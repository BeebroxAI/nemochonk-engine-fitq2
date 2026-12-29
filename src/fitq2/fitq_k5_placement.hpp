#pragma once
// K5a placement calculator on real manifest data (host-only).
// - balanced_owners ported bit-exactly from build_full_manifest.balanced_owners (same order, double precision, tie-breaks).
// - Layer sets from config (K5Config exl3_moe_layers; S_R4_11 placeholder until freeze) + exact 102-set suite.
// - ONE allocated slab per (layer, format=FITQ2, device) holding that (layer, device)'s FITQ2 expert pairs (on FITQ2-format
//   MoE layers) AND all FITQ2-replaced non-expert linears on that device (all 413 R linears: 412 non-head + output.weight
//   sliced row-wise across cards 0 and 1 as slab_layer=-1 slabs). EXL3-format MoE layers keep EXL3 expert bytes while their
//   non-expert FITQ2 tensors live in FITQ2 slabs (no double counting, no missing bytes).
// - Packed sign bits stored on device (s_in_bits/s_out_bits); sign_in shared once per slab.
#include "fitq_runtime_budget.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace fitq {
namespace k5 {

constexpr uint64_t K5_GIB = 1024ull * 1024ull * 1024ull;

// Exact CPython MT19937 + init_by_array(seed int) + getrandbits + randbelow + sample port.
struct PyMT19937 {
    uint32_t mt[624];
    int mti = 625;
    explicit PyMT19937(uint32_t seed_word) { init_by_array(&seed_word, 1); }
    void init_genrand(uint32_t s) {
        mt[0] = s;
        for (int i = 1; i < 624; ++i) mt[i] = uint32_t(1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + uint32_t(i));
        mti = 624;
    }
    void init_by_array(const uint32_t* key, int key_length) {
        init_genrand(19650218u);
        int i = 1, j = 0;
        int k = 624 > key_length ? 624 : key_length;
        for (; k; --k) {
            mt[i] = uint32_t((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + uint32_t(j));
            ++i; ++j;
            if (i >= 624) { mt[0] = mt[623]; i = 1; }
            if (j >= key_length) j = 0;
        }
        for (k = 623; k; --k) {
            mt[i] = uint32_t((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - uint32_t(i));
            ++i;
            if (i >= 624) { mt[0] = mt[623]; i = 1; }
        }
        mt[0] = 0x80000000u;
    }
    uint32_t genrand_uint32() {
        uint32_t y;
        static const uint32_t mag01[2] = {0u, 0x9908b0dfu};
        if (mti >= 624) {
            int kk;
            for (kk = 0; kk < 624 - 397; ++kk) {
                y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
                mt[kk] = mt[kk + 397] ^ (y >> 1) ^ mag01[y & 1u];
            }
            for (; kk < 623; ++kk) {
                y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
                mt[kk] = mt[kk - 227] ^ (y >> 1) ^ mag01[y & 1u];
            }
            y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
            mt[623] = mt[396] ^ (y >> 1) ^ mag01[y & 1u];
            mti = 0;
        }
        y = mt[mti++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    uint32_t getrandbits(int k) {
        if (k <= 0) return 0;
        if (k <= 32) return genrand_uint32() >> (32 - k);
        return genrand_uint32();
    }
    uint32_t randbelow(int n) {
        if (n <= 0) return 0;
        uint32_t t = uint32_t(n); int k = 0;
        while (t) { ++k; t >>= 1; }
        uint32_t r = getrandbits(k);
        while (r >= uint32_t(n)) r = getrandbits(k);
        return r;
    }
    std::vector<int> sample(const std::vector<int>& population, int k) {
        std::vector<int> result(static_cast<size_t>(k));
        int n = int(population.size());
        int p4 = 1;
        while (p4 < k * 3) p4 *= 4;
        int setsize = 21 + p4;
        if (setsize > n) {
            std::vector<int> pool = population;
            for (int i = 0; i < k; ++i) {
                int j = int(randbelow(n - i));
                result[size_t(i)] = pool[size_t(j)];
                pool[size_t(j)] = pool[size_t(n - i - 1)];
            }
        } else {
            std::set<int> selected;
            for (int i = 0; i < k; ++i) {
                int j = int(randbelow(n));
                while (selected.count(j)) j = int(randbelow(n));
                selected.insert(j);
                result[size_t(i)] = population[size_t(j)];
            }
        }
        return result;
    }
};

// Exact port of build_full_manifest.balanced_owners for flat pair indexing (lidx*512 + e), with moe_layers sorted ascending.
inline std::optional<std::vector<int>> balanced_owners_exact(
    const std::vector<int64_t>& sizes, const std::vector<int>& moe_layers,
    const std::vector<uint64_t>& routes_counts, const std::vector<int>& routes_tokens,
    std::array<int64_t, 3> room, const std::array<double, 3>& expert_ms, double trunk_ms) {
    const size_t NL = moe_layers.size();
    const size_t NS = NL * 512;
    std::vector<std::tuple<double, int, int, int>> ranked;
    ranked.reserve(NS);
    for (size_t lidx = 0; lidx < NL; ++lidx) {
        std::vector<int> experts(512);
        std::iota(experts.begin(), experts.end(), 0);
        std::sort(experts.begin(), experts.end(), [&](int a, int b) {
            uint64_t ca = routes_counts[lidx * 512 + size_t(a)], cb = routes_counts[lidx * 512 + size_t(b)];
            if (ca != cb) return ca > cb;
            return a < b;
        });
        double tokens = double(routes_tokens[lidx]);
        const int len_experts = 512;
        for (int rank = 0; rank < len_experts; ++rank) {
            int expert = experts[size_t(rank)];
            uint64_t cnt = routes_counts[lidx * 512 + size_t(expert)];
            double share = (double(cnt) + 10.0 / double(len_experts)) / (tokens + 1.0);
            ranked.emplace_back(-share, rank, int(lidx), expert);
        }
    }
    std::sort(ranked.begin(), ranked.end());

    std::vector<std::array<double, 3>> load(NL);
    for (size_t lidx = 0; lidx < NL; ++lidx) load[lidx] = {trunk_ms, 0.0, 10.0 * expert_ms[2]};
    std::vector<int> owners(NS, 2);
    int64_t sum_sizes = 0;
    for (int64_t s : sizes) sum_sizes += s;
    room[2] -= sum_sizes;

    auto move_pair = [&](size_t lidx, int expert, double share_arg, int device) {
        size_t idx = lidx * 512 + size_t(expert);
        int64_t sz = sizes[idx];
        owners[idx] = device;
        room[size_t(device)] -= sz;
        room[2] += sz;
        load[lidx][size_t(device)] += share_arg * expert_ms[size_t(device)];
        load[lidx][2] -= share_arg * expert_ms[2];
    };

    for (const auto& item : ranked) {
        double share = std::get<0>(item);
        size_t lidx = size_t(std::get<2>(item));
        int expert = std::get<3>(item);
        size_t idx = lidx * 512 + size_t(expert);
        int best_d = -1; double best_after = 0.0;
        for (int d = 0; d < 2; ++d) {
            if (room[size_t(d)] >= sizes[idx]) {
                double after = load[lidx][size_t(d)] - share * expert_ms[size_t(d)];
                if (best_d < 0 || after < best_after) { best_d = d; best_after = after; }
            }
        }
        if (best_d >= 0 && best_after < load[lidx][2]) move_pair(lidx, expert, -share, best_d);
    }
    for (auto it = ranked.rbegin(); it != ranked.rend(); ++it) {
        if (room[2] >= 0) break;
        size_t lidx = size_t(std::get<2>(*it));
        int expert = std::get<3>(*it);
        size_t idx = lidx * 512 + size_t(expert);
        if (owners[idx] == 2) {
            int best_d = -1; double best_load = 0.0;
            for (int d = 0; d < 2; ++d) {
                if (room[size_t(d)] >= sizes[idx]) {
                    if (best_d < 0 || load[lidx][size_t(d)] < best_load) { best_d = d; best_load = load[lidx][size_t(d)]; }
                }
            }
            if (best_d >= 0) move_pair(lidx, expert, -std::get<0>(*it), best_d);
        }
    }
    if (room[2] < 0) return std::nullopt;
    return owners;
}

// One per-device non-expert FITQ2 linear placement record (412 non-head + 2 head card slices = 414 records / 413 mk keys).
struct K5NonExpItem {
    std::string rec_key, mk;
    int slab_layer = -1, head_card = -1, dev = 0;  // head_card: -1 normal, 0/1 card slice of output.weight
    int code_id = 0, W = 0, N = 0, K = 0, rot_in = 128, rot_out = 128;  // N is slice-local output rows on this device
    float unit = 0, centre = 0;
    std::vector<std::string> part_phys;             // [streams, s_row] (+ out_signs if rot_out > 1)
    std::vector<uint64_t> part_bytes;               // total slice bytes stored on this device's slab per part
    std::vector<uint64_t> part_outer_count;         // outer loop count reading source (1 for contiguous; K/16 for head streams)
    std::vector<uint64_t> part_src_stride;          // source byte stride between consecutive outer blocks
    std::vector<uint64_t> part_src_off;             // base source byte offset of slice within outer 0
    std::string sign_phys;
    uint64_t sign_bytes = 0;
    int64_t exl3_replaced_bytes = 0;                // EXL3 bytes unloaded from this device by replacing this record
};

struct K5Data {
    std::vector<int> moe_layers;
    int n_experts = 512;
    std::vector<int> m_list;
    std::vector<int64_t> exl3_pair_bytes;
    std::vector<int64_t> fq_pair_parts_sum;
    std::vector<int64_t> dn_sign_bytes_flat;
    std::vector<int64_t> gu_sign_bytes_per_layer;
    std::vector<std::string> gu_sign_phys_per_layer;
    std::vector<std::string> dn_sign_phys_flat;
    std::vector<std::array<uint64_t, 6>> expert_part_bytes_per_layer;
    std::vector<K5NonExpItem> nonexp_items;
    int router_device = 1;
    std::vector<int> unpruned_layers, s_r4_11_from_halo;
    std::vector<std::vector<int>> sets102;
    std::array<int64_t, 3> caps_expert_bytes{13010343488ll, 31770285568ll, int64_t(100.05 * double(K5_GIB))};
    double halo_start_gib = 100.05, halo_step_gib = 0.01, halo_max_gib = 100.30;
    int64_t vram_total_bytes[2] = {34208743424ll, 34208743424ll};
    int64_t nonweight_base_bytes[2] = {0, 0};
    int64_t ex_nonexp_live_bytes[2] = {0, 0};
    std::vector<int> expert_code_per_layer;  // CodeId, one per MoE layer; fq3p5 if the data file names none
    const CodeSpec& expert_code(size_t lidx) const { return *code_spec_by_id(expert_code_per_layer.at(lidx)); }

    static K5Data from_json(const nlohmann::json& j) {
        K5Data d;
        d.moe_layers = j.at("moe_layers").get<std::vector<int>>();
        d.n_experts = j.at("n_experts").get<int>();
        d.m_list = j.at("m_list").get<std::vector<int>>();
        d.exl3_pair_bytes = j.at("exl3_pair_bytes_flat").get<std::vector<int64_t>>();
        d.fq_pair_parts_sum = j.at("fq_pair_parts_sum_flat").get<std::vector<int64_t>>();
        d.dn_sign_bytes_flat = j.at("dn_sign_bytes_flat").get<std::vector<int64_t>>();
        d.gu_sign_bytes_per_layer = j.at("gu_sign_bytes_per_layer").get<std::vector<int64_t>>();
        d.gu_sign_phys_per_layer = j.at("gu_sign_phys_per_layer").get<std::vector<std::string>>();
        d.dn_sign_phys_flat = j.at("dn_sign_phys_flat").get<std::vector<std::string>>();
        d.expert_part_bytes_per_layer.clear();
        for (const auto& arr : j.at("expert_part_bytes_per_layer")) {
            std::array<uint64_t, 6> a{};
            for (int i = 0; i < 6; ++i) a[size_t(i)] = arr.at(size_t(i)).get<uint64_t>();
            d.expert_part_bytes_per_layer.push_back(a);
        }
        d.expert_code_per_layer.assign(d.moe_layers.size(), CODE_FQ3P5);
        if (j.contains("expert_code_per_layer")) {
            const auto names = j.at("expert_code_per_layer").get<std::vector<std::string>>();
            if (names.size() != d.moe_layers.size()) throw std::runtime_error("expert_code_per_layer: one code per MoE layer expected");
            for (size_t i = 0; i < names.size(); ++i) {
                if (names[i] != "fq3p5" && names[i] != "fq3") throw std::runtime_error("expert_code_per_layer: no expert kernel for " + names[i]);
                d.expert_code_per_layer[i] = code_spec_by_name(names[i])->code_id;
            }
        }
        for (size_t i = 0; i < d.moe_layers.size(); ++i) {  // both products of an expert have M * 1536 weights
            const uint64_t streams = uint64_t(d.m_list.at(i)) * 1536 / 256 * uint64_t(d.expert_code(i).W) * 4;
            if (d.expert_part_bytes_per_layer.at(i)[0] != streams || d.expert_part_bytes_per_layer[i][3] != streams)
                throw std::runtime_error("expert bytes of layer " + std::to_string(d.moe_layers[i]) + " do not match its code");
        }
        d.nonexp_items.clear();
        if (j.contains("router_device")) d.router_device = j.at("router_device").get<int>();
        for (const auto& e : j.at("nonexp_items")) {
            K5NonExpItem it;
            it.rec_key = e.at("rec_key").get<std::string>();
            it.mk = e.at("mk").get<std::string>();
            it.slab_layer = e.at("slab_layer").get<int>();
            it.head_card = e.at("head_card").get<int>();
            it.dev = e.at("dev").get<int>();
            it.code_id = e.at("code_id").get<int>(); it.W = e.at("W").get<int>();
            it.N = e.at("N").get<int>(); it.K = e.at("K").get<int>();
            it.rot_in = e.at("rot_in").get<int>(); it.rot_out = e.at("rot_out").get<int>();
            it.unit = e.at("unit").get<float>(); it.centre = e.at("centre").get<float>();
            it.part_phys = e.at("part_phys").get<std::vector<std::string>>();
            it.part_bytes = e.at("part_bytes").get<std::vector<uint64_t>>();
            it.part_outer_count = e.at("part_outer_count").get<std::vector<uint64_t>>();
            it.part_src_stride = e.at("part_src_stride").get<std::vector<uint64_t>>();
            it.part_src_off = e.at("part_src_off").get<std::vector<uint64_t>>();
            it.sign_phys = e.value("sign_phys", std::string());
            it.sign_bytes = e.value("sign_bytes", uint64_t(0));
            it.exl3_replaced_bytes = e.value("exl3_replaced_bytes", int64_t(0));
            d.nonexp_items.push_back(std::move(it));
        }
        d.unpruned_layers = j.at("unpruned_layers").get<std::vector<int>>();
        d.s_r4_11_from_halo = j.at("s_r4_11_from_halo").get<std::vector<int>>();
        d.sets102.clear();
        for (const auto& s : j.at("sets102")) d.sets102.push_back(s.get<std::vector<int>>());
        d.caps_expert_bytes[0] = j.at("caps_expert_bytes").at("0").get<int64_t>();
        d.caps_expert_bytes[1] = j.at("caps_expert_bytes").at("1").get<int64_t>();
        d.halo_start_gib = j.at("halo_caps_gib_sweep").at("start").get<double>();
        d.halo_step_gib = j.at("halo_caps_gib_sweep").at("step").get<double>();
        d.halo_max_gib = j.at("halo_caps_gib_sweep").at("max").get<double>();
        for (int i = 0; i < 2; ++i) {
            std::string k = std::to_string(i);
            d.vram_total_bytes[i] = j.at("vram_total_bytes").at(k).get<int64_t>();
            d.nonweight_base_bytes[i] = j.at("nonweight_base_bytes").at(k).get<int64_t>();
            d.ex_nonexp_live_bytes[i] = j.at("ex_nonexp_live_bytes").at(k).get<int64_t>();
        }
        return d;
    }

    bool is_moe_layer(int L) const {
        return std::binary_search(moe_layers.begin(), moe_layers.end(), L);
    }
    int moe_lidx(int L) const {
        auto it = std::lower_bound(moe_layers.begin(), moe_layers.end(), L);
        return (it != moe_layers.end() && *it == L) ? int(it - moe_layers.begin()) : -1;
    }
    bool layer_is_exl3(int L, const std::vector<int>& exl3_moe_layers) const {
        if (!is_moe_layer(L)) return true;
        return std::find(exl3_moe_layers.begin(), exl3_moe_layers.end(), L) != exl3_moe_layers.end();
    }
};

inline uint64_t align4u(uint64_t x) { return (x + 3ull) & ~3ull; }
inline uint64_t ws_align256(uint64_t x) { return (x + 255ull) & ~255ull; }

// Canonical workspace layout shared by placement budget and runtime kernel pointer offsets.
// Linear regions are sized for one linear slice of T_slice tokens (runtime linear loop always slices to <= T_slice).
struct K5WsOffsets {
    // Piece A (contiguous main WS slab, offsets relative to Piece A base):
    uint64_t exp_xf32 = 0, exp_yf32 = 0, exp_eids = 0, exp_tok = 0, exp_slot = 0, exp_table = 0, exp_end = 0;
    uint64_t x_rot = 0, q8 = 0, sx = 0, cb8 = 0, sin_f32 = 0, y_f32 = 0, y_bf16 = 0, total_used = 0;
    uint64_t hx_rot = 0, hq8 = 0, hsx = 0, hcb8 = 0, hsin = 0;  // dedicated head-only activation scratch
    uint64_t ks_ws = 0, hks_ws = 0;          // K3 GEMV K-split partials: slot 0 (router/main stream) vs slot 1 (head stream)
    uint64_t hy_f32 = 0, hy_bf16 = 0;        // head-only bf16 output conversion scratch (disjoint from slot 0)
    uint64_t main_slab_used = 0, expert_slab_used = 0;
    // Piece B (contiguous expert scratch slab, offsets relative to Piece B base): 1 stream slot x (ExpWS, GrpWS); slot-1 fields zeroed
    uint64_t ew_exp_off[2] = {0, 0}, ew_grp_off[2] = {0, 0};
};
inline K5WsOffsets compute_k5_ws_offsets(uint64_t max_nonexp_K, uint64_t max_bf16_N, uint64_t T_slice,
                                        uint64_t P_call, uint64_t sizeof_pair_pod) {
    K5WsOffsets o;
    uint64_t c = 0;
    auto take = [&](uint64_t bytes) { c = ws_align256(c); uint64_t off = c; c += bytes; return off; };
    const uint64_t P_f32 = std::max<uint64_t>(P_call, uint64_t(k5::K5_EXP_STAGE_PRODUCTS));
    const uint64_t P_idx = std::max<uint64_t>(P_call, uint64_t(k5::K5_EXP_IDX_CAP));
    o.exp_xf32 = take(P_f32 * 1536ull * 4ull);
    o.exp_yf32 = take(P_f32 * 1536ull * 4ull);
    o.exp_eids = take(P_idx * 4ull);
    o.exp_tok = take(P_idx * 4ull);
    o.exp_slot = take(P_idx * 4ull);
    o.exp_table = take(512ull * sizeof_pair_pod);
    o.exp_end = c;
    if (max_nonexp_K > 0) {
        // K3 linear slot 0 (router / main stream):
        // Partial sums share the rotated input's space: that is read for the last time before the multiplication, on the same stream.
        o.x_rot = o.ks_ws = take(std::max<uint64_t>(T_slice * max_nonexp_K * 4ull, k3_ks_ws_alloc_bytes()));
        o.q8 = take(T_slice * max_nonexp_K * 1ull);
        o.sx = take(T_slice * (max_nonexp_K / 128ull) * 4ull);
        o.cb8 = take(T_slice * (max_nonexp_K / 128ull) * 4ull);
        o.sin_f32 = take(max_nonexp_K * 4ull);
        o.y_f32 = max_bf16_N > 0 ? take(T_slice * max_bf16_N * 4ull) : 0;
        o.y_bf16 = max_bf16_N > 0 ? take(T_slice * max_bf16_N * 2ull) : 0;
        // K3 linear slot 1 (head stream): completely disjoint activation, output, and ks_ws scratch:
        o.hx_rot = o.hks_ws = take(std::max<uint64_t>(T_slice * max_nonexp_K * 4ull, k3_ks_ws_alloc_bytes()));
        o.hq8 = take(T_slice * max_nonexp_K * 1ull);
        o.hsx = take(T_slice * (max_nonexp_K / 128ull) * 4ull);
        o.hcb8 = take(T_slice * (max_nonexp_K / 128ull) * 4ull);
        o.hsin = take(max_nonexp_K * 4ull);
        o.hy_f32 = max_bf16_N > 0 ? take(T_slice * max_bf16_N * 4ull) : 0;
        o.hy_bf16 = max_bf16_N > 0 ? take(T_slice * max_bf16_N * 2ull) : 0;
    }
    o.main_slab_used = c;

    uint64_t ew4[4] = {0, 0, 0, 0};
    o.expert_slab_used = k5_expert_scratch_piece_offsets(ew4);
    o.ew_exp_off[0] = ew4[0]; o.ew_grp_off[0] = ew4[1];
    o.ew_exp_off[1] = ew4[2]; o.ew_grp_off[1] = ew4[3];
    o.total_used = o.main_slab_used + o.expert_slab_used;
    return o;
}

inline uint64_t k5_nonexp_act_workspace_bytes(uint64_t T_slice, uint64_t K, uint64_t N) {
    if (K == 0 || N == 0) return 0;
    return T_slice * K * 4ull + T_slice * K + 2ull * T_slice * (K / 128ull) * 4ull + K * 4ull
         + T_slice * N * 4ull + T_slice * N * 2ull;
}
constexpr int K5_EXPERT_CALL_PRODUCTS = 256;
inline uint64_t k5_expert_staging_workspace_bytes(uint64_t P_call, uint64_t sizeof_pair_pod) {
    return compute_k5_ws_offsets(0, 0, 1, P_call, sizeof_pair_pod).exp_end;
}
inline uint64_t k5_device_runtime_workspace_bytes(int dev, uint64_t max_nonexp_K, uint64_t max_bf16_N,
                                                 uint64_t T_slice, uint64_t P_call, uint64_t sizeof_pair_pod) {
    (void)dev;
    return compute_k5_ws_offsets(max_nonexp_K, max_bf16_N, T_slice, P_call, sizeof_pair_pod).total_used;
}

struct K5SlabMember {
    std::string phys, key_tag;
    uint64_t offset = 0, bytes = 0, raw_bytes = 0;
    int dev = -1, linear_slot_idx = -1, linear_part = 0, shared_sign_kind = 0;
    // Source slicing fields (defaults = whole contiguous tensor read):
    uint64_t src_outer_count = 1, src_stride = 0, src_off = 0;
    int slice_tag = -1;  // -1 unsplit; >=0 card index for row-split physical tensors (ownership key phys+":card"+slice_tag)
};

struct K5LinearSlot {
    bool is_expert = false, is_gate_up = true;
    int layer_L = 0, lidx = 0, e_or_attn = 0, nonexp_idx = -1, dev = 0, slab_idx = -1;
    uint64_t streams_off = 0, srow_off = 0, os_off = 0, sib_off = 0;
    int N = 0, K = 0, W = 0, code_id = 0, rot_in = 128, rot_out = 128;
    float unit = 0, centre = 0;
};

struct K5Slab {
    int layer_L = 0, lidx = 0, format = 1, dev = -1;  // format 1 = FITQ2 slab (unique per (layer_L, format, dev))
    uint64_t expert_part_bytes = 0, attn_part_bytes = 0, total_bytes = 0;  // attn_part_bytes = non-expert FITQ2 member bytes
    std::vector<K5SlabMember> members;
};

struct K5SetPlan {
    std::vector<int> exl3_moe_layers;
    std::vector<int> owners_flat;  // [36*512]
    std::array<uint64_t, 3> fitq_expert_slab_bytes{0, 0, 0}, fitq_nonexp_slab_bytes{0, 0, 0}, fitq_slab_total_bytes{0, 0, 0};
    std::array<uint64_t, 3> exl3_expert_bytes{0, 0, 0}, expert_total_bytes{0, 0, 0};
    std::array<uint64_t, 3> nonexp_after_bytes{0, 0, 0}, total_vram_after_bytes{0, 0, 0}, free_vram_after_bytes{0, 0, 0};
    std::array<uint64_t, 3> fitq_runtime_ws_bytes{0, 0, 0};
    std::array<uint64_t, 3> ws_main_slab_bytes{0, 0, 0}, ws_expert_slab_bytes{0, 0, 0};
    std::array<int64_t, 3> new_ws_delta_bytes{0, 0, 0};
    uint64_t pair_pod_bytes = 0;
    std::array<uint64_t, 3> exl3_replaced_nonexp_bytes{0, 0, 0};
    std::array<uint64_t, 3> max_nonexp_k_dev{0, 0, 0}, max_nonexp_n_dev{0, 0, 0}, max_bf16_n_dev{0, 0, 0};
    std::array<int64_t, 3> caps_bytes{0, 0, 0};
    uint64_t halo_ws_plus_staging_bytes = 0, halo_ws_plus_staging_cap_bytes = 0;
    std::vector<K5Slab> slabs;
    std::vector<K5LinearSlot> linears;
    bool owners_ok = false, slab_sums_consistent = true, caps_fit = false, ws_fit = false, vram_envelope_ok = false, fit_ok = false;
    int n_fitq_slabs = 0;
    uint64_t t_slice = 263;
    bool expect_full_nonexp = true;
};

inline K5SetPlan build_set_plan(const K5Data& data, const std::vector<int>& S_exl3_layers, int64_t halo_cap_bytes,
                                const std::vector<uint64_t>& routes_counts, const std::vector<int>& routes_tokens,
                                uint64_t T_slice, uint64_t sizeof_pair_pod,
                                uint64_t ws_cap_per_device_bytes, int64_t halo_ws_plus_staging_cap_bytes, uint64_t pinned_staging_bytes,
                                bool store_members, const std::vector<int>* fixed_owners = nullptr) {
    // With fixed_owners the plan's own expert owners are used instead of the balancing rule. All size checks below still apply.
    K5SetPlan out;
    if (halo_ws_plus_staging_cap_bytes < 0 || halo_cap_bytes <= 0) { out.fit_ok = false; return out; }
    out.exl3_moe_layers = S_exl3_layers;
    std::sort(out.exl3_moe_layers.begin(), out.exl3_moe_layers.end());
    std::set<int> Sset(out.exl3_moe_layers.begin(), out.exl3_moe_layers.end());
    out.pair_pod_bytes = sizeof_pair_pod;
    out.halo_ws_plus_staging_cap_bytes = halo_ws_plus_staging_cap_bytes;

    for (const auto& it : data.nonexp_items) {
        if (it.dev >= 0 && it.dev < 3) {
            out.max_nonexp_k_dev[size_t(it.dev)] = std::max(out.max_nonexp_k_dev[size_t(it.dev)], uint64_t(it.K));
            out.max_nonexp_n_dev[size_t(it.dev)] = std::max(out.max_nonexp_n_dev[size_t(it.dev)], uint64_t(it.N));
            if (it.mk.find("routed_expert_down_proj.") != std::string::npos || it.mk.find("routed_expert_up_proj.") != std::string::npos) {
                out.max_bf16_n_dev[size_t(it.dev)] = std::max(out.max_bf16_n_dev[size_t(it.dev)], uint64_t(it.N));
            }
        }
    }
    // lower each R9700 expert cap by the exact new runtime WS bytes added on that card.
    for (int d = 0; d < 3; ++d) {
        K5WsOffsets wsd = compute_k5_ws_offsets(out.max_nonexp_k_dev[size_t(d)], out.max_bf16_n_dev[size_t(d)],
                                                T_slice, K5_EXPERT_CALL_PRODUCTS, sizeof_pair_pod);
        out.ws_main_slab_bytes[size_t(d)] = wsd.main_slab_used;
        out.ws_expert_slab_bytes[size_t(d)] = wsd.expert_slab_used;
        uint64_t ws = wsd.total_used;
        uint64_t lws = k5_legacy_runtime_ws_bytes(out.max_nonexp_k_dev[size_t(d)], out.max_bf16_n_dev[size_t(d)],
                                                  T_slice, K5_EXPERT_CALL_PRODUCTS, sizeof_pair_pod);
        out.new_ws_delta_bytes[size_t(d)] = int64_t(ws) - int64_t(lws);
    }
    out.caps_bytes = {data.caps_expert_bytes[0] - out.new_ws_delta_bytes[0],
                      data.caps_expert_bytes[1] - out.new_ws_delta_bytes[1], halo_cap_bytes};

    const size_t NL = data.moe_layers.size();
    std::vector<int64_t> mixed(NL * 512);
    for (size_t lidx = 0; lidx < NL; ++lidx) {
        bool exl3_layer = Sset.count(data.moe_layers[lidx]) > 0;
        for (int e = 0; e < 512; ++e) {
            size_t idx = lidx * 512 + size_t(e);
            mixed[idx] = exl3_layer ? data.exl3_pair_bytes[idx] : (data.fq_pair_parts_sum[idx] + data.dn_sign_bytes_flat[idx]);
        }
    }
    const std::array<double, 3> expert_ms{28.3, 17.3, 37.5};
    auto owners_opt = fixed_owners ? std::optional<std::vector<int>>(*fixed_owners)
                                   : balanced_owners_exact(mixed, data.moe_layers, routes_counts, routes_tokens,
                                                           {out.caps_bytes[0], out.caps_bytes[1], out.caps_bytes[2]}, expert_ms, 1500.0);
    if (!owners_opt) { out.fit_ok = false; return out; }
    out.owners_flat = *owners_opt;
    out.owners_ok = out.owners_flat.size() == NL * 512;
    for (int d : out.owners_flat) if (d < 0 || d > 2) out.owners_ok = false;
    if (!out.owners_ok) { out.fit_ok = false; return out; }

    std::map<std::pair<int, int>, int> slab_id_of;  // (layer_L, dev) -> slab index (format always 1 = FITQ2)
    std::map<int, std::map<std::string, uint64_t>> slab_sign_offsets;

    auto get_or_add_slab = [&](int layer_L, int lidx, int d) -> int {
        auto key = std::make_pair(layer_L, d);
        auto it = slab_id_of.find(key);
        if (it != slab_id_of.end()) return it->second;
        int id = int(out.slabs.size());
        K5Slab s; s.layer_L = layer_L; s.lidx = lidx; s.format = 1; s.dev = d;
        out.slabs.push_back(std::move(s));
        slab_id_of[key] = id;
        return id;
    };

    auto add_member = [&](int sidx, const std::string& phys, uint64_t raw_bytes, int lin_slot_idx, int lin_part, int ss_kind,
                          bool is_expert_bytes, bool is_nonexp_bytes,
                          uint64_t outer_cnt = 1, uint64_t stride_b = 0, uint64_t src_off_b = 0, int slice_tag = -1) -> uint64_t {
        K5Slab& s = out.slabs[size_t(sidx)];
        uint64_t off = align4u(s.total_bytes);
        uint64_t alloc_b = align4u(raw_bytes);
        s.total_bytes = off + alloc_b;
        if (is_expert_bytes) s.expert_part_bytes += alloc_b;
        if (is_nonexp_bytes) s.attn_part_bytes += alloc_b;
        if (store_members) {
            K5SlabMember m;
            m.phys = phys; m.offset = off; m.bytes = alloc_b; m.raw_bytes = raw_bytes; m.dev = s.dev;
            m.linear_slot_idx = lin_slot_idx; m.linear_part = lin_part; m.shared_sign_kind = ss_kind;
            m.src_outer_count = outer_cnt == 0 ? 1 : outer_cnt; m.src_stride = stride_b; m.src_off = src_off_b;
            m.slice_tag = slice_tag;
            m.key_tag = phys + "@d" + std::to_string(s.dev) + "@off" + std::to_string(off);
            s.members.push_back(std::move(m));
        }
        return off;
    };

    auto ensure_slab_sign = [&](int sidx, const std::string& phys, uint64_t bytes, int ss_kind) -> uint64_t {
        auto& m = slab_sign_offsets[size_t(sidx)];
        auto it = m.find(phys);
        if (it != m.end()) return it->second;
        uint64_t off = add_member(sidx, phys, bytes, -1, 0, ss_kind, ss_kind == 1, ss_kind == 2);
        m[phys] = off;
        return off;
    };

    // 1. ALL 413 non-expert FITQ2 linears (414 per-device placement records) — on every layer format, plus head card slices.
    for (size_t ni = 0; ni < data.nonexp_items.size(); ++ni) {
        const K5NonExpItem& it = data.nonexp_items[ni];
        int sidx = get_or_add_slab(it.slab_layer, data.moe_lidx(it.slab_layer), it.dev);
        int ls_idx = -1;
        if (store_members) {
            K5LinearSlot slot;
            slot.is_expert = false; slot.is_gate_up = false; slot.layer_L = it.slab_layer;
            slot.lidx = data.moe_lidx(it.slab_layer); slot.nonexp_idx = int(ni); slot.e_or_attn = it.head_card;
            slot.dev = it.dev; slot.slab_idx = sidx;
            slot.N = it.N; slot.K = it.K; slot.W = it.W; slot.code_id = it.code_id;
            slot.rot_in = it.rot_in; slot.rot_out = it.rot_out; slot.unit = it.unit; slot.centre = it.centre;
            ls_idx = int(out.linears.size());
            out.linears.push_back(slot);
        }
        for (size_t p = 0; p < it.part_phys.size(); ++p) {
            uint64_t outer_cnt = p < it.part_outer_count.size() ? it.part_outer_count[p] : 1;
            uint64_t stride_b = p < it.part_src_stride.size() ? it.part_src_stride[p] : 0;
            uint64_t src_off_b = p < it.part_src_off.size() ? it.part_src_off[p] : 0;
            uint64_t off = add_member(sidx, it.part_phys[p], it.part_bytes[p], ls_idx, int(p), 0, false, true,
                                      outer_cnt, stride_b, src_off_b, it.head_card);
            if (store_members) {
                K5LinearSlot& sl = out.linears[size_t(ls_idx)];
                if (p == 0) sl.streams_off = off; else if (p == 1) sl.srow_off = off; else if (p == 2) sl.os_off = off;
            }
        }
        uint64_t sib_off = it.sign_phys.empty() ? 0 : ensure_slab_sign(sidx, it.sign_phys, it.sign_bytes, 2);
        if (store_members) out.linears[size_t(ls_idx)].sib_off = sib_off;
        out.exl3_replaced_nonexp_bytes[size_t(it.dev)] += uint64_t(it.exl3_replaced_bytes);
    }

    // 2. FITQ2 expert pairs on non-EXL3 MoE layers (shared slabs with that layer's non-expert FITQ2 items on same device).
    for (size_t lidx = 0; lidx < NL; ++lidx) {
        int L = data.moe_layers[lidx];
        if (Sset.count(L)) continue;
        const auto& epb = data.expert_part_bytes_per_layer[lidx];
        const CodeSpec& code = data.expert_code(lidx);
        int M = data.m_list[lidx];
        for (int d = 0; d < 3; ++d) {
            bool any_pair = false;
            for (int e = 0; e < 512; ++e) if (out.owners_flat[lidx * 512 + size_t(e)] == d) any_pair = true;
            if (!any_pair) continue;
            int sidx = get_or_add_slab(L, int(lidx), d);
            uint64_t gu_sib_off = ensure_slab_sign(sidx, data.gu_sign_phys_per_layer[lidx],
                                                   uint64_t(data.gu_sign_bytes_per_layer[lidx]), 1);
            for (int e = 0; e < 512; ++e) {
                size_t idx = lidx * 512 + size_t(e);
                if (out.owners_flat[idx] != d) continue;
                std::string gu_mk = "layers." + std::to_string(L) + ".experts." + std::to_string(e) + ".gate_up";
                std::string dn_mk = "layers." + std::to_string(L) + ".experts." + std::to_string(e) + ".down";
                int gu_ls = -1;
                if (store_members) {
                    K5LinearSlot slot;
                    slot.is_expert = true; slot.is_gate_up = true; slot.layer_L = L; slot.lidx = int(lidx);
                    slot.e_or_attn = e; slot.dev = d; slot.slab_idx = sidx;
                    slot.N = M; slot.K = 1536; slot.W = code.W; slot.code_id = code.code_id; slot.rot_in = 128; slot.rot_out = 128;
                    slot.unit = f32_from_hex(code.unit_hex); slot.centre = code.centre;
                    slot.sib_off = gu_sib_off;
                    gu_ls = int(out.linears.size());
                    out.linears.push_back(slot);
                }
                const uint64_t gu_sizes[3] = {epb[0], epb[1], epb[2]};
                const char* gu_suf[3] = {".streams", ".s_row", ".out_signs"};
                for (int p = 0; p < 3; ++p) {
                    uint64_t off = add_member(sidx, gu_mk + gu_suf[p], gu_sizes[p], gu_ls, p, 0, true, false);
                    if (store_members) {
                        K5LinearSlot& sl = out.linears[size_t(gu_ls)];
                        if (p == 0) sl.streams_off = off; else if (p == 1) sl.srow_off = off; else sl.os_off = off;
                    }
                }
                int dn_ls = -1;
                if (store_members) {
                    K5LinearSlot slot;
                    slot.is_expert = true; slot.is_gate_up = false; slot.layer_L = L; slot.lidx = int(lidx);
                    slot.e_or_attn = e; slot.dev = d; slot.slab_idx = sidx;
                    slot.N = 1536; slot.K = M; slot.W = code.W; slot.code_id = code.code_id; slot.rot_in = 128; slot.rot_out = 128;
                    slot.unit = f32_from_hex(code.unit_hex); slot.centre = code.centre;
                    dn_ls = int(out.linears.size());
                    out.linears.push_back(slot);
                }
                const uint64_t dn_sizes[3] = {epb[3], epb[4], epb[5]};
                const char* dn_suf[3] = {".streams", ".s_row", ".out_signs"};
                for (int p = 0; p < 3; ++p) {
                    uint64_t off = add_member(sidx, dn_mk + dn_suf[p], dn_sizes[p], dn_ls, p, 0, true, false);
                    if (store_members) {
                        K5LinearSlot& sl = out.linears[size_t(dn_ls)];
                        if (p == 0) sl.streams_off = off; else if (p == 1) sl.srow_off = off; else sl.os_off = off;
                    }
                }
                uint64_t dn_sib_off = add_member(sidx, data.dn_sign_phys_flat[idx], uint64_t(data.dn_sign_bytes_flat[idx]),
                                                 dn_ls, 3, 0, true, false);
                if (store_members) out.linears[size_t(dn_ls)].sib_off = dn_sib_off;
            }
        }
    }

    uint64_t halo_ws_bytes = k5_device_runtime_workspace_bytes(2, 0, 0, T_slice, K5_EXPERT_CALL_PRODUCTS, sizeof_pair_pod);
    out.halo_ws_plus_staging_bytes = halo_ws_bytes + pinned_staging_bytes;
    bool ws_limits_ok = true;
    for (const auto& s : out.slabs) {
        if (s.expert_part_bytes + s.attn_part_bytes != s.total_bytes) out.slab_sums_consistent = false;
        out.fitq_expert_slab_bytes[size_t(s.dev)] += s.expert_part_bytes;
        out.fitq_nonexp_slab_bytes[size_t(s.dev)] += s.attn_part_bytes;
    }
    for (size_t lidx = 0; lidx < NL; ++lidx) {
        bool exl3_layer = Sset.count(data.moe_layers[lidx]) > 0;
        for (int e = 0; e < 512; ++e) {
            size_t idx = lidx * 512 + size_t(e);
            int d = out.owners_flat[idx];
            if (exl3_layer) out.exl3_expert_bytes[size_t(d)] += uint64_t(data.exl3_pair_bytes[idx]);
        }
    }
    for (int d = 0; d < 3; ++d) {
        out.fitq_slab_total_bytes[size_t(d)] = out.fitq_expert_slab_bytes[size_t(d)] + out.fitq_nonexp_slab_bytes[size_t(d)];
        out.expert_total_bytes[size_t(d)] = out.fitq_expert_slab_bytes[size_t(d)] + out.exl3_expert_bytes[size_t(d)];
        uint64_t ws = k5_device_runtime_workspace_bytes(d, out.max_nonexp_k_dev[size_t(d)], out.max_bf16_n_dev[size_t(d)],
                                                        T_slice, K5_EXPERT_CALL_PRODUCTS, sizeof_pair_pod);
        out.fitq_runtime_ws_bytes[size_t(d)] = ws;
        if (ws > ws_cap_per_device_bytes) ws_limits_ok = false;
    }
    if (out.halo_ws_plus_staging_bytes > halo_ws_plus_staging_cap_bytes) ws_limits_ok = false;
    for (int d = 0; d < 2; ++d) {
        int64_t ne_after = int64_t(data.ex_nonexp_live_bytes[d]) - int64_t(out.exl3_replaced_nonexp_bytes[size_t(d)])
                         + int64_t(out.fitq_nonexp_slab_bytes[size_t(d)]);
        out.nonexp_after_bytes[size_t(d)] = ne_after > 0 ? uint64_t(ne_after) : 0;
    }
    out.nonexp_after_bytes[2] = 0;
    for (int d = 0; d < 2; ++d) {
        out.total_vram_after_bytes[size_t(d)] = uint64_t(data.nonweight_base_bytes[d]) + out.nonexp_after_bytes[size_t(d)]
                                              + out.expert_total_bytes[size_t(d)] + out.fitq_runtime_ws_bytes[size_t(d)];
        int64_t vt = data.vram_total_bytes[d];
        int64_t used = int64_t(out.total_vram_after_bytes[size_t(d)]);
        out.free_vram_after_bytes[size_t(d)] = used <= vt ? uint64_t(vt - used) : 0;
    }
    out.n_fitq_slabs = int(out.slabs.size());
    out.t_slice = T_slice;
    out.caps_fit = true;
    for (int d = 0; d < 3; ++d) if (out.expert_total_bytes[size_t(d)] > uint64_t(out.caps_bytes[size_t(d)])) out.caps_fit = false;
    const uint64_t kVramFloor = K5_GIB / 2ull;
    out.ws_fit = ws_limits_ok;
    out.vram_envelope_ok = ws_limits_ok
                        && out.free_vram_after_bytes[0] >= kVramFloor && out.free_vram_after_bytes[1] >= kVramFloor
                        && out.total_vram_after_bytes[0] <= uint64_t(data.vram_total_bytes[0])
                        && out.total_vram_after_bytes[1] <= uint64_t(data.vram_total_bytes[1]);
    out.fit_ok = out.owners_ok && out.slab_sums_consistent && out.caps_fit && out.vram_envelope_ok;
    return out;
}

struct K5ChosenPlacement {
    double chosen_halo_cap_gib = 0.0;
    int64_t chosen_halo_cap_bytes = 0;
    std::vector<double> halo_caps_tried;
    K5SetPlan main_plan;
    int n_102_fit = 0;
    bool all_102_fit = false, found = false;
};

inline K5ChosenPlacement choose_k5_placement(const K5Data& data, const std::vector<int>& config_exl3_layers,
                                            const std::vector<uint64_t>& routes_counts, const std::vector<int>& routes_tokens,
                                            uint64_t sizeof_pair_pod, uint64_t T_slice, uint64_t pinned_staging_bytes) {
    K5ChosenPlacement res;
    const uint64_t ws_cap_dev = K5_GIB / 4ull;  // 0.25 GiB on each R9700
    const int c0 = int(std::lround(data.halo_start_gib * 100.0));
    const int cmax = int(std::lround(data.halo_max_gib * 100.0));
    const int cstep = std::max(1, int(std::lround(data.halo_step_gib * 100.0)));
    for (int c = c0; c <= cmax; c += cstep) {
        double hcap_gib = double(c) / 100.0;
        res.halo_caps_tried.push_back(hcap_gib);
        int64_t hcap_b = int64_t(std::llround(hcap_gib * double(K5_GIB)));
        int64_t halo_ws_st_cap = int64_t(std::llround((data.halo_max_gib - hcap_gib) * double(K5_GIB)));
        K5SetPlan mainp = build_set_plan(data, config_exl3_layers, hcap_b, routes_counts, routes_tokens,
                                         T_slice, sizeof_pair_pod, ws_cap_dev, halo_ws_st_cap, pinned_staging_bytes, true);
        int n_ok = 0;
        for (const auto& S : data.sets102) {
            K5SetPlan sp = build_set_plan(data, S, hcap_b, routes_counts, routes_tokens,
                                          T_slice, sizeof_pair_pod, ws_cap_dev, halo_ws_st_cap, pinned_staging_bytes, false);
            if (sp.fit_ok) ++n_ok;
        }
        res.main_plan = std::move(mainp);
        res.n_102_fit = n_ok;
        if (res.main_plan.fit_ok && n_ok == int(data.sets102.size())) {
            res.found = true;
            res.chosen_halo_cap_gib = hcap_gib;
            res.chosen_halo_cap_bytes = hcap_b;
            res.all_102_fit = true;
            break;
        }
    }
    return res;
}

}  // namespace k5
}  // namespace fitq
