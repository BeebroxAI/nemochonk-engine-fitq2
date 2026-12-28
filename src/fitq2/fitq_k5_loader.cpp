// K5b implementation: bounded pinned pool, host-staged slab loader with floor guards and rollback, provider, real HIP backends.
#include "fitq_k5_loader.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <tuple>

extern "C" int fitq_experts_bind_device_workspaces(int dev, uintptr_t expert_slab_base, uint64_t expert_slab_bytes,
                                                   const uint64_t* four_offsets);
extern "C" void fitq_experts_unbind_all_workspaces();

namespace fitq {
namespace k5 {

PinnedPool::PinnedPool(PinnedAllocator* alloc, uint64_t max_pool_bytes, uint64_t chunk_bytes)
    : alloc_(alloc), max_pool_bytes_(max_pool_bytes), chunk_bytes_(chunk_bytes) {
    if (chunk_bytes_ == 0 || chunk_bytes_ > max_pool_bytes_) chunk_bytes_ = max_pool_bytes_ > 0 ? max_pool_bytes_ : 1;
}

PinnedPool::~PinnedPool() { free_all(); }

void* PinnedPool::acquire(uint64_t request_bytes, uint64_t& out_bytes) {
    (void)request_bytes;
    out_bytes = 0;
    for (auto& s : slots_) {
        if (!s.busy) {
            s.busy = true;
            out_bytes = s.bytes;
            return s.p;
        }
    }
    if (pool_bytes_owned_ + chunk_bytes_ > max_pool_bytes_) return nullptr;
    void* p = alloc_->allocate(chunk_bytes_);
    if (!p) return nullptr;
    pool_bytes_owned_ += chunk_bytes_;
    slots_.push_back(Slot{p, chunk_bytes_, true});
    uint64_t cur = alloc_->allocated_bytes();
    if (cur > peak_bytes_) peak_bytes_ = cur;
    out_bytes = chunk_bytes_;
    return p;
}

void PinnedPool::release(void* p) {
    if (!p) return;
    for (auto& s : slots_) if (s.p == p && s.busy) { s.busy = false; return; }
}

void PinnedPool::free_all() {
    for (auto& s : slots_) if (s.p) alloc_->free(s.p);
    slots_.clear();
    pool_bytes_owned_ = 0;
}

std::map<std::string, int> WeightLoader::expected_nonshared_owner_map(const K5Data& data, const K5SetPlan& plan) {
    std::map<std::string, int> m;
    std::set<int> S(plan.exl3_moe_layers.begin(), plan.exl3_moe_layers.end());
    for (size_t lidx = 0; lidx < data.moe_layers.size(); ++lidx) {
        int L = data.moe_layers[lidx];
        if (S.count(L)) continue;
        for (int e = 0; e < data.n_experts; ++e) {
            size_t idx = lidx * size_t(data.n_experts) + size_t(e);
            int d = plan.owners_flat[idx];
            if (d < 0 || d > 2) continue;
            std::string gu = "layers." + std::to_string(L) + ".experts." + std::to_string(e) + ".gate_up";
            std::string dn = "layers." + std::to_string(L) + ".experts." + std::to_string(e) + ".down";
            for (const char* s : {".streams", ".s_row", ".out_signs"}) {
                m[gu + s] = d;
                m[dn + s] = d;
            }
            m[data.dn_sign_phys_flat[idx]] = d;
        }
    }
    for (const auto& it : data.nonexp_items) {
        for (const auto& ph : it.part_phys) {
            std::string key = it.head_card >= 0 ? (ph + ":card" + std::to_string(it.head_card)) : ph;
            m[key] = it.dev;
        }
    }
    return m;
}

WeightLoader::WeightLoader(SlabBackend* backend, PinnedPool* pool, MemFloorSource* memsrc, LoadConfig cfg)
    : backend_(backend), pool_(pool), memsrc_(memsrc), cfg_(cfg) {}

WeightLoader::~WeightLoader() { unload(); }

void WeightLoader::unload() {
    if (backend_ && backend_->is_real_hip_backend()) {
        (void)hipDeviceSynchronize();
        fitq_experts_unbind_all_workspaces();
    }
    for (auto& r : allocs_) if (r.handle) backend_->free(r.handle);
    allocs_.clear();
    if (pool_) pool_->free_all();
    provider_.clear_state();
}

bool WeightLoader::range_in_slab_on_device(int dev, uint64_t addr, uint64_t bytes) const {
    for (const auto& r : allocs_) {
        if (r.workspace || r.dev != dev) continue;
        if (addr >= r.base && bytes <= r.bytes && addr - r.base <= r.bytes - bytes) return true;
    }
    return false;
}

LoadResult WeightLoader::load(const K5Data& data, const K5SetPlan& plan, const TensorSource& source,
                              const std::vector<int>& config_exl3_layers) {
    unload();
    LoadResult res;
    std::array<uint64_t, 3> local_cum_slab{0, 0, 0}, local_cum_ws{0, 0, 0};
    int slabs_alloc_count = 0;
    std::vector<uintptr_t> plan_slab_base(plan.slabs.size(), 0);
    std::map<std::string, int> loaded_owner;
    uint64_t shared_copies = 0;

    auto abort_now = [&](const char* code, const std::string& stage, const std::string& detail) -> LoadResult {
        LoadResult r;
        r.ok = false; r.error_code = code; r.stage = stage; r.detail = detail;
        r.slabs_allocated_before_abort = slabs_alloc_count;
        r.pinned_peak_bytes = pool_->peak_allocated_bytes();
        r.slabs_loaded = slabs_alloc_count;
        r.slab_bytes = local_cum_slab;
        r.workspace_bytes = local_cum_ws;
        unload();
        r.slabs_loaded = 0; r.workspace_buffers_allocated = 0;
        r.slab_bytes = {0, 0, 0}; r.workspace_bytes = {0, 0, 0};
        r.pinned_after_load_bytes = pool_->allocated_bytes();
        r.nonshared_loaded_count = 0; r.shared_sign_copy_count = 0; r.tensor_device_owner.clear();
        return r;
    };

    std::vector<int> cfg_sorted = config_exl3_layers, plan_s = plan.exl3_moe_layers;
    std::sort(cfg_sorted.begin(), cfg_sorted.end()); std::sort(plan_s.begin(), plan_s.end());
    if (cfg_sorted != plan_s) return abort_now("CONFIG_MISMATCH", "precheck", "config exl3_moe_layers != plan.exl3_moe_layers");

    std::set<std::tuple<int, int, int>> slab_keys;
    for (size_t si = 0; si < plan.slabs.size(); ++si) {
        const K5Slab& s = plan.slabs[si];
        if (s.format != 1 || s.dev < 0 || s.dev > 2) return abort_now("BAD_SLAB", "precheck", "invalid slab format/device");
        if (!slab_keys.insert({s.layer_L, s.format, s.dev}).second) return abort_now("DUPLICATE_SLAB", "precheck", "duplicate (layer,format,device) slab");
        if (s.total_bytes == 0 || s.members.empty()) return abort_now("PLAN_NOT_MATERIALIZED", "precheck", "slab has no materialized members");
        uint64_t expected_off = 0;
        std::set<std::string> phys_in_slab;
        for (const auto& m : s.members) {
            if (m.offset != expected_off || m.bytes != align4u(m.raw_bytes) || m.raw_bytes == 0)
                return abort_now("BAD_MEMBER_LAYOUT", "precheck", "non-contiguous or misaligned member in slab " + std::to_string(s.layer_L));
            uint64_t oc_chk = m.src_outer_count == 0 ? 1 : m.src_outer_count;
            if (oc_chk == 0 || m.raw_bytes % oc_chk != 0 || (m.raw_bytes / oc_chk) == 0)
                return abort_now("BAD_SLICE_LAYOUT", "precheck", "raw_bytes not divisible by src_outer_count: " + m.phys);
            expected_off = m.offset + m.bytes;
            if (!phys_in_slab.insert(m.phys).second)
                return abort_now("DUPLICATE_IN_SLAB", "precheck", "duplicate phys in slab: " + m.phys);
        }
        if (expected_off != s.total_bytes || s.expert_part_bytes + s.attn_part_bytes != s.total_bytes)
            return abort_now("SLAB_BYTE_MISMATCH", "precheck", "member sum != slab total_bytes");
    }

    // allocate ALL FITQ2 runtime workspaces during loading, behind memory-floor guards,
    // never on first kernel use. Two contiguous pieces per device (Piece A main WS, Piece B expert scratch),
    // each individually <= 128 MiB and together summing to plan.fitq_runtime_ws_bytes[d].
    for (int d = 0; d < 3; ++d) {
        uint64_t wsb = plan.fitq_runtime_ws_bytes[size_t(d)];
        if (wsb == 0) continue;
        K5WsOffsets wso = compute_k5_ws_offsets(plan.max_nonexp_k_dev[size_t(d)], plan.max_bf16_n_dev[size_t(d)],
                                                plan.t_slice ? plan.t_slice : 263,
                                                K5_EXPERT_CALL_PRODUCTS,
                                                plan.pair_pod_bytes ? plan.pair_pod_bytes : sizeof(uint64_t) * 256);
        if (wso.total_used != wsb || wso.main_slab_used == 0 || wso.expert_slab_used == 0) {
            return abort_now("WS_LAYOUT_MISMATCH", "workspace", "compute_k5_ws_offsets total_used != plan.fitq_runtime_ws_bytes");
        }
        const uint64_t piece_bytes[2] = {wso.main_slab_used, wso.expert_slab_used};
        void* wh[2] = {nullptr, nullptr};
        uintptr_t base_b = 0;
        for (int pi = 0; pi < 2; ++pi) {
            uint64_t pb = piece_bytes[pi];
            uint64_t avail_h = memsrc_->available_host_bytes();
            if (avail_h < cfg_.host_floor_bytes) {
                return abort_now("HOST_FLOOR", "ws_alloc_guard", "host MemAvailable would fall below floor on workspace alloc");
            }
            if (d == 0 || d == 1) {
                uint64_t fv = memsrc_->free_vram_bytes(d);
                if (fv < pb || (fv - pb) < cfg_.vram_floor_bytes) {
                    return abort_now("VRAM_FLOOR", "ws_alloc_guard", "R9700 free VRAM guard would fall below floor on workspace alloc");
                }
            }
            std::string err;
            void* p = backend_->allocate(d, pb, true, err);
            if (!p) return abort_now("WS_ALLOC_FAIL", "workspace", err);
            allocs_.push_back(AllocRec{p, d, backend_->device_base(p), pb, true});
            wh[pi] = p;
            if (pi == 1) base_b = backend_->device_base(p);
            local_cum_ws[size_t(d)] += pb;
            res.workspace_buffers_allocated++;
        }
        if (backend_->is_real_hip_backend()) {
            uint64_t ew4[4] = {wso.ew_exp_off[0], wso.ew_grp_off[0], wso.ew_exp_off[1], wso.ew_grp_off[1]};
            int brc = fitq_experts_bind_device_workspaces(d, base_b, wso.expert_slab_used, ew4);
            if (brc != 0) return abort_now("WS_BIND_FAIL", "workspace", "failed to bind preallocated expert workspaces on dev " + std::to_string(d));
        }
    }

    std::vector<size_t> order(plan.slabs.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (plan.slabs[a].dev != plan.slabs[b].dev) return plan.slabs[a].dev < plan.slabs[b].dev;
        return plan.slabs[a].layer_L < plan.slabs[b].layer_L;
    });

    for (size_t oi = 0; oi < order.size(); ++oi) {
        size_t si = order[oi];
        const K5Slab& s = plan.slabs[si];
        uint64_t avail_h = memsrc_->available_host_bytes();
        uint64_t pool_alloc = pool_->allocated_bytes();
        uint64_t pool_rem = pool_->pool_cap() > pool_alloc ? pool_->pool_cap() - pool_alloc : 0;
        if (avail_h < cfg_.host_floor_bytes || (avail_h - cfg_.host_floor_bytes) < pool_rem) {
            return abort_now("HOST_FLOOR", "slab_alloc_guard", "host MemAvailable guard would fall below 8.0 GiB");
        }
        if (s.dev == 0 || s.dev == 1) {
            uint64_t fv = memsrc_->free_vram_bytes(s.dev);
            if (fv < s.total_bytes || (fv - s.total_bytes) < cfg_.vram_floor_bytes) {
                return abort_now("VRAM_FLOOR", "slab_alloc_guard", "R9700 free VRAM guard would fall below 0.5 GiB");
            }
        }
        uint64_t slab_cap_d = cfg_.device_slab_cap_explicit ? cfg_.device_slab_cap_bytes[size_t(s.dev)]
                                                            : plan.fitq_slab_total_bytes[size_t(s.dev)];
        if (local_cum_slab[size_t(s.dev)] + s.total_bytes > slab_cap_d) {
            return abort_now("DEVICE_CAP", "slab_alloc_guard", "device FITQ2 slab bytes would exceed device slab cap");
        }

        std::string err;
        void* h = backend_->allocate(s.dev, s.total_bytes, false, err);
        if (!h) return abort_now("ALLOC_FAIL", "slab_alloc", err);
        uintptr_t sbase = backend_->device_base(h);
        allocs_.push_back(AllocRec{h, s.dev, sbase, s.total_bytes, false});
        ++slabs_alloc_count;
        local_cum_slab[size_t(s.dev)] += s.total_bytes;
        plan_slab_base[si] = sbase;

        for (const auto& m : s.members) {
            uint64_t nb = 0; std::string dt; std::vector<int64_t> shape;
            if (!source.tensor_info(m.phys, nb, dt, shape)) {
                return abort_now("MISSING_TENSOR", "tensor_info", m.phys);
            }
            uint64_t oc0 = m.src_outer_count == 0 ? 1 : m.src_outer_count;
            uint64_t inner0 = m.raw_bytes / oc0;
            uint64_t src_max_end = m.src_off + (oc0 - 1) * m.src_stride + inner0;
            if (m.slice_tag < 0 ? (nb != m.raw_bytes) : (src_max_end > nb || m.src_off >= nb)) {
                return abort_now("WRONG_SIZE", "tensor_info", m.phys + " expected_bytes=" + std::to_string(m.raw_bytes) + " actual=" + std::to_string(nb) + " slice_src_end=" + std::to_string(src_max_end));
            }
            uint64_t outer_cnt = m.src_outer_count == 0 ? 1 : m.src_outer_count;
            uint64_t inner_b = m.raw_bytes / outer_cnt;
            for (uint64_t o = 0; o < outer_cnt; ++o) {
                uint64_t done = 0;
                while (done < inner_b) {
                    uint64_t src_pos = m.src_off + o * m.src_stride + done;
                    uint64_t dst_pos = m.offset + o * inner_b + done;
                    uint64_t want = std::min(pool_->chunk_bytes(), inner_b - done);
                    uint64_t got = 0;
                    void* buf = pool_->acquire(want, got);
                    if (!buf || got < want) { if (buf) pool_->release(buf); return abort_now("POOL_CAP", "staging", "pinned pool acquire failed/capped"); }
                    bool okr = source.read_bytes(m.phys, src_pos, want, buf, err);
                    if (!okr) { pool_->release(buf); return abort_now("READ_FAIL", "read_bytes", m.phys + ": " + err); }
                    bool okw = backend_->write(h, dst_pos, buf, want, err);
                    pool_->release(buf);
                    if (!okw) return abort_now("SLAB_WRITE_FAIL", "slab_write", m.phys + ": " + err);
                    done += want;
                }
            }
            if (m.bytes > m.raw_bytes) {
                uint64_t pad = m.bytes - m.raw_bytes;
                uint64_t got = 0;
                void* buf = pool_->acquire(pad, got);
                if (!buf) return abort_now("POOL_CAP", "pad_staging", "pad staging failed");
                uint64_t written = std::min(pad, got);
                std::memset(buf, 0, written);
                backend_->write(h, m.offset + m.raw_bytes, buf, written, err);
                pool_->release(buf);
            }
            if (m.shared_sign_kind == 0) {
                std::string okey = m.slice_tag >= 0 ? (m.phys + ":card" + std::to_string(m.slice_tag)) : m.phys;
                auto ins = loaded_owner.insert({okey, m.dev});
                if (!ins.second) return abort_now("DUPLICATE_ASSIGNMENT", "tensor_owner", "physical tensor assigned twice: " + m.phys);
            } else {
                ++shared_copies;
            }
        }
    }

    if (backend_->overlap_write_bytes() != 0 || backend_->underfilled_slab_count() != 0) {
        return abort_now("SLAB_COVERAGE", "verify", "slab byte coverage not exact or overlapping writes detected");
    }

    pool_->free_all();

    std::map<std::string, int> expected_owner = expected_nonshared_owner_map(data, plan);
    if (cfg_.check_full_coverage && loaded_owner != expected_owner) {
        size_t missing = 0, wrong_dev = 0, extra = 0;
        for (const auto& kv : expected_owner) {
            auto it = loaded_owner.find(kv.first);
            if (it == loaded_owner.end()) ++missing;
            else if (it->second != kv.second) ++wrong_dev;
        }
        for (const auto& kv : loaded_owner) if (!expected_owner.count(kv.first)) ++extra;
        return abort_now("COVERAGE_MISMATCH", "verify", "missing=" + std::to_string(missing) + " wrong_dev=" + std::to_string(wrong_dev) + " extra=" + std::to_string(extra));
    }

    std::map<std::pair<int, int>, fitq::FitqDeviceLinear> gu_map, dn_map;
    std::map<std::pair<int, int>, int> pair_gu_dev, pair_dn_dev;
    provider_.attn_.clear(); provider_.experts_.clear(); provider_.expert_dev_.clear();
    for (const auto& slot : plan.linears) {
        if (slot.slab_idx < 0 || slot.slab_idx >= int(plan.slabs.size())) return abort_now("BAD_SLOT", "provider", "invalid slab_idx");
        const K5Slab& s = plan.slabs[size_t(slot.slab_idx)];
        uintptr_t sbase = plan_slab_base[size_t(slot.slab_idx)];
        if (slot.dev != s.dev) return abort_now("SLOT_DEVICE_MISMATCH", "provider", "slot dev != slab dev");
        if (slot.is_expert) {
            const auto& epb = data.expert_part_bytes_per_layer[size_t(slot.lidx)];
            uint64_t sb[4] = {slot.is_gate_up ? epb[0] : epb[3], slot.is_gate_up ? epb[1] : epb[4],
                              slot.is_gate_up ? epb[2] : epb[5],
                              slot.is_gate_up ? uint64_t(data.gu_sign_bytes_per_layer[size_t(slot.lidx)])
                                              : uint64_t(data.dn_sign_bytes_flat[slot.lidx * size_t(data.n_experts) + size_t(slot.e_or_attn)])};
            if (slot.streams_off + sb[0] > s.total_bytes || slot.srow_off + sb[1] > s.total_bytes ||
                slot.os_off + sb[2] > s.total_bytes || slot.sib_off + sb[3] > s.total_bytes)
                return abort_now("SLOT_OFFSET_OOB", "provider", "expert linear offset out of slab bounds");
        } else {
            if (slot.nonexp_idx < 0 || size_t(slot.nonexp_idx) >= data.nonexp_items.size()) return abort_now("BAD_NONEXP_IDX", "provider", "nonexp_idx out of range");
            const K5NonExpItem& it = data.nonexp_items[size_t(slot.nonexp_idx)];
            uint64_t sb[3] = {it.part_bytes.size() > 0 ? it.part_bytes[0] : 0, it.part_bytes.size() > 1 ? it.part_bytes[1] : 0, it.part_bytes.size() > 2 ? it.part_bytes[2] : 0};
            if (slot.streams_off + sb[0] > s.total_bytes || slot.srow_off + sb[1] > s.total_bytes ||
                (slot.rot_out > 1 && slot.os_off + sb[2] > s.total_bytes) || slot.sib_off + it.sign_bytes > s.total_bytes)
                return abort_now("SLOT_OFFSET_OOB", "provider", "attention linear offset out of slab bounds");
        }
        fitq::FitqDeviceLinear dl;
        dl.streams = reinterpret_cast<const uint32_t*>(sbase + slot.streams_off);
        dl.s_row = reinterpret_cast<const float*>(sbase + slot.srow_off);
        dl.s_in_pm1 = nullptr; dl.s_out_pm1 = nullptr;
        dl.N = slot.N; dl.K = slot.K; dl.W = slot.W; dl.code_id = slot.code_id;
        dl.rot_in = slot.rot_in; dl.rot_out = slot.rot_out; dl.unit = slot.unit; dl.centre = slot.centre;
        dl.s_in_bits = reinterpret_cast<const uint8_t*>(sbase + slot.sib_off);
        dl.s_out_bits = slot.rot_out > 1 ? reinterpret_cast<const uint8_t*>(sbase + slot.os_off) : nullptr;

        if (!slot.is_expert) {
            const K5NonExpItem& it = data.nonexp_items[size_t(slot.nonexp_idx)];
            provider_.nonexp_mks_.insert(it.mk);
            if (it.head_card >= 0) {
                provider_.head_dl_[it.head_card] = dl;
            } else {
                if (provider_.attn_.count(it.mk)) return abort_now("DUPLICATE_NONEXP_LINEAR", "provider", "duplicate non-expert mk " + it.mk);
                provider_.attn_[it.mk] = dl;
            }
        } else {
            std::pair<int, int> key{slot.layer_L, slot.e_or_attn};
            if (slot.is_gate_up) { gu_map[key] = dl; pair_gu_dev[key] = slot.dev; }
            else { dn_map[key] = dl; pair_dn_dev[key] = slot.dev; }
        }
    }

    for (const auto& kv : gu_map) {
        int L = kv.first.first, e = kv.first.second;
        auto itd = dn_map.find(kv.first);
        if (itd == dn_map.end()) return abort_now("INCOMPLETE_EXPERT_PAIR", "provider", "gate_up without down");
        if (pair_gu_dev[kv.first] != pair_dn_dev[kv.first]) return abort_now("PAIR_DEVICE_MISMATCH", "provider", "gu and dn on different devices");
        size_t lidx = size_t(data.moe_lidx(L));
        int expected_dev = plan.owners_flat[lidx * size_t(data.n_experts) + size_t(e)];
        if (pair_gu_dev[kv.first] != expected_dev) return abort_now("PAIR_OWNER_MISMATCH", "provider", "pair device != owners_flat placement");
        auto& ev = provider_.experts_[L];
        if (ev.empty()) ev.resize(size_t(data.n_experts));
        auto& dv = provider_.expert_dev_[L];
        if (dv.empty()) dv.resize(size_t(data.n_experts), -1);
        ev[size_t(e)] = fitq::FitqDeviceExpertPair{kv.second, itd->second};
        dv[size_t(e)] = pair_gu_dev[kv.first];
    }
    for (const auto& kv : provider_.experts_) {
        for (int e = 0; e < data.n_experts; ++e) {
            if (provider_.expert_dev_.at(kv.first)[size_t(e)] < 0) {
                return abort_now("MISSING_EXPERT_IN_LAYER", "provider", "not all 512 experts populated for layer");
            }
        }
    }

    provider_.all_expert_dev_.clear();
    for (size_t lidx = 0; lidx < data.moe_layers.size(); ++lidx) {
        auto& av = provider_.all_expert_dev_[data.moe_layers[lidx]];
        av.assign(plan.owners_flat.begin() + std::vector<int>::difference_type(lidx * 512),
                  plan.owners_flat.begin() + std::vector<int>::difference_type((lidx + 1) * 512));
    }
    provider_.loaded_ = true;
    provider_.moe_layers_ = data.moe_layers;
    provider_.exl3_layers_ = config_exl3_layers;
    for (int d = 0; d < 3; ++d) provider_.ws_budget_[d] = plan.fitq_runtime_ws_bytes[size_t(d)];
    provider_.t_slice_ = plan.t_slice;
    provider_.max_k0_ = plan.max_nonexp_k_dev[0];
    for (int d = 0; d < 3; ++d) { provider_.max_k_dev_[d] = plan.max_nonexp_k_dev[size_t(d)]; provider_.max_n_dev_[d] = plan.max_nonexp_n_dev[size_t(d)]; }
    for (int d = 0; d < 3; ++d) provider_.max_bf16_n_dev_[d] = plan.max_bf16_n_dev[size_t(d)];
    if (plan.expect_full_nonexp && (provider_.attn_.size() != 412 || provider_.head_dl_.size() != 2 || provider_.nonexp_mks_.size() != 413)) {
        return abort_now("NONEXP_COVERAGE", "provider", "expected 412 non-head linears + 2 head cards + 413 mks; got "
            + std::to_string(provider_.attn_.size()) + ", " + std::to_string(provider_.head_dl_.size()) + ", " + std::to_string(provider_.nonexp_mks_.size()));
    }

    res.ok = true;
    res.slabs_loaded = slabs_alloc_count;
    res.slab_bytes = local_cum_slab;
    res.workspace_bytes = local_cum_ws;
    res.pinned_peak_bytes = pool_->peak_allocated_bytes();
    res.pinned_after_load_bytes = pool_->allocated_bytes();
    res.nonshared_loaded_count = loaded_owner.size();
    res.shared_sign_copy_count = shared_copies;
    res.tensor_device_owner = loaded_owner;
    return res;
}

HipSlabBackend::~HipSlabBackend() {
    for (auto it = recs_.rbegin(); it != recs_.rend(); ++it) if (it->ptr) (void)hipFree(it->ptr);
    recs_.clear();
}

void* HipSlabBackend::allocate(int dev, uint64_t bytes, bool is_workspace, std::string& err) {
    if (dev < 0 || dev > 2 || bytes == 0) { err = "invalid dev or zero bytes"; return nullptr; }
    if (hipSetDevice(dev) != hipSuccess) { err = "hipSetDevice failed"; return nullptr; }
    void* p = nullptr;
    hipError_t e = hipMalloc(&p, bytes);
    if (e != hipSuccess) { err = std::string("hipMalloc failed: ") + hipGetErrorString(e); return nullptr; }
    recs_.push_back(Rec{p, dev, bytes, is_workspace});
    if (is_workspace) ws_bytes_[dev] += bytes; else slab_bytes_[dev] += bytes;
    return p;
}

void HipSlabBackend::free(void* handle) {
    Rec* r = find(handle);
    if (!r) return;
    (void)hipSetDevice(r->dev);
    (void)hipDeviceSynchronize();  // WS_SAFE: never free while a kernel on this device may still use the buffer
    (void)hipFree(r->ptr);
    if (r->ws) ws_bytes_[r->dev] -= r->bytes; else slab_bytes_[r->dev] -= r->bytes;
    void* ptr_val = r->ptr;
    for (auto it = recs_.begin(); it != recs_.end(); ++it) {
        if (it->ptr == ptr_val) { recs_.erase(it); break; }
    }
}

HipSlabBackend::Rec* HipSlabBackend::find(void* h) const {
    for (const auto& r : recs_) if (r.ptr == h) return const_cast<Rec*>(&r);
    return nullptr;
}

uintptr_t HipSlabBackend::device_base(void* handle) const {
    Rec* r = find(handle);
    return r ? reinterpret_cast<uintptr_t>(r->ptr) : 0;
}

bool HipSlabBackend::write(void* handle, uint64_t slab_offset, const void* src, uint64_t bytes, std::string& err) {
    Rec* r = find(handle);
    if (!r || slab_offset + bytes > r->bytes) { err = "slab write out of bounds or bad handle"; return false; }
    (void)hipSetDevice(r->dev);
    hipError_t e = hipMemcpy(static_cast<char*>(r->ptr) + slab_offset, src, bytes, hipMemcpyHostToDevice);
    if (e != hipSuccess) { err = std::string("hipMemcpy to slab failed: ") + hipGetErrorString(e); return false; }
    return true;
}

uint64_t HipSlabBackend::allocated_slab_bytes(int dev) const { return (dev >= 0 && dev < 3) ? slab_bytes_[dev] : 0; }
uint64_t HipSlabBackend::allocated_workspace_bytes(int dev) const { return (dev >= 0 && dev < 3) ? ws_bytes_[dev] : 0; }
uint64_t HipSlabBackend::live_slab_count() const {
    uint64_t n = 0; for (const auto& r : recs_) if (!r.ws) ++n; return n;
}

void* HipPinnedAllocator::allocate(uint64_t bytes) {
    void* p = nullptr;
    if (hipHostMalloc(&p, bytes, hipHostMallocDefault) != hipSuccess) return nullptr;
    bytes_ += bytes;
    sizes_[p] = bytes;
    return p;
}

void HipPinnedAllocator::free(void* p) {
    if (!p) return;
    auto it = sizes_.find(p);
    if (it != sizes_.end()) { bytes_ -= it->second; sizes_.erase(it); }
    (void)hipHostFree(p);
}

uint64_t LinuxMemFloorSource::available_host_bytes() const {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) return uint64_t(kb) * 1024ull;
        }
    }
    return 0;
}

uint64_t LinuxMemFloorSource::free_vram_bytes(int dev) const {
    int prev = 0;
    (void)hipGetDevice(&prev);
    (void)hipSetDevice(dev);
    size_t free_b = 0, tot_b = 0;
    uint64_t result = 0;
    if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess) result = free_b;
    (void)hipSetDevice(prev);
    return result;
}

}  // namespace k5
}  // namespace fitq
