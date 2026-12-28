#pragma once
// Shared exact runtime workspace/budget formulas for K4/K5 (host tests and GPU launch wrappers agree on these).
#include <cstddef>
#include <cstdint>

namespace fitq {

// K4 internal sub-batching product cap: token sub-batches of dt = max(1, 128/topk) tokens -> P_alloc = dt*topk <= max(128, topk).
// Since topk <= 16, dt*topk <= 128 (for topk in {1,2,4,8,16,10}: topk=10 -> dt=12 -> 120 products; topk=7 -> dt=18 -> 126 products).
constexpr int K4_SUBBATCH_PRODUCT_CAP = 128;

inline int k4_subbatch_tokens(int T, int topk) {
    if (topk <= 0) return 1;
    int dt = K4_SUBBATCH_PRODUCT_CAP / topk;
    if (dt < 1) dt = 1;
    return dt > T ? T : dt;
}

// Exact K4 ExpWorkspace allocated bytes in fitq_experts.hip for capacity P_alloc products and fixed strides
// (EXP_LAT = 1536, EXP_MCAP = 8192). Pointers: xrot_gu, q8_gu, sx_gu, cb8_gu, ygu, act, xrot_dn, q8_dn, sx_dn, cb8_dn, ydn_pre.
inline uint64_t k4_expert_workspace_bytes(int P_alloc) {
    if (P_alloc <= 0) return 0;
    uint64_t P = uint64_t(P_alloc);
    uint64_t bytes = 0;
    bytes += P * 1536ull * 4ull;        // xrot_gu float
    bytes += P * 1536ull * 1ull;        // q8_gu int8
    bytes += P * 12ull * 4ull * 2ull;   // sx_gu, cb8_gu float (12 = 1536/128)
    bytes += P * 8192ull * 4ull * 2ull; // ygu, act float (stride EXP_MCAP=8192)
    bytes += P * 8192ull * 4ull;        // xrot_dn float
    bytes += P * 8192ull * 1ull;        // q8_dn int8
    bytes += P * 64ull * 4ull * 2ull;   // sx_dn, cb8_dn float (64 = 8192/128)
    bytes += P * 1536ull * 4ull;        // ydn_pre float
    return bytes;
}

// K3 non-expert FitqWorkspace bytes for token slice T_slice (LINEAR_TOKENS = 263 in full_model.hip):
// x_rot float [T*K], q8 int8 [T*K], sx float [T*K/128], cb8 float [T*K/128], y_f32 float [T*N].
inline uint64_t k3_linear_workspace_bytes(int T_slice, int K, int N) {
    if (T_slice <= 0 || K <= 0 || N <= 0) return 0;
    uint64_t T = uint64_t(T_slice);
    return T * uint64_t(K) * 4ull + T * uint64_t(K) + 2ull * T * uint64_t(K / 128) * 4ull + T * uint64_t(N) * 4ull;
}

// single source of truth for ALL FITQ2 runtime workspace sub-buffers.
// Every buffer below lives either in Piece A (main WS slab) or Piece B (expert scratch slab), both <= 128 MiB.
namespace k5 {
#ifndef FITQ_K4_GRP_CCHUNK_CFG
#define FITQ_K4_GRP_CCHUNK_CFG 1536
#endif
constexpr int K4_GRP_CCHUNK = FITQ_K4_GRP_CCHUNK_CFG;  // measured chunk rows per grouped GEMM slice (1 expert slot per device)
#ifndef FITQ_K4_GRP_PT_CFG
#define FITQ_K4_GRP_PT_CFG 32
#endif
constexpr int K4_GRP_PT = FITQ_K4_GRP_PT_CFG;
constexpr int K4_GRP_PCAP = 16384;
constexpr int K4_GRP_PAD_CAP = K4_GRP_PCAP + 512 * K4_GRP_PT;  // 32,768
constexpr int K5_EXP_STAGE_PRODUCTS = 1024;  // exp_xf32/exp_yf32 staging capacity for UNGROUPED small-P adapter fallback only
constexpr int K5_EXP_IDX_CAP = 10240;        // = K5_ROUTING_PRODUCT_CHUNK: eids/tok/slot index capacity for full-chunk grouping
constexpr int K5_EXP_WS_SLOTS = 1;           // engine has ONE expert stream per device -> 1 slot, 2nd stream -4
}  // namespace k5

inline uint64_t ws_b_al256(uint64_t x) { return (x + 255ull) & ~255ull; }

// Tokens of a small step: two chats with two drafts each.
constexpr int K3_SMALL_STEP = 6;
// Partial sums of a small step of one matrix: splits * blocks of 256 rows stay below 256.
inline uint64_t k3_ks_ws_bytes() { return 256ull * 256 * K3_SMALL_STEP * sizeof(float); }
// Matrices of one input run as a fan and keep their partial sums side by side.
constexpr int K3_MAX_FAN = 4;
inline uint64_t k3_ks_ws_alloc_bytes() { return K3_MAX_FAN * k3_ks_ws_bytes(); }

struct K5ExpSubOffsets {
    uint64_t xrot_gu, q8_gu, sx_gu, cb8_gu, ygu, act, xrot_dn, q8_dn, sx_dn, cb8_dn, ydn_pre, bytes;
};
inline K5ExpSubOffsets k5_exp_ws_suboffsets() {
    K5ExpSubOffsets o{}; uint64_t c = 0;
    auto take = [&](uint64_t b) { c = ws_b_al256(c); uint64_t r = c; c += b; return r; };
    o.xrot_gu = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 1536ull * 4ull);
    o.q8_gu = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 1536ull);
    o.sx_gu = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 12ull * 4ull);
    o.cb8_gu = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 12ull * 4ull);
    o.ygu = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 8192ull * 4ull);
    o.act = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 8192ull * 4ull);
    o.xrot_dn = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 8192ull * 4ull);
    o.q8_dn = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 8192ull);
    o.sx_dn = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 64ull * 4ull);
    o.cb8_dn = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 64ull * 4ull);
    o.ydn_pre = take(size_t(K4_SUBBATCH_PRODUCT_CAP) * 1536ull * 4ull);
    o.bytes = ws_b_al256(c);
    return o;
}

struct K5GrpSubOffsets {
    uint64_t d_off, d_cursor, d_counts, d_cpad, d_p_orig, d_eid_tile,
             q8_gu, sx_gu, cb8_gu, ygu, q8_dn, sx_dn, cb8_dn, ydn, bytes;
};
inline K5GrpSubOffsets k5_grp_ws_suboffsets() {
    const uint64_t C = uint64_t(k5::K4_GRP_CCHUNK);
    K5GrpSubOffsets o{}; uint64_t c = 0;
    auto take = [&](uint64_t b) { c = ws_b_al256(c); uint64_t r = c; c += b; return r; };
    o.d_off = take(513ull * 4ull);
    o.d_cursor = take(512ull * 4ull);
    o.d_counts = take(512ull * 4ull);
    o.d_cpad = take(4ull);
    o.d_p_orig = take(uint64_t(k5::K4_GRP_PAD_CAP) * 4ull);
    o.d_eid_tile = take(uint64_t(k5::K4_GRP_PAD_CAP / k5::K4_GRP_PT) * 4ull);
    o.q8_gu = take(C * 1536ull);
    o.sx_gu = take(C * 12ull * 4ull);
    o.cb8_gu = take(C * 12ull * 4ull);
    o.ygu = take(C * 8192ull * 4ull);
    o.q8_dn = take(C * 8192ull);
    o.sx_dn = take(C * 64ull * 4ull);
    o.cb8_dn = take(C * 64ull * 4ull);
    o.ydn = take(C * 1536ull * 4ull);
    o.bytes = ws_b_al256(c);
    return o;
}

// Piece B layout: 1 stream slot x (ExpWorkspace + GrpWorkspace), all offsets relative to Piece B base.
// out4[2], out4[3] set to 0 (slot 1 removed).
inline uint64_t k5_expert_scratch_piece_offsets(uint64_t out4[4]) {
    uint64_t c = 0;
    for (int i = 0; i < 4; ++i) out4[i] = 0;
    for (int s = 0; s < k5::K5_EXP_WS_SLOTS; ++s) {
        c = ws_b_al256(c); out4[s * 2 + 0] = c; c += k5_exp_ws_suboffsets().bytes;
        c = ws_b_al256(c); out4[s * 2 + 1] = c; c += k5_grp_ws_suboffsets().bytes;
    }
    return ws_b_al256(c);
}

// Pre-#33 workspace byte formula (k4_ws + legacy linear/256-product staging layout) used to compute the exact
// new buffer bytes added on each card so R9700 expert caps can be lowered by that exact delta.
inline uint64_t k5_legacy_runtime_ws_bytes(uint64_t maxK, uint64_t maxbf16N, uint64_t T_slice, uint64_t P_call, uint64_t sizeof_pair_pod) {
    uint64_t c = 0;
    auto take = [&](uint64_t bytes) { c = ws_b_al256(c); c += bytes; };
    take(P_call * 1536ull * 4ull); take(P_call * 1536ull * 4ull);
    take(P_call * 4ull); take(P_call * 4ull); take(P_call * 4ull); take(512ull * sizeof_pair_pod);
    if (maxK > 0) {
        take(T_slice * maxK * 4ull); take(T_slice * maxK); take(T_slice * (maxK / 128ull) * 4ull);
        take(T_slice * (maxK / 128ull) * 4ull); take(maxK * 4ull);
        if (maxbf16N > 0) { take(T_slice * maxbf16N * 4ull); take(T_slice * maxbf16N * 2ull); }
        take(T_slice * maxK * 4ull); take(T_slice * maxK); take(T_slice * (maxK / 128ull) * 4ull);
        take(T_slice * (maxK / 128ull) * 4ull); take(maxK * 4ull);
    }
    return k4_expert_workspace_bytes(K4_SUBBATCH_PRODUCT_CAP) + c;
}

}  // namespace fitq
