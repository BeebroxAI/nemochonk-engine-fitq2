#pragma once
// Shared exact runtime workspace/budget formulas for K4/K5 (host tests and GPU launch wrappers agree on these).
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

}  // namespace fitq
