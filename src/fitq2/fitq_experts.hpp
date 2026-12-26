#pragma once
// K4 routed expert CPU reference/test API (host side). Implemented as inline functions linking K1/K2/K3 host modules.
#include "fitq_common.hpp"
#include "fitq_linear.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace fitq {
namespace exp_test {

inline uint32_t rne_u32(uint32_t u) { return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; }
inline float bf16_rne_f32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t r = rne_u32(u);
    float out;
    std::memcpy(&out, &r, 4);
    return out;
}

// Exact engine exl3.hip Activated epilogue:
//   value = bf16(y); if Activated: clamped = max(bf16(16*tanh(value/16)), 0); value = bf16(clamped*clamped).
inline void activated_engine_f32(float* y, int n) {
    for (int i = 0; i < n; ++i) {
        float v = bf16_rne_f32(y[i]);
        float c = std::max(bf16_rne_f32(16.0f * std::tanh(v / 16.0f)), 0.0f);
        y[i] = bf16_rne_f32(c * c);
    }
}

inline std::vector<float> unpack_pm1(const std::vector<uint8_t>& raw, int n) {
    std::vector<float> out(size_t(n), 1.0f);
    for (int i = 0; i < n; ++i) out[i] = ((raw[i >> 3] >> (i & 7)) & 1u) ? -1.0f : 1.0f;
    return out;
}

// Exact 7-step expert MLP chain in unrotated latent basis for T tokens, using K1/K2/K3 host module functions.
// Returns FP32 chain in double y_out [T, 1536]; accumulates int32 dot4 mismatches in *int32_mismatches if non-null.
inline void expert_mlp_chain_cpu(const LoadedPacked& gate_up, const std::vector<uint8_t>& q_gu,
                                 const LoadedPacked& down, const std::vector<uint8_t>& q_dn,
                                 const float* x_latent, int T, bool use_a8, std::vector<double>& y_out,
                                 long long* int32_mismatches = nullptr) {
    const int K_lat = gate_up.K;       // 1536
    const int M = gate_up.N;           // M_l (= down.K)
    const int N_lat = down.N;          // 1536
    auto s_in_gu = unpack_pm1(gate_up.sign_in_raw, K_lat);
    auto s_out_gu = unpack_pm1(gate_up.out_signs_raw, M);
    auto s_in_dn = unpack_pm1(down.sign_in_raw, M);
    auto s_out_dn = unpack_pm1(down.out_signs_raw, N_lat);

    // gate_up: input rotate -> linear (fp32 W_tilde or A8 epilogue) in rotated intermediate basis before unrotate?
    // K3 linear_fp32_cpu and linear_a8_cpu ALREADY apply s_out * fwht(y_pre, rot_out) when rot_out > 1, so they produce
    // y_gu_unrot directly. Reuse them:
    std::vector<float> x_rot_gu(size_t(T) * K_lat);
    std::vector<int8_t> q8_gu(size_t(T) * K_lat);
    std::vector<float> sx_gu(size_t(T) * (K_lat / 128)), cb8_gu(size_t(T) * (K_lat / 128));
    for (int t = 0; t < T; ++t) {
        input_rotate_f32_cpu(x_latent + size_t(t) * K_lat, K_lat, gate_up.rot_in, s_in_gu.data(), x_rot_gu.data() + size_t(t) * K_lat);
        a8_quant_128_cpu(x_rot_gu.data() + size_t(t) * K_lat, K_lat, q8_gu.data() + size_t(t) * K_lat,
                         sx_gu.data() + size_t(t) * (K_lat / 128), cb8_gu.data() + size_t(t) * (K_lat / 128));
    }
    std::vector<double> y_gu_unrot;
    if (use_a8) {
        lin_test::linear_a8_cpu(gate_up, q_gu, q8_gu.data(), sx_gu.data(), cb8_gu.data(), T, y_gu_unrot, int32_mismatches);
    } else {
        lin_test::linear_fp32_cpu(gate_up, q_gu, x_rot_gu.data(), T, y_gu_unrot, int32_mismatches);
    }

    // Activated in float32 after y_gu_unrot cast to float
    std::vector<float> act(size_t(T) * M);
    for (int i = 0; i < T * M; ++i) {
        float v = float(y_gu_unrot[i]);
        // engine bf16(float(y)) first then Activated: activated_engine_f32 applies bf16 internally on input
        act[i] = v;
    }
    // activated_engine_f32 applies bf16(y) then Activated formula -> exact
    activated_engine_f32(act.data(), T * M);

    // down input rotation by per-expert (down) s_in and optional A8
    std::vector<float> x_rot_dn(size_t(T) * M);
    std::vector<int8_t> q8_dn(size_t(T) * M);
    std::vector<float> sx_dn(size_t(T) * (M / 128)), cb8_dn(size_t(T) * (M / 128));
    for (int t = 0; t < T; ++t) {
        input_rotate_f32_cpu(act.data() + size_t(t) * M, M, down.rot_in, s_in_dn.data(), x_rot_dn.data() + size_t(t) * M);
        a8_quant_128_cpu(x_rot_dn.data() + size_t(t) * M, M, q8_dn.data() + size_t(t) * M,
                         sx_dn.data() + size_t(t) * (M / 128), cb8_dn.data() + size_t(t) * (M / 128));
    }
    (void)s_out_dn;
    if (use_a8) {
        lin_test::linear_a8_cpu(down, q_dn, q8_dn.data(), sx_dn.data(), cb8_dn.data(), T, y_out, int32_mismatches);
    } else {
        lin_test::linear_fp32_cpu(down, q_dn, x_rot_dn.data(), T, y_out, int32_mismatches);
    }
}

}  // namespace exp_test
}  // namespace fitq
