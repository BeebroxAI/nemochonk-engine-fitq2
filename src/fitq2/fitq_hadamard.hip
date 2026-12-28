// K2 GPU translation unit: block Hadamard with input signs + A8 block-128 quant kernels.
// Cross-compiled to objects for gfx1201 and gfx1151; never executed on GPU in Phase 0 host tests.
#include "fitq_common.hpp"

#include <hip/hip_runtime.h>
#include <cmath>

namespace fitq {
namespace {

// Warp-per-128-block FWHT + input signs (32 lanes x 4 registers, zero barriers, identical butterfly stage order).
__device__ __forceinline__ void fwht128_warp_regs(float& r0, float& r1, float& r2, float& r3) {
    const unsigned long long mask = 0xFFFFFFFFFFFFFFFFull;
    #pragma unroll
    for (int w = 1; w < 32; w <<= 1) {
        float p0 = __shfl_xor_sync(mask, r0, w);
        float p1 = __shfl_xor_sync(mask, r1, w);
        float p2 = __shfl_xor_sync(mask, r2, w);
        float p3 = __shfl_xor_sync(mask, r3, w);
        // lane element indices are (lane + 32*i); bit of w in lane index decides low/high
        bool low = ((threadIdx.x & 31) & w) == 0;
        r0 = low ? (r0 + p0) : (p0 - r0);
        r1 = low ? (r1 + p1) : (p1 - r1);
        r2 = low ? (r2 + p2) : (p2 - r2);
        r3 = low ? (r3 + p3) : (p3 - r3);
    }
    float t;
    t = r0 + r1; r1 = r0 - r1; r0 = t;
    t = r2 + r3; r3 = r2 - r3; r2 = t;
    t = r0 + r2; r2 = r0 - r2; r0 = t;
    t = r1 + r3; r3 = r1 - r3; r1 = t;
}

__global__ __launch_bounds__(256) void k_hadamard_128_signs_warp(const float* __restrict__ x, const float* __restrict__ s_in_pm1,
                                                                 float* __restrict__ out, int K, int groups_per_row, int nblocks) {
    const int bid = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bid >= nblocks) return;
    const int lane = threadIdx.x & 31;
    const int row = bid / groups_per_row;
    const int grp = bid % groups_per_row;
    const int col0 = grp * 128 + lane;
    float r0 = x[size_t(row) * K + col0];
    float r1 = x[size_t(row) * K + col0 + 32];
    float r2 = x[size_t(row) * K + col0 + 64];
    float r3 = x[size_t(row) * K + col0 + 96];
    if (s_in_pm1) {
        r0 *= s_in_pm1[col0]; r1 *= s_in_pm1[col0 + 32];
        r2 *= s_in_pm1[col0 + 64]; r3 *= s_in_pm1[col0 + 96];
    }
    fwht128_warp_regs(r0, r1, r2, r3);
    const float inv = 0.08838834764831845f;
    size_t o = size_t(row) * K + col0;
    out[o] = r0 * inv; out[o + 32] = r1 * inv; out[o + 64] = r2 * inv; out[o + 96] = r3 * inv;
}

__global__ __launch_bounds__(256) void k_a8_quant_128_warp(const float* __restrict__ x_rot, int rows, int K, int nb, int nblocks,
                                                           int8_t* __restrict__ q8_out, float* __restrict__ sx_out, float* __restrict__ cb8_out) {
    const int bid = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bid >= nblocks) return;
    const int lane = threadIdx.x & 31;
    const int row = bid / nb;
    const int b = bid % nb;
    const int col0 = b * 128 + lane;
    const size_t idx = size_t(row) * K + col0;
    float v0 = x_rot[idx], v1 = x_rot[idx + 32], v2 = x_rot[idx + 64], v3 = x_rot[idx + 96];
    float pk = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) pk = fmaxf(pk, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, pk, s));
    double sc = (pk > 0.0f) ? (double(pk) / 32512.0) : 1.0;
    int q[4];
    float vs[4] = {v0, v1, v2, v3};
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double qd = rint(double(vs[i]) / sc);
        long long q16 = (long long)qd;
        if (q16 > 32512LL) q16 = 32512LL;
        if (q16 < -32512LL) q16 = -32512LL;
        q[i] = int((q16 + 128LL) >> 8);
        qsum += q[i];
        q8_out[idx + 32 * i] = (int8_t)q[i];
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, qsum, s);
    if (lane == 0) {
        float sx = float(sc * 256.0);
        sx_out[row * nb + b] = sx;
        if (cb8_out) cb8_out[row * nb + b] = sx * float(qsum);
    }
}

__global__ __launch_bounds__(256) void k_fitq_in_a8_fused(const float* __restrict__ x, const uint8_t* __restrict__ s_in_bits,
                                                           float* __restrict__ x_rot_out, int K, int nb, int rot_in, int nblocks,
                                                           int8_t* __restrict__ q8_out, float* __restrict__ sx_out, float* __restrict__ cb8_out) {
    const int bid = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bid >= nblocks) return;
    const int lane = threadIdx.x & 31;
    const int row = bid / nb;
    const int g = bid % nb;
    const size_t idx = size_t(row) * K + size_t(g) * 128 + lane;
    float v0 = x[idx], v1 = x[idx + 32], v2 = x[idx + 64], v3 = x[idx + 96];
    if (rot_in == 128) {
        if (s_in_bits) {
            size_t c0 = size_t(g) * 128 + lane;
            uint32_t m0 = (s_in_bits[(c0 + 0) >> 3] >> ((c0 + 0) & 7)) & 1u;
            uint32_t m1 = (s_in_bits[(c0 + 32) >> 3] >> ((c0 + 32) & 7)) & 1u;
            uint32_t m2 = (s_in_bits[(c0 + 64) >> 3] >> ((c0 + 64) & 7)) & 1u;
            uint32_t m3 = (s_in_bits[(c0 + 96) >> 3] >> ((c0 + 96) & 7)) & 1u;
            if (m0) v0 = -v0; if (m1) v1 = -v1; if (m2) v2 = -v2; if (m3) v3 = -v3;
        }
        fwht128_warp_regs(v0, v1, v2, v3);
        const float inv = 0.08838834764831845f;
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
        if (x_rot_out) {
            x_rot_out[idx] = v0; x_rot_out[idx + 32] = v1; x_rot_out[idx + 64] = v2; x_rot_out[idx + 96] = v3;
        }
    } else if (x_rot_out) {
        x_rot_out[idx] = v0; x_rot_out[idx + 32] = v1; x_rot_out[idx + 64] = v2; x_rot_out[idx + 96] = v3;
    }
    float pk = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) pk = fmaxf(pk, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, pk, s));
    double sc = (pk > 0.0f) ? (double(pk) / 32512.0) : 1.0;
    float vs[4] = {v0, v1, v2, v3};
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double qd = rint(double(vs[i]) / sc);
        int q16 = (int)qd;
        if (q16 > 32512) q16 = 32512;
        if (q16 < -32512) q16 = -32512;
        int q8v = (q16 + 128) >> 8;
        q8_out[idx + 32 * i] = (int8_t)q8v;
        qsum += q8v;
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, qsum, s);
    if (lane == 0) {
        float sx = float(sc * 256.0);
        sx_out[row * nb + g] = sx;
        if (cb8_out) cb8_out[row * nb + g] = sx * float(qsum);
    }
}

}  // namespace

extern "C" void fitq_input_a8_fused_launch(const float* x, const uint8_t* s_in_bits, float* x_rot_out,
                                           int rows, int K, int rot_in, int8_t* q8_out, float* sx_out, float* cb8_out,
                                           hipStream_t stream) {
    if (rows <= 0 || K <= 0 || (K % 128) != 0) return;
    int nb = K / 128;
    int nblocks = rows * nb;
    k_fitq_in_a8_fused<<<dim3(unsigned((nblocks + 7) / 8)), 256, 0, stream>>>(x, s_in_bits, x_rot_out, K, nb, rot_in, nblocks,
                                                                              q8_out, sx_out, cb8_out);
}

void launch_input_hadamard_f32(const float* x, const float* s_in_pm1, float* x_rot_out, int rows, int K, int block, hipStream_t stream) {
    if (rows <= 0 || K <= 0 || block != 128 || (K % 128) != 0) return;
    int groups_per_row = K / 128;
    int nblocks = rows * groups_per_row;
    dim3 grid((nblocks + 7) / 8);
    k_hadamard_128_signs_warp<<<grid, 256, 0, stream>>>(x, s_in_pm1, x_rot_out, K, groups_per_row, nblocks);
}

void launch_a8_quant_128(const float* x_rot, int rows, int K, int8_t* q8_out, float* sx_out, float* cb8_out, hipStream_t stream) {
    if (rows <= 0 || K <= 0 || (K % 128) != 0) return;
    int nb = K / 128;
    int nblocks = rows * nb;
    dim3 grid((nblocks + 7) / 8);
    k_a8_quant_128_warp<<<grid, 256, 0, stream>>>(x_rot, rows, K, nb, nblocks, q8_out, sx_out, cb8_out);
}

}  // namespace fitq
