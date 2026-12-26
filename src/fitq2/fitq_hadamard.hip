// K2 GPU translation unit: block Hadamard with input signs + A8 block-128 quant kernels.
// Cross-compiled to objects for gfx1201 and gfx1151; never executed on GPU in Phase 0 host tests.
#include "fitq_common.hpp"

#include <hip/hip_runtime.h>
#include <cmath>

namespace fitq {
namespace {

// Race-free butterfly using two shared buffers (ping-pong between stages).
__global__ void k_hadamard_128_signs_clean(const float* __restrict__ x, const float* __restrict__ s_in_pm1,
                                           float* __restrict__ out, int K, int groups_per_row) {
    const int row = blockIdx.x / groups_per_row;
    const int grp = blockIdx.x % groups_per_row;
    const int tid = threadIdx.x;
    const int base = grp * 128;
    __shared__ float sh_a[128];
    __shared__ float sh_b[128];
    float v = x[size_t(row) * K + base + tid];
    if (s_in_pm1) v *= s_in_pm1[base + tid];
    sh_a[tid] = v;
    __syncthreads();
    float* src = sh_a;
    float* dst = sh_b;
    for (int w = 1; w < 128; w <<= 1) {
        int pair = tid / (2 * w);
        int idx = tid % (2 * w);
        if (idx < w) {
            dst[pair * 2 * w + idx] = src[pair * 2 * w + idx] + src[pair * 2 * w + idx + w];
        } else {
            int low = pair * 2 * w + (idx - w);
            dst[pair * 2 * w + idx] = src[low] - src[low + w];
        }
        __syncthreads();
        float* t = src; src = dst; dst = t;
        __syncthreads();
    }
    out[size_t(row) * K + base + tid] = src[tid] * 0.08838834764831845f;  // 1/sqrt(128) exact fp32
}

__global__ void k_a8_quant_128(const float* __restrict__ x_rot, int rows, int K,
                               int8_t* __restrict__ q8_out, float* __restrict__ sx_out, float* __restrict__ cb8_out) {
    const int row = blockIdx.x / (K / 128);
    const int b = blockIdx.x % (K / 128);
    const int tid = threadIdx.x;
    const int idx = row * K + b * 128 + tid;
    __shared__ float s_abs[128];
    __shared__ float s_peak;
    __shared__ int s_qsum[128];
    float v = x_rot[idx];
    s_abs[tid] = fabsf(v);
    s_qsum[tid] = 0;
    __syncthreads();
    for (int stride = 64; stride >= 1; stride >>= 1) {
        if (tid < stride) s_abs[tid] = fmaxf(s_abs[tid], s_abs[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) s_peak = s_abs[0];
    __syncthreads();
    float peak = s_peak;
    double sc = (peak > 0.0f) ? (double(peak) / 32512.0) : 1.0;
    double qd = rint(double(v) / sc);
    long long q16 = (long long)qd;
    if (q16 > 32512LL) q16 = 32512LL;
    if (q16 < -32512LL) q16 = -32512LL;
    int q8v = int((q16 + 128LL) >> 8);
    q8_out[idx] = (int8_t)q8v;
    s_qsum[tid] = q8v;
    __syncthreads();
    for (int stride = 64; stride >= 1; stride >>= 1) {
        if (tid < stride) s_qsum[tid] += s_qsum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        float sx = float(sc * 256.0);
        sx_out[row * (K / 128) + b] = sx;
        if (cb8_out) cb8_out[row * (K / 128) + b] = sx * float(s_qsum[0]);
    }
}

}  // namespace

void launch_input_hadamard_f32(const float* x, const float* s_in_pm1, float* x_rot_out, int rows, int K, int block, hipStream_t stream) {
    if (rows <= 0 || K <= 0 || block != 128 || (K % 128) != 0) return;
    int groups_per_row = K / 128;
    dim3 grid(rows * groups_per_row);
    k_hadamard_128_signs_clean<<<grid, 128, 0, stream>>>(x, s_in_pm1, x_rot_out, K, groups_per_row);
}

void launch_a8_quant_128(const float* x_rot, int rows, int K, int8_t* q8_out, float* sx_out, float* cb8_out, hipStream_t stream) {
    if (rows <= 0 || K <= 0 || (K % 128) != 0) return;
    dim3 grid(rows * (K / 128));
    k_a8_quant_128<<<grid, 128, 0, stream>>>(x_rot, rows, K, q8_out, sx_out, cb8_out);
}

}  // namespace fitq
