// K4 GPU translation unit: routed FITQ2 expert MLP kernels (fq3p5) for gfx1201 and gfx1151.
// Cross-compiled to objects only during Phase 0; never launched on GPU in host tests.
// Workspace buffers use fixed strides (latent 1536, intermediate capacity 8192) so variable M_l is handled cleanly.
#include "fitq_common.hpp"
#include "fitq_ring_core.hpp"
#include "fitq_a8_quant.hpp"
#include "fitq_runtime_budget.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

namespace fitq {
std::atomic<int> g_fitq_grp_min_products{160};  // measured threshold minimum across 14 widths (98 interleaved points)
extern "C" void fitq_experts_set_grouped_threshold(int min_products) {
    if (min_products < 1) min_products = 1;
    fitq::g_fitq_grp_min_products.store(min_products, std::memory_order_relaxed);
}
namespace {

constexpr int EXP_LAT = 1536;     // MoE latent width (verified gate_up.K == down.N == 1536)
constexpr int EXP_MCAP = 8192;    // intermediate buffer capacity (real M_l max 7168)

struct ExpWorkspace {
    float* xrot_gu = nullptr;      // [P, 1536]
    int8_t* q8_gu = nullptr;
    float* sx_gu = nullptr;        // [P, 12]
    float* cb8_gu = nullptr;
    float* ygu = nullptr;          // [P, 8192] (in-place H_out reuse)
    float* act = nullptr;          // [P, 8192]
    float* xrot_dn = nullptr;      // [P, 8192]
    int8_t* q8_dn = nullptr;
    float* sx_dn = nullptr;        // [P, 64]
    float* cb8_dn = nullptr;
    float* ydn_pre = nullptr;      // [P, 1536]
    int cap_P = 0;
    bool fixed_done = false;
    bool ok_flag = true;
    uintptr_t bound_stream_tag = 0;
    bool bound_stream_known = false;

    // Non-allocating check: workspace views are bound during loading by fitq_experts_bind_device_workspaces.
    int ensure_fixed_stream(hipStream_t stream, int P_req) {
        if (P_req <= 0 || P_req > K4_SUBBATCH_PRODUCT_CAP) return -3;
        if (!fixed_done || !xrot_gu || !ygu || !q8_dn) return -30;  // never allocate on first use
        uintptr_t stag = reinterpret_cast<uintptr_t>(stream);
        if (!bound_stream_known) { bound_stream_tag = stag; bound_stream_known = true; }
        else if (bound_stream_tag != stag) return -4;
        return 0;
    }
    void set_view_from_base(uint8_t* b) {
        const auto so = k5_exp_ws_suboffsets();
        xrot_gu = reinterpret_cast<float*>(b + so.xrot_gu);
        q8_gu = reinterpret_cast<int8_t*>(b + so.q8_gu);
        sx_gu = reinterpret_cast<float*>(b + so.sx_gu);
        cb8_gu = reinterpret_cast<float*>(b + so.cb8_gu);
        ygu = reinterpret_cast<float*>(b + so.ygu);
        act = reinterpret_cast<float*>(b + so.act);
        xrot_dn = reinterpret_cast<float*>(b + so.xrot_dn);
        q8_dn = reinterpret_cast<int8_t*>(b + so.q8_dn);
        sx_dn = reinterpret_cast<float*>(b + so.sx_dn);
        cb8_dn = reinterpret_cast<float*>(b + so.cb8_dn);
        ydn_pre = reinterpret_cast<float*>(b + so.ydn_pre);
        cap_P = K4_SUBBATCH_PRODUCT_CAP; ok_flag = true; fixed_done = true;
        bound_stream_tag = 0; bound_stream_known = false;
    }
};
// Two preallocated stream slots per device: concurrent streams on the same device never share buffers.
static ExpWorkspace g_exp_ws_arr[8][2];
inline int cur_ws_dev_idx() { int d = 0; if (hipGetDevice(&d) != hipSuccess) return 0; return (d >= 0 && d < 8) ? d : 0; }

__device__ __forceinline__ void decode_fq3p5_step(const uint32_t* tile_w, int t, uint8_t* q4) {
    const int ns = 64;
    const int wc = (64 * 6 + 31) / 32;  // 12 coarse words, 16 fine words
    uint32_t state = extract_window_one(tile_w, wc, 6, 24, ns, t);
    uint32_t f = extract_fine_one(tile_w + wc, ns, 2, t);
    uint32_t A = state * FITQ_K0[t & 3];
    uint32_t cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    for (int e = 0; e < 4; ++e) {
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t fv = (f >> (8 * e)) & 0xFFu;
        q4[e] = uint8_t((cv + 4u * fv) & 0xFFu);
    }
}

// Bit-exact 128-point Hadamard: intra-warp butterfly via shuffle (wave32), cross-warp via shared. Identical add/sub pairs & order.
__device__ __forceinline__ void k4_had128_reg(float v_in, float& v_out, float* sh_a, float* sh_b, int tid) {
    if (warpSize == 32) {
        float v = v_in;
        #pragma unroll
        for (int w = 1; w < 32; w <<= 1) {
            float o = __shfl_xor_sync(0xffffffffffffffffull, v, w);
            v = ((tid & w) == 0) ? (v + o) : (o - v);
        }
        #pragma unroll
        for (int w = 32; w < 128; w <<= 1) {
            sh_a[tid] = v;
            __syncthreads();
            float o = sh_a[tid ^ w];
            v = ((tid & w) == 0) ? (v + o) : (o - v);
            __syncthreads();
        }
        v_out = v;
        return;
    }
    sh_a[tid] = v_in;
    __syncthreads();
    float* sp = sh_a; float* dp = sh_b;
    for (int w = 1; w < 128; w <<= 1) {
        int pr = tid / (2 * w), idx = tid % (2 * w);
        if (idx < w) dp[pr * 2 * w + idx] = sp[pr * 2 * w + idx] + sp[pr * 2 * w + idx + w];
        else { int low = pr * 2 * w + (idx - w); dp[pr * 2 * w + idx] = sp[low] - sp[low + w]; }
        __syncthreads();
        float* t = sp; sp = dp; dp = t;
        __syncthreads();
    }
    v_out = sp[tid];
}

// Bit-exact warp-only 128-point FWHT: r[j] holds logical index (j*32 + lane) (j = 0..3).
// Identical FP32 add/sub pairs and order as k4_had128_reg: intra-warp shfl_xor w=1,2,4,8,16 per r[j],
// then cross-warp steps w=32 (j pairs 0<->1, 2<->3, pure register swap in same thread) and w=64 (j pairs 0<->2, 1<->3).
// Zero shared memory, zero __syncthreads() -> warp-local early exits are safe and throughput is register/shuffle only.
__device__ __forceinline__ void k4_fwht128_warp_exact(float (&r)[4], int lane) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = r[i];
        #pragma unroll
        for (int w = 1; w < 32; w <<= 1) {
            float o = __shfl_xor_sync(0xffffffffffffffffull, v, w);
            v = ((lane & w) == 0) ? (v + o) : (o - v);
        }
        r[i] = v;
    }
    {
        float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        r[0] = a0 + a1; r[1] = a0 - a1;
        r[2] = a2 + a3; r[3] = a2 - a3;
    }
    {
        float b0 = r[0], b1 = r[1], b2 = r[2], b3 = r[3];
        r[0] = b0 + b2; r[2] = b0 - b2;
        r[1] = b1 + b3; r[3] = b1 - b3;
    }
}

// Input Hadamard_128 after s_in multiply, plus A8 block-128 quant. grid = (P, K/128), block = 128 threads.
__global__ __launch_bounds__(128) void k_exp_rot_a8(const float* __restrict__ x_src, int src_stride,
                                                     const FitqDeviceExpertPair* __restrict__ table,
                                                     const int* __restrict__ expert_index_map,
                                                     const int* __restrict__ d_expert_ids, int topk, int use_down,
                                                     float* __restrict__ xrot, int out_stride,
                                                     int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8,
                                                     const uint16_t* __restrict__ x_bf16 = nullptr,
                                                     const int* __restrict__ d_tok_map = nullptr) {
    const int p = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = use_down ? table[ti].down : table[ti].gate_up;
    const int K = dl.K;
    if (g * 128 >= K) return;
    const int tok = (topk > 0) ? (p / topk) : p;
    const int src_row = use_down ? p : tok;
    __shared__ float a[128], b[128];
    float v;
    if (!use_down && x_bf16 != nullptr) {
        const int r_src = d_tok_map ? d_tok_map[p] : tok;
        v = __uint_as_float(uint32_t(x_bf16[size_t(r_src) * size_t(src_stride) + size_t(g) * 128 + size_t(tid)]) << 16);
    } else {
        const int src_base = src_row * src_stride + g * 128;
        v = x_src[src_base + tid];
    }
    if (dl.s_in_bits) { uint8_t b = dl.s_in_bits[(size_t(g) * 128 + tid) >> 3]; if ((b >> (tid & 7)) & 1u) v = -v; }
    else if (dl.s_in_pm1) v *= dl.s_in_pm1[g * 128 + tid];
    float h = 0.0f;
    k4_had128_reg(v, h, a, b, tid);
    float vr = h / sqrtf(128.0f);
    xrot[size_t(p) * out_stride + size_t(g) * 128 + tid] = vr;

    float pm = fabsf(vr);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffffffffffull, pm, off));
    __shared__ float warp_pk[4];
    const int wid = tid >> 5;
    if ((tid & 31) == 0) warp_pk[wid] = pm;
    __syncthreads();
    const float peak_all = fmaxf(fmaxf(warp_pk[0], warp_pk[1]), fmaxf(warp_pk[2], warp_pk[3]));
    int q8v = a8_code(vr, peak_all, 127.0f / peak_all);
    q8[size_t(p) * out_stride + size_t(g) * 128 + tid] = (int8_t)q8v;
    int qs = q8v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    __shared__ int warp_qs[4];
    if ((tid & 31) == 0) warp_qs[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int qtot = warp_qs[0] + warp_qs[1] + warp_qs[2] + warp_qs[3];
        float sxf = float(a8_scale(peak_all) * 256.0);
        sx[size_t(p) * (out_stride / 128) + g] = sxf;
        cb8[size_t(p) * (out_stride / 128) + g] = sxf * float(qtot);
    }
}

// Gate_up or down GEMM in rotated output basis (before H_out), writing y_pre with out_stride. grid = (nt_blocks, P), block = 256.
__global__ __launch_bounds__(256) void k_exp_gemm_pre(int which, const FitqDeviceExpertPair* __restrict__ table,
                                                       const int* __restrict__ expert_index_map,
                                                       const int* __restrict__ d_expert_ids,
                                                       const float* __restrict__ xrot, const int8_t* __restrict__ q8,
                                                       const float* __restrict__ sx, const float* __restrict__ cb8,
                                                       float* __restrict__ y_pre, int x_stride, int out_stride, int use_a8) {
    const int nt = blockIdx.x;
    const int p = blockIdx.y;
    const int tid = threadIdx.x;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = which == 0 ? table[ti].gate_up : table[ti].down;
    const int N = dl.N, K = dl.K;
    if (nt * 16 >= N) return;
    const int rloc = tid >> 4, cloc = tid & 15;
    __shared__ uint8_t sh_q[256];
    __shared__ int32_t sh_i[256];
    __shared__ float sh_f[256];
    __shared__ float sh_y[16];
    if (tid < 16) sh_y[tid] = 0.0f;
    __syncthreads();
    for (int b = 0; b < (K >> 7); ++b) {
        int32_t idot = 0;
        float facc = 0.0f;
        for (int u = 0; u < 8; ++u) {
            int kt = (b << 3) + u;
            const uint32_t* tile_w = dl.streams + (size_t(kt) * size_t(N >> 4) + size_t(nt)) * 28u;  // fq3p5 W=28
            if (tid < 64) {
                uint8_t q4[4];
                decode_fq3p5_step(tile_w, tid, q4);
                sh_q[tid * 4 + 0] = q4[0]; sh_q[tid * 4 + 1] = q4[1]; sh_q[tid * 4 + 2] = q4[2]; sh_q[tid * 4 + 3] = q4[3];
            }
            __syncthreads();
            float qv = float(sh_q[rloc * 16 + cloc]);
            int col = b * 128 + u * 16 + cloc;
            if (use_a8) {
                int8_t xv = q8[size_t(p) * size_t(x_stride) + col];
                idot += int32_t(qv) * int32_t(xv);
            } else {
                facc += (qv - dl.centre) * xrot[size_t(p) * size_t(x_stride) + col];
            }
            __syncthreads();
        }
        sh_i[tid] = idot; sh_f[tid] = facc;
        __syncthreads();
        if (tid < 16) {
            if (use_a8) {
                int32_t si = 0;
                for (int j = 0; j < 16; ++j) si += sh_i[tid * 16 + j];
                float sxb = sx[size_t(p) * size_t(x_stride / 128) + b];
                float cbb = cb8 ? cb8[size_t(p) * size_t(x_stride / 128) + b] : 0.0f;
                sh_y[tid] += sxb * float(si) - dl.centre * cbb;
            } else {
                float sf = 0.0f;
                for (int j = 0; j < 16; ++j) sf += sh_f[tid * 16 + j];
                sh_y[tid] += sf;
            }
        }
        __syncthreads();
    }
    if (tid < 16) {
        int r = nt * 16 + tid;
        y_pre[size_t(p) * out_stride + r] = sh_y[tid] * (dl.unit * dl.s_row[r]);
    }
}

// Block-128 Hadamard with 1/sqrt(128) then optional s_out multiply from src to dst (in-place safe). grid = (P, ceil(maxN/128)), block=128.
__global__ __launch_bounds__(128) void k_exp_had128(const float* __restrict__ src, int src_stride,
                                                    float* __restrict__ dst, int dst_stride, int use_down,
                                                    const FitqDeviceExpertPair* __restrict__ table,
                                                    const int* __restrict__ expert_index_map,
                                                    const int* __restrict__ d_expert_ids, int apply_s_out,
                                                    int fuse_act = 0, float* __restrict__ act_dst = nullptr) {
    const int p = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = use_down ? table[ti].down : table[ti].gate_up;
    const int N = dl.N;
    if (g * 128 >= N) return;
    const size_t soff = size_t(p) * src_stride + size_t(g) * 128;
    const size_t doff = size_t(p) * dst_stride + size_t(g) * 128;
    __shared__ float a[128], b[128];
    float h = 0.0f;
    k4_had128_reg(src[soff + tid], h, a, b, tid);
    float v = h / sqrtf(128.0f);
    if (apply_s_out) {
        if (dl.s_out_bits) { size_t ri = size_t(g) * 128 + tid; uint8_t b = dl.s_out_bits[ri >> 3]; if ((b >> (tid & 7)) & 1u) v = -v; }
        else if (dl.s_out_pm1) v *= dl.s_out_pm1[g * 128 + tid];
    }
    dst[doff + tid] = v;
    if (fuse_act && act_dst) {
        auto bf16r = [](float x) -> float { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); };
        float b0 = bf16r(v);
        float c = fmaxf(bf16r(16.0f * tanhf(b0 / 16.0f)), 0.0f);
        act_dst[doff + tid] = bf16r(c * c);
    }
}

// Fused A8-path s_out Hadamard + ygu + exact bf16 Activated epilogue + down s_in Hadamard + A8 quant.
// Produces bit-identical ygu, act, xrot_dn, q8_dn, sx_dn, cb8_dn as separate k_exp_had128(1, fuse_act=1) + k_exp_rot_a8(use_down=1).
__global__ __launch_bounds__(128) void k_exp_had_act_rot_a8(const float* __restrict__ ygu_src, int ygu_stride,
                                                            float* __restrict__ ygu_dst, int ygu_out_stride,
                                                            int m_stride, float* __restrict__ act_dst,
                                                            float* __restrict__ xrot, int out_stride,
                                                            const FitqDeviceExpertPair* __restrict__ table,
                                                            const int* __restrict__ expert_index_map,
                                                            const int* __restrict__ d_expert_ids,
                                                            int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8) {
    const int p = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl_gu = table[ti].gate_up;
    const FitqDeviceLinear& dl_dn = table[ti].down;
    if (g * 128 >= dl_gu.N) return;
    const size_t soff = size_t(p) * ygu_stride + size_t(g) * 128;
    const size_t doff = size_t(p) * ygu_out_stride + size_t(g) * 128;
    __shared__ float a[128], b[128];
    float h1 = 0.0f;
    k4_had128_reg(ygu_src[soff + tid], h1, a, b, tid);
    float v = h1 / sqrtf(128.0f);
    if (dl_gu.s_out_bits) { size_t ri = size_t(g) * 128 + tid; uint8_t b = dl_gu.s_out_bits[ri >> 3]; if ((b >> (tid & 7)) & 1u) v = -v; }
    else if (dl_gu.s_out_pm1) v *= dl_gu.s_out_pm1[g * 128 + tid];
    ygu_dst[doff + tid] = v;
    auto bf16r = [](float x) -> float { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); };
    float b0 = bf16r(v);
    float c = fmaxf(bf16r(16.0f * tanhf(b0 / 16.0f)), 0.0f);
    float act_v = bf16r(c * c);
    act_dst[size_t(p) * size_t(m_stride) + size_t(g) * 128 + tid] = act_v;
    if (g * 128 >= dl_dn.K) return;
    float vd = act_v;
    if (dl_dn.s_in_bits) { uint8_t b = dl_dn.s_in_bits[(size_t(g) * 128 + tid) >> 3]; if ((b >> (tid & 7)) & 1u) vd = -vd; }
    else if (dl_dn.s_in_pm1) vd *= dl_dn.s_in_pm1[g * 128 + tid];
    float h2 = 0.0f;
    k4_had128_reg(vd, h2, a, b, tid);
    float vr = h2 / sqrtf(128.0f);
    xrot[size_t(p) * out_stride + size_t(g) * 128 + tid] = vr;
    float pm = fabsf(vr);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffffffffffull, pm, off));
    __shared__ float warp_pk[4];
    const int wid = tid >> 5;
    if ((tid & 31) == 0) warp_pk[wid] = pm;
    __syncthreads();
    const float peak_all = fmaxf(fmaxf(warp_pk[0], warp_pk[1]), fmaxf(warp_pk[2], warp_pk[3]));
    int q8v = a8_code(vr, peak_all, 127.0f / peak_all);
    q8[size_t(p) * out_stride + size_t(g) * 128 + tid] = (int8_t)q8v;
    int qs = q8v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    __shared__ int warp_qs[4];
    if ((tid & 31) == 0) warp_qs[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int qtot = warp_qs[0] + warp_qs[1] + warp_qs[2] + warp_qs[3];
        float sxf = float(a8_scale(peak_all) * 256.0);
        sx[size_t(p) * (out_stride / 128) + g] = sxf;
        cb8[size_t(p) * (out_stride / 128) + g] = sxf * float(qtot);
    }
}

__device__ __forceinline__ float exp_bf16(float x) {
    return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16);
}

__global__ void k_exp_activated(const float* __restrict__ ygu, float* __restrict__ act,
                                const FitqDeviceExpertPair* __restrict__ table,
                                const int* __restrict__ expert_index_map, const int* __restrict__ d_expert_ids) {
    const int p = blockIdx.x;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const int M = table[ti].gate_up.N;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        float v = exp_bf16(ygu[size_t(p) * EXP_MCAP + i]);
        float c = fmaxf(exp_bf16(16.0f * tanhf(v / 16.0f)), 0.0f);
        act[size_t(p) * EXP_MCAP + i] = exp_bf16(c * c);
    }
}

}  // namespace

// Fast fq3p5 A8 direct-from-streams GEMV (ported from verified fq_valu_bench.hip 195 GB/s kernel; exact int32 dot4).
__device__ __forceinline__ int k4_dot4i8(uint32_t a, uint32_t b, int acc) {
    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}
// Experts come in three codes with four weights per step: fq3p5 has 24-bit states, 6 bits per step and 2 fine bits per weight,
// fq3 has 32-bit states, 8 bits per step and 1 fine bit. fq2, for the drafter, has the states of fq3, a second product and no fine bits.
template <int CID>
struct ExpertCode {
    static_assert(CID == CODE_FQ3P5 || CID == CODE_FQ3 || CID == CODE_FQ2);
    static constexpr bool FQ2 = CID == CODE_FQ2, FQ3 = CID == CODE_FQ3 || FQ2;
    static constexpr int W = FQ2 ? 16 : FQ3 ? 24 : 28, STATE_WORDS = FQ3 ? 16 : 12, STEP = FQ3 ? 8 : 6, STATE = FQ3 ? 32 : 24;
    static constexpr int FINE_STEPS = FQ3 ? 8 : 4, FINE_BITS = FQ3 ? 1 : 2;  // steps per fine word, fine bits per weight
    static constexpr uint32_t STATE_MASK = FQ3 ? 0xFFFFFFFFu : 0xFFFFFFu, FINE_MASK = FQ3 ? 0x01010101u : 0x03030303u;
    static constexpr int FINE_SHIFT = FQ3 ? 3 : 2;  // log2 of the factor of the fine part
};
template <int CID>
__device__ __forceinline__ uint32_t k4_step_words(uint32_t w0, uint32_t w1, uint32_t fword, int off, uint32_t k, uint32_t fsh, uint32_t second) {
    using C = ExpertCode<CID>;
    uint64_t comb = (uint64_t(w0) << 32) | uint64_t(w1);
    uint32_t st = uint32_t(comb >> (64 - C::STATE - off)) & C::STATE_MASK;
    uint32_t a = st * k;
    uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    if constexpr (C::FQ2) return cw + ((st * second) & 0x0F0F0F0Fu);
    uint32_t f = (fword >> fsh) & C::FINE_MASK;
    return cw + (f << C::FINE_SHIFT);
}
template <int CID>
struct K4FqLane {
    using C = ExpertCode<CID>;
    int w0a, w1a, offa; uint32_t ka;
    int w0b, w1b, offb; uint32_t kb;
    uint32_t fsa, fsb;
    int f_idx;
    uint32_t second_a, second_b;  // factors of fq2's second product
    __device__ __host__ static void prep(int t, int& w0, int& w1, int& off, uint32_t& k) {
        int s0 = C::STEP * (t + 1) - C::STATE;
        if (s0 < 0) s0 += 64 * C::STEP;
        w0 = s0 >> 5; off = s0 & 31; w1 = (w0 + 1) % C::STATE_WORDS;
        k = (t & 3) == 0 ? 0xA4B0A0D3u : (t & 3) == 1 ? 0x56A38BFBu : (t & 3) == 2 ? 0x67BC822Du : 0xED744423u;
    }
    __device__ __host__ void init(int lane) {
        int r = lane & 15, h = lane >> 4;
        prep(4 * r + 2 * h, w0a, w1a, offa, ka);
        prep(4 * r + 2 * h + 1, w0b, w1b, offb, kb);
        const int t = 4 * r + 2 * h;
        fsa = C::FINE_BITS * (t % C::FINE_STEPS); fsb = fsa + C::FINE_BITS; f_idx = C::FQ2 ? 0 : C::STATE_WORDS + t / C::FINE_STEPS;  // fq2 has no fine words
        second_a = h ? FITQ_K1[2] : FITQ_K1[0]; second_b = h ? FITQ_K1[3] : FITQ_K1[1];
    }
};

// Output rotation, signs and store of one 128-row block by one warp; h[j*32 + lane] is the block. Writes bf16 rows if
// y_bf16 is set, else floats. The grouped and ungrouped paths share it, so their results stay bitwise equal.
__device__ __attribute__((noinline)) void k4_out_epilogue_warp(const FitqDeviceLinear& dl, const float* h, float* y_f32, int yf_stride,
                                                               uint16_t* y_bf16, const int* d_slot_map, int orig_p, int bx, int lane) {
    float r[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = h[j * 32 + lane];
    k4_fwht128_warp_exact(r, lane);
    const size_t row = y_bf16 ? size_t(d_slot_map[orig_p]) * EXP_LAT : size_t(orig_p) * size_t(yf_stride);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t ri = size_t(bx) * 128 + size_t(j) * 32 + lane;
        float vo = r[j] / sqrtf(128.0f);
        if (dl.s_out_bits) { if ((dl.s_out_bits[ri >> 3] >> (ri & 7)) & 1u) vo = -vo; }
        else if (dl.s_out_pm1) vo *= dl.s_out_pm1[ri];
        if (y_bf16) y_bf16[row + ri] = __bfloat16_as_ushort(__float2bfloat16(vo));
        else y_f32[row + ri] = vo;
    }
}

__device__ __forceinline__ float k5_gemm_b_accum(float facc, float sxb, int s_int, float centre, const float* cb_row, int b) {
    float part = sxb * float(s_int);
    if (cb_row != nullptr) part -= centre * cb_row[b];
    facc += part;
    return facc;
}

template <int CID>
__global__ __launch_bounds__(256) void k_exp_gemm_a8_fast(int which, const FitqDeviceExpertPair* __restrict__ table,
                                                         const int* __restrict__ expert_index_map,
                                                         const int* __restrict__ d_expert_ids,
                                                         const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                         const float* __restrict__ cb8,
                                                         float* __restrict__ y_pre, int x_stride, int out_stride,
                                                         float* __restrict__ y_final, int yf_stride,
                                                         uint16_t* __restrict__ y_bf16_out = nullptr,
                                                         const int* __restrict__ d_slot_map = nullptr) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int tpct = int(blockDim.x) >> 5;
    const int nt = blockIdx.x * tpct + wave;
    const int p = blockIdx.y;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = which == 0 ? table[ti].gate_up : table[ti].down;
    const int N = dl.N, K = dl.K;
    if (nt * 16 >= N) return;
    K4FqLane<CID> lc; lc.init(lane);
    constexpr int W = ExpertCode<CID>::W;
    const size_t kt_stride = size_t(N >> 4) * W;
    const uint32_t* wbase = dl.streams + size_t(nt) * W;
    const size_t xrow = size_t(p) * size_t(x_stride);
    const size_t srow_off = size_t(p) * size_t(x_stride >> 7);
    const float* sx_row = sx + srow_off;
    const float* cb_row = cb8 ? (cb8 + srow_off) : nullptr;
    const int8_t* q_row = xq + xrow;
    float facc = 0.0f;
    const int nb = K >> 7;
    for (int b = 0; b < nb; ++b) {
        int acc0 = 0, acc1 = 0;
        const uint32_t* tp = wbase + size_t(b * 8) * kt_stride;
        #pragma unroll 2
        for (int kt = 0; kt < 8; ++kt, tp += kt_stride) {
            uint32_t fw = tp[lc.f_idx];
            uint32_t q0 = k4_step_words<CID>(tp[lc.w0a], tp[lc.w1a], fw, lc.offa, lc.ka, lc.fsa, lc.second_a);
            uint32_t q1 = k4_step_words<CID>(tp[lc.w0b], tp[lc.w1b], fw, lc.offb, lc.kb, lc.fsb, lc.second_b);
            const uint32_t* ax = reinterpret_cast<const uint32_t*>(q_row + (b << 7)) + size_t(kt * 4 + 2 * (lane >> 4));
            acc0 = k4_dot4i8(q0, ax[0], acc0);
            acc1 = k4_dot4i8(q1, ax[1], acc1);
        }
        int s_int = acc0 + acc1;
        s_int += __shfl_xor_sync(0xffffffffffffffffull, s_int, 16);
        if (lane < 16) facc = k5_gemm_b_accum(facc, sx_row[b], s_int, dl.centre, cb_row, b);
    }
    __shared__ float sh_h[128];
    if (lane < 16) {
        int r_global = nt * 16 + lane;
        float scale = dl.unit * dl.s_row[r_global];
        float yv = facc * scale;
        y_pre[size_t(p) * size_t(out_stride) + size_t(r_global)] = yv;
        if (y_final || y_bf16_out) sh_h[wave * 16 + lane] = yv;
    }
    if (y_final || y_bf16_out) {
        __syncthreads();
        if (wave == 0) k4_out_epilogue_warp(dl, sh_h, y_final, yf_stride, y_bf16_out, d_slot_map, p, blockIdx.x, lane);
    }
}

constexpr int DOWN_SPLIT_BLOCKS = 56;  // input blocks of 128 that k_exp_down_split has room for
// Down product of k_exp_gemm_a8_fast with 128 output rows per group and 8 * S / TL waves. S > 1 splits the input blocks over S
// waves per tile, TL > 1 gives a wave several tiles. Block sums are added in the original order, so the bits do not change.
template <int CID, int S, int TL>
__global__ __launch_bounds__(256 * S / TL) void k_exp_down_split(const FitqDeviceExpertPair* __restrict__ table, const int* __restrict__ expert_index_map,
                                                               const int* __restrict__ d_expert_ids, const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                               const float* __restrict__ cb8, int x_stride, float* __restrict__ y_final, int yf_stride,
                                                               uint16_t* __restrict__ y_bf16_out, const int* __restrict__ d_slot_map) {
    static_assert(S == 1 || TL == 1);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, p = blockIdx.y, e = d_expert_ids[p];
    const FitqDeviceLinear& dl = table[expert_index_map ? expert_index_map[e] : e].down;
    const int N = dl.N, nb = dl.K >> 7, first = wave / S * TL, part = wave % S;
    if (int(blockIdx.x) * 128 >= N) return;
    K4FqLane<CID> lc; lc.init(lane);
    constexpr int W = ExpertCode<CID>::W;
    const size_t step = size_t(N >> 4) * W;
    const uint32_t* wbase = dl.streams + size_t(blockIdx.x * 8 + first) * W;
    const float *sx_row = sx + size_t(p) * size_t(x_stride >> 7), *cb_row = cb8 + size_t(p) * size_t(x_stride >> 7);
    const uint32_t* q_row = reinterpret_cast<const uint32_t*>(xq + size_t(p) * size_t(x_stride)) + 2 * (lane >> 4);
    __shared__ float sh_h[128];
    __shared__ float sums[S > 1 ? DOWN_SPLIT_BLOCKS * 128 : 1];
    float facc[TL] = {};
    for (int b = nb * part / S, end = nb * (part + 1) / S; b < end; ++b) {
        int a0[TL] = {}, a1[TL] = {};
        const uint32_t* tp = wbase + size_t(b * 8) * step;
        #pragma unroll 2
        for (int kt = 0; kt < 8; ++kt, tp += step) {
            const uint32_t* ax = q_row + b * 32 + kt * 4;
            const uint32_t x0 = ax[0], x1 = ax[1];
            #pragma unroll
            for (int t = 0; t < TL; ++t) {
                const uint32_t* w = tp + t * W;
                const uint32_t fw = w[lc.f_idx];
                a0[t] = k4_dot4i8(k4_step_words<CID>(w[lc.w0a], w[lc.w1a], fw, lc.offa, lc.ka, lc.fsa, lc.second_a), x0, a0[t]);
                a1[t] = k4_dot4i8(k4_step_words<CID>(w[lc.w0b], w[lc.w1b], fw, lc.offb, lc.kb, lc.fsb, lc.second_b), x1, a1[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TL; ++t) {
            int v = a0[t] + a1[t];
            v += __shfl_xor_sync(0xffffffffffffffffull, v, 16);
            if (lane >= 16) continue;
            if constexpr (S > 1) sums[b * 128 + first * 16 + lane] = sx_row[b] * float(v) - dl.centre * cb_row[b];
            else facc[t] = k5_gemm_b_accum(facc[t], sx_row[b], v, dl.centre, cb_row, b);
        }
    }
    if constexpr (S > 1) {
        __syncthreads();
        if (wave < 4) {
            float f = 0;
            #pragma unroll 4
            for (int b = 0; b < nb; ++b) f += sums[b * 128 + threadIdx.x];
            sh_h[threadIdx.x] = f * (dl.unit * dl.s_row[blockIdx.x * 128 + threadIdx.x]);
        }
    } else if (lane < 16) {
        #pragma unroll
        for (int t = 0; t < TL; ++t) sh_h[(first + t) * 16 + lane] = facc[t] * (dl.unit * dl.s_row[blockIdx.x * 128 + (first + t) * 16 + lane]);
    }
    __syncthreads();
    if (wave == 0) k4_out_epilogue_warp(dl, sh_h, y_final, yf_stride, y_bf16_out, d_slot_map, p, blockIdx.x, lane);
}

// ---------------- Expert-grouped A8 WMMA prefill path (groups all products of one batch by expert) ----------------
constexpr int GRP_PT = k5::K4_GRP_PT;
constexpr int GRP_CCHUNK = k5::K4_GRP_CCHUNK;
static_assert(GRP_PT >= 32 && (GRP_PT % 32) == 0, "GRP_PT must be a positive multiple of 32");
static_assert((GRP_CCHUNK % GRP_PT) == 0, "GRP_CCHUNK must be a multiple of GRP_PT");
constexpr int GRP_PCAP = 16384;       // max products per fitq_experts_launch call for grouped path
constexpr int GRP_PAD_CAP = GRP_PCAP + 512 * GRP_PT;  // 32,768

struct GrpWorkspace {
    bool inited = false;
    hipEvent_t done_ev = nullptr;
    int* d_off = nullptr;       // 513
    int* d_cursor = nullptr;    // 512
    int* d_counts = nullptr;    // 512
    int* d_cpad = nullptr;      // 1
    int* d_p_orig = nullptr;    // GRP_PAD_CAP
    int* d_eid_tile = nullptr;  // GRP_PAD_CAP / GRP_PT
    int* h_cpad_pin = nullptr;  // pinned host
    int8_t* q8_gu = nullptr;    // [GRP_CCHUNK, 1536]
    float* sx_gu = nullptr;     // [GRP_CCHUNK, 12]
    float* cb8_gu = nullptr;
    float* ygu = nullptr;       // [GRP_CCHUNK, EXP_MCAP] (rows stored with stride dl.N <= EXP_MCAP)
    int8_t* q8_dn = nullptr;    // [GRP_CCHUNK, EXP_MCAP]
    float* sx_dn = nullptr;     // [GRP_CCHUNK, 64]
    float* cb8_dn = nullptr;
    float* ydn = nullptr;       // [GRP_CCHUNK, EXP_LAT]

    void set_view_from_base(uint8_t* b) {
        const auto so = k5_grp_ws_suboffsets();
        d_off = reinterpret_cast<int*>(b + so.d_off);
        d_cursor = reinterpret_cast<int*>(b + so.d_cursor);
        d_counts = reinterpret_cast<int*>(b + so.d_counts);
        d_cpad = reinterpret_cast<int*>(b + so.d_cpad);
        d_p_orig = reinterpret_cast<int*>(b + so.d_p_orig);
        d_eid_tile = reinterpret_cast<int*>(b + so.d_eid_tile);
        q8_gu = reinterpret_cast<int8_t*>(b + so.q8_gu);
        sx_gu = reinterpret_cast<float*>(b + so.sx_gu);
        cb8_gu = reinterpret_cast<float*>(b + so.cb8_gu);
        ygu = reinterpret_cast<float*>(b + so.ygu);
        q8_dn = reinterpret_cast<int8_t*>(b + so.q8_dn);
        sx_dn = reinterpret_cast<float*>(b + so.sx_dn);
        cb8_dn = reinterpret_cast<float*>(b + so.cb8_dn);
        ydn = reinterpret_cast<float*>(b + so.ydn);
        inited = true;
    }
};
static GrpWorkspace g_grp_ws_arr[8][2];

// Per-device stream -> slot registry (2 preallocated slots per device). Mutex protects host table only.
static std::mutex g_exp_slot_mtx;
static uintptr_t g_exp_slot_stag[8][2] = {{0, 0}};
static bool g_exp_slot_used[8][2] = {{false, false}};
static void* g_standalone_expert_slab[8] = {nullptr};

static int acquire_exp_slot_locked(int dev, hipStream_t stream, bool assign_new) {
    const uintptr_t stag = reinterpret_cast<uintptr_t>(stream);
    for (int s = 0; s < k5::K5_EXP_WS_SLOTS; ++s) if (g_exp_slot_used[dev][s] && g_exp_slot_stag[dev][s] == stag) return s;
    if (!assign_new) return -1;
    for (int s = 0; s < k5::K5_EXP_WS_SLOTS; ++s) {
        if (!g_exp_slot_used[dev][s]) {
            g_exp_slot_used[dev][s] = true; g_exp_slot_stag[dev][s] = stag;
            g_exp_ws_arr[dev][s].bound_stream_tag = stag;
            g_exp_ws_arr[dev][s].bound_stream_known = true;
            return s;
        }
    }
    return -1;  // single preallocated expert stream slot already owned by another stream -> caller returns -4
}

static int bind_expert_views_locked(int dev, uint8_t* exp_slab_base, uint64_t slab_bytes,
                                    const uint64_t* ew4, bool create_host_sync_objects) {
    (void)ew4;
    if (!exp_slab_base) return -1;
    uint64_t tmp4[4];
    uint64_t need = k5_expert_scratch_piece_offsets(tmp4);
    if (slab_bytes < need) return -2;
    (void)ew4;
    for (int s = 0; s < k5::K5_EXP_WS_SLOTS; ++s) {
        uint8_t* eb = exp_slab_base + tmp4[s * 2 + 0];
        uint8_t* gb = exp_slab_base + tmp4[s * 2 + 1];
        g_exp_ws_arr[dev][s].set_view_from_base(eb);
        g_grp_ws_arr[dev][s].set_view_from_base(gb);
        if (create_host_sync_objects) {
            if (!g_grp_ws_arr[dev][s].done_ev &&
                hipEventCreateWithFlags(&g_grp_ws_arr[dev][s].done_ev, hipEventDisableTiming) != hipSuccess) return -3;
            if (!g_grp_ws_arr[dev][s].h_cpad_pin &&
                hipHostMalloc(&g_grp_ws_arr[dev][s].h_cpad_pin, sizeof(int)) != hipSuccess) return -4;
        }
    }
    return 0;
}

__global__ void k_grp_reset(int* counts, int* p_orig, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < 512) counts[i] = 0;
    if (i < n) p_orig[i] = -1;
}
__global__ void k_grp_hist(const int* __restrict__ eids, int P, int* __restrict__ counts) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p < P) atomicAdd(&counts[eids[p]], 1);
}
__global__ __launch_bounds__(32) void k_grp_scan(const int* __restrict__ counts, int* __restrict__ off,
                                                 int* __restrict__ cursor, int* __restrict__ cpad) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < 512; ++e) {
            int pc = ((counts[e] + GRP_PT - 1) / GRP_PT) * GRP_PT;
            off[e] = acc;
            cursor[e] = acc;
            acc += pc;
        }
        off[512] = acc;
        *cpad = acc;
    }
}
__global__ void k_grp_scatter(const int* __restrict__ eids, int P, int* __restrict__ cursor,
                              int* __restrict__ p_orig) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= P) return;
    int e = eids[p];
    int pos = atomicAdd(&cursor[e], 1);
    p_orig[pos] = p;
}
__global__ void k_grp_tiles(const int* __restrict__ off, const int* __restrict__ cpad,
                            int* __restrict__ eid_tile) {
    int pt = blockIdx.x * 256 + threadIdx.x;
    int gpos = pt * GRP_PT;
    if (gpos >= *cpad) { eid_tile[pt] = -1; return; }
    int lo = 0, hi = 511;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (off[mid + 1] <= gpos) lo = mid + 1; else hi = mid;
    }
    eid_tile[pt] = lo;
}

// Gate-up input rotation + A8 quant on padded rows: 1 warp per 128-col group (8 warps/block), register-exact FWHT (zero block syncs).
// Bitwise identical to ungrouped k_exp_rot_a8 (s_in sign -> k4_had128_reg-equivalent FWHT -> /sqrt(128) -> exact A8 block quant).
__global__ __launch_bounds__(256) void k_grp_rot_a8(const float* __restrict__ x_src, int src_stride, int topk, int c0,
                                                   const FitqDeviceExpertPair* __restrict__ table,
                                                   const int* __restrict__ expert_index_map,
                                                   const int* __restrict__ d_p_orig, const int* __restrict__ d_eid_tile,
                                                   const int* __restrict__ d_cpad,
                                                   int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8,
                                                   const uint16_t* __restrict__ x_bf16 = nullptr, const int* __restrict__ d_tok_map = nullptr) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_local = blockIdx.y * 8 + wid;
    const int g = blockIdx.x;
    const int gpos = c0 + r_local;
    if (gpos >= d_cpad[0]) return;
    const size_t qbase = size_t(r_local) * EXP_LAT + size_t(g) * 128;
    if (d_p_orig[gpos] < 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) q8[qbase + size_t(j) * 32 + lane] = 0;
        if (lane == 0) { sx[size_t(r_local) * (EXP_LAT / 128) + g] = 256.0f; cb8[size_t(r_local) * (EXP_LAT / 128) + g] = 0.0f; }
        return;
    }
    const int e = d_eid_tile[gpos / GRP_PT];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = table[ti].gate_up;
    if (g * 128 >= dl.K) return;
    const int orig_p = d_p_orig[gpos];
    const int tok = d_tok_map ? d_tok_map[orig_p] : (orig_p / topk);
    float r[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t col = size_t(g) * 128 + size_t(j) * 32 + lane;
        float v = x_bf16 ? __uint_as_float(uint32_t(x_bf16[size_t(tok) * src_stride + col]) << 16) : x_src[size_t(tok) * src_stride + col];
        if (dl.s_in_bits) { uint8_t b = dl.s_in_bits[col >> 3]; if ((b >> (col & 7)) & 1u) v = -v; }
        else if (dl.s_in_pm1) v *= dl.s_in_pm1[col];
        r[j] = v;
    }
    k4_fwht128_warp_exact(r, lane);
    float vr[4], pk = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { vr[j] = r[j] / sqrtf(128.0f); pk = fmaxf(pk, fabsf(vr[j])); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pk = fmaxf(pk, __shfl_xor_sync(0xffffffffffffffffull, pk, off));
    const float inv = 127.0f / pk;
    int qs = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q8v = a8_code(vr[j], pk, inv);
        q8[qbase + size_t(j) * 32 + lane] = (int8_t)q8v;
        qs += q8v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    if (lane == 0) {
        float sxf = float(a8_scale(pk) * 256.0);
        sx[size_t(r_local) * (EXP_LAT / 128) + g] = sxf;
        cb8[size_t(r_local) * (EXP_LAT / 128) + g] = sxf * float(qs);
    }
}

// Middle fused gate_up out-Hadamard + signs + SwiGLU bf16 + down s_in Hadamard + A8 quant on padded rows.
__global__ __launch_bounds__(128) void k_grp_mid_a8(const float* __restrict__ ygu_src, int c0,
                                                   const FitqDeviceExpertPair* __restrict__ table,
                                                   const int* __restrict__ expert_index_map,
                                                   const int* __restrict__ d_eid_tile, const int* __restrict__ d_cpad,
                                                   int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8) {
    const int r_local = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int gpos = c0 + r_local;
    if (gpos >= d_cpad[0]) return;
    const int e = d_eid_tile[gpos / GRP_PT];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl_gu = table[ti].gate_up;
    const FitqDeviceLinear& dl_dn = table[ti].down;
    if (g * 128 >= dl_gu.N) return;
    __shared__ float a[128], b[128];
    float h1 = 0.0f;
    k4_had128_reg(ygu_src[size_t(r_local) * dl_gu.N + size_t(g) * 128 + tid], h1, a, b, tid);
    float v = h1 / sqrtf(128.0f);
    if (dl_gu.s_out_bits) { size_t ri = size_t(g) * 128 + tid; uint8_t b = dl_gu.s_out_bits[ri >> 3]; if ((b >> (tid & 7)) & 1u) v = -v; }
    else if (dl_gu.s_out_pm1) v *= dl_gu.s_out_pm1[g * 128 + tid];
    auto bf16r = [](float x) -> float { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); };
    float b0 = bf16r(v);
    float c = fmaxf(bf16r(16.0f * tanhf(b0 / 16.0f)), 0.0f);
    float act_v = bf16r(c * c);
    if (g * 128 >= dl_dn.K) return;
    float vd = act_v;
    if (dl_dn.s_in_bits) { uint8_t b = dl_dn.s_in_bits[(size_t(g) * 128 + tid) >> 3]; if ((b >> (tid & 7)) & 1u) vd = -vd; }
    else if (dl_dn.s_in_pm1) vd *= dl_dn.s_in_pm1[g * 128 + tid];
    float h2 = 0.0f;
    k4_had128_reg(vd, h2, a, b, tid);
    float vr = h2 / sqrtf(128.0f);
    float pm = fabsf(vr);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffffffffffull, pm, off));
    __shared__ float warp_pk[4];
    const int wid = tid >> 5;
    if ((tid & 31) == 0) warp_pk[wid] = pm;
    __syncthreads();
    const float peak_all = fmaxf(fmaxf(warp_pk[0], warp_pk[1]), fmaxf(warp_pk[2], warp_pk[3]));
    double sc = peak_all > 0.0f ? (double(peak_all) / 32512.0) : 1.0;
    int q16 = (int)rint(double(vr) / sc);
    if (q16 > 32512) q16 = 32512;
    if (q16 < -32512) q16 = -32512;
    int q8v = (q16 + 128) >> 8;
    q8[size_t(r_local) * EXP_MCAP + size_t(g) * 128 + tid] = (int8_t)q8v;
    int qs = q8v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    __shared__ int warp_qs[4];
    if ((tid & 31) == 0) warp_qs[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int qtot = warp_qs[0] + warp_qs[1] + warp_qs[2] + warp_qs[3];
        float sxf = float(sc * 256.0);
        sx[size_t(r_local) * (EXP_MCAP / 128) + g] = sxf;
        cb8[size_t(r_local) * (EXP_MCAP / 128) + g] = sxf * float(qtot);
    }
}

typedef int k5_i32x4 __attribute__((ext_vector_type(4)));
typedef int k5_i32x8 __attribute__((ext_vector_type(8)));
typedef int k5_i32x2 __attribute__((ext_vector_type(2)));
#if defined(__GFX12__)
#define K5_WMMA_GFX12 1
#else
#define K5_WMMA_GFX12 0
#endif
__device__ __forceinline__ int wmma_c_off5(int lane, int i) {
    return K5_WMMA_GFX12 ? (i + ((lane & 16) >> 1)) : (2 * i + (lane >> 4));
}
__device__ __forceinline__ k5_i32x8 wmma_iu8_acc5(k5_i32x8 acc, const uint32_t au[4], const int8_t* b_row16) {
#if K5_WMMA_GFX12
    int kidx = (threadIdx.x & 16) >> 3;
    k5_i32x2 a2, b2;
    a2[0] = int(au[kidx]); a2[1] = int(au[kidx + 1]);
    uint32_t b0w, b1w;
    __builtin_memcpy(&b0w, b_row16 + kidx * 4, 4);
    __builtin_memcpy(&b1w, b_row16 + kidx * 4 + 4, 4);
    b2[0] = int(b0w); b2[1] = int(b1w);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b2, false, a2, acc, false);
#else
    k5_i32x4 a4, b4;
    __builtin_memcpy(&a4, au, 16);
    __builtin_memcpy(&b4, b_row16, 16);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b4, false, a4, acc, false);
#endif
}

// Grouped iu8 WMMA GEMM over 32-padded-row tiles (binning GRP_PT=32). N-tile index and row-tile index can be mapped to
// blockIdx.x/.y so schedule-adjacent CTAs either share N (locality along rows) or share row range.
// WHICH=0: gate_up (x=q8_gu stride EXP_LAT, out=ygu row stride dl.N). WHICH=1: down (x=q8_dn stride EXP_MCAP, out=ydn row stride EXP_LAT).
template <int CID, int WHICH>
__global__ __launch_bounds__(256) void k_grp_wmma_a8(const FitqDeviceExpertPair* __restrict__ table,
                                                    const int* __restrict__ expert_index_map,
                                                    const int* __restrict__ d_eid_tile, const int* __restrict__ d_cpad,
                                                    const int* __restrict__ d_p_orig,
                                                    int c0, const int8_t* __restrict__ q8, const float* __restrict__ sx,
                                                    const float* __restrict__ cb8, float* __restrict__ y_out) {
    constexpr int W_WORDS = (CID == 0) ? 28 : (CID == 1) ? 40 : (CID == 2) ? 48 : 24;
    constexpr int STRIDE_Q = (WHICH == 0) ? EXP_LAT : EXP_MCAP;
    constexpr int SX_STRIDE = STRIDE_Q / 128;
    constexpr int LDS_WORDS = 64 * 36;
    __shared__ uint32_t sh_q[2 * LDS_WORDS];
    __shared__ float sh_sx[2 * 32];
    __shared__ float sh_cb[2 * 32];

    const int row_tile_blk = int(blockIdx.y);
    const int n_blk_idx = int(blockIdx.x);
    const int gpos_base = c0 + row_tile_blk * GRP_PT;
    if (gpos_base >= d_cpad[0]) return;  // CTA-uniform
    const int e = d_eid_tile[gpos_base / GRP_PT];
    if (e < 0) return;  // CTA-uniform
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear dl = (WHICH == 0) ? table[ti].gate_up : table[ti].down;
    if (n_blk_idx * 64 >= dl.N) return;  // CTA-uniform before all barriers

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nt_local = tid >> 6;
    const int t = tid & 63;
    const int nb = dl.K >> 7;
    const bool has_cb = (cb8 != nullptr);
    const int nt_n = dl.N >> 4;

    int nt_glob_dec = n_blk_idx * 4 + nt_local;
    if (nt_glob_dec >= nt_n) nt_glob_dec = nt_n - 1;

    int j0, j1, off, fa, fb, sha, shb;
    uint32_t ma, mb, k0m = FITQ_K0[t & 3], k1m = FITQ_K1[t & 3];
    {
        const int kS = (CID == 0) ? 6 : 8;
        const int Lb = (CID == 0) ? 24 : 32;
        const int Bb = 64 * kS;
        const int nw = (CID == 0) ? 12 : 16;
        int s0 = ((t + 1) * kS - Lb) % Bb;
        if (s0 < 0) s0 += Bb;
        j0 = s0 >> 5; off = s0 & 31;
        j1 = (j0 + 1 == nw) ? 0 : j0 + 1;
        const int WC = (CID == 0) ? 12 : 16;
        mb = 0u; fb = 0; shb = 0;
        if (CID == 0) { fa = WC + (t >> 2); sha = 2 * (t & 3); ma = 0x03030303u; }
        else if (CID == 2) { fa = WC + (t >> 1); sha = 4 * (t & 1); ma = 0x0F0F0F0Fu; }
        else if (CID == 3) { fa = WC + (t >> 3); sha = t & 7; ma = 0x01010101u; }
        else {
            int g = t >> 3, s = t & 7;
            switch (s) {
                case 0: fa = WC + 3*g; sha = 0; ma = 0x07070707u; break;
                case 1: fa = WC + 3*g; sha = 3; ma = 0x07070707u; break;
                case 2: fa = WC + 3*g + 1; sha = 0; ma = 0x07070707u; break;
                case 3: fa = WC + 3*g + 1; sha = 3; ma = 0x07070707u; break;
                case 4: fa = WC + 3*g + 2; sha = 0; ma = 0x07070707u; break;
                case 5: fa = WC + 3*g + 2; sha = 3; ma = 0x07070707u; break;
                case 6: fa = WC + 3*g; sha = 6; ma = 0x03030303u;
                        fb = WC + 3*g + 1; shb = 4; mb = 0x04040404u; break;
                default: fa = WC + 3*g + 1; sha = 7; ma = 0x01010101u;
                         fb = WC + 3*g + 2; shb = 5; mb = 0x06060606u; break;
            }
        }
    }
    const int lds_row_dec = nt_local * 16 + (t >> 2);
    const int lds_col_w = t & 3;

    const int wn = warp & 3;
    const int wt = warp >> 2;
    const int lrow = wn * 16 + (lane & 15);
    const int nt_glob = n_blk_idx * 4 + wn;
    const int r_glob = nt_glob * 16 + (lane & 15);
    const int tw_base_loc = row_tile_blk * GRP_PT + wt * 16;
    const size_t boff = size_t(tw_base_loc + (lane & 15)) * STRIDE_Q;

    // Products fill a tile from its first row, so a half whose first row is padding holds none. Nothing reads its output.
    const bool live = d_p_orig[gpos_base + wt * 16] >= 0;
    float f0[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) f0[i] = 0.f;

    const size_t nt_stride_w = size_t(nt_n) * W_WORDS;
    auto dec_blk_regs = [&](int bb, uint32_t outq[8]) {
        // The pointer comes from the expert table, so the compiler cannot see that it is global memory and would use flat loads.
        const auto* tw_base = (const __attribute__((address_space(1))) uint32_t*)dl.streams + (size_t(bb * 8) * size_t(nt_n) + size_t(nt_glob_dec)) * W_WORDS;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const auto* tw = tw_base + size_t(u) * nt_stride_w;
            uint64_t comb = (uint64_t(tw[j0]) << 32) | uint64_t(tw[j1]);
            uint32_t state = (CID == 0) ? uint32_t((comb >> (40 - off)) & 0xFFFFFFull)
                                        : uint32_t(comb >> (32 - off));
            uint32_t A = state * k0m;
            uint32_t cw;
            if (CID == 0 || CID == 3) cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            else if (CID == 1) { uint32_t B_ = state * k1m; cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B_ & 0x0F0F0F0Fu); }
            else { uint32_t B_ = state * k1m; cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B_ & 0x0F0F0F0Fu) + ((B_ >> 4) & 0x0F0F0F0Fu); }
            uint32_t f = (tw[fa] >> sha) & ma;
            if (CID != 3) f |= (tw[fb] >> shb) & mb;
            outq[u] = (CID == 0) ? (cw + 4u * f) : (CID == 1) ? (4u * cw + 7u * f) : (CID == 2) ? (3u * cw + 4u * f) : (cw + 8u * f);
        }
    };
    auto st_lds8 = [&](uint32_t* shw, const uint32_t qv[8]) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int chunk = u ^ (lds_row_dec & 7);
            shw[lds_row_dec * 36 + chunk * 4 + lds_col_w] = qv[u];
        }
    };
    auto stage_gscales = [&](int bb, int slot) {
        const int t_ = threadIdx.x;
        const int rb = row_tile_blk * GRP_PT;
        if (t_ < GRP_PT) {
            sh_sx[slot * GRP_PT + t_] = sx[size_t(rb + t_) * size_t(SX_STRIDE) + size_t(bb)];
        } else if (has_cb && t_ >= 32 && t_ < 64) {
            sh_cb[slot * GRP_PT + (t_ - 32)] = cb8[size_t(rb + (t_ - 32)) * size_t(SX_STRIDE) + size_t(bb)];
        }
    };
    uint32_t qfirst[8];
    dec_blk_regs(0, qfirst);
    st_lds8(sh_q, qfirst);
    stage_gscales(0, 0);
    __syncthreads();
    for (int b = 0; b < nb; ++b) {
        uint32_t qnext[8];
        if (b + 1 < nb) dec_blk_regs(b + 1, qnext);
        const uint32_t* shw = sh_q + size_t(b & 1) * LDS_WORDS;
        if (live) {
            k5_i32x8 c0 = {0,0,0,0,0,0,0,0};
        #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t au[4];
                const int chunk = u ^ (lrow & 7);
                __builtin_memcpy(au, &shw[lrow * 36 + chunk * 4], 16);
                const size_t kt = size_t(b * 8 + u);
                c0 = wmma_iu8_acc5(c0, au, q8 + boff + kt * 16);
            }
            const float* ss = sh_sx + size_t(b & 1) * GRP_PT;
            const float* scb = sh_cb + size_t(b & 1) * GRP_PT;
        #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int l0 = wt * 16 + wmma_c_off5(lane, i);
                const float* cbr = has_cb ? (scb + l0) : nullptr;
                f0[i] = k5_gemm_b_accum(f0[i], ss[l0], c0[i], dl.centre, cbr, 0);
            }
        }
        if (b + 1 < nb) {
            st_lds8(sh_q + size_t((b + 1) & 1) * LDS_WORDS, qnext);
            stage_gscales(b + 1, (b + 1) & 1);
        }
        __syncthreads();
    }
    if (live && nt_glob < nt_n) {
        float scale = dl.unit * dl.s_row[r_glob];
        const int ystride = (WHICH == 0) ? int(dl.N) : EXP_LAT;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r0 = tw_base_loc + wmma_c_off5(lane, i);
            float yv = f0[i] * scale;
            y_out[size_t(r0) * size_t(ystride) + size_t(r_glob)] = yv;
        }
    }
}
// The same for Strix Halo and the two expert codes, without shared memory: a wave
// unpacks the two weight tiles it multiplies, the lower lanes half of each tile and the upper lanes the other half.
// Same order of additions as k_grp_wmma_a8. On the R9700 the wide operands do not exist, so the kernel stays empty there.
template <int CID, int WHICH>
__global__ __launch_bounds__(256) void k_grp_pair_a8(const FitqDeviceExpertPair* __restrict__ table, const int* __restrict__ expert_index_map,
                                                    const int* __restrict__ d_eid_tile, const int* __restrict__ d_cpad,
                                                    const int* __restrict__ d_p_orig, int c0, const int8_t* __restrict__ q8,
                                                    const float* __restrict__ sx, const float* __restrict__ cb8, float* __restrict__ y_out) {
#if !K5_WMMA_GFX12
    using C = ExpertCode<CID>;
    constexpr int W = C::W, STRIDE_Q = WHICH == 0 ? EXP_LAT : EXP_MCAP, SX_STRIDE = STRIDE_Q / 128;
    const int r0 = blockIdx.y * GRP_PT, gpos = c0 + r0;
    if (gpos >= d_cpad[0]) return;
    const int e = d_eid_tile[gpos / GRP_PT];
    if (e < 0) return;
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear dl = WHICH == 0 ? table[ti].gate_up : table[ti].down;
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), row = lane & 15;
    const bool upper = lane & 16;
    const int nt_n = dl.N >> 4, nb = dl.K >> 7, nt = (blockIdx.x * 8 + wave) * 2;  // N is a multiple of 128, so nt + 1 exists
    if (nt >= nt_n) return;
    // A lane needs the neighbouring steps t and t + 1. Both states lie in one 64-bit window, both fine parts in one word.
    // t is even, so off is at most 24 with fq3 and the second state still ends inside the window.
    const int t = row * 4 + (upper ? 2 : 0), start = ((t + 1) * C::STEP - C::STATE + 64 * C::STEP) % (64 * C::STEP);
    const int j0 = start >> 5, j1 = j0 == C::STATE_WORDS - 1 ? 0 : j0 + 1, off = start & 31;
    const int fine_at = C::STATE_WORDS + t / C::FINE_STEPS, shift = C::FINE_BITS * (t % C::FINE_STEPS);
    const uint32_t k0 = FITQ_K0[t & 3], k1 = FITQ_K0[(t & 3) + 1];
    const uint32_t in0 = uint32_t(r0 + row) * STRIDE_Q, sx0 = uint32_t(r0 + wmma_c_off5(lane, lane & 7)) * SX_STRIDE;
    const bool second = d_p_orig[gpos + 16] >= 0;  // the upper 16 rows hold products
    // The pointer comes from the expert table; without the cast the compiler would use flat loads.
    const auto* streams = (const __attribute__((address_space(1))) uint32_t*)dl.streams;
    float f[2][2][8] = {};
    for (int b = 0; b < nb; ++b) {
        k5_i32x8 c[2][2] = {};
        const auto* tw = streams + (size_t(b) * 8 * nt_n + nt) * W;
        #pragma unroll
        for (int u = 0; u < 8; ++u, tw += size_t(nt_n) * W) {
            uint32_t au[2][4];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const auto* q = tw + n * W;
                const uint64_t window = (uint64_t(q[j0]) << 32) | q[j1];
                const uint32_t fine = q[fine_at] >> shift, m = 0x0F0F0F0Fu;
                const uint32_t a0 = (uint32_t(window >> (64 - C::STATE - off)) & C::STATE_MASK) * k0;
                const uint32_t a1 = (uint32_t(window >> (64 - C::STATE - C::STEP - off)) & C::STATE_MASK) * k1;
                const uint32_t w0 = (a0 & m) + ((a0 >> 4) & m) + ((fine & C::FINE_MASK) << C::FINE_SHIFT);
                const uint32_t w1 = (a1 & m) + ((a1 >> 4) & m) + (((fine >> C::FINE_BITS) & C::FINE_MASK) << C::FINE_SHIFT);
                const uint32_t o0 = __builtin_amdgcn_permlanex16(w0, w0, 0x76543210u, 0xFEDCBA98u, false, false);
                const uint32_t o1 = __builtin_amdgcn_permlanex16(w1, w1, 0x76543210u, 0xFEDCBA98u, false, false);
                au[n][0] = upper ? o0 : w0; au[n][1] = upper ? o1 : w1; au[n][2] = upper ? w0 : o0; au[n][3] = upper ? w1 : o1;
            }
            #pragma unroll
            for (int g = 0; g < 2; ++g) if (!g || second) {
                uint32_t x[4];
                __builtin_memcpy(x, q8 + in0 + uint32_t(g) * 16 * STRIDE_Q + (b * 8 + u) * 16, 16);
                #pragma unroll
                for (int n = 0; n < 2; ++n) c[n][g] = wmma_iu8_acc5(c[n][g], au[n], reinterpret_cast<const int8_t*>(x));
            }
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            // Each lane loads the scale of result lane % 8; a DPP8 broadcast hands it to the other lanes.
            const uint32_t at = sx0 + uint32_t(g) * 16 * SX_STRIDE + b;
            const uint32_t s = __builtin_bit_cast(uint32_t, sx[at]), z = __builtin_bit_cast(uint32_t, cb8[at]);
#define FITQ_ADD(i) { const float si = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(s, i * 011111111)); \
                      const float zi = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(z, i * 011111111)); \
                      for (int n = 0; n < 2; ++n) f[n][g][i] = k5_gemm_b_accum(f[n][g][i], si, c[n][g][i], dl.centre, &zi, 0); }
            FITQ_ADD(0) FITQ_ADD(1) FITQ_ADD(2) FITQ_ADD(3) FITQ_ADD(4) FITQ_ADD(5) FITQ_ADD(6) FITQ_ADD(7)
#undef FITQ_ADD
        }
    }
    const int stride = WHICH == 0 ? dl.N : EXP_LAT;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int r = (nt + n) * 16 + row;
        const float scale = dl.unit * dl.s_row[r];
        #pragma unroll
        for (int g = 0; g < 2; ++g) if (!g || second)
            #pragma unroll
            for (int i = 0; i < 8; ++i) y_out[size_t(r0 + g * 16 + wmma_c_off5(lane, i)) * stride + r] = f[n][g][i] * scale;
    }
#endif
}

static bool on_gfx11() {
    static const std::vector<bool> gfx11 = [] {
        int n = 0;
        hipGetDeviceCount(&n);
        std::vector<bool> v(n);
        for (int d = 0; d < n; ++d) {
            hipDeviceProp_t prop;
            v[d] = hipGetDeviceProperties(&prop, d) == hipSuccess && std::string(prop.gcnArchName).rfind("gfx11", 0) == 0;
        }
        return v;
    }();
    int d = 0;
    return hipGetDevice(&d) == hipSuccess && d < int(gfx11.size()) && gfx11[d];
}

// One warp per 128-row block, eight products per CTA, no barriers.
__global__ __launch_bounds__(256) void k_grp_down_out(const float* __restrict__ ydn, int c0,
                                                     const FitqDeviceExpertPair* __restrict__ table,
                                                     const int* __restrict__ expert_index_map,
                                                     const int* __restrict__ d_p_orig, const int* __restrict__ d_eid_tile,
                                                     const int* __restrict__ d_cpad,
                                                     float* __restrict__ y_out, int y_stride,
                                                     uint16_t* __restrict__ y_bf16_out = nullptr, const int* __restrict__ d_slot_map = nullptr) {
    const int r_local = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int gpos = c0 + r_local;
    if (gpos >= d_cpad[0]) return;
    const int orig_p = d_p_orig[gpos];
    if (orig_p < 0) return;
    const int e = d_eid_tile[gpos / GRP_PT];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = table[ti].down;
    const int bx = blockIdx.x;
    k4_out_epilogue_warp(dl, ydn + size_t(r_local) * EXP_LAT + size_t(bx) * 128, y_out, y_stride, y_bf16_out, d_slot_map, orig_p, bx,
                         threadIdx.x & 31);
}

__device__ __forceinline__ void k5_fwht4(float& r0, float& r1, float& r2, float& r3) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int w = 1; w < 32; w <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffffffffffull, r0, w);
        float p1 = __shfl_xor_sync(0xffffffffffffffffull, r1, w);
        float p2 = __shfl_xor_sync(0xffffffffffffffffull, r2, w);
        float p3 = __shfl_xor_sync(0xffffffffffffffffull, r3, w);
        bool low = (lane & w) == 0;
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

__global__ __launch_bounds__(256) void k_grp_mid_warp(const float* __restrict__ ygu_src, int c0, int nb_row, const int* __restrict__ dp_orig,
                                                     const FitqDeviceExpertPair* __restrict__ table,
                                                     const int* __restrict__ expert_index_map,
                                                     const int* __restrict__ d_eid_tile, const int* __restrict__ d_cpad,
                                                     int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8) {
    const int lane = threadIdx.x & 31;
    const int warp_blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int nb_per_row = nb_row;
    const int r_local = warp_blk / nb_per_row;
    const int g = warp_blk % nb_per_row;
    const int gpos = c0 + r_local;
    if (gpos >= d_cpad[0]) return;
    if (dp_orig[gpos] < 0) {
        const size_t zidx = size_t(r_local) * EXP_MCAP + size_t(g) * 128 + size_t(lane);
        for (int i = 0; i < 4; ++i) q8[zidx + 32 * i] = 0;
        if (lane == 0) {
            sx[size_t(r_local) * (EXP_MCAP / 128) + g] = 256.0f;
            cb8[size_t(r_local) * (EXP_MCAP / 128) + g] = 0.0f;
        }
        return;
    }
    const int e = d_eid_tile[gpos / GRP_PT];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl_gu = table[ti].gate_up;
    const FitqDeviceLinear& dl_dn = table[ti].down;
    if (g * 128 >= dl_gu.N || g * 128 >= dl_dn.K) return;

    const size_t ybase = size_t(r_local) * size_t(dl_gu.N) + size_t(g) * 128 + size_t(lane);
    float v0 = ygu_src[ybase], v1 = ygu_src[ybase + 32], v2 = ygu_src[ybase + 64], v3 = ygu_src[ybase + 96];
    k5_fwht4(v0, v1, v2, v3);
    float vs[4] = {v0 / sqrtf(128.0f), v1 / sqrtf(128.0f), v2 / sqrtf(128.0f), v3 / sqrtf(128.0f)};
    float vd[4];
    auto bf16r = [](float x) -> float { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        size_t col = size_t(g) * 128 + size_t(i) * 32 + lane;
        float v = vs[i];
        if (dl_gu.s_out_bits) { uint8_t b = dl_gu.s_out_bits[col >> 3]; if ((b >> (col & 7)) & 1u) v = -v; }
        else if (dl_gu.s_out_pm1) v *= dl_gu.s_out_pm1[col];
        float b0 = bf16r(v);
        float c = fmaxf(bf16r(16.0f * tanhf(b0 / 16.0f)), 0.0f);
        float av = bf16r(c * c);
        float d = av;
        if (dl_dn.s_in_bits) { uint8_t b = dl_dn.s_in_bits[col >> 3]; if ((b >> (col & 7)) & 1u) d = -d; }
        else if (dl_dn.s_in_pm1) d *= dl_dn.s_in_pm1[col];
        vd[i] = d;
    }
    k5_fwht4(vd[0], vd[1], vd[2], vd[3]);
    const size_t idx = size_t(r_local) * EXP_MCAP + size_t(g) * 128 + size_t(lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) vd[i] = vd[i] / sqrtf(128.0f);
    float pk = fmaxf(fmaxf(fabsf(vd[0]), fabsf(vd[1])), fmaxf(fabsf(vd[2]), fabsf(vd[3])));
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) pk = fmaxf(pk, __shfl_xor_sync(0xffffffffffffffffull, pk, s));
    double sc = (pk > 0.0f) ? (double(pk) / 32512.0) : 1.0;
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double qd = rint(double(vd[i]) / sc);
        int q16 = (int)qd;
        if (q16 > 32512) q16 = 32512;
        if (q16 < -32512) q16 = -32512;
        int q8v = (q16 + 128) >> 8;
        q8[idx + 32 * i] = (int8_t)q8v;
        qsum += q8v;
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) qsum += __shfl_xor_sync(0xffffffffffffffffull, qsum, s);
    if (lane == 0) {
        float sxf = float(sc * 256.0);
        sx[size_t(r_local) * (EXP_MCAP / 128) + g] = sxf;
        cb8[size_t(r_local) * (EXP_MCAP / 128) + g] = sxf * float(qsum);
    }
}

__global__ __launch_bounds__(128) void k_grp_mid_exact(const float* __restrict__ ygu_src, int c0,
                                                      const FitqDeviceExpertPair* __restrict__ table,
                                                      const int* __restrict__ expert_index_map,
                                                      const int* __restrict__ d_eid_tile, const int* __restrict__ d_cpad,
                                                      const int* __restrict__ d_p_orig,
                                                      int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8) {
    const int r_local = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int gpos = c0 + r_local;
    if (gpos >= d_cpad[0]) return;  // CTA-uniform
    const int e = d_eid_tile[gpos / GRP_PT];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl_gu = table[ti].gate_up;
    const FitqDeviceLinear& dl_dn = table[ti].down;
    if (g * 128 >= dl_gu.N || g * 128 >= dl_dn.K) return;  // CTA-uniform
    const int orig_p = d_p_orig[gpos];
    if (orig_p < 0) {
        q8[size_t(r_local) * EXP_MCAP + size_t(g) * 128 + tid] = 0;
        if (tid == 0) {
            sx[size_t(r_local) * (EXP_MCAP / 128) + g] = 256.0f;
            cb8[size_t(r_local) * (EXP_MCAP / 128) + g] = 0.0f;
        }
        return;
    }
    __shared__ float a[128], b[128];
    float h1 = 0.0f;
    k4_had128_reg(ygu_src[size_t(r_local) * size_t(dl_gu.N) + size_t(g) * 128 + tid], h1, a, b, tid);
    float v = h1 / sqrtf(128.0f);
    if (dl_gu.s_out_bits) { size_t ri = size_t(g) * 128 + tid; uint8_t b = dl_gu.s_out_bits[ri >> 3]; if ((b >> (tid & 7)) & 1u) v = -v; }
    else if (dl_gu.s_out_pm1) v *= dl_gu.s_out_pm1[g * 128 + tid];
    auto bf16r = [](float x) -> float { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); };
    float b0 = bf16r(v);
    float c = fmaxf(bf16r(16.0f * tanhf(b0 / 16.0f)), 0.0f);
    float act_v = bf16r(c * c);
    float vd = act_v;
    if (dl_dn.s_in_bits) { uint8_t b = dl_dn.s_in_bits[(size_t(g) * 128 + tid) >> 3]; if ((b >> (tid & 7)) & 1u) vd = -vd; }
    else if (dl_dn.s_in_pm1) vd *= dl_dn.s_in_pm1[g * 128 + tid];
    float h2 = 0.0f;
    k4_had128_reg(vd, h2, a, b, tid);
    float vr = h2 / sqrtf(128.0f);
    float pm = fabsf(vr);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffffffffffull, pm, off));
    __shared__ float warp_pk[4];
    const int wid = tid >> 5;
    if ((tid & 31) == 0) warp_pk[wid] = pm;
    __syncthreads();
    const float peak_all = fmaxf(fmaxf(warp_pk[0], warp_pk[1]), fmaxf(warp_pk[2], warp_pk[3]));
    double sc = peak_all > 0.0f ? (double(peak_all) / 32512.0) : 1.0;
    int q16 = (int)rint(double(vr) / sc);
    if (q16 > 32512) q16 = 32512;
    if (q16 < -32512) q16 = -32512;
    int q8v = (q16 + 128) >> 8;
    q8[size_t(r_local) * EXP_MCAP + size_t(g) * 128 + tid] = (int8_t)q8v;
    int qs = q8v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    __shared__ int warp_qs[4];
    if ((tid & 31) == 0) warp_qs[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int qtot = warp_qs[0] + warp_qs[1] + warp_qs[2] + warp_qs[3];
        float sxf = float(sc * 256.0);
        sx[size_t(r_local) * (EXP_MCAP / 128) + g] = sxf;
        cb8[size_t(r_local) * (EXP_MCAP / 128) + g] = sxf * float(qtot);
    }
}

// Fast bit-exact mid kernel (1 warp per 128-col group, 8 warps per 256-thread block; no block barriers):
// executes exact same ops/order as k_grp_mid_exact on every live element -> grouped==ungrouped stays bitwise 0.
__global__ __launch_bounds__(256) void k_grp_mid_reg_exact(const float* __restrict__ ygu_src, int c0,
                                                         const FitqDeviceExpertPair* __restrict__ table,
                                                         const int* __restrict__ expert_index_map,
                                                         const int* __restrict__ d_eid_tile, const int* __restrict__ d_cpad,
                                                         const int* __restrict__ d_p_orig,
                                                         int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_local = blockIdx.y * 8 + wid;
    const int g = blockIdx.x;
    const int gpos = c0 + r_local;
    if (gpos >= d_cpad[0]) return;
    const int orig_p = d_p_orig[gpos];
    const size_t qbase = size_t(r_local) * EXP_MCAP + size_t(g) * 128;
    if (orig_p < 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) q8[qbase + size_t(j) * 32 + lane] = 0;
        if (lane == 0) { sx[qbase / 128] = 256.0f; cb8[qbase / 128] = 0.0f; }
        return;
    }
    const int e = d_eid_tile[gpos / GRP_PT];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl_gu = table[ti].gate_up;
    const FitqDeviceLinear& dl_dn = table[ti].down;
    if (g * 128 >= dl_gu.N || g * 128 >= dl_dn.K) return;

    const float* yrow = ygu_src + size_t(r_local) * size_t(dl_gu.N) + size_t(g) * 128;
    float r[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = yrow[size_t(j) * 32 + lane];
    k4_fwht128_warp_exact(r, lane);
    auto bf16r = [](float x) -> float { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); };
    float vd[4], vr[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t ri = size_t(g) * 128 + size_t(j) * 32 + lane;
        float v = r[j] / sqrtf(128.0f);
        if (dl_gu.s_out_bits) { uint8_t b = dl_gu.s_out_bits[ri >> 3]; if ((b >> (ri & 7)) & 1u) v = -v; }
        else if (dl_gu.s_out_pm1) v *= dl_gu.s_out_pm1[ri];
        float b0 = bf16r(v);
        float c = fmaxf(bf16r(16.0f * tanhf(b0 / 16.0f)), 0.0f);
        float av = bf16r(c * c);
        float d = av;
        if (dl_dn.s_in_bits) { uint8_t b = dl_dn.s_in_bits[ri >> 3]; if ((b >> (ri & 7)) & 1u) d = -d; }
        else if (dl_dn.s_in_pm1) d *= dl_dn.s_in_pm1[ri];
        vd[j] = d;
    }
    k4_fwht128_warp_exact(vd, lane);
    float pk = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { vr[j] = vd[j] / sqrtf(128.0f); float pm = fabsf(vr[j]); pk = fmaxf(pk, pm); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pk = fmaxf(pk, __shfl_xor_sync(0xffffffffffffffffull, pk, off));
    const float inv = 127.0f / pk;
    int qs = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q8v = a8_code(vr[j], pk, inv);
        q8[qbase + size_t(j) * 32 + lane] = (int8_t)q8v;
        qs += q8v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    if (lane == 0) {
        float sxf = float(a8_scale(pk) * 256.0);
        sx[qbase / 128] = sxf;
        cb8[qbase / 128] = sxf * float(qs);
    }
}

template <int CID>
static int launch_expert_grouped_a8_code(const FitqExpertBatch* batch, hipStream_t stream, int slot,
                                    const uint16_t* x_bf16 = nullptr, const int* d_tok_map = nullptr,
                                    uint16_t* y_bf16_out = nullptr, const int* d_slot_map = nullptr) {
    const int P = batch->T * batch->topk;
    GrpWorkspace& ws = g_grp_ws_arr[size_t(cur_ws_dev_idx())][slot];
    if (!ws.inited || !ws.done_ev || !ws.h_cpad_pin) return -30;
    if (ws.done_ev) hipStreamWaitEvent(stream, ws.done_ev, 0);
    int P_pad_bound = (P + 512 * GRP_PT + GRP_CCHUNK - 1) / GRP_CCHUNK * GRP_CCHUNK;
    if (P_pad_bound > GRP_PAD_CAP) P_pad_bound = GRP_PAD_CAP;
    k_grp_reset<<<unsigned((P_pad_bound + 255) / 256), 256, 0, stream>>>(ws.d_counts, ws.d_p_orig, P_pad_bound);
    k_grp_hist<<<unsigned((P + 255) / 256), 256, 0, stream>>>(batch->d_expert_ids, P, ws.d_counts);
    k_grp_scan<<<1, 32, 0, stream>>>(ws.d_counts, ws.d_off, ws.d_cursor, ws.d_cpad);
    // Rows after padding every expert's group to GRP_PT, the same sum as in k_grp_scan.
    int cpad = 0;
    if (batch->h_expert_ids) {
        int counts[512] = {};
        for (int p = 0; p < P; ++p) {
            const int e = batch->h_expert_ids[p];
            if (e < 0 || e >= 512) return -21;
            if (counts[e]++ % GRP_PT == 0) cpad += GRP_PT;
        }
    }
#ifndef FITQ_CHECK_CPAD
    if (!batch->h_expert_ids)
#endif
    {
        hipMemcpyAsync(ws.h_cpad_pin, ws.d_cpad, sizeof(int), hipMemcpyDeviceToHost, stream);
        hipEventRecord(ws.done_ev, stream);
        if (hipEventSynchronize(ws.done_ev) != hipSuccess) return -18;  // event-scoped sync: only waits this call's scan+D2H
        if (batch->h_expert_ids && cpad != *ws.h_cpad_pin) return -22;
        cpad = *ws.h_cpad_pin;
    }
    if (cpad <= 0 || cpad > GRP_PAD_CAP) return -19;
    k_grp_tiles<<<unsigned((cpad / GRP_PT + 255) / 256), 256, 0, stream>>>(ws.d_off, ws.d_cpad, ws.d_eid_tile);
    k_grp_scatter<<<unsigned((P + 255) / 256), 256, 0, stream>>>(batch->d_expert_ids, P, ws.d_cursor, ws.d_p_orig);

    const int m_hint = batch->m_l_hint > 0 ? batch->m_l_hint : EXP_MCAP;
    const int gu_gx = (m_hint + 63) / 64;
    static const bool stage_prof = (getenv("K5_STAGE_PROF") != nullptr);
    hipEvent_t ev[6]; float st_sum[5] = {0,0,0,0,0};
    if (stage_prof) for (int i = 0; i < 6; ++i) hipEventCreate(&ev[i]);
    const bool pair_tiles = on_gfx11() && GRP_PT == 32;
    for (int c0 = 0; c0 < cpad; c0 += GRP_CCHUNK) {
        const int clen = std::min(GRP_CCHUNK, ((cpad - c0 + GRP_PT - 1) / GRP_PT) * GRP_PT);
        if (stage_prof) hipEventRecord(ev[0], stream);
        dim3 gr_rot(unsigned(EXP_LAT / 128), unsigned((clen + 7) / 8));
        k_grp_rot_a8<<<gr_rot, 256, 0, stream>>>(batch->x_latent, EXP_LAT, batch->topk, c0, batch->expert_table,
                                                batch->expert_index_map, ws.d_p_orig, ws.d_eid_tile, ws.d_cpad,
                                                ws.q8_gu, ws.sx_gu, ws.cb8_gu, x_bf16, d_tok_map);
        if (stage_prof) hipEventRecord(ev[1], stream);
        dim3 gg0((unsigned)gu_gx, (unsigned)(clen / GRP_PT));
        if (pair_tiles) k_grp_pair_a8<CID, 0><<<dim3(unsigned((m_hint + 255) / 256), gg0.y), 256, 0, stream>>>(batch->expert_table, batch->expert_index_map, ws.d_eid_tile,
                                                    ws.d_cpad, ws.d_p_orig, c0, ws.q8_gu, ws.sx_gu, ws.cb8_gu, ws.ygu);
        else k_grp_wmma_a8<CID, 0><<<gg0, 256, 0, stream>>>(batch->expert_table, batch->expert_index_map, ws.d_eid_tile, ws.d_cpad,
                                                    ws.d_p_orig, c0, ws.q8_gu, ws.sx_gu, ws.cb8_gu, ws.ygu);
        if (stage_prof) hipEventRecord(ev[2], stream);
        k_grp_mid_reg_exact<<<dim3(unsigned((m_hint + 127) / 128), unsigned((clen + 7) / 8)), 256, 0, stream>>>(ws.ygu, c0, batch->expert_table,
                                              batch->expert_index_map, ws.d_eid_tile, ws.d_cpad, ws.d_p_orig, ws.q8_dn, ws.sx_dn, ws.cb8_dn);
        if (stage_prof) hipEventRecord(ev[3], stream);
        dim3 gg1((unsigned)(EXP_LAT / 64), (unsigned)(clen / GRP_PT));
        if (pair_tiles) k_grp_pair_a8<CID, 1><<<dim3(unsigned((EXP_LAT + 255) / 256), gg1.y), 256, 0, stream>>>(batch->expert_table, batch->expert_index_map, ws.d_eid_tile,
                                                    ws.d_cpad, ws.d_p_orig, c0, ws.q8_dn, ws.sx_dn, ws.cb8_dn, ws.ydn);
        else k_grp_wmma_a8<CID, 1><<<gg1, 256, 0, stream>>>(batch->expert_table, batch->expert_index_map, ws.d_eid_tile, ws.d_cpad,
                                                    ws.d_p_orig, c0, ws.q8_dn, ws.sx_dn, ws.cb8_dn, ws.ydn);
        if (stage_prof) hipEventRecord(ev[4], stream);
        dim3 gd_out(unsigned(EXP_LAT / 128), unsigned((clen + 7) / 8));
        k_grp_down_out<<<gd_out, 256, 0, stream>>>(ws.ydn, c0, batch->expert_table, batch->expert_index_map,
                                                  ws.d_p_orig, ws.d_eid_tile, ws.d_cpad, batch->y_latent_out, EXP_LAT,
                                                  y_bf16_out, d_slot_map);
        if (stage_prof) {
            hipEventRecord(ev[5], stream);
            hipEventSynchronize(ev[5]);
            float m;
            hipEventElapsedTime(&m, ev[0], ev[1]); st_sum[0] += m;
            hipEventElapsedTime(&m, ev[1], ev[2]); st_sum[1] += m;
            hipEventElapsedTime(&m, ev[2], ev[3]); st_sum[2] += m;
            hipEventElapsedTime(&m, ev[3], ev[4]); st_sum[3] += m;
            hipEventElapsedTime(&m, ev[4], ev[5]); st_sum[4] += m;
        }
    }
    if (stage_prof) {
        float tot = st_sum[0]+st_sum[1]+st_sum[2]+st_sum[3]+st_sum[4];
        printf("K5_STAGE_SUM cpad=%d chunks=%d: rot=%.2f gu=%.2f mid=%.2f dn=%.2f dout=%.2f | sum=%.2fms\n", cpad, (cpad+GRP_CCHUNK-1)/GRP_CCHUNK, st_sum[0], st_sum[1], st_sum[2], st_sum[3], st_sum[4], tot);
        for (int i = 0; i < 6; ++i) hipEventDestroy(ev[i]);
    }
    if (hipGetLastError() != hipSuccess) return -20;
    hipEventRecord(ws.done_ev, stream);
    return 0;
}

static int launch_expert_grouped_a8(const FitqExpertBatch* batch, hipStream_t stream, int slot,
                                    const uint16_t* x_bf16 = nullptr, const int* d_tok_map = nullptr,
                                    uint16_t* y_bf16_out = nullptr, const int* d_slot_map = nullptr) {
    if (batch->code_id == CODE_FQ3P5) return launch_expert_grouped_a8_code<CODE_FQ3P5>(batch, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
    if (batch->code_id == CODE_FQ3) return launch_expert_grouped_a8_code<CODE_FQ3>(batch, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
    return -23;
}

// Executes one token sub-batch [t0, t0 + dt) of the caller batch reusing g_ws fixed-size workspace.
template <int CID>
static int launch_expert_token_chunk_code(const FitqExpertBatch* batch, int t0, int dt, int use_a8, hipStream_t stream, int slot,
                                     const uint16_t* x_bf16 = nullptr, const int* d_tok_map = nullptr,
                                     uint16_t* y_bf16_out = nullptr, const int* d_slot_map = nullptr) {
    if (!use_a8 && CID != CODE_FQ3P5) return -23;  // the float path decodes fq3p5 only
    auto& g_ws = g_exp_ws_arr[size_t(cur_ws_dev_idx())][slot];
    const int topk = batch->topk;
    const int P = dt * topk;
    const int m_hint = (batch->m_l_hint >= 128 && batch->m_l_hint <= EXP_MCAP && (batch->m_l_hint % 128 == 0)) ? batch->m_l_hint : 0;
    FitqExpertBatch sub = *batch;
    sub.T = dt;
    sub.d_expert_ids = batch->d_expert_ids + size_t(t0) * size_t(topk);
    sub.x_latent = batch->x_latent ? (batch->x_latent + size_t(t0) * EXP_LAT) : nullptr;
    sub.y_latent_out = batch->y_latent_out ? (batch->y_latent_out + size_t(t0) * size_t(topk) * size_t(EXP_LAT)) : nullptr;
    const int* sub_tok_map = d_tok_map ? (d_tok_map + size_t(t0) * size_t(topk)) : nullptr;
    const int* sub_slot_map = d_slot_map ? (d_slot_map + size_t(t0) * size_t(topk)) : nullptr;

    dim3 gr_gu(unsigned(P), unsigned(EXP_LAT / 128));
    k_exp_rot_a8<<<gr_gu, 128, 0, stream>>>(sub.x_latent, EXP_LAT, sub.expert_table,
                                           sub.expert_index_map, sub.d_expert_ids, topk, 0,
                                           g_ws.xrot_gu, EXP_LAT, g_ws.q8_gu, g_ws.sx_gu, g_ws.cb8_gu,
                                           x_bf16, sub_tok_map);
    if (hipGetLastError() != hipSuccess) return -10;

    dim3 gg(unsigned(m_hint ? (m_hint / 64) : (EXP_MCAP / 64)), unsigned(P));
    if (use_a8) k_exp_gemm_a8_fast<CID><<<gg, 128, 0, stream>>>(0, sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_gu, g_ws.sx_gu, g_ws.cb8_gu, g_ws.ygu, EXP_LAT, EXP_MCAP, nullptr, EXP_LAT);
    else k_exp_gemm_pre<<<dim3(unsigned(EXP_MCAP / 16), unsigned(P)), 256, 0, stream>>>(0, sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.xrot_gu, g_ws.q8_gu, g_ws.sx_gu, g_ws.cb8_gu, g_ws.ygu, EXP_LAT, EXP_MCAP, 0);
    if (hipGetLastError() != hipSuccess) return -11;

    // Fused A8-path s_out Hadamard + epilogue + down A8 quant (single kernel); separate kernels on FP32 path.
    dim3 gh(unsigned(P), unsigned(m_hint ? (m_hint / 128) : (EXP_MCAP / 128)));
    if (use_a8) {
        k_exp_had_act_rot_a8<<<gh, 128, 0, stream>>>(g_ws.ygu, EXP_MCAP, g_ws.ygu, EXP_MCAP, EXP_MCAP, g_ws.act,
                                                    g_ws.xrot_dn, EXP_MCAP, sub.expert_table,
                                                    sub.expert_index_map, sub.d_expert_ids,
                                                    g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn);
    } else {
        k_exp_had128<<<gh, 128, 0, stream>>>(g_ws.ygu, EXP_MCAP, g_ws.ygu, EXP_MCAP, 0, sub.expert_table,
                                             sub.expert_index_map, sub.d_expert_ids, 1, 1, g_ws.act);
        if (hipGetLastError() != hipSuccess) return -12;
        k_exp_rot_a8<<<gh, 128, 0, stream>>>(g_ws.act, EXP_MCAP, sub.expert_table,
                                            sub.expert_index_map, sub.d_expert_ids, topk, 1,
                                            g_ws.xrot_dn, EXP_MCAP, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn);
    }
    if (hipGetLastError() != hipSuccess) return -14;

    if (use_a8) {
        dim3 gd(unsigned(EXP_LAT / 128), unsigned(P));
        // Strix Halo has 40 units with room for 1,280 waves. Tiny launches leave most of them empty, so their waves take fewer
        // blocks each; at 14-20 and 27-33 products the last groups would wait for a free unit, so their waves take four tiles.
        const bool halo = on_gfx11() && m_hint && m_hint <= DOWN_SPLIT_BLOCKS * 128, fewer = (P >= 14 && P <= 20) || (P >= 27 && P <= 33);
        if (halo && P <= 3) k_exp_down_split<CID, 4, 1><<<gd, 1024, 0, stream>>>(sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn, EXP_MCAP, sub.y_latent_out, EXP_LAT, y_bf16_out, sub_slot_map);
        else if (halo && P <= 6) k_exp_down_split<CID, 2, 1><<<gd, 512, 0, stream>>>(sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn, EXP_MCAP, sub.y_latent_out, EXP_LAT, y_bf16_out, sub_slot_map);
        else if (halo && fewer) k_exp_down_split<CID, 1, 4><<<gd, 64, 0, stream>>>(sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn, EXP_MCAP, sub.y_latent_out, EXP_LAT, y_bf16_out, sub_slot_map);
        else k_exp_gemm_a8_fast<CID><<<gd, 256, 0, stream>>>(1, sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn, g_ws.ydn_pre, EXP_MCAP, EXP_LAT, sub.y_latent_out, EXP_LAT, y_bf16_out, sub_slot_map);
    } else {
        dim3 gd(unsigned(EXP_LAT / 64), unsigned(P));
        k_exp_gemm_pre<<<dim3(unsigned(EXP_LAT / 16), unsigned(P)), 256, 0, stream>>>(1, sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.xrot_dn, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn, g_ws.ydn_pre, EXP_MCAP, EXP_LAT, 0);
    }
    if (hipGetLastError() != hipSuccess) return -15;

    if (!use_a8) {
        dim3 gho(unsigned(P), unsigned(EXP_LAT / 128));
        k_exp_had128<<<gho, 128, 0, stream>>>(g_ws.ydn_pre, EXP_LAT, sub.y_latent_out, EXP_LAT, 1, sub.expert_table,
                                              sub.expert_index_map, sub.d_expert_ids, 1);
        if (hipGetLastError() != hipSuccess) return -16;
    }
    return 0;
}

static int launch_expert_token_chunk(const FitqExpertBatch* batch, int t0, int dt, int use_a8, hipStream_t stream, int slot,
                                     const uint16_t* x_bf16 = nullptr, const int* d_tok_map = nullptr,
                                     uint16_t* y_bf16_out = nullptr, const int* d_slot_map = nullptr) {
    if (batch->code_id == CODE_FQ3P5) return launch_expert_token_chunk_code<CODE_FQ3P5>(batch, t0, dt, use_a8, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
    if (batch->code_id == CODE_FQ3) return launch_expert_token_chunk_code<CODE_FQ3>(batch, t0, dt, use_a8, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
    if (batch->code_id == CODE_FQ2) return launch_expert_token_chunk_code<CODE_FQ2>(batch, t0, dt, use_a8, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
    return -23;
}

extern "C" int fitq_experts_will_use_grouped(int nprod, int use_a8) {
    static const bool disable_grp = (getenv("FITQ_K5_DISABLE_GROUPED") != nullptr);
    if (disable_grp || !use_a8) return 0;
    return (nprod >= g_fitq_grp_min_products.load(std::memory_order_relaxed) && nprod <= GRP_PCAP) ? 1 : 0;
}

extern "C" int fitq_experts_launch(const FitqExpertBatch* batch, int use_a8, int sync_after, hipStream_t stream) {
    if (!batch || !batch->expert_table || !batch->d_expert_ids || !batch->x_latent || !batch->y_latent_out) return -1;
    const int T = batch->T, topk = batch->topk;
    if (T <= 0 || topk <= 0 || topk > 16 || T > 65535) return -2;
    static const bool disable_grp = (getenv("FITQ_K5_DISABLE_GROUPED") != nullptr);
    const int P_tot = T * topk;
    const int dev = cur_ws_dev_idx();
    int slot = -1;
    { std::lock_guard<std::mutex> lk(g_exp_slot_mtx); slot = acquire_exp_slot_locked(dev, stream, true); }
    if (slot < 0) return -4;
    if (use_a8 && !disable_grp && P_tot >= g_fitq_grp_min_products.load(std::memory_order_relaxed) && P_tot <= GRP_PCAP) {
        int grc = launch_expert_grouped_a8(batch, stream, slot);
        if (grc != 0) return grc;
        if (sync_after && hipStreamSynchronize(stream) != hipSuccess) return -17;
        return 0;
    }
    // Fixed sub-batching: dt tokens per chunk so dt*topk <= K4_SUBBATCH_PRODUCT_CAP (128) -> fixed workspace independent of T.
    const int dt_cap = k4_subbatch_tokens(T, topk);
    const int P_alloc = dt_cap * topk;
    auto& g_ws = g_exp_ws_arr[size_t(dev)][slot];
    int wrc_ws = g_ws.ensure_fixed_stream(stream, P_alloc);
    if (wrc_ws != 0) return wrc_ws;
    for (int t0 = 0; t0 < T; t0 += dt_cap) {
        int dt = T - t0;
        if (dt > dt_cap) dt = dt_cap;
        int rc = launch_expert_token_chunk(batch, t0, dt, use_a8, stream, slot);
        if (rc != 0) return rc;
    }
    if (sync_after) {
        if (hipStreamSynchronize(stream) != hipSuccess) return -17;
    }
    return 0;
}

// ungrouped A8 sub-batched path reading bf16 token latents and writing bf16 outputs directly.
extern "C" int fitq_experts_launch_bf16_direct(const FitqExpertBatch* batch, const uint16_t* x_bf16, const int* d_tok_map,
                                              uint16_t* y_bf16_out, const int* d_slot_map, int sync_after, hipStream_t stream) {
    if (!batch || !batch->expert_table || !batch->d_expert_ids || !x_bf16 || !d_tok_map || !y_bf16_out || !d_slot_map) return -1;
    const int T = batch->T, topk = batch->topk;
    if (T <= 0 || topk <= 0 || topk > 16 || T > 65535) return -2;
    const int dev = cur_ws_dev_idx();
    int slot = -1;
    { std::lock_guard<std::mutex> lk(g_exp_slot_mtx); slot = acquire_exp_slot_locked(dev, stream, true); }
    if (slot < 0) return -4;
    const int dt_cap = k4_subbatch_tokens(T, topk);
    const int P_alloc = dt_cap * topk;
    auto& g_ws = g_exp_ws_arr[size_t(dev)][slot];
    int wrc_ws = g_ws.ensure_fixed_stream(stream, P_alloc);
    if (wrc_ws != 0) return wrc_ws;
    for (int t0 = 0; t0 < T; t0 += dt_cap) {
        int dt = T - t0;
        if (dt > dt_cap) dt = dt_cap;
        int rc = launch_expert_token_chunk(batch, t0, dt, 1, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
        if (rc != 0) return rc;
    }
    if (sync_after && hipStreamSynchronize(stream) != hipSuccess) return -17;
    return 0;
}

// Test-support only (never called by engine): copies internal workspace arrays of the LAST executed sub-batch to host memory.
extern "C" int fitq_experts_debug_copy_last_ws(int P_sub, int M_l,
                                               float* h_xrot_gu, int8_t* h_q8_gu, float* h_sx_gu, float* h_ygu,
                                                float* h_act, float* h_xrot_dn, int8_t* h_q8_dn, float* h_sx_dn, hipStream_t stream) {
    int dev = cur_ws_dev_idx(), slot = 0;
    { std::lock_guard<std::mutex> lk(g_exp_slot_mtx); slot = acquire_exp_slot_locked(dev, stream, false); }
    if (slot < 0) return -4;
    auto& g_ws = g_exp_ws_arr[size_t(dev)][slot];
    if (P_sub <= 0 || M_l <= 0 || M_l > EXP_MCAP) return -1;
    auto cp = [&](void* dst, const void* src, size_t bytes) -> bool {
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream) == hipSuccess;
    };
    bool ok = true;
    if (h_ygu) ok = ok && cp(h_ygu, g_ws.ygu, size_t(P_sub) * EXP_MCAP * sizeof(float));
    if (h_xrot_gu) ok = ok && cp(h_xrot_gu, g_ws.xrot_gu, size_t(P_sub) * EXP_LAT * sizeof(float));
    if (h_q8_gu) ok = ok && cp(h_q8_gu, g_ws.q8_gu, size_t(P_sub) * EXP_LAT * sizeof(int8_t));
    if (h_sx_gu) ok = ok && cp(h_sx_gu, g_ws.sx_gu, size_t(P_sub) * (EXP_LAT / 128) * sizeof(float));
    if (h_act) ok = ok && cp(h_act, g_ws.act, size_t(P_sub) * EXP_MCAP * sizeof(float));
    if (h_xrot_dn) ok = ok && cp(h_xrot_dn, g_ws.xrot_dn, size_t(P_sub) * EXP_MCAP * sizeof(float));
    if (h_q8_dn) ok = ok && cp(h_q8_dn, g_ws.q8_dn, size_t(P_sub) * EXP_MCAP * sizeof(int8_t));
    if (h_sx_dn) ok = ok && cp(h_sx_dn, g_ws.sx_dn, size_t(P_sub) * (EXP_MCAP / 128) * sizeof(float));
    if (!ok || hipStreamSynchronize(stream) != hipSuccess) return -2;
    return 0;
}

extern "C" int fitq_experts_launch_ref(const FitqExpertBatch* batch, int use_a8, int sync_after, hipStream_t stream) {
    if (!batch || !batch->expert_table || !batch->d_expert_ids || !batch->x_latent || !batch->y_latent_out) return -1;
    const int T = batch->T, topk = batch->topk;
    if (T <= 0 || topk <= 0) return -2;
    const int dt_cap = k4_subbatch_tokens(T, topk);
    const int dev = cur_ws_dev_idx();
    int slot = -1;
    { std::lock_guard<std::mutex> lk(g_exp_slot_mtx); slot = acquire_exp_slot_locked(dev, stream, true); }
    if (slot < 0) return -4;
    auto& g_ws = g_exp_ws_arr[size_t(dev)][slot];
    int wrc = g_ws.ensure_fixed_stream(stream, dt_cap * topk);
    if (wrc != 0) return wrc;
    for (int t0 = 0; t0 < T; t0 += dt_cap) {
        int dt = T - t0 > dt_cap ? dt_cap : T - t0;
        int rc = launch_expert_token_chunk(batch, t0, dt, use_a8, stream, slot);
        if (rc != 0) return rc;
    }
    if (sync_after) { if (hipStreamSynchronize(stream) != hipSuccess) return -17; }
    return 0;
}

extern "C" int fitq_experts_launch_grouped_bf16(const FitqExpertBatch* batch, const uint16_t* x_bf16, const int* d_tok_map,
                                                uint16_t* y_bf16_out, const int* d_slot_map, int sync_after, hipStream_t stream) {
    if (!batch || !batch->expert_table || !batch->d_expert_ids || !(x_bf16 || batch->x_latent) || !d_tok_map || !y_bf16_out || !d_slot_map) return -1;
    const int T = batch->T, topk = batch->topk;
    if (T <= 0 || topk <= 0 || topk > 16) return -2;
    const int P_tot = T * topk;
    static const bool disable_grp = (getenv("FITQ_K5_DISABLE_GROUPED") != nullptr);
    if (disable_grp || P_tot < g_fitq_grp_min_products.load(std::memory_order_relaxed) || P_tot > GRP_PCAP) return -6;
    const int dev = cur_ws_dev_idx();
    int slot = -1;
    { std::lock_guard<std::mutex> lk(g_exp_slot_mtx); slot = acquire_exp_slot_locked(dev, stream, true); }
    if (slot < 0) return -4;
    int grc = launch_expert_grouped_a8(batch, stream, slot, x_bf16, d_tok_map, y_bf16_out, d_slot_map);
    if (grc != 0) return grc;
    if (sync_after && hipStreamSynchronize(stream) != hipSuccess) return -17;
    return 0;
}

}  // namespace fitq

namespace fitq {
// C-linkage workspace binding/preallocation API (called during loading / explicit test setup, never on first kernel use).
extern "C" int fitq_experts_bind_device_workspaces(int dev, uintptr_t expert_slab_base, uint64_t expert_slab_bytes,
                                                   const uint64_t* four_offsets) {
    (void)four_offsets;  // offsets are derived from the single canonical k5_expert_scratch_piece_offsets layout
    if (dev < 0 || dev >= 8 || !expert_slab_base) return -1;
    std::lock_guard<std::mutex> lk(fitq::g_exp_slot_mtx);
    int prev = 0; if (hipGetDevice(&prev) != hipSuccess) prev = 0;
    if (hipSetDevice(dev) != hipSuccess) return -2;
    int rc = fitq::bind_expert_views_locked(dev, reinterpret_cast<uint8_t*>(expert_slab_base), expert_slab_bytes, nullptr, true);
    hipSetDevice(prev);
    return rc;
}

extern "C" void fitq_experts_unbind_all_workspaces() {
    std::lock_guard<std::mutex> lk(fitq::g_exp_slot_mtx);
    int prev = 0; if (hipGetDevice(&prev) != hipSuccess) prev = 0;
    for (int d = 0; d < 8; ++d) {
        if (!fitq::g_exp_slot_used[d][0] && !fitq::g_exp_ws_arr[d][0].fixed_done) continue;
        hipSetDevice(d);
        hipDeviceSynchronize();
        for (int s = 0; s < k5::K5_EXP_WS_SLOTS; ++s) {
            auto& g = fitq::g_grp_ws_arr[d][s];
            if (g.done_ev) { hipEventDestroy(g.done_ev); g.done_ev = nullptr; }
            if (g.h_cpad_pin) { hipHostFree(g.h_cpad_pin); g.h_cpad_pin = nullptr; }
            fitq::g_grp_ws_arr[d][s] = fitq::GrpWorkspace{};
            fitq::g_exp_ws_arr[d][s] = fitq::ExpWorkspace{};
            fitq::g_exp_slot_used[d][s] = false;
            fitq::g_exp_slot_stag[d][s] = 0;
        }
    }
    hipSetDevice(prev);
}

// Standalone (non-loader) GPU test/bench helper: allocates Piece B size via hipMalloc during setup behind
// explicit VRAM and host MemAvailable floor checks and binds views. Idempotent per device. Never called by kernels.
extern "C" int fitq_experts_preallocate_standalone_ws(int dev, uint64_t min_free_vram_bytes, uint64_t min_host_avail_bytes) {
    if (dev < 0 || dev >= 8) return -1;
    size_t free_b = 0, tot_b = 0;
    if (hipSetDevice(dev) != hipSuccess || hipMemGetInfo(&free_b, &tot_b) != hipSuccess) return -2;
    uint64_t ew4[4]; uint64_t need = fitq::k5_expert_scratch_piece_offsets(ew4);
    if (uint64_t(free_b) < need + min_free_vram_bytes) return -3;
    if (min_host_avail_bytes > 0) {
        unsigned long long avail_kb = 0;
        std::ifstream mf("/proc/meminfo");
        std::string ln;
        while (std::getline(mf, ln)) if (ln.rfind("MemAvailable:", 0) == 0) { std::sscanf(ln.c_str(), "MemAvailable: %llu kB", &avail_kb); break; }
        if (uint64_t(avail_kb) * 1024ull < min_host_avail_bytes) return -4;
    }
    {
        std::lock_guard<std::mutex> lk(fitq::g_exp_slot_mtx);
        if (fitq::g_standalone_expert_slab[dev]) {
            // Already allocated and bound during this process's setup:
            return 0;
        }
    }
    void* p = nullptr;
    if (hipMalloc(&p, size_t(need)) != hipSuccess) return -5;
    {
        std::lock_guard<std::mutex> lk(fitq::g_exp_slot_mtx);
        fitq::g_standalone_expert_slab[dev] = p;
    }
    int rc = fitq_experts_bind_device_workspaces(dev, reinterpret_cast<uintptr_t>(p), need, ew4);
    return rc;
}

// Host query helper for tests: returns (slot1_base - slot0_base) bytes for ExpWS pointer buffers, proving slot separation.
extern "C" int fitq_experts_ws_slot_info(int dev, uint64_t* exp0, uint64_t* grp0, uint64_t* exp1, uint64_t* grp1, uint64_t* max_buf_bytes) {
    if (dev < 0 || dev >= 8 || !exp0 || !grp0 || !exp1 || !grp1) return -1;
    *exp0 = reinterpret_cast<uintptr_t>(fitq::g_exp_ws_arr[dev][0].ygu);
    *grp0 = reinterpret_cast<uintptr_t>(fitq::g_grp_ws_arr[dev][0].ygu);
    *exp1 = 0;  // slot 1 removed; only 1 expert stream slot per device.
    *grp1 = 0;
    const auto gs = fitq::k5_grp_ws_suboffsets();
    uint64_t mb = gs.ygu - gs.cb8_gu;  // largest grp buffer span
    *max_buf_bytes = mb;
    return 0;
}
}  // namespace fitq
