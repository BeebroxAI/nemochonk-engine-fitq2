// K4 GPU translation unit: routed FITQ2 expert MLP kernels (fq3p5) for gfx1201 and gfx1151.
// Cross-compiled to objects only during Phase 0; never launched on GPU in host tests.
// Workspace buffers use fixed strides (latent 1536, intermediate capacity 8192) so variable M_l is handled cleanly.
#include "fitq_common.hpp"
#include "fitq_ring_core.hpp"
#include "fitq_runtime_budget.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>

namespace fitq {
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

    // Returns 0 on success, -3 on allocation/cap failure, -4 if workspace reused on a different stream.
    int ensure_fixed_stream(hipStream_t stream, int P_req) {
        // WS_SAFE: fixed maximum P capacity allocated ONCE per device; NEVER freed or grown after kernels run.
        if (P_req <= 0 || P_req > K4_SUBBATCH_PRODUCT_CAP) return -3;
        uintptr_t stag = reinterpret_cast<uintptr_t>(stream);
        if (!bound_stream_known) { bound_stream_tag = stag; bound_stream_known = true; }
        else if (bound_stream_tag != stag) return -4;
        if (fixed_done) return 0;
        const int P = K4_SUBBATCH_PRODUCT_CAP;
        ok_flag = true;
        bool ok = true;
        ok = ok && (hipMalloc(&xrot_gu, size_t(P) * EXP_LAT * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&q8_gu, size_t(P) * EXP_LAT * sizeof(int8_t)) == hipSuccess);
        ok = ok && (hipMalloc(&sx_gu, size_t(P) * (EXP_LAT / 128) * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&cb8_gu, size_t(P) * (EXP_LAT / 128) * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&ygu, size_t(P) * EXP_MCAP * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&act, size_t(P) * EXP_MCAP * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&xrot_dn, size_t(P) * EXP_MCAP * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&q8_dn, size_t(P) * EXP_MCAP * sizeof(int8_t)) == hipSuccess);
        ok = ok && (hipMalloc(&sx_dn, size_t(P) * (EXP_MCAP / 128) * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&cb8_dn, size_t(P) * (EXP_MCAP / 128) * sizeof(float)) == hipSuccess);
        ok = ok && (hipMalloc(&ydn_pre, size_t(P) * EXP_LAT * sizeof(float)) == hipSuccess);
        ok_flag = ok;
        if (!ok) return -3;
        cap_P = P;
        fixed_done = true;
        return 0;
    }
};
static ExpWorkspace g_ws_arr[8];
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

// Input Hadamard_128 after s_in multiply, plus A8 block-128 quant. grid = (P, K/128), block = 128 threads.
__global__ __launch_bounds__(128) void k_exp_rot_a8(const float* __restrict__ x_src, int src_stride,
                                                     const FitqDeviceExpertPair* __restrict__ table,
                                                     const int* __restrict__ expert_index_map,
                                                     const int* __restrict__ d_expert_ids, int topk, int use_down,
                                                     float* __restrict__ xrot, int out_stride,
                                                     int8_t* __restrict__ q8, float* __restrict__ sx, float* __restrict__ cb8) {
    const int p = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = use_down ? table[ti].down : table[ti].gate_up;
    const int K = dl.K;
    if (g * 128 >= K) return;
    const int tok = p / topk;
    const int src_row = use_down ? p : tok;  // gate_up reads x_latent[token], down reads act[product]
    const int src_base = src_row * src_stride + g * 128;
    __shared__ float a[128], b[128];
    float v = x_src[src_base + tid];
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
    double sc = peak_all > 0.0f ? (double(peak_all) / 32512.0) : 1.0;
    long long q16 = (long long)rint(double(vr) / sc);
    if (q16 > 32512LL) q16 = 32512LL;
    if (q16 < -32512LL) q16 = -32512LL;
    int q8v = int((q16 + 128LL) >> 8);
    q8[size_t(p) * out_stride + size_t(g) * 128 + tid] = (int8_t)q8v;
    int qs = q8v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    __shared__ int warp_qs[4];
    if ((tid & 31) == 0) warp_qs[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int qtot = warp_qs[0] + warp_qs[1] + warp_qs[2] + warp_qs[3];
        float sxf = float(sc * 256.0);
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
    double sc = peak_all > 0.0f ? (double(peak_all) / 32512.0) : 1.0;
    long long q16 = (long long)rint(double(vr) / sc);
    if (q16 > 32512LL) q16 = 32512LL;
    if (q16 < -32512LL) q16 = -32512LL;
    int q8v = int((q16 + 128LL) >> 8);
    q8[size_t(p) * out_stride + size_t(g) * 128 + tid] = (int8_t)q8v;
    int qs = q8v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffffffffffull, qs, off);
    __shared__ int warp_qs[4];
    if ((tid & 31) == 0) warp_qs[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int qtot = warp_qs[0] + warp_qs[1] + warp_qs[2] + warp_qs[3];
        float sxf = float(sc * 256.0);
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
__device__ __forceinline__ uint32_t k4_step_words(uint32_t w0, uint32_t w1, uint32_t fword, int off, uint32_t k, uint32_t fsh) {
    uint64_t comb = (uint64_t(w0) << 32) | uint64_t(w1);
    uint32_t st = uint32_t((comb >> (40 - off)) & 0xFFFFFFull);
    uint32_t a = st * k;
    uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    uint32_t f = (fword >> fsh) & 0x03030303u;
    return cw + (f << 2);
}
struct K4FqLane {
    int w0a, w1a, offa; uint32_t ka;
    int w0b, w1b, offb; uint32_t kb;
    uint32_t fsa, fsb;
    int f_idx;
    __device__ __host__ static void prep(int t, int& w0, int& w1, int& off, uint32_t& k) {
        int s0 = 6 * (t + 1) - 24;
        if (s0 < 0) s0 += 384;
        w0 = s0 >> 5; off = s0 & 31; w1 = (w0 + 1) % 12;
        k = (t & 3) == 0 ? 0xA4B0A0D3u : (t & 3) == 1 ? 0x56A38BFBu : (t & 3) == 2 ? 0x67BC822Du : 0xED744423u;
    }
    __device__ __host__ void init(int lane) {
        int r = lane & 15, h = lane >> 4;
        prep(4 * r + 2 * h, w0a, w1a, offa, ka);
        prep(4 * r + 2 * h + 1, w0b, w1b, offb, kb);
        fsa = 4 * h; fsb = 4 * h + 2; f_idx = r;
    }
};

__device__ __attribute__((noinline)) void k4_out_had_epilogue_noinline(const FitqDeviceLinear& dl, const float* sh_h,
                                                                      float* y_final, int yf_stride, int p, int bx, int tid) {
    float hsum = 0.0f;
    for (int j = 0; j < 128; ++j) hsum += ((__builtin_popcount(tid & j) & 1) ? -sh_h[j] : sh_h[j]);
    float vo = hsum / sqrtf(128.0f);
    const size_t ri = size_t(bx) * 128 + size_t(tid);
    if (dl.s_out_bits) { uint8_t sb = dl.s_out_bits[ri >> 3]; if ((sb >> (tid & 7)) & 1u) vo = -vo; }
    else if (dl.s_out_pm1) vo *= dl.s_out_pm1[ri];
    y_final[size_t(p) * size_t(yf_stride) + ri] = vo;
}

__global__ __launch_bounds__(256) void k_exp_gemm_a8_fast(int which, const FitqDeviceExpertPair* __restrict__ table,
                                                         const int* __restrict__ expert_index_map,
                                                         const int* __restrict__ d_expert_ids,
                                                         const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                         const float* __restrict__ cb8,
                                                         float* __restrict__ y_pre, int x_stride, int out_stride,
                                                         float* __restrict__ y_final, int yf_stride) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int tpct = int(blockDim.x) >> 5;
    const int nt = blockIdx.x * tpct + wave;
    const int p = blockIdx.y;
    const int e = d_expert_ids[p];
    const int ti = expert_index_map ? expert_index_map[e] : e;
    const FitqDeviceLinear& dl = which == 0 ? table[ti].gate_up : table[ti].down;
    const int N = dl.N, K = dl.K;
    if (nt * 16 >= N) return;
    K4FqLane lc; lc.init(lane);
    const size_t kt_stride = size_t(N >> 4) * 28ull;
    const uint32_t* wbase = dl.streams + size_t(nt) * 28ull;
    const size_t xrow = size_t(p) * size_t(x_stride);
    const size_t srow_off = size_t(p) * size_t(x_stride >> 7);
    const float* sx_row = sx + srow_off;
    const float* cb_row = cb8 ? (cb8 + srow_off) : nullptr;
    const int8_t* q_row = xq + xrow;
    float acc_f = 0.0f;
    const int nb = K >> 7;
    for (int b = 0; b < nb; ++b) {
        int acc0 = 0, acc1 = 0;
        const uint32_t* tp = wbase + size_t(b * 8) * kt_stride;
        #pragma unroll 2
        for (int kt = 0; kt < 8; ++kt, tp += kt_stride) {
            uint32_t fw = tp[12 + lc.f_idx];
            uint32_t q0 = k4_step_words(tp[lc.w0a], tp[lc.w1a], fw, lc.offa, lc.ka, lc.fsa);
            uint32_t q1 = k4_step_words(tp[lc.w0b], tp[lc.w1b], fw, lc.offb, lc.kb, lc.fsb);
            const uint32_t* ax = reinterpret_cast<const uint32_t*>(q_row + (b << 7)) + size_t(kt * 4 + 2 * (lane >> 4));
            acc0 = k4_dot4i8(q0, ax[0], acc0);
            acc1 = k4_dot4i8(q1, ax[1], acc1);
        }
        float part = sx_row[b] * float(acc0 + acc1);
        if ((lane & 16) == 0 && cb_row) part -= dl.centre * cb_row[b];
        acc_f += part;
    }
    acc_f += __shfl_xor_sync(0xffffffffffffffffull, acc_f, 16);
    __shared__ float sh_h[128];
    if (lane < 16) {
        int r_global = nt * 16 + lane;
        float yv = acc_f * (dl.unit * dl.s_row[r_global]);
        y_pre[size_t(p) * size_t(out_stride) + size_t(r_global)] = yv;
        if (y_final) sh_h[wave * 16 + lane] = yv;
    }
    if (y_final) {
        __syncthreads();
        const int tid = int(threadIdx.x);
        if (tid < 128) k4_out_had_epilogue_noinline(dl, sh_h, y_final, yf_stride, p, blockIdx.x, tid);
    }
}

// Executes one token sub-batch [t0, t0 + dt) of the caller batch reusing g_ws fixed-size workspace.
static int launch_expert_token_chunk(const FitqExpertBatch* batch, int t0, int dt, int use_a8, hipStream_t stream) {
    auto& g_ws = g_ws_arr[size_t(cur_ws_dev_idx())];
    const int topk = batch->topk;
    const int P = dt * topk;
    const int m_hint = (batch->m_l_hint >= 128 && batch->m_l_hint <= EXP_MCAP && (batch->m_l_hint % 128 == 0)) ? batch->m_l_hint : 0;
    FitqExpertBatch sub = *batch;
    sub.T = dt;
    sub.d_expert_ids = batch->d_expert_ids + size_t(t0) * size_t(topk);
    sub.x_latent = batch->x_latent + size_t(t0) * EXP_LAT;
    sub.y_latent_out = batch->y_latent_out + size_t(t0) * size_t(topk) * size_t(EXP_LAT);

    dim3 gr_gu(unsigned(P), unsigned(EXP_LAT / 128));
    k_exp_rot_a8<<<gr_gu, 128, 0, stream>>>(sub.x_latent, EXP_LAT, sub.expert_table,
                                           sub.expert_index_map, sub.d_expert_ids, topk, 0,
                                           g_ws.xrot_gu, EXP_LAT, g_ws.q8_gu, g_ws.sx_gu, g_ws.cb8_gu);
    if (hipGetLastError() != hipSuccess) return -10;

    dim3 gg(unsigned(m_hint ? (m_hint / 64) : (EXP_MCAP / 64)), unsigned(P));
    if (use_a8) k_exp_gemm_a8_fast<<<gg, 128, 0, stream>>>(0, sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_gu, g_ws.sx_gu, g_ws.cb8_gu, g_ws.ygu, EXP_LAT, EXP_MCAP, nullptr, EXP_LAT);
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
        k_exp_gemm_a8_fast<<<gd, 256, 0, stream>>>(1, sub.expert_table, sub.expert_index_map, sub.d_expert_ids, g_ws.q8_dn, g_ws.sx_dn, g_ws.cb8_dn, g_ws.ydn_pre, EXP_MCAP, EXP_LAT, sub.y_latent_out, EXP_LAT);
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

extern "C" int fitq_experts_launch(const FitqExpertBatch* batch, int use_a8, int sync_after, hipStream_t stream) {
    if (!batch || !batch->expert_table || !batch->d_expert_ids || !batch->x_latent || !batch->y_latent_out) return -1;
    const int T = batch->T, topk = batch->topk;
    if (T <= 0 || topk <= 0 || topk > 16 || T > 65535) return -2;
    // Fixed sub-batching: dt tokens per chunk so dt*topk <= K4_SUBBATCH_PRODUCT_CAP (128) -> fixed workspace independent of T.
    const int dt_cap = k4_subbatch_tokens(T, topk);
    const int P_alloc = dt_cap * topk;
    auto& g_ws = g_ws_arr[size_t(cur_ws_dev_idx())];
    int wrc_ws = g_ws.ensure_fixed_stream(stream, P_alloc);
    if (wrc_ws != 0) return wrc_ws;
    for (int t0 = 0; t0 < T; t0 += dt_cap) {
        int dt = T - t0;
        if (dt > dt_cap) dt = dt_cap;
        int rc = launch_expert_token_chunk(batch, t0, dt, use_a8, stream);
        if (rc != 0) return rc;
    }
    if (sync_after) {
        if (hipStreamSynchronize(stream) != hipSuccess) return -17;
    }
    return 0;
}

// Test-support only (never called by engine): copies internal workspace arrays of the LAST executed sub-batch to host memory.
extern "C" int fitq_experts_debug_copy_last_ws(int P_sub, int M_l,
                                               float* h_xrot_gu, int8_t* h_q8_gu, float* h_sx_gu, float* h_ygu,
                                                float* h_act, float* h_xrot_dn, int8_t* h_q8_dn, float* h_sx_dn, hipStream_t stream) {
    auto& g_ws = g_ws_arr[size_t(cur_ws_dev_idx())];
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

}  // namespace fitq
