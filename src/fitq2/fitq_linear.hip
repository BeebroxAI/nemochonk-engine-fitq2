// K3: Non-expert FITQ linear kernels (fq5, fq6, also fq3p5) and host reference functions.
// Fast A8 paths:
//   T = 1, 2       : barrier-free (after init) v_dot4_i32_i8 GEMV, lane-per-output-row, deterministic K-split for small N.
//   T >= 3         : v_wmma_i32_16x16x16_iu8 (unsigned weights A x signed q8 B), exact int32 per 128-block,
//                    then ascending-b FP32 sx_b/cb8 scaling -> bit-identical FP32 order to baseline kernel under -ffp-contract=off.
#include "fitq_linear.hpp"
#include "fitq_ring_core.hpp"
#include "fitq_runtime_budget.hpp"
#ifndef FITQ_PROMPT_SUB
#define FITQ_PROMPT_SUB 32
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <vector>

namespace fitq {
namespace lin_test {

static int32_t int_block_dot_direct(const uint8_t* q, const int8_t* x8) {
    int32_t s = 0;
    for (int i = 0; i < 128; ++i) s += int32_t(q[i]) * int32_t(x8[i]);
    return s;
}

static RingParams make_ring_params(const CodeSpec& cs) {
    RingParams rp;
    rp.W = cs.W; rp.V = cs.V; rp.L = cs.L; rp.kS_c = cs.kS_c;
    rp.f_bits = cs.f_bits; rp.sc = cs.sc; rp.delta = cs.delta;
    rp.family = (std::string(cs.family) == "Q2") ? 2 : (std::string(cs.family) == "Q3" ? 3 : 4);
    return rp;
}

bool decode_q_matrix_local(const LoadedPacked& lp, std::vector<uint8_t>& q_out) {
    const CodeSpec* cs = code_spec_by_id(lp.code_id);
    if (!cs || cs->W != lp.W || lp.N % 16 || lp.K % 16) return false;
    RingParams rp = make_ring_params(*cs);
    int kt_n = lp.K / 16, nt_n = lp.N / 16;
    q_out.resize(size_t(lp.N) * size_t(lp.K));
    uint8_t qr[256];
    for (int nt = 0; nt < nt_n; ++nt) {
        for (int kt = 0; kt < kt_n; ++kt) {
            size_t tile = size_t(kt) * size_t(nt_n) + size_t(nt);
            if (!decode_one_ring(lp.streams.data() + tile * lp.W, 256, rp, qr)) return false;
            for (int rloc = 0; rloc < 16; ++rloc) {
                uint8_t* dst = q_out.data() + size_t(nt * 16 + rloc) * lp.K + size_t(kt) * 16;
                for (int cloc = 0; cloc < 16; ++cloc) dst[cloc] = qr[rloc * 16 + cloc];
            }
        }
    }
    return true;
}

static void fwht_d_local(double* x, int n, int block) {
    for (int off = 0; off < n; off += block) {
        for (int h = 1; h < block; h <<= 1) {
            for (int i = 0; i < block; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    double a = x[off + i + j], b = x[off + i + j + h];
                    x[off + i + j] = a + b;
                    x[off + i + j + h] = a - b;
                }
            }
        }
        double norm = std::sqrt(double(block));
        for (int j = 0; j < block; ++j) x[off + j] /= norm;
    }
}

static std::vector<float> unpack_s_out(const LoadedPacked& lp) {
    std::vector<float> so(size_t(lp.N), 1.0f);
    if (lp.rot_out > 1) {
        for (int i = 0; i < lp.N; ++i) {
            uint32_t bit = (lp.out_signs_raw[i >> 3] >> (i & 7)) & 1u;
            so[i] = bit ? -1.0f : 1.0f;
        }
    }
    return so;
}

void linear_fp32_cpu(const LoadedPacked& lp, const std::vector<uint8_t>& q_mat, const float* x_rot, int T,
                     std::vector<double>& y_out, long long* int32_mismatch_counter) {
    (void)int32_mismatch_counter;
    int N = lp.N, K = lp.K;
    y_out.assign(size_t(T) * size_t(N), 0.0);
    std::vector<float> so = unpack_s_out(lp);
    for (int t = 0; t < T; ++t) {
        std::vector<double> ypre(size_t(N), 0.0);
        const float* xt = x_rot + size_t(t) * K;
        for (int r = 0; r < N; ++r) {
            double s = 0.0;
            const uint8_t* qr = q_mat.data() + size_t(r) * K;
            for (int k = 0; k < K; ++k) s += ((double(qr[k]) - double(lp.centre)) * double(lp.unit)) * double(lp.s_row[r]) * double(xt[k]);
            ypre[r] = s;
        }
        double* dst = y_out.data() + size_t(t) * N;
        if (lp.rot_out > 1) {
            fwht_d_local(ypre.data(), N, lp.rot_out);
            for (int r = 0; r < N; ++r) dst[r] = ypre[r] * double(so[r]);
        } else {
            for (int r = 0; r < N; ++r) dst[r] = ypre[r];
        }
    }
}

void linear_a8_cpu(const LoadedPacked& lp, const std::vector<uint8_t>& q_mat, const int8_t* q8, const float* sx, const float* cb8, int T,
                   std::vector<double>& y_out, long long* int32_mismatches) {
    int N = lp.N, K = lp.K;
    y_out.assign(size_t(T) * size_t(N), 0.0);
    std::vector<float> so = unpack_s_out(lp);
    long long mism = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> ypre(size_t(N), 0.0);
        const int8_t* xt = q8 + size_t(t) * K;
        const float* sxt = sx + size_t(t) * (K / 128);
        const float* cbt = cb8 ? cb8 + size_t(t) * (K / 128) : nullptr;
        for (int b = 0; b < K / 128; ++b) {
            for (int r = 0; r < N; ++r) {
                const uint8_t* qr = q_mat.data() + size_t(r) * K + b * 128;
                const int8_t* xb = xt + b * 128;
                int32_t d4 = 0, dir = 0;
                for (int i = 0; i < 128; i += 4) {
                    uint32_t wq, wx;
                    std::memcpy(&wq, qr + i, 4);
                    std::memcpy(&wx, xb + i, 4);
                    d4 += dot4_u8s8(wq, wx);
                    for (int j = 0; j < 4; ++j) dir += int32_t(qr[i + j]) * int32_t(xb[i + j]);
                }
                if (d4 != dir || dir != int_block_dot_direct(qr, xb)) ++mism;
                double sum_q8 = 0.0;
                if (!cbt) {
                    for (int i = 0; i < 128; ++i) sum_q8 += double(xb[i]);
                }
                double corr = cbt ? double(cbt[b]) : (double(sxt[b]) * sum_q8);
                double term = double(d4) * double(sxt[b]) - double(lp.centre) * corr;
                ypre[r] += term;
            }
        }
        double* dst = y_out.data() + size_t(t) * N;
        for (int r = 0; r < N; ++r) ypre[r] *= double(lp.unit) * double(lp.s_row[r]);
        if (lp.rot_out > 1) {
            fwht_d_local(ypre.data(), N, lp.rot_out);
            for (int r = 0; r < N; ++r) dst[r] = ypre[r] * double(so[r]);
        } else {
            for (int r = 0; r < N; ++r) dst[r] = ypre[r];
        }
    }
    if (int32_mismatches) *int32_mismatches += mism;
}

}  // namespace lin_test

namespace {

__device__ __forceinline__ void decode_ring_step_dev(const uint32_t* w_c, const uint32_t* w_f, const RingParams& rp,
                                                     int t, uint8_t* q4_out) {
    const int ns = 64;
    uint32_t state = extract_window_one(w_c, (ns * rp.kS_c + 31) / 32, rp.kS_c, rp.L, ns, t);
    uint32_t f = rp.f_bits > 0 ? extract_fine_one(w_f, ns, rp.f_bits, t) : 0u;
    uint32_t A = state * FITQ_K0[t & 3];
    uint32_t B_ = state * FITQ_K1[t & 3];
    uint32_t cw = 0;
    if (rp.family == 2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (rp.family == 3) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B_ & 0x0F0F0F0Fu);
    } else {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B_ - 15u * ((B_ >> 4) & 0x0F0F0F0Fu));
    }
    for (int e = 0; e < 4; ++e) {
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t val = cv;
        if (rp.f_bits > 0) {
            uint32_t fv = (f >> (8 * e)) & 0xFFu;
            val = uint32_t(rp.sc) * cv + uint32_t(rp.delta) * fv;
        }
        q4_out[e] = uint8_t(val & 0xFFu);
    }
}

// Original baseline kernel (kept for A16 use_a8==0 and as exact reference for A8 verification).
__global__ __launch_bounds__(256) void k_fitq_linear_gemm_ref(FitqDeviceLinear dl, RingParams rp, int use_a8,
                                                             FitqDeviceActA8 act, const float* __restrict__ x_rot,
                                                             float* __restrict__ y_out) {
    const int nt = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int rloc = tid >> 4;
    const int cloc = tid & 15;
    __shared__ uint8_t sh_q[256];
    __shared__ int32_t sh_i[256];
    __shared__ float sh_f[256];
    __shared__ float sh_y[16];
    if (tid < 16) sh_y[tid] = 0.0f;
    __syncthreads();

    const int wc = (64 * rp.kS_c + 31) / 32;
    for (int b = 0; b < (dl.K >> 7); ++b) {
        int32_t idot = 0;
        float facc = 0.0f;
        for (int u = 0; u < 8; ++u) {
            int kt = (b << 3) + u;
            const uint32_t* tile_w = dl.streams + (size_t(kt) * (dl.N >> 4) + size_t(nt)) * size_t(rp.W);
            if (tid < 64) {
                uint8_t q4[4];
                decode_ring_step_dev(tile_w, tile_w + wc, rp, tid, q4);
                sh_q[tid * 4 + 0] = q4[0];
                sh_q[tid * 4 + 1] = q4[1];
                sh_q[tid * 4 + 2] = q4[2];
                sh_q[tid * 4 + 3] = q4[3];
            }
            __syncthreads();
            uint32_t qv = sh_q[rloc * 16 + cloc];
            int col = b * 128 + u * 16 + cloc;
            if (use_a8) {
                int8_t xv = act.q8[size_t(t) * dl.K + col];
                idot += int32_t(qv) * int32_t(xv);
            } else {
                facc += (float(qv) - dl.centre) * x_rot[size_t(t) * dl.K + col];
            }
            __syncthreads();
        }
        sh_i[tid] = idot;
        sh_f[tid] = facc;
        __syncthreads();
        if (tid < 16) {
            if (use_a8) {
                int32_t s_int = 0;
                for (int j = 0; j < 16; ++j) s_int += sh_i[tid * 16 + j];
                float sx_b = act.sx[size_t(t) * (dl.K / 128) + b];
                float cb_b = act.cb8 ? act.cb8[size_t(t) * (dl.K / 128) + b] : 0.0f;
                sh_y[tid] += sx_b * float(s_int) - dl.centre * cb_b;
            } else {
                float s_f = 0.0f;
                for (int j = 0; j < 16; ++j) s_f += sh_f[tid * 16 + j];
                sh_y[tid] += s_f;
            }
        }
        __syncthreads();
    }
    if (tid < 16) {
        int r = nt * 16 + tid;
        float scale = dl.unit * dl.s_row[r];
        y_out[size_t(t) * dl.N + r] = sh_y[tid] * scale;
    }
}

typedef int int32x4_v __attribute__((ext_vector_type(4)));
typedef int int32x8_v __attribute__((ext_vector_type(8)));
typedef int int32x2_v __attribute__((ext_vector_type(2)));
#if defined(__GFX12__)
#define FITQ_WMMA_GFX12 1
#else
#define FITQ_WMMA_GFX12 0
#endif
__device__ __forceinline__ int wmma_c_off(int lane, int i) {
    return FITQ_WMMA_GFX12 ? (i + ((lane & 16) >> 1)) : (2 * i + (lane >> 4));
}
__device__ __forceinline__ int32x8_v wmma_iu8_acc(int32x8_v acc, const uint32_t au[4], const int8_t* b_row16) {
#if FITQ_WMMA_GFX12
    int kidx = (threadIdx.x & 16) >> 3;  // 0 or 2 uint32 words (byte offset 0 or 8)
    int32x2_v a2, b2;
    a2[0] = int(au[kidx]); a2[1] = int(au[kidx + 1]);
    uint32_t b0w, b1w;
    __builtin_memcpy(&b0w, b_row16 + kidx * 4, 4);
    __builtin_memcpy(&b1w, b_row16 + kidx * 4 + 4, 4);
    b2[0] = int(b0w); b2[1] = int(b1w);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b2, false, a2, acc, false);
#else
    int32x4_v a4, b4;
    __builtin_memcpy(&a4, au, 16);
    __builtin_memcpy(&b4, b_row16, 16);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b4, false, a4, acc, false);
#endif
}

__device__ __forceinline__ int dot4_i8_acc(uint32_t a, uint32_t b, int acc) {
    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}

struct StepMeta {
    int j0[4], j1[4], off[4];
    int fa[4], fb[4], sha[4], shb[4];
    uint32_t ma[4], mb[4];
};

__device__ __forceinline__ void make_step_meta(StepMeta& sm, int rloc, int cid) {
    int kS = (cid == 0) ? 6 : 8;
    int Lb = (cid == 0) ? 24 : 32;
    int B = 64 * kS;
    int nw = (cid == 0) ? 12 : 16;
    int WC = (cid == 0) ? 12 : 16;
    #pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        int t = 4 * rloc + c4;
        int s0 = ((t + 1) * kS - Lb) % B;
        if (s0 < 0) s0 += B;
        sm.j0[c4] = s0 >> 5;
        sm.off[c4] = s0 & 31;
        int j1 = sm.j0[c4] + 1;
        sm.j1[c4] = (j1 == nw) ? 0 : j1;
        sm.mb[c4] = 0u;
        sm.fb[c4] = 0;
        sm.shb[c4] = 0;
        if (cid == 0) {
            sm.fa[c4] = WC + (t >> 2);
            sm.sha[c4] = 2 * (t & 3);
            sm.ma[c4] = 0x03030303u;
        } else if (cid == 2) {
            sm.fa[c4] = WC + (t >> 1);
            sm.sha[c4] = 4 * (t & 1);
            sm.ma[c4] = 0x0F0F0F0Fu;
        } else {
            int g = t >> 3, s = t & 7;
            switch (s) {
                case 0: sm.fa[c4] = WC + 3*g; sm.sha[c4] = 0; sm.ma[c4] = 0x07070707u; break;
                case 1: sm.fa[c4] = WC + 3*g; sm.sha[c4] = 3; sm.ma[c4] = 0x07070707u; break;
                case 2: sm.fa[c4] = WC + 3*g + 1; sm.sha[c4] = 0; sm.ma[c4] = 0x07070707u; break;
                case 3: sm.fa[c4] = WC + 3*g + 1; sm.sha[c4] = 3; sm.ma[c4] = 0x07070707u; break;
                case 4: sm.fa[c4] = WC + 3*g + 2; sm.sha[c4] = 0; sm.ma[c4] = 0x07070707u; break;
                case 5: sm.fa[c4] = WC + 3*g + 2; sm.sha[c4] = 3; sm.ma[c4] = 0x07070707u; break;
                case 6:
                    sm.fa[c4] = WC + 3*g; sm.sha[c4] = 6; sm.ma[c4] = 0x03030303u;
                    sm.fb[c4] = WC + 3*g + 1; sm.shb[c4] = 4; sm.mb[c4] = 0x04040404u; break;
                default:
                    sm.fa[c4] = WC + 3*g + 1; sm.sha[c4] = 7; sm.ma[c4] = 0x01010101u;
                    sm.fb[c4] = WC + 3*g + 2; sm.shb[c4] = 5; sm.mb[c4] = 0x06060606u; break;
            }
        }
    }
}

template <int CID>
__device__ __forceinline__ uint32_t decode_step_sm(const uint32_t* __restrict__ tw, const StepMeta& sm, int c4) {
    uint64_t comb = (uint64_t(tw[sm.j0[c4]]) << 32) | uint64_t(tw[sm.j1[c4]]);
    uint32_t state = (CID == 0) ? uint32_t((comb >> (40 - sm.off[c4])) & 0xFFFFFFull)
                                : uint32_t(comb >> (32 - sm.off[c4]));
    uint32_t A = state * FITQ_K0[c4 & 3];
    uint32_t cw;
    if (CID == 0) {
        cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    } else if (CID == 1) {
        uint32_t B_ = state * FITQ_K1[c4 & 3];
        cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B_ & 0x0F0F0F0Fu);
    } else {
        uint32_t B_ = state * FITQ_K1[c4 & 3];
        cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
           + (B_ & 0x0F0F0F0Fu) + ((B_ >> 4) & 0x0F0F0F0Fu);
    }
    uint32_t f = ((tw[sm.fa[c4]] >> sm.sha[c4]) & sm.ma[c4]) | ((tw[sm.fb[c4]] >> sm.shb[c4]) & sm.mb[c4]);
    if (CID == 0) return cw + 4u * f;
    if (CID == 1) return 4u * cw + 7u * f;
    return 3u * cw + 4u * f;
}

template <int CID, int NT>
__global__ __launch_bounds__(256) void k_fitq_a8_gemv(FitqDeviceLinear dl, FitqDeviceActA8 act,
                                                      float* __restrict__ out_direct,
                                                      float* __restrict__ out_partial) {
    constexpr int W_WORDS = (CID == 0) ? 28 : (CID == 1) ? 40 : 48;
    __shared__ int sh_sumx[NT * 256];
    const int nb = dl.K >> 7;
    for (int ti = 0; ti < NT; ++ti) {
        for (int b = threadIdx.x; b < nb; b += 256) {
            const int8_t* xp = act.q8 + size_t(ti) * size_t(dl.K) + size_t(b) * 128;
            int s = 0;
            for (int i = 0; i < 128; ++i) s += int(xp[i]);
            sh_sumx[ti * 256 + b] = s;
        }
    }
    __syncthreads();

    const int r_raw = blockIdx.x * 256 + threadIdx.x;
    const int r_valid = r_raw < dl.N ? r_raw : (dl.N - 1);
    const int rloc = r_valid & 15;
    const int nt_idx = r_valid >> 4;
    const int nt_n = dl.N >> 4;
    StepMeta sm;
    make_step_meta(sm, rloc, CID);

    const int ks_id = blockIdx.y, ks_n = gridDim.y;
    const int b0 = (nb * ks_id) / ks_n, b1 = (nb * (ks_id + 1)) / ks_n;
    float facc[NT];
    #pragma unroll
    for (int ti = 0; ti < NT; ++ti) facc[ti] = 0.0f;
    const bool has_cb = (act.cb8 != nullptr);

    for (int b = b0; b < b1; ++b) {
        int acc_s[NT];
        #pragma unroll
        for (int ti = 0; ti < NT; ++ti) acc_s[ti] = 0;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int kt = b * 8 + u;
            const uint32_t* tw = dl.streams + (size_t(kt) * size_t(nt_n) + size_t(nt_idx)) * W_WORDS;
            #pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                uint32_t qw = decode_step_sm<CID>(tw, sm, c4) ^ 0x80808080u;
                const size_t xoff = size_t(b) * 128 + size_t(u) * 16 + size_t(c4) * 4;
                #pragma unroll
                for (int ti = 0; ti < NT; ++ti) {
                    uint32_t xw;
                    __builtin_memcpy(&xw, act.q8 + size_t(ti) * size_t(dl.K) + xoff, 4);
                    acc_s[ti] = dot4_i8_acc(qw, xw, acc_s[ti]);
                }
            }
        }
        #pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            const int corr128 = 128 * sh_sumx[ti * 256 + b];
            float sxb = act.sx[size_t(ti) * size_t(nb) + b];
            float cbb = has_cb ? act.cb8[size_t(ti) * size_t(nb) + b] : 0.0f;
            facc[ti] += sxb * float(acc_s[ti] + corr128) - dl.centre * cbb;
        }
    }
    #pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        if (r_raw < dl.N) {
            float v = facc[ti] * (dl.unit * dl.s_row[r_raw]);
            if (ks_n == 1) out_direct[size_t(ti) * dl.N + r_raw] = v;
            else out_partial[(size_t(ks_id) * NT + ti) * dl.N + r_raw] = v;
        }
    }
}

__global__ void k_gemv_ks_reduce(const float* __restrict__ partial, float* __restrict__ y,
                                int ksplit, size_t plane_elems, size_t total_elems) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float s = 0.0f;
    for (int k = 0; k < ksplit; ++k) s += partial[size_t(k) * plane_elems + i];
    y[i] = s;
}

// LDS-staged double-buffered A8 WMMA GEMM: 64 weight rows per CTA, (2*SUB_T) tokens per CTA.
// Decode is shared cooperatively across all 256 threads (each thread decodes one fixed ring step t per (b,u)),
// then warps execute pure iu8 WMMA reading decoded weights from LDS (1 barrier per 128-K block).
template <int CID, int SUB_T>
__global__ __launch_bounds__(256, 2) void k_fitq_a8_wmma_lds(FitqDeviceLinear dl, FitqDeviceActA8 act,
                                                          int T_total, float* __restrict__ y_out) {
    constexpr int W_WORDS = (CID == 0) ? 28 : (CID == 1) ? 40 : 48;
    constexpr int LDS_WORDS = 64 * 36;  // row stride 36 words (144 B, 16B aligned) with chunk XOR swizzle
    constexpr int CTA_T = 2 * SUB_T, PARTS = SUB_T / 16;  // each warp multiplies PARTS groups of 16 tokens
    __shared__ uint32_t sh_q[2 * LDS_WORDS];
    __shared__ float sh_sx[2 * CTA_T];
    __shared__ float sh_cb[2 * CTA_T];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nt_n = dl.N >> 4;
    const int nb = dl.K >> 7;
    const bool has_cb = (act.cb8 != nullptr);

    // Thread's fixed decode task: nt_local (0..3), step t (0..63) of ring (kt, nt).
    const int nt_local = tid >> 6;
    const int t = tid & 63;
    int nt_glob_dec = blockIdx.x * 4 + nt_local;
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
        if (CID == 0) {
            fa = WC + (t >> 2); sha = 2 * (t & 3); ma = 0x03030303u;
        } else if (CID == 2) {
            fa = WC + (t >> 1); sha = 4 * (t & 1); ma = 0x0F0F0F0Fu;
        } else {
            int g = t >> 3, s = t & 7;
            switch (s) {
                case 0: fa = WC + 3*g; sha = 0; ma = 0x07070707u; break;
                case 1: fa = WC + 3*g; sha = 3; ma = 0x07070707u; break;
                case 2: fa = WC + 3*g + 1; sha = 0; ma = 0x07070707u; break;
                case 3: fa = WC + 3*g + 1; sha = 3; ma = 0x07070707u; break;
                case 4: fa = WC + 3*g + 2; sha = 0; ma = 0x07070707u; break;
                case 5: fa = WC + 3*g + 2; sha = 3; ma = 0x07070707u; break;
                case 6:
                    fa = WC + 3*g; sha = 6; ma = 0x03030303u;
                    fb = WC + 3*g + 1; shb = 4; mb = 0x04040404u; break;
                default:
                    fa = WC + 3*g + 1; sha = 7; ma = 0x01010101u;
                    fb = WC + 3*g + 2; shb = 5; mb = 0x06060606u; break;
            }
        }
    }
    const int lds_row_dec = nt_local * 16 + (t >> 2);
    const int lds_col_w = (t & 3);

    // WMMA phase lane mapping: warp wn (0..3) owns 16-row band wn*16; wt (0..1) owns SUB_T token columns.
    const int wn = warp & 3;
    const int wt = warp >> 2;
    const int lrow = wn * 16 + (lane & 15);
    const int t_warp_base = blockIdx.y * (2 * SUB_T) + wt * SUB_T;
    const int r_glob = (blockIdx.x * 4 + wn) * 16 + (lane & 15);

    const int cta_t0 = blockIdx.y * CTA_T;
    size_t boff[PARTS];
    float f[PARTS][8];
    #pragma unroll
    for (int g = 0; g < PARTS; ++g) {
        const int token = t_warp_base + g * 16 + (lane & 15);
        boff[g] = size_t(token < T_total ? token : T_total - 1) * size_t(dl.K);
        #pragma unroll
        for (int i = 0; i < 8; ++i) f[g][i] = 0.f;
    }
    const size_t nt_stride_w = size_t(nt_n) * W_WORDS;

    auto decode_b_to_regs = [&](int bb, uint32_t outq[8]) {
        const uint32_t* tw_base = dl.streams + (size_t(bb * 8) * size_t(nt_n) + size_t(nt_glob_dec)) * W_WORDS;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t* tw = tw_base + size_t(u) * nt_stride_w;
            uint64_t comb = (uint64_t(tw[j0]) << 32) | uint64_t(tw[j1]);
            uint32_t state = (CID == 0) ? uint32_t((comb >> (40 - off)) & 0xFFFFFFull)
                                        : uint32_t(comb >> (32 - off));
            uint32_t A = state * k0m;
            uint32_t cw;
            if (CID == 0) cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            else if (CID == 1) {
                uint32_t B_ = state * k1m;
                cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B_ & 0x0F0F0F0Fu);
            } else {
                uint32_t B_ = state * k1m;
                cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
                   + (B_ & 0x0F0F0F0Fu) + ((B_ >> 4) & 0x0F0F0F0Fu);
            }
            uint32_t f = ((tw[fa] >> sha) & ma) | ((tw[fb] >> shb) & mb);
            outq[u] = (CID == 0) ? (cw + 4u * f) : (CID == 1) ? (4u * cw + 7u * f) : (3u * cw + 4u * f);
        }
    };
    auto store_regs_to_lds = [&](uint32_t* shw, const uint32_t qv[8]) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int chunk = u ^ (lds_row_dec & 7);
            shw[lds_row_dec * 36 + chunk * 4 + lds_col_w] = qv[u];
        }
    };
    auto stage_scales = [&](int bb, int slot) {
        const int tid = threadIdx.x;
        if (tid < CTA_T) {
            int gt = cta_t0 + tid;
            if (gt >= T_total) gt = T_total - 1;
            sh_sx[slot * CTA_T + tid] = act.sx[size_t(gt) * size_t(nb) + size_t(bb)];
        } else if (has_cb && tid < 2 * CTA_T) {
            int lt = tid - CTA_T;
            int gt = cta_t0 + lt;
            if (gt >= T_total) gt = T_total - 1;
            sh_cb[slot * CTA_T + lt] = act.cb8[size_t(gt) * size_t(nb) + size_t(bb)];
        }
    };
    uint32_t qfirst[8];
    decode_b_to_regs(0, qfirst);
    store_regs_to_lds(sh_q, qfirst);
    stage_scales(0, 0);
    __syncthreads();

    for (int b = 0; b < nb; ++b) {
        uint32_t qnext[8];
        if (b + 1 < nb) decode_b_to_regs(b + 1, qnext);
        const uint32_t* shw = sh_q + size_t(b & 1) * LDS_WORDS;
        int32x8_v c[PARTS] = {};
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            uint32_t au[4];
            const int chunk = u ^ (lrow & 7);
            __builtin_memcpy(au, &shw[lrow * 36 + chunk * 4], 16);
            const size_t kt = size_t(b * 8 + u);
            #pragma unroll
            for (int g = 0; g < PARTS; ++g) c[g] = wmma_iu8_acc(c[g], au, act.q8 + boff[g] + kt * 16);
        }
        const float* ss = sh_sx + size_t(b & 1) * CTA_T;
        const float* scb = sh_cb + size_t(b & 1) * CTA_T;
        #pragma unroll
        for (int g = 0; g < PARTS; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int l = wt * SUB_T + g * 16 + wmma_c_off(lane, i);
                f[g][i] += ss[l] * float(c[g][i]) - dl.centre * (has_cb ? scb[l] : 0.0f);
            }
        }
        if (b + 1 < nb) {
            store_regs_to_lds(sh_q + size_t((b + 1) & 1) * LDS_WORDS, qnext);
            stage_scales(b + 1, (b + 1) & 1);
        }
        __syncthreads();
    }
    if (blockIdx.x * 4 + wn < nt_n) {
        const float scale = dl.unit * dl.s_row[r_glob];
        #pragma unroll
        for (int g = 0; g < PARTS; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = t_warp_base + g * 16 + wmma_c_off(lane, i);
                if (token < T_total) y_out[size_t(token) * size_t(dl.N) + size_t(r_glob)] = f[g][i] * scale;
            }
        }
    }
}

// Prompt kernel without shared decode: every wave decodes the 16x16 weight tile it multiplies, two ring steps per lane,
// and uses it for 16 * GROUPS tokens. PARTS waves split K, so the loop needs no barrier. The centre correction does not
// depend on the row and is added once at the end.
struct RingStep { int j0, j1, off, fa, fb, sha, shb; uint32_t ma, mb, k0m, k1m; };
template <int CID>
__device__ __forceinline__ RingStep ring_step(int t) {
    constexpr int kS = CID == 0 ? 6 : 8, Lb = CID == 0 ? 24 : 32, WC = CID == 0 ? 12 : 16;
    RingStep r{};
    const int s0 = ((t + 1) * kS - Lb + 64 * kS) % (64 * kS);
    r.j0 = s0 >> 5; r.off = s0 & 31; r.j1 = r.j0 + 1 == WC ? 0 : r.j0 + 1;
    r.k0m = FITQ_K0[t & 3]; r.k1m = FITQ_K1[t & 3];
    if (CID == 0) { r.fa = WC + (t >> 2); r.sha = 2 * (t & 3); r.ma = 0x03030303u; }
    else if (CID == 2) { r.fa = WC + (t >> 1); r.sha = 4 * (t & 1); r.ma = 0x0F0F0F0Fu; }
    else {
        const int g = WC + 3 * (t >> 3), s = t & 7;
        if (s < 6) { r.fa = g + (s >> 1); r.sha = 3 * (s & 1); r.ma = 0x07070707u; }
        else if (s == 6) { r.fa = g; r.sha = 6; r.ma = 0x03030303u; r.fb = g + 1; r.shb = 4; r.mb = 0x04040404u; }
        else { r.fa = g + 1; r.sha = 7; r.ma = 0x01010101u; r.fb = g + 2; r.shb = 5; r.mb = 0x06060606u; }
    }
    return r;
}
template <int CID>
__device__ __forceinline__ uint32_t ring_weights(const uint32_t* tw, const RingStep& r) {
    const uint64_t comb = (uint64_t(tw[r.j0]) << 32) | tw[r.j1];
    const uint32_t state = CID == 0 ? uint32_t((comb >> (40 - r.off)) & 0xFFFFFFull) : uint32_t(comb >> (32 - r.off));
    const uint32_t A = state * r.k0m, B = CID ? state * r.k1m : 0u, m = 0x0F0F0F0Fu;
    uint32_t cw = (A & m) + ((A >> 4) & m);
    if (CID) cw += B & m;
    if (CID == 2) cw += (B >> 4) & m;
    uint32_t f = (tw[r.fa] >> r.sha) & r.ma;
    if (CID == 1) f |= (tw[r.fb] >> r.shb) & r.mb;
    return CID == 0 ? cw + 4u * f : CID == 1 ? 4u * cw + 7u * f : 3u * cw + 4u * f;
}
template <int CID, int GROUPS, int PARTS>
__global__ __launch_bounds__(256) void k_fitq_a8_direct(FitqDeviceLinear dl, FitqDeviceActA8 act, int first, int T_total,
                                                        float* __restrict__ y_out) {
    constexpr int W = CID == 0 ? 28 : CID == 1 ? 40 : 48, TILES = 8 / PARTS;
    __shared__ float sums[8][8][32];
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int part = wave % PARTS, tile = wave / PARTS, row = lane & 15;
    const int nt_n = dl.N >> 4, nb = dl.K >> 7, nt = blockIdx.x * TILES + tile;
    const bool live = nt < nt_n;
    const int tok0 = first + blockIdx.y * GROUPS * 16;
    const RingStep s0 = ring_step<CID>(row * 4 + ((lane & 16) >> 3)), s1 = ring_step<CID>(row * 4 + ((lane & 16) >> 3) + 1);
    // 32-bit offsets: a 64-bit address per group and per scale would not leave enough registers for 8 groups.
    // Each lane holds the scale of result lane % 8; a DPP8 broadcast hands it to the other lanes.
    uint32_t in[GROUPS], sx_at[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        in[g] = uint32_t(min(tok0 + g * 16 + row, T_total - 1)) * uint32_t(dl.K);
        sx_at[g] = uint32_t(min(tok0 + g * 16 + wmma_c_off(lane, lane & 7), T_total - 1)) * uint32_t(nb);
    }
    float f[GROUPS][8];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g)
        #pragma unroll
        for (int i = 0; i < 8; ++i) f[g][i] = 0.f;
    if (live) for (int b = nb * part / PARTS, end = nb * (part + 1) / PARTS; b < end; ++b) {
        int32x8_v c[GROUPS] = {};
        const uint32_t* tw = dl.streams + (size_t(b) * 8 * nt_n + nt) * W;
        #pragma unroll
        for (int u = 0; u < 8; ++u, tw += size_t(nt_n) * W) {
            const uint32_t w0 = ring_weights<CID>(tw, s0), w1 = ring_weights<CID>(tw, s1);
#if FITQ_WMMA_GFX12
            const uint32_t au[4] = {w0, w1, w0, w1};  // the instruction reads the lane's own half
#else
            const uint32_t o0 = __builtin_amdgcn_permlanex16(w0, w0, 0x76543210u, 0xFEDCBA98u, false, false);
            const uint32_t o1 = __builtin_amdgcn_permlanex16(w1, w1, 0x76543210u, 0xFEDCBA98u, false, false);
            const bool up = lane & 16;
            const uint32_t au[4] = {up ? o0 : w0, up ? o1 : w1, up ? w0 : o0, up ? w1 : o1};
#endif
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) c[g] = wmma_iu8_acc(c[g], au, act.q8 + (b * 8 + u) * 16 + in[g]);
        }
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const uint32_t scales = __builtin_bit_cast(uint32_t, act.sx[size_t(b) + sx_at[g]]);
            f[g][0] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 0 * 011111111)) * float(c[g][0]);
            f[g][1] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 1 * 011111111)) * float(c[g][1]);
            f[g][2] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 2 * 011111111)) * float(c[g][2]);
            f[g][3] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 3 * 011111111)) * float(c[g][3]);
            f[g][4] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 4 * 011111111)) * float(c[g][4]);
            f[g][5] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 5 * 011111111)) * float(c[g][5]);
            f[g][6] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 6 * 011111111)) * float(c[g][6]);
            f[g][7] += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, 7 * 011111111)) * float(c[g][7]);
        }
    }
    const float scale = live ? dl.unit * dl.s_row[nt * 16 + row] : 0.f;
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sums[wave][i][lane] = f[g][i];
        __syncthreads();
        // Each wave adds up 8 / PARTS of the 8 results a lane holds.
        for (int i = part; live && i < 8; i += PARTS) {
            const int token = tok0 + g * 16 + wmma_c_off(lane, i);
            if (token >= T_total) continue;
            float total = 0.f, centre = 0.f;
            #pragma unroll
            for (int p = 0; p < PARTS; ++p) total += sums[tile * PARTS + p][i][lane];
            if (act.cb8) for (int b = 0; b < nb; ++b) centre += act.cb8[size_t(token) * nb + b];
            y_out[size_t(token) * dl.N + nt * 16 + row] = (total - dl.centre * centre) * scale;
        }
        __syncthreads();
    }
}

// The same for whole chunks of 16 * GROUPS tokens, with two weight tiles per wave: each input load serves both tiles.
template <int CID, int GROUPS, int PARTS>
__global__ __launch_bounds__(256) void k_fitq_a8_direct2(FitqDeviceLinear dl, FitqDeviceActA8 act, float* __restrict__ y_out) {
    constexpr int W = CID == 0 ? 28 : CID == 1 ? 40 : 48, PAIRS = 8 / PARTS;
    __shared__ float sums[8][8][32];
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int part = wave % PARTS, pair = wave / PARTS, row = lane & 15;
    const int nt_n = dl.N >> 4, nb = dl.K >> 7, nt = (blockIdx.x * PAIRS + pair) * 2;
    const bool live = nt < nt_n;
    const uint32_t next = nt + 1 < nt_n ? W : 0;  // an odd last tile is computed twice and stored once
    const int tok0 = blockIdx.y * GROUPS * 16;
    const RingStep s0 = ring_step<CID>(row * 4 + ((lane & 16) >> 3)), s1 = ring_step<CID>(row * 4 + ((lane & 16) >> 3) + 1);
    const uint32_t in0 = uint32_t(tok0 + row) * uint32_t(dl.K), sx0 = uint32_t(tok0 + wmma_c_off(lane, lane & 7)) * uint32_t(nb);
    float f[2][GROUPS][8];
    #pragma unroll
    for (int n = 0; n < 2; ++n)
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g)
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[n][g][i] = 0.f;
    if (live) for (int b = nb * part / PARTS, end = nb * (part + 1) / PARTS; b < end; ++b) {
        int32x8_v c[2][GROUPS] = {};
        const uint32_t* tw = dl.streams + (size_t(b) * 8 * nt_n + nt) * W;
        #pragma unroll
        for (int u = 0; u < 8; ++u, tw += size_t(nt_n) * W) {
            uint32_t au[2][4];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint32_t* t = n ? tw + next : tw;
                const uint32_t w0 = ring_weights<CID>(t, s0), w1 = ring_weights<CID>(t, s1);
#if FITQ_WMMA_GFX12
                au[n][0] = w0; au[n][1] = w1; au[n][2] = w0; au[n][3] = w1;
#else
                const uint32_t o0 = __builtin_amdgcn_permlanex16(w0, w0, 0x76543210u, 0xFEDCBA98u, false, false);
                const uint32_t o1 = __builtin_amdgcn_permlanex16(w1, w1, 0x76543210u, 0xFEDCBA98u, false, false);
                const bool up = lane & 16;
                au[n][0] = up ? o0 : w0; au[n][1] = up ? o1 : w1; au[n][2] = up ? w0 : o0; au[n][3] = up ? w1 : o1;
#endif
            }
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                const int8_t* src = act.q8 + size_t(in0 + uint32_t(g * 16) * uint32_t(dl.K)) + (b * 8 + u) * 16;
#if FITQ_WMMA_GFX12
                int32x2_v x2, a0, a1;  // a lane uses only its own 8 of the 16 bytes
                __builtin_memcpy(&x2, src + ((lane & 16) >> 1), 8);
                a0[0] = int(au[0][0]); a0[1] = int(au[0][1]); a1[0] = int(au[1][0]); a1[1] = int(au[1][1]);
                c[0][g] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x2, false, a0, c[0][g], false);
                c[1][g] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x2, false, a1, c[1][g], false);
#else
                uint32_t x[4];
                __builtin_memcpy(x, src, 16);
                c[0][g] = wmma_iu8_acc(c[0][g], au[0], reinterpret_cast<const int8_t*>(x));
                c[1][g] = wmma_iu8_acc(c[1][g], au[1], reinterpret_cast<const int8_t*>(x));
#endif
            }
        }
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const uint32_t scales = __builtin_bit_cast(uint32_t, act.sx[size_t(sx0 + uint32_t(g * 16) * uint32_t(nb)) + b]);
#define FITQ_ADD(i) { const float s = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(scales, i * 011111111)); \
                      f[0][g][i] += s * float(c[0][g][i]); f[1][g][i] += s * float(c[1][g][i]); }
            FITQ_ADD(0) FITQ_ADD(1) FITQ_ADD(2) FITQ_ADD(3) FITQ_ADD(4) FITQ_ADD(5) FITQ_ADD(6) FITQ_ADD(7)
#undef FITQ_ADD
        }
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const bool store = nt + n < nt_n;
        const float scale = store ? dl.unit * dl.s_row[(nt + n) * 16 + row] : 0.f;
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sums[wave][i][lane] = f[n][g][i];
            __syncthreads();
            for (int i = part; store && i < 8; i += PARTS) {
                const int token = tok0 + g * 16 + wmma_c_off(lane, i);
                float total = 0.f, centre = 0.f;
                #pragma unroll
                for (int p = 0; p < PARTS; ++p) total += sums[pair * PARTS + p][i][lane];
                if (act.cb8) for (int b = 0; b < nb; ++b) centre += act.cb8[size_t(token) * nb + b];
                y_out[size_t(token) * dl.N + (nt + n) * 16 + row] = (total - dl.centre * centre) * scale;
            }
            __syncthreads();
        }
    }
}

// K3 GEMV K-split partial buffer is preallocated during loading and pre-bound per (dev, stream).
// Never allocated on first use; sharing one pointer across two different streams on the same device is rejected.
static std::mutex g_ks_ws_mtx;
static float* g_ks_ws_ptrs[8][8] = {};
static uintptr_t g_ks_ws_tags[8][8] = {};
static int g_ks_ws_cnt[8] = {0};

static float* lookup_ks_ws(hipStream_t stream) {
    int d = 0; if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 8) return nullptr;
    const uintptr_t stag = reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lk(g_ks_ws_mtx);
    for (int i = 0; i < g_ks_ws_cnt[d]; ++i) if (g_ks_ws_tags[d][i] == stag) return g_ks_ws_ptrs[d][i];
    return nullptr;
}

extern "C" int fitq_ks_ws_bind(int dev, hipStream_t stream, void* ks_ws_ptr) {
    if (dev < 0 || dev >= 8 || !ks_ws_ptr) return -1;
    const uintptr_t stag = reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lk(g_ks_ws_mtx);
    // Reject if this exact buffer is already bound to a DIFFERENT stream on the same device:
    for (int i = 0; i < g_ks_ws_cnt[dev]; ++i) {
        if (g_ks_ws_ptrs[dev][i] == ks_ws_ptr && g_ks_ws_tags[dev][i] != stag) return -2;
    }
    for (int i = 0; i < g_ks_ws_cnt[dev]; ++i) {
        if (g_ks_ws_tags[dev][i] == stag) { g_ks_ws_ptrs[dev][i] = static_cast<float*>(ks_ws_ptr); return 0; }
    }
    if (g_ks_ws_cnt[dev] >= 8) return -3;
    const int idx = g_ks_ws_cnt[dev]++;
    g_ks_ws_tags[dev][idx] = stag; g_ks_ws_ptrs[dev][idx] = static_cast<float*>(ks_ws_ptr);
    return 0;
}

extern "C" void fitq_ks_ws_unbind_all() {
    std::lock_guard<std::mutex> lk(g_ks_ws_mtx);
    for (int d = 0; d < 8; ++d) { g_ks_ws_cnt[d] = 0; for (int i = 0; i < 8; ++i) { g_ks_ws_ptrs[d][i] = nullptr; g_ks_ws_tags[d][i] = 0; } }
}

__device__ __forceinline__ float round_bf16(float x) { return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16); }
// One wave: adds up the partial results of `splits` launches (one split: src is y itself), rotates 128 columns of a token
// and applies the signs, then the activation if asked for.
__device__ __forceinline__ void rotate_output(const float* src, int splits, size_t plane, float* y, int N, const float* s_out_pm1,
                                              const uint8_t* s_out_bits, int block, int lane, bool activated) {
    const int nb = N >> 7, tok = block / nb, grp = block % nb;
    const size_t base = size_t(tok) * N + size_t(grp) * 128;
    float r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = src[base + size_t(i) * 32 + lane];
    for (int k = 1; k < splits; ++k)
        #pragma unroll
        for (int i = 0; i < 4; ++i) r[i] += src[size_t(k) * plane + base + size_t(i) * 32 + lane];
    #pragma unroll
    for (int w = 1; w < 32; w <<= 1) {
        const bool low = (lane & w) == 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, r[i], w);
            r[i] = low ? (r[i] + p) : (p - r[i]);
        }
    }
    {
        float t;
        t = r[0] + r[1]; r[1] = r[0] - r[1]; r[0] = t;
        t = r[2] + r[3]; r[3] = r[2] - r[3]; r[2] = t;
        t = r[0] + r[2]; r[2] = r[0] - r[2]; r[0] = t;
        t = r[1] + r[3]; r[3] = r[1] - r[3]; r[1] = t;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i] = r[i] / sqrtf(128.0f);
        const size_t ri = size_t(grp) * 128 + size_t(i) * 32 + lane;
        if (s_out_bits) { if ((s_out_bits[ri >> 3] >> (ri & 7)) & 1u) r[i] = -r[i]; }
        else if (s_out_pm1) r[i] *= s_out_pm1[ri];
        if (activated) {
            const float c = fmaxf(round_bf16(16.0f * tanhf(round_bf16(r[i]) / 16.0f)), 0.0f);
            r[i] = round_bf16(c * c);
        }
        y[base + size_t(i) * 32 + lane] = r[i];
    }
}
__global__ __launch_bounds__(256) void k_out_hadamard128_warp(const float* src, int splits, float* y, int N, const float* s_out_pm1,
                                                             const uint8_t* s_out_bits, int nblocks, bool activated) {
    const int block = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (block < nblocks) rotate_output(src, splits, size_t(nblocks) * 128, y, N, s_out_pm1, s_out_bits, block, threadIdx.x & 31, activated);
}
struct OutputFan {
    struct Part { const float* src; float* y; const float* s_out_pm1; const uint8_t* s_out_bits; int splits, N, blocks; } part[K3_MAX_FAN];
};
__global__ __launch_bounds__(256) void k_out_hadamard128_fan(OutputFan fan, int n) {
    int block = blockIdx.x * 8 + (threadIdx.x >> 5), i = 0;
    while (i < n && block >= fan.part[i].blocks) block -= fan.part[i++].blocks;
    if (i == n) return;
    const OutputFan::Part p = fan.part[i];
    rotate_output(p.src, p.splits, size_t(p.blocks) * 128, p.y, p.N, p.s_out_pm1, p.s_out_bits, block, threadIdx.x & 31, false);
}

template <int NT>
static void launch_gemv(const FitqDeviceLinear& dl, const FitqDeviceActA8& act, dim3 grid, float* y, float* partial, hipStream_t stream) {
    if (dl.code_id == 0) k_fitq_a8_gemv<0, NT><<<grid, 256, 0, stream>>>(dl, act, y, partial);
    else if (dl.code_id == 1) k_fitq_a8_gemv<1, NT><<<grid, 256, 0, stream>>>(dl, act, y, partial);
    else k_fitq_a8_gemv<2, NT><<<grid, 256, 0, stream>>>(dl, act, y, partial);
}

template <int GROUPS>
static void launch_direct(const FitqDeviceLinear& dl, const FitqDeviceActA8& act, int first, int chunks, int T, float* y, hipStream_t stream) {
    constexpr int PARTS = 4, TILES = 8 / PARTS;
    const dim3 grid{unsigned((dl.N / 16 + TILES - 1) / TILES), unsigned(chunks)};
    if (dl.code_id == 0) k_fitq_a8_direct<0, GROUPS, PARTS><<<grid, 256, 0, stream>>>(dl, act, first, T, y);
    else if (dl.code_id == 1) k_fitq_a8_direct<1, GROUPS, PARTS><<<grid, 256, 0, stream>>>(dl, act, first, T, y);
    else k_fitq_a8_direct<2, GROUPS, PARTS><<<grid, 256, 0, stream>>>(dl, act, first, T, y);
}
static void launch_direct2(const FitqDeviceLinear& dl, const FitqDeviceActA8& act, int chunks, float* y, hipStream_t stream) {
    constexpr int G = 4, P = 4, TILES = 16 / P;
    const dim3 grid{unsigned((dl.N / 16 + TILES - 1) / TILES), unsigned(chunks)};
    if (dl.code_id == 0) k_fitq_a8_direct2<0, G, P><<<grid, 256, 0, stream>>>(dl, act, y);
    else if (dl.code_id == 1) k_fitq_a8_direct2<1, G, P><<<grid, 256, 0, stream>>>(dl, act, y);
    else k_fitq_a8_direct2<2, G, P><<<grid, 256, 0, stream>>>(dl, act, y);
}
// Whole chunks of 64 tokens with two tiles per wave. What is left over 64 goes into one chunk of 128, which is faster than two.
static void launch_direct(const FitqDeviceLinear& dl, const FitqDeviceActA8& act, int T, float* y, hipStream_t stream) {
    const int left = T % 128, full = (left > 64 ? T - left : T) / 64, first = full * 64, rest = T - first;
    if (full) launch_direct2(dl, act, full, y, stream);
    if (!rest) return;
    if (rest <= 16) launch_direct<1>(dl, act, first, 1, T, y, stream);
    else if (rest <= 32) launch_direct<2>(dl, act, first, 1, T, y, stream);
    else if (rest <= 64) launch_direct<4>(dl, act, first, 1, T, y, stream);
    else launch_direct<8>(dl, act, first, 1, T, y, stream);
}

// Measured: on the R9700 (gfx12) the direct kernel takes half the time of the shared decode, on Strix Halo twice as long.
static bool prefers_direct() {
#ifdef FITQ_FORCE_DIRECT  // tests on other GPUs
    return true;
#endif
    static const std::vector<bool> gfx12 = [] {
        int n = 0;
        hipGetDeviceCount(&n);
        std::vector<bool> v(n);
        for (int d = 0; d < n; ++d) {
            hipDeviceProp_t prop;
            v[d] = hipGetDeviceProperties(&prop, d) == hipSuccess && std::string(prop.gcnArchName).rfind("gfx12", 0) == 0;
        }
        return v;
    }();
    int d = 0;
    return hipGetDevice(&d) == hipSuccess && d < int(gfx12.size()) && gfx12[d];
}

// How many launches share the input columns of a small step. The same for every number of tokens, because the order of the
// additions is part of the result. The partial sums stay within k3_ks_ws_bytes() per matrix.
static int gemv_splits(const FitqDeviceLinear& dl) {
    const int blocks = (dl.N + 255) / 256;
    int ks = 1;
    while (ks < 16 && blocks * ks < 128) ks <<= 1;
    return ks;
}
static void launch_gemv(const FitqDeviceLinear& dl, const FitqDeviceActA8& act, int T, int splits, float* y, float* partial, hipStream_t stream) {
    const dim3 grid{unsigned((dl.N + 255) / 256), unsigned(splits)};
    if (T == 1) launch_gemv<1>(dl, act, grid, y, partial, stream);
    else if (T == 2) launch_gemv<2>(dl, act, grid, y, partial, stream);
    else if (T == 3) launch_gemv<3>(dl, act, grid, y, partial, stream);
    else if (T == 4) launch_gemv<4>(dl, act, grid, y, partial, stream);
    else if (T == 5) launch_gemv<5>(dl, act, grid, y, partial, stream);
    else launch_gemv<6>(dl, act, grid, y, partial, stream);
    static_assert(K3_SMALL_STEP == 6);
}

static int launch_common(const FitqDeviceLinear* dl, int use_a8, FitqDeviceActA8 act_a8,
                         const float* x_f32_rot, int T, float* y_out, int sync_after,
                         hipStream_t stream, bool fast, bool activated = false) {
    RingParams rp;
    const CodeSpec* cs = code_spec_by_id(dl->code_id);
    rp.W = cs->W; rp.V = cs->V; rp.L = cs->L; rp.kS_c = cs->kS_c;
    rp.f_bits = cs->f_bits; rp.sc = cs->sc; rp.delta = cs->delta;
    rp.family = (std::string(cs->family) == "Q2") ? 2 : (std::string(cs->family) == "Q3" ? 3 : 4);

    const float* sums = y_out;  // what the output rotation reads
    int splits = 1;
    if (use_a8 && fast && (dl->K >> 7) <= 256) {
        if (T <= K3_SMALL_STEP) {
            const int ks = gemv_splits(*dl);
            float* ks_buf = lookup_ks_ws(stream);
            if (ks > 1 && !ks_buf) return -23;  // caller must pre-bind ks_ws during loading via fitq_ks_ws_bind
            launch_gemv(*dl, act_a8, T, ks, y_out, ks_buf, stream);
            hipError_t st0 = hipGetLastError();
            if (st0 != hipSuccess) return -10;
            if (ks > 1 && dl->rot_out == 128) {
                sums = ks_buf; splits = ks;
            } else if (ks > 1) {
                const size_t plane = size_t(dl->N) * size_t(T);
                const size_t tot = plane;
                size_t threads = 256;
                size_t blocks = (tot + threads - 1) / threads;
                k_gemv_ks_reduce<<<unsigned(blocks), 256, 0, stream>>>(ks_buf, y_out, ks, plane, tot);
            }
        } else if (prefers_direct()) {
            launch_direct(*dl, act_a8, T, y_out, stream);
        } else if (T < 64) {
            dim3 grid{unsigned((dl->N + 63) / 64), unsigned((T + 31) / 32)};
            const int cid = dl->code_id;
            if (cid == 0) k_fitq_a8_wmma_lds<0, 16><<<grid, 256, 0, stream>>>(*dl, act_a8, T, y_out);
            else if (cid == 1) k_fitq_a8_wmma_lds<1, 16><<<grid, 256, 0, stream>>>(*dl, act_a8, T, y_out);
            else k_fitq_a8_wmma_lds<2, 16><<<grid, 256, 0, stream>>>(*dl, act_a8, T, y_out);
        } else {
            constexpr int SUB = FITQ_PROMPT_SUB;  // 2 * SUB tokens share one decode
            dim3 grid{unsigned((dl->N + 63) / 64), unsigned((T + 2 * SUB - 1) / (2 * SUB))};
            const int cid = dl->code_id;
            if (cid == 0) k_fitq_a8_wmma_lds<0, SUB><<<grid, 256, 0, stream>>>(*dl, act_a8, T, y_out);
            else if (cid == 1) k_fitq_a8_wmma_lds<1, SUB><<<grid, 256, 0, stream>>>(*dl, act_a8, T, y_out);
            else k_fitq_a8_wmma_lds<2, SUB><<<grid, 256, 0, stream>>>(*dl, act_a8, T, y_out);
        }
    } else {
        dim3 grid(unsigned(dl->N / 16), unsigned(T));
        k_fitq_linear_gemm_ref<<<grid, 256, 0, stream>>>(*dl, rp, use_a8 ? 1 : 0, act_a8, x_f32_rot, y_out);
    }
    hipError_t st = hipGetLastError();
    if (st != hipSuccess) return -10;
    if (dl->rot_out == 128) {
        int nblocks = T * (dl->N / 128);
        k_out_hadamard128_warp<<<dim3(unsigned((nblocks + 7) / 8)), 256, 0, stream>>>(sums, splits, y_out, dl->N, dl->s_out_pm1, dl->s_out_bits, nblocks, activated);
        st = hipGetLastError();
        if (st != hipSuccess) return -11;
    }
    if (sync_after) {
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) return -12;
    }
    return 0;
}

}  // namespace

extern "C" int fitq_linear_launch(const FitqDeviceLinear* dl, int use_a8, FitqDeviceActA8 act_a8,
                                  const float* x_f32_rot, int T, float* y_out, int sync_after, hipStream_t stream) {
    if (!dl || !dl->streams || !dl->s_row || !y_out || T <= 0) return -1;
    if (dl->N <= 0 || (dl->N % 16) != 0 || dl->K <= 0 || (dl->K % 128) != 0) return -2;
    if (dl->code_id < 0 || dl->code_id > 2) return -3;
    if (dl->rot_out > 1 && (dl->rot_out != 128 || (dl->N % 128) != 0)) return -4;
    return launch_common(dl, use_a8, act_a8, x_f32_rot, T, y_out, sync_after, stream, true);
}

extern "C" int fitq_linear_launch_activated(const FitqDeviceLinear* dl, FitqDeviceActA8 act_a8, int T, float* y_out, hipStream_t stream) {
    if (!dl || !dl->streams || !dl->s_row || !y_out || T <= 0) return -1;
    if (dl->N <= 0 || (dl->N % 128) != 0 || dl->K <= 0 || (dl->K % 128) != 0) return -2;
    if (dl->code_id < 0 || dl->code_id > 2) return -3;
    if (dl->rot_out != 128) return -4;
    return launch_common(dl, 1, act_a8, nullptr, T, y_out, 0, stream, true, true);
}

extern "C" int fitq_linear_launch_fan(const FitqDeviceLinear* const* dls, float* const* ys, int n, FitqDeviceActA8 act_a8, int T, hipStream_t stream) {
    if (n < 2 || n > K3_MAX_FAN || T < 1 || T > K3_SMALL_STEP) return 1;
    for (int i = 0; i < n; ++i) {
        const FitqDeviceLinear& dl = *dls[i];
        if (dl.rot_out != 128 || dl.N % 128 || dl.K != dls[0]->K || dl.K % 128 || (dl.K >> 7) > 256 || dl.code_id < 0 || dl.code_id > 2 || !dl.streams || !dl.s_row) return 1;
    }
    float* partial = lookup_ks_ws(stream);
    if (!partial) return -23;
    OutputFan fan{};
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        const FitqDeviceLinear& dl = *dls[i];
        const int splits = gemv_splits(dl);
        launch_gemv(dl, act_a8, T, splits, ys[i], partial, stream);
        fan.part[i] = {splits > 1 ? partial : ys[i], ys[i], dl.s_out_pm1, dl.s_out_bits, splits, dl.N, T * (dl.N / 128)};
        blocks += fan.part[i].blocks;
        if (splits > 1) partial += size_t(dl.N) * T * splits;
    }
    k_out_hadamard128_fan<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(fan, n);
    return hipGetLastError() == hipSuccess ? 0 : -10;
}

// Reference (original slow kernel) for verification only.
extern "C" int fitq_linear_launch_ref(const FitqDeviceLinear* dl, int use_a8, FitqDeviceActA8 act_a8,
                                      const float* x_f32_rot, int T, float* y_out, int sync_after, hipStream_t stream) {
    if (!dl || !dl->streams || !dl->s_row || !y_out || T <= 0) return -1;
    if (dl->N <= 0 || (dl->N % 16) != 0 || dl->K <= 0 || (dl->K % 128) != 0) return -2;
    return launch_common(dl, use_a8, act_a8, x_f32_rot, T, y_out, sync_after, stream, false);
}

}  // namespace fitq
