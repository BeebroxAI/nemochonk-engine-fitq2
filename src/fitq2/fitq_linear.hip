// K3: Non-expert FITQ linear kernels (fq5, fq6, also fq3p5) and host reference functions.
// GPU kernels are cross-compiled only during Phase 0; host CPU reference paths run in tests.
#include "fitq_linear.hpp"
#include "fitq_ring_core.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace fitq {
namespace lin_test {

// Direct integer sum helper (for zero-mismatch verification of dot4 accumulation).
static int32_t int_block_dot_direct(const uint8_t* q, const int8_t* x8) {
    int32_t s = 0;
    for (int i = 0; i < 128; ++i) s += int32_t(q[i]) * int32_t(x8[i]);
    return s;
}

}  // namespace lin_test
}  // namespace fitq

// Host-side reference routines (compiled into host+device pass by hipcc; pure CPU logic).
namespace fitq {
namespace lin_test {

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
            double base_w = double(lp.unit) * double(lp.s_row[r]);
            for (int k = 0; k < K; ++k) s += ((double(qr[k]) - double(lp.centre)) * double(lp.unit)) * double(lp.s_row[r]) * double(xt[k]);
            (void)base_w;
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
                // dot4-accumulated int32 sum vs direct int32 sum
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

__global__ __launch_bounds__(256) void k_fitq_linear_gemm(FitqDeviceLinear dl, RingParams rp, int use_a8,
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

__global__ __launch_bounds__(128) void k_out_hadamard128_inplace(float* __restrict__ y, int N, const float* __restrict__ s_out_pm1, const uint8_t* __restrict__ s_out_bits) {
    const int nb = N >> 7;
    const int tok = blockIdx.x / nb;
    const int grp = blockIdx.x % nb;
    const int tid = threadIdx.x;
    const size_t base = size_t(tok) * N + size_t(grp) * 128;
    __shared__ float a[128], b[128];
    a[tid] = y[base + tid];
    __syncthreads();
    float* src = a; float* dst = b;
    for (int w = 1; w < 128; w <<= 1) {
        int pair = tid / (2 * w), idx = tid % (2 * w);
        if (idx < w) dst[pair * 2 * w + idx] = src[pair * 2 * w + idx] + src[pair * 2 * w + idx + w];
        else { int low = pair * 2 * w + (idx - w); dst[pair * 2 * w + idx] = src[low] - src[low + w]; }
        __syncthreads();
        float* tmp = src; src = dst; dst = tmp;
        __syncthreads();
    }
    float v = src[tid] / sqrtf(128.0f);
    if (s_out_bits) { size_t ri = size_t(grp) * 128 + tid; uint8_t b = s_out_bits[ri >> 3]; if ((b >> (tid & 7)) & 1u) v = -v; }
    else if (s_out_pm1) v *= s_out_pm1[size_t(grp) * 128 + tid];
    y[base + tid] = v;
}

}  // namespace

extern "C" int fitq_linear_launch(const FitqDeviceLinear* dl, int use_a8, FitqDeviceActA8 act_a8,
                                  const float* x_f32_rot, int T, float* y_out, int sync_after, hipStream_t stream) {
    if (!dl || !dl->streams || !dl->s_row || !y_out || T <= 0) return -1;
    if (dl->N <= 0 || (dl->N % 16) != 0 || dl->K <= 0 || (dl->K % 128) != 0) return -2;
    if (dl->code_id < 0 || dl->code_id > 2) return -3;
    if (dl->rot_out > 1 && (dl->rot_out != 128 || (dl->N % 128) != 0)) return -4;
    RingParams rp;
    const CodeSpec* cs = code_spec_by_id(dl->code_id);
    rp.W = cs->W; rp.V = cs->V; rp.L = cs->L; rp.kS_c = cs->kS_c;
    rp.f_bits = cs->f_bits; rp.sc = cs->sc; rp.delta = cs->delta;
    rp.family = (std::string(cs->family) == "Q2") ? 2 : (std::string(cs->family) == "Q3" ? 3 : 4);
    dim3 grid(unsigned(dl->N / 16), unsigned(T));
    k_fitq_linear_gemm<<<grid, 256, 0, stream>>>(*dl, rp, use_a8 ? 1 : 0, act_a8, x_f32_rot, y_out);
    hipError_t st = hipGetLastError();
    if (st != hipSuccess) return -10;
    if (dl->rot_out == 128) {
        k_out_hadamard128_inplace<<<size_t(T) * size_t(dl->N / 128), 128, 0, stream>>>(y_out, dl->N, dl->s_out_pm1, dl->s_out_bits);
        st = hipGetLastError();
        if (st != hipSuccess) return -11;
    }
    if (sync_after) {
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) return -12;
    }
    return 0;
}

}  // namespace fitq
