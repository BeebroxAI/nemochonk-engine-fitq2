// K2: A8 block-128 activation quantization and grouped Hadamard (CPU host functions).
#include "fitq_common.hpp"

#include <algorithm>
#include <cmath>

namespace fitq {

void fwht_f64_cpu(double* x, int n, int block) {
    if (block <= 0 || n % block != 0) return;
    for (int off = 0; off < n; off += block) {
        for (int h = 1; h < block; h <<= 1) {
            for (int i = 0; i < block; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    double a = x[off + i + j], c = x[off + i + j + h];
                    x[off + i + j] = a + c;
                    x[off + i + j + h] = a - c;
                }
            }
        }
        double norm = std::sqrt(double(block));  // exact _fwht: y / math.sqrt(b)
        for (int j = 0; j < block; ++j) x[off + j] /= norm;
    }
}

void fwht_f32_cpu(float* x, int n, int block) {
    std::vector<double> tmp(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) tmp[i] = double(x[i]);
    fwht_f64_cpu(tmp.data(), n, block);
    for (int i = 0; i < n; ++i) x[i] = float(tmp[i]);
}

void a8_quant_128_cpu(const float* x_rot, int K, int8_t* q8_out, float* sx_out, float* cb8_out) {
    const int nb = K / 128;
    for (int b = 0; b < nb; ++b) {
        const float* blk = x_rot + b * 128;
        float peak = 0.0f;
        for (int i = 0; i < 128; ++i) peak = std::max(peak, std::fabs(blk[i]));
        double s = (peak > 0.0f) ? (double(peak) / 32512.0) : 1.0;
        long long sum_q8 = 0;
        for (int i = 0; i < 128; ++i) {
            double qd = std::rint(double(blk[i]) / s);
            long long q16 = (long long)qd;
            if (q16 > 32512LL) q16 = 32512LL;
            if (q16 < -32512LL) q16 = -32512LL;
            int q8v = int((q16 + 128LL) >> 8);
            q8_out[b * 128 + i] = (int8_t)q8v;
            sum_q8 += (long long)q8v;
        }
        float sx = float(s * 256.0);
        sx_out[b] = sx;
        if (cb8_out) cb8_out[b] = float(sx * float(sum_q8));
    }
}

void input_rotate_f32_cpu(const float* x, int K, int rot_in, const float* s_in_pm1, float* x_rot_out) {
    if (rot_in <= 1) {
        for (int i = 0; i < K; ++i) x_rot_out[i] = x[i];
        return;
    }
    std::vector<double> tmp(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) tmp[i] = double(x[i]) * double(s_in_pm1 ? s_in_pm1[i] : 1.0f);
    fwht_f64_cpu(tmp.data(), K, rot_in);
    for (int i = 0; i < K; ++i) x_rot_out[i] = float(tmp[i]);
}

void output_unrotate_f32_cpu(float* y_pre, int N, int rot_out, const float* s_out_pm1) {
    if (rot_out <= 1) return;
    std::vector<double> tmp(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) tmp[i] = double(y_pre[i]);
    fwht_f64_cpu(tmp.data(), N, rot_out);
    for (int i = 0; i < N; ++i) y_pre[i] = float(tmp[i] * double(s_out_pm1 ? s_out_pm1[i] : 1.0f));
}

void unpack_signs_pm1_cpu(const uint8_t* raw, int n, float* out_pm1) {
    for (int b = 0; b < n; ++b) {
        uint32_t bit = (raw[b >> 3] >> (b & 7)) & 1u;
        out_pm1[b] = bit ? -1.0f : 1.0f;
    }
}

}  // namespace fitq
