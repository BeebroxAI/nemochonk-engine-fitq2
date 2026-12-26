#pragma once
#include "fitq_common.hpp"

namespace fitq {
namespace lin_test {

// Exact integer dot of 4 uint8 codes and 4 int8 activations packed little-endian in two uint32 words.
__host__ __device__ inline int32_t dot4_u8s8(uint32_t q4, uint32_t x4) {
    int32_t s = 0;
    for (int j = 0; j < 4; ++j) {
        int32_t q = int32_t((q4 >> (8 * j)) & 0xFFu);
        int32_t x = int32_t((int8_t)((x4 >> (8 * j)) & 0xFFu));
        s += q * x;
    }
    return s;
}

bool decode_q_matrix_local(const LoadedPacked& lp, std::vector<uint8_t>& q_out);
void linear_fp32_cpu(const LoadedPacked& lp, const std::vector<uint8_t>& q_mat, const float* x_rot, int T,
                     std::vector<double>& y_out, long long* int32_mismatch_counter);
void linear_a8_cpu(const LoadedPacked& lp, const std::vector<uint8_t>& q_mat, const int8_t* q8, const float* sx, const float* cb8, int T,
                   std::vector<double>& y_out, long long* int32_mismatches);

}  // namespace lin_test
}  // namespace fitq
