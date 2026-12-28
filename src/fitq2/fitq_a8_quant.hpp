// A8 block quantisation of one value: q16 = rint(v / (peak / 32512)) in double, clamped, then (q16 + 128) >> 8.
// The 8-bit code only changes where v * 127 / peak + 0.501953125 crosses an integer. Single precision decides
// everything away from those points with the same result; values close to one use the double formula.
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>

namespace fitq {

__host__ __device__ inline double a8_scale(float peak) { return peak > 0.0f ? double(peak) / 32512.0 : 1.0; }

__host__ __device__ inline int a8_code_exact(float v, float peak) {
    int q16 = int(rint(double(v) / a8_scale(peak)));
    if (q16 > 32512) q16 = 32512;
    if (q16 < -32512) q16 = -32512;
    return (q16 + 128) >> 8;
}

// inv = 127.0f / peak. Error of y is below 3e-5; NaN and infinity (peak zero or tiny) take the exact path.
__host__ __device__ inline int a8_code(float v, float peak, float inv) {
    const float y = v * inv + 0.501953125f;
    const float lo = floorf(y), frac = y - lo;
    if (frac > 1e-4f && frac < 1.0f - 1e-4f) return int(lo);
    return a8_code_exact(v, peak);
}

}  // namespace fitq
