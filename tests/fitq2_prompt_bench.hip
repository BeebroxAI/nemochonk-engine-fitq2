// Prompt trunk kernel: time and agreement with the reference kernel, on random weights of the real trunk shapes.
#include "fitq_common.hpp"
#include "fitq_runtime_budget.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace fitq;
extern "C" int fitq_linear_launch_ref(const FitqDeviceLinear*, int, FitqDeviceActA8, const float*, int, float*, int, hipStream_t);
#define CK(x) do { if ((x) != hipSuccess) { std::fprintf(stderr, "HIP error line %d\n", __LINE__); std::exit(2); } } while (0)

template <class V> auto upload(const V& v) {
    typename V::value_type* p;
    CK(hipMalloc(&p, v.size() * sizeof(v[0])));
    CK(hipMemcpy(p, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice));
    return p;
}

int main() {
    struct Shape { int K, N, count; };  // R9700-0 trunk, all fq5; count = matrices per step
    const Shape shapes[] = {{5632, 15360, 40}, {5632, 7680, 40}, {5632, 5120, 40}, {5632, 2560, 40}, {2560, 5632, 40}, {5632, 7168, 36},
                            {7168, 5632, 36}, {5632, 22528, 4}, {22528, 5632, 4}, {5632, 8192, 12}, {8192, 5632, 12}, {5632, 256, 24}, {1024, 5632, 12}};
    const int TS[] = {16, 32, 64, 128, 200, 256};
    hipStream_t stream;
    CK(hipStreamCreate(&stream));
    const size_t scratch = k3_ks_ws_bytes() / 4, guard = 4096;
    std::vector<float> canary(scratch + guard, 12345.f);
    float* ks = upload(canary);
    if (fitq_ks_ws_bind(0, stream, ks)) return 3;
    std::mt19937 rng(7);
    double total[257] = {}, worst = 0;
    for (const Shape& s : shapes) {
        std::vector<uint32_t> w(size_t(s.K / 16) * (s.N / 16) * 40);
        for (auto& x : w) x = rng();
        std::vector<float> row(s.N), sx(256 * s.K / 128), cb(sx.size());
        std::vector<int8_t> q(size_t(256) * s.K);
        for (auto& x : row) x = 0.5f + (rng() % 1000) / 1000.f;
        for (auto& x : q) x = int8_t(int(rng() % 255) - 127);
        for (size_t b = 0; b < sx.size(); ++b) {
            sx[b] = 0.001f + (rng() % 1000) * 1e-5f;
            int sum = 0;
            for (int i = 0; i < 128; ++i) sum += q[b * 128 + i];
            cb[b] = sx[b] * sum;
        }
        FitqDeviceLinear dl{};
        dl.streams = upload(w); dl.s_row = upload(row);
        dl.N = s.N; dl.K = s.K; dl.W = 40; dl.code_id = 1; dl.rot_in = 128; dl.rot_out = 1; dl.unit = 0.033f; dl.centre = 114.5f;
        FitqDeviceActA8 act{upload(q), upload(sx), upload(cb)};
        std::vector<float> a(size_t(256) * s.N), b(a.size());
        float *ya = upload(a), *yb = upload(b);
        std::printf("K %5d N %5d", s.K, s.N);
        for (int T : TS) {
            std::vector<double> us;
            for (int r = 0; r < 9; ++r) {
                CK(hipStreamSynchronize(stream));
                auto t = std::chrono::steady_clock::now();
                for (int i = 0; i < 2; ++i) if (fitq_linear_launch(&dl, 1, act, nullptr, T, ya, 0, stream)) return 4;
                CK(hipStreamSynchronize(stream));
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 2);
            }
            std::nth_element(us.begin(), us.begin() + 4, us.end());
            if (fitq_linear_launch_ref(&dl, 1, act, nullptr, T, yb, 1, stream)) return 5;
            CK(hipMemcpy(a.data(), ya, size_t(T) * s.N * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(b.data(), yb, size_t(T) * s.N * 4, hipMemcpyDeviceToHost));
            double num = 0, den = 0;
            for (size_t i = 0; i < size_t(T) * s.N; ++i) num += (double(a[i]) - b[i]) * (double(a[i]) - b[i]), den += double(b[i]) * b[i];
            if (!(den > 0)) return 6;
            worst = std::max(worst, std::sqrt(num / den));
            total[T] += us[4] * s.count / 1000;
            std::printf(" | T%d %7.1f us", T, us[4]);
        }
        std::printf("\n");
        for (const void* p : {(const void*)dl.streams, (const void*)dl.s_row, (const void*)act.q8, (const void*)act.sx, (const void*)act.cb8, (const void*)ya, (const void*)yb}) CK(hipFree(const_cast<void*>(p)));
    }
    std::vector<float> end(guard);
    CK(hipMemcpy(end.data(), ks + scratch, guard * 4, hipMemcpyDeviceToHost));
    const bool clean = std::all_of(end.begin(), end.end(), [](float x) { return x == 12345.f; });
    std::printf("TRUNK ms per step");
    for (int T : TS) std::printf(" | T%d %.2f", T, total[T]);
    std::printf("\nworst relative L2 against reference %.3g, scratch overrun %s\n", worst, clean ? "none" : "YES");
    return clean && worst < 1e-5 ? 0 : 1;
}
