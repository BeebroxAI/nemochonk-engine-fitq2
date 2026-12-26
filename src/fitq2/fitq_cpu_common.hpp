#pragma once
// Shared host-side helpers for K1-K4 (lead integration header — links only against fitq_loader/hadamard/linear/experts).
#include "fitq_common.hpp"
#include "fitq_ring_core.hpp"
#include <cstdio>
#include <stdexcept>

namespace fitq {

inline RingParams ring_params_for(const CodeSpec& cs) {
    RingParams rp;
    rp.W = cs.W; rp.V = cs.V; rp.L = cs.L; rp.kS_c = cs.kS_c;
    rp.f_bits = cs.f_bits; rp.sc = cs.sc; rp.delta = cs.delta;
    rp.family = (std::string(cs.family) == "Q2") ? 2 : (std::string(cs.family) == "Q3" ? 3 : 4);
    return rp;
}
inline RingParams ring_params_for_code_id(int code_id) {
    const CodeSpec* cs = code_spec_by_id(code_id);
    if (!cs) throw std::runtime_error("unknown code_id " + std::to_string(code_id));
    return ring_params_for(*cs);
}

inline bool check_ring_pad_bits_cpu(const uint32_t* words, int nvals, const CodeSpec& cs) {
    return check_ring_pad_bits_dev(words, nvals, ring_params_for(cs));
}

// Golden file reader matching make_goldens.py byte-sequential layout.
struct GoldenPack {
    int code_id = 0, N = 0, K = 0, W = 0, rot_in = 128, rot_out = 1;
    float unit = 0, centre = 0;
    std::vector<uint32_t> streams;       // [kt_n, nt_sub, W]
    std::vector<float> s_row, s_in, s_out, x_orig, x_rot;
    std::vector<uint8_t> q_mat, sign_in_raw, out_signs_packed;
    std::vector<double> y_unrot, y_chain, y_a8;
    std::vector<int8_t> q8;
    std::vector<float> sx, cb8;
};

inline std::vector<uint8_t> read_whole_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b((size_t(sz)));
    if (sz > 0 && std::fread(b.data(), 1, size_t(sz), f) != size_t(sz)) {
        std::fclose(f);
        throw std::runtime_error("short read on " + path);
    }
    std::fclose(f);
    return b;
}

template <typename T>
inline std::vector<T> unpack_vec(const uint8_t*& p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return {};
}

template <typename T>
inline void read_arr(const uint8_t*& p, std::vector<T>& dst, size_t n) {
    dst.resize(n);
    if (n) std::memcpy(dst.data(), p, n * sizeof(T));
    p += n * sizeof(T);
}

inline GoldenPack load_golden_pack(const std::string& path) {
    auto bytes = read_whole_file(path);
    const uint8_t* p = bytes.data();
    const uint8_t* end = p + bytes.size();
    if (end - p < 36 || std::memcmp(p, "FQG1", 4) != 0) throw std::runtime_error("bad golden magic in " + path);
    p += 4;
    int hdr[6];
    std::memcpy(hdr, p, 24); p += 24;
    GoldenPack g;
    g.code_id = hdr[0]; g.N = hdr[1]; g.K = hdr[2]; g.W = hdr[3]; g.rot_in = hdr[4]; g.rot_out = hdr[5];
    std::memcpy(&g.unit, p, 4); p += 4;
    std::memcpy(&g.centre, p, 4); p += 4;
    read_arr<uint32_t>(p, g.streams, size_t(g.K / 16) * size_t(g.N / 16) * size_t(g.W));
    read_arr<float>(p, g.s_row, size_t(g.N));
    read_arr<uint8_t>(p, g.q_mat, size_t(g.N) * size_t(g.K));
    read_arr<float>(p, g.s_in, size_t(g.K));
    read_arr<float>(p, g.s_out, size_t(g.N));
    read_arr<uint8_t>(p, g.sign_in_raw, size_t(g.K / 8));
    read_arr<uint8_t>(p, g.out_signs_packed, size_t(g.N / 8));
    read_arr<float>(p, g.x_orig, size_t(g.K));
    read_arr<float>(p, g.x_rot, size_t(g.K));
    read_arr<double>(p, g.y_unrot, size_t(g.N));
    read_arr<double>(p, g.y_chain, size_t(g.N));
    read_arr<int8_t>(p, g.q8, size_t(g.K));
    read_arr<float>(p, g.sx, size_t(g.K / 128));
    read_arr<float>(p, g.cb8, size_t(g.K / 128));
    read_arr<double>(p, g.y_a8, size_t(g.N));
    if (p != end) throw std::runtime_error("golden trailing/missing bytes in " + path + ": off=" + std::to_string(p - bytes.data()) + " len=" + std::to_string(bytes.size()));
    return g;
}

inline double rel_l2_f64(const std::vector<double>& a, const std::vector<double>& r) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - r[i]; num += d * d; den += r[i] * r[i]; }
    return den > 0 ? std::sqrt(num / den) : (num > 0 ? 1e9 : 0.0);
}
inline double row_rel_l2_1token(const std::vector<double>& a, const std::vector<double>& r) {
    return rel_l2_f64(a, r);
}
// Max per-token row relative L2 over T tokens of width N (vectors laid out [T, N]).
inline double max_row_rel_l2(const double* a, const double* r, int T, int N) {
    double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        double num = 0.0, den = 0.0;
        for (int n = 0; n < N; ++n) { double d = a[t * N + n] - r[t * N + n]; num += d * d; den += r[t * N + n] * r[t * N + n]; }
        double rr = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1e9 : 0.0);
        if (rr > worst) worst = rr;
    }
    return worst;
}

}  // namespace fitq
