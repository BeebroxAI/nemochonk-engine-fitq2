#pragma once
// Exact C++/HIP port of fitq_codec ring decode (Python reference decoder of https://github.com/Morrowmake/fitq).
// Pure integer bit math, header-only __host__ __device__ — no HIP runtime calls inside.
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define FITQ_HD __host__ __device__
#else
#define FITQ_HD
#endif

namespace fitq {

struct RingParams {
    int W;       // words per ring (28, 40, 48)
    int V;       // values per step (4)
    int L;       // coarse state bits (24 or 32)
    int kS_c;    // coarse bits per step (6 or 8)
    int f_bits;  // fine bits (2, 3, 4)
    int sc;      // scale multiplier (1, 4, 3)
    int delta;   // additive fine multiplier (4, 7, 4)
    int family;  // 2=Q2, 3=Q3, 4=Q4 (0 = SYAV if ever needed)
};

constexpr uint32_t FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constexpr uint32_t FITQ_SYA_K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

FITQ_HD inline void ring_word_counts(int ns, const RingParams& rp, int& wc, int& wf) {
    wc = (ns * rp.kS_c + 31) / 32;
    switch (rp.f_bits) {
        case 0: wf = 0; break;
        case 1: wf = (ns + 7) / 8; break;
        case 2: wf = ns / 4; break;
        case 3: wf = (3 * ns + 7) / 8; break;
        case 4: wf = ns / 2; break;
        default: wf = 0; break;
    }
}

// Extract MSB-first L-bit tail-biting window at step t from big-endian bit stream of `words` (W_c words).
FITQ_HD inline uint32_t extract_window_one(const uint32_t* words, int nw, int kS, int L, int ns, int t) {
    const int B = ns * kS;
    int s0 = ((t + 1) * kS - L) % B;
    if (s0 < 0) s0 += B;
    if (B == 32 * nw) {
        int j = s0 / 32;
        int off = s0 % 32;
        uint32_t wj = words[j % nw];
        uint32_t wj1 = words[(j + 1) % nw];
        uint64_t comb = (uint64_t(wj) << 32) | uint64_t(wj1);
        uint64_t mask = (L == 32) ? 0xFFFFFFFFull : ((uint64_t(1) << L) - 1);
        return uint32_t((comb >> (64 - off - L)) & mask);
    }
    // General bit-by-bit MSB-first fallback (big-endian bit order per uint32 word).
    uint32_t acc = 0;
    for (int i = 0; i < L; ++i) {
        int pos = (s0 + i) % B;
        int byte = pos >> 3;
        int bit_in_byte = pos & 7;
        uint32_t w = words[(byte >> 2) % nw];
        int lane = byte & 3;  // 0 = bits 31..24 (MSB-first byte of big-endian uint32)
        uint8_t bval = uint8_t((w >> (24 - 8 * lane)) & 0xFFu);
        uint32_t bit = (bval >> (7 - bit_in_byte)) & 1u;
        acc = (acc << 1) | bit;
    }
    return acc;
}

FITQ_HD inline uint32_t extract_fine_one(const uint32_t* wf, int ns, int f_bits, int t) {
    (void)ns;
    switch (f_bits) {
        case 1: return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
        case 2: return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
        case 4: return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        case 3: {
            int g = t >> 3, s = t & 7;
            switch (s) {
                case 0: return wf[3 * g] & 0x07070707u;
                case 1: return (wf[3 * g] >> 3) & 0x07070707u;
                case 2: return wf[3 * g + 1] & 0x07070707u;
                case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
                case 4: return wf[3 * g + 2] & 0x07070707u;
                case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
                case 6: return ((wf[3 * g] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
                default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
            }
        }
        default: return 0;
    }
}

// Decode one ring of `nvals` values (nvals = ns*V, W words) into q_out[nvals] uint8.
FITQ_HD inline bool decode_one_ring(const uint32_t* words, int nvals, const RingParams& rp, uint8_t* q_out) {
    int ns = nvals / rp.V;
    if (ns * rp.V != nvals || ns <= 0) return false;
    int wc = 0, wf = 0;
    ring_word_counts(ns, rp, wc, wf);
    const uint32_t* w_c = words;
    const uint32_t* w_f = words + wc;
    for (int t = 0; t < ns; ++t) {
        uint32_t state = extract_window_one(w_c, wc, rp.kS_c, rp.L, ns, t);
        uint32_t f = (rp.f_bits > 0) ? extract_fine_one(w_f, ns, rp.f_bits, t) : 0u;
        if (rp.family == 0) {
            uint32_t r1 = state * FITQ_SYA_K[t & 3];
            uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
            for (int v = 0; v < 4 && v < rp.V; ++v)
                q_out[t * rp.V + v] = uint8_t((r >> (8 * v)) & 0xFFu);
        } else {
            uint32_t A = state * FITQ_K0[t & 3];
            uint32_t B_ = state * FITQ_K1[t & 3];
            int nq = rp.V / 4;
            for (int qi = 0; qi < nq; ++qi) {
                uint32_t cw = 0;
                if (rp.family == 2) {  // Q2
                    uint32_t X = (qi == 0) ? A : B_;
                    cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
                } else if (rp.family == 3) {  // Q3
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B_ & 0x0F0F0F0Fu);
                } else if (rp.family == 4) {  // Q4
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B_ - 15u * ((B_ >> 4) & 0x0F0F0F0Fu));
                } else {
                    return false;
                }
                for (int e = 0; e < 4; ++e) {
                    int v = 4 * qi + e;
                    uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                    uint32_t val = cv;
                    if (rp.f_bits > 0) {
                        uint32_t fv = (f >> (8 * e)) & 0xFFu;
                        val = uint32_t(rp.sc) * cv + uint32_t(rp.delta) * fv;
                    }
                    q_out[t * rp.V + v] = uint8_t(val & 0xFFu);
                }
            }
        }
    }
    return true;
}

// check_ring_pad_bits from fitq_codec.py (words length = wc + wf = W).
FITQ_HD inline bool check_ring_pad_bits_dev(const uint32_t* words, int nvals, const RingParams& rp) {
    if (nvals <= 0 || nvals > 256 || (nvals & 31)) return false;
    if (rp.V == 16 && (nvals % 64)) return false;
    int ns = nvals / rp.V;
    if (ns * rp.kS_c < rp.L || (ns % 4)) return false;
    int wc = 0, wf = 0;
    ring_word_counts(ns, rp, wc, wf);
    if (wc + wf != rp.W) return false;
    int cpad = 32 * wc - ns * rp.kS_c;
    if (cpad > 0 && cpad < 32 && (words[wc - 1] & ((1u << cpad) - 1u))) return false;
    if (rp.f_bits == 1 && (ns % 8) == 4) {
        if (words[wc + wf - 1] & 0xF0F0F0F0u) return false;
    } else if (rp.f_bits == 3 && (ns % 8) == 4) {
        if ((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0C0C0u) return false;
    }
    return true;
}

}  // namespace fitq
