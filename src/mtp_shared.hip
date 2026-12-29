#pragma once
// The drafter for generation steps: 8-bit weights, each matrix read once for the rows of all chats.
// Prompts keep the BF16 kernels of mtp.hip for the three matrices they use.
#include "mtp.hip"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace model {
// Signed 8-bit weights with one scale per output. `apart`, if any, holds the weight of input `apart_from` + r of output r,
// which is far larger than the others of mtp_linear and would spoil their scale; its 8-bit value is 0.
struct Packed {
    const int8_t* w = nullptr;
    const float *scales = nullptr, *apart = nullptr;
    int rows = 0, cols = 0, apart_from = 0;
};
constexpr int DRAFT_CHATS = 2, DRAFT_ROWS = 6;  // rows of a generation step of all chats
struct RowList { int at[DRAFT_ROWS]; };

// One wave per output. Input t is row from.at[t] of x, output t row to.at[t] of y. A row's bits do not depend on the others.
// `cols` is a multiple of 128.
template <int T>
__global__ __launch_bounds__(32) void dense_packed(Packed m, const float* x, RowList from, float* y, RowList to, bool activate) {
    const int r = blockIdx.x;
    auto words = reinterpret_cast<const int32_t*>(m.w + size_t(r) * m.cols);
    const float4* in[T];
    float sum[T] = {};
    #pragma unroll
    for (int t = 0; t < T; ++t) in[t] = reinterpret_cast<const float4*>(x + size_t(from.at[t]) * m.cols);
    for (int i = threadIdx.x; i < m.cols / 4; i += 32) {
        const int32_t four = words[i];
        const float a = float(four << 24 >> 24), b = float(four << 16 >> 24), c = float(four << 8 >> 24), d = float(four >> 24);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 v = in[t][i];
            sum[t] = fmaf(d, v.w, fmaf(c, v.z, fmaf(b, v.y, fmaf(a, v.x, sum[t]))));
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int offset = 16; offset; offset >>= 1) sum[t] += __shfl_down(sum[t], offset);
        if (threadIdx.x) continue;
        float value = sum[t] * m.scales[r];
        if (m.apart) value = fmaf(m.apart[r], reinterpret_cast<const float*>(in[t])[m.apart_from + r], value);
        y[size_t(to.at[t]) * m.rows + r] = activate ? relu2(bf16(value)) : bf16(value);
    }
}
template <int T = DRAFT_ROWS>
inline void launch_packed(hipStream_t stream, int count, const Packed& m, const float* x, const RowList& from, float* y, const RowList& to, bool activate = false) {
    if (count == T) dense_packed<T><<<m.rows, 32, 0, stream>>>(m, x, from, y, to, activate);
    else if constexpr (T > 1) launch_packed<T - 1>(stream, count, m, x, from, y, to, activate);
}

// The 8-bit form of a BF16 matrix: per output the scale of least squared error among 16.
struct PackedHost { std::vector<int8_t> w; std::vector<float> scales, apart; };
inline PackedHost pack_weights(const std::vector<uint16_t>& bf, int rows, int cols, int apart_from = -1) {
    PackedHost p{std::vector<int8_t>(size_t(rows) * cols), std::vector<float>(rows), std::vector<float>(apart_from < 0 ? 0 : rows)};
    const int workers = 16;
    std::vector<std::thread> threads;
    for (int k = 0; k < workers; ++k) threads.emplace_back([&, k] {
        std::vector<float> v(cols);
        for (int r = rows * k / workers; r < rows * (k + 1) / workers; ++r) {
            for (int c = 0; c < cols; ++c) v[c] = std::bit_cast<float>(uint32_t(bf[size_t(r) * cols + c]) << 16);
            if (apart_from >= 0) p.apart[r] = std::exchange(v[apart_from + r], 0.0f);
            float top = 0;
            for (float x : v) top = std::max(top, std::abs(x));
            if (!(top > 0)) { p.scales[r] = 0; continue; }
            double least = INFINITY;
            for (int j = 0; j < 16; ++j) {
                const float scale = top / 127 * (1 - 0.04f * j);
                double error = 0;
                for (float x : v) {
                    const double e = std::clamp(std::nearbyint(x / scale), -127.0f, 127.0f) * scale - x;
                    error += e * e;
                }
                if (error < least) least = error, p.scales[r] = scale;
            }
            for (int c = 0; c < cols; ++c) p.w[size_t(r) * cols + c] = int8_t(std::clamp(std::nearbyint(v[c] / p.scales[r]), -127.0f, 127.0f));
        }
    });
    for (std::thread& t : threads) t.join();
    return p;
}

// The packed matrices and the scratch that a round of drafts needs per chat.
struct SharedDrafter {
    Packed linear, wq, wk, wv, wo, down, up, w1, w2;
    float *query, *attention, *update, *latent, *shared_hidden, *shared;  // DRAFT_CHATS rows each
    // The experts in FITQ2, null if they are in EXL3. They run on R9700-0's expert queue, whose scratch they use; it is idle between steps.
    const fitq::FitqDeviceExpertPair* fitq_experts = nullptr;
    int fitq_code = 0;
    hipStream_t expert_stream = nullptr;
    hipEvent_t routed = nullptr, experts_done = nullptr;
};
// One chat's part of a round: `count` rows from `row` on, whose first has position `first`. `d` has this chat's cache, and
// tables, ids and expert buffers that no other part of the round uses.
struct DraftPart { const Drafter* d; int row, count, first; };

// draft_rows for all parts of a step. Computes the `total` rows from 0 on, of which some may belong to no part.
inline void draft_rows_shared(const SharedDrafter& s, const DraftPart* parts, int n, int total, hipStream_t stream, const uint16_t* embeddings, const float* hidden) {
    const Drafter& d = *parts[0].d;
    RowList all, values;
    for (int t = 0; t < DRAFT_ROWS; ++t) all.at[t] = t, values.at[t] = total + t;
    draft_input<<<dim3(total, 2), 256, 0, stream>>>(embeddings, hidden, d.norm_e, d.norm_h, d.input);
    launch_packed(stream, total, s.linear, d.input, all, d.x, all);
    rms_norm<<<total, 256, 0, stream>>>(d.x, d.attention_norm, d.normed, H);
    launch_packed(stream, total, s.wk, d.normed, all, d.keys_values, all);
    launch_packed(stream, total, s.wv, d.normed, all, d.keys_values, values);
    for (int i = 0; i < n; ++i)
        cache_kv<<<dim3(parts[i].count, 2), 256, 0, stream>>>(d.keys_values + parts[i].row * KV, total, parts[i].d->kv, parts[i].d->kv_scales, parts[i].first, d.cached);
}
// draft_last for all parts: part i's hidden state goes to row i of `hidden`.
inline void draft_last_shared(const SharedDrafter& s, const DraftPart* parts, int n, hipStream_t stream, const engine::Exl3Scratch& scratch, float* hidden) {
    const Drafter& d = *parts[0].d;
    RowList last{}, slot{};
    for (int i = 0; i < n; ++i) last.at[i] = parts[i].row + parts[i].count - 1, slot.at[i] = i;
    auto x = [&](int i) { return d.x + size_t(last.at[i]) * H; };
    auto normed = [&](int i) { return d.normed + size_t(last.at[i]) * H; };
    launch_packed(stream, n, s.wq, d.normed, last, s.query, slot);
    for (int i = 0; i < n; ++i) {
        const Drafter& own = *parts[i].d;
        const int row = parts[i].first + parts[i].count - 1, begin = row + 1 > TOPK ? row + 1 - TOPK : 0;
        cached_rows<<<TOPK / 256, 256, 0, stream>>>(begin, row + 1 - begin, own.cached, own.attended);
        sparse_attention_rows<<<32, 256, 0, stream>>>(s.query + i * Q, own.kv, own.kv_scales, own.attended, row + 1 - begin, s.attention + i * Q);
    }
    launch_packed(stream, n, s.wo, s.attention, slot, s.update, slot);
    for (int i = 0; i < n; ++i) {
        const Drafter& own = *parts[i].d;
        add_bf16<<<H / 256, 256, 0, stream>>>(x(i), s.update + i * H, H);
        rms_norm<<<1, 256, 0, stream>>>(x(i), own.ffn_norm, normed(i), H);
        dense_bf16<<<512, 32, 0, stream>>>(own.gate, normed(i), own.router_logits, 512, H, false);
        route_top10_fast<<<1, 32, 0, stream>>>(own.router_logits, own.biases, own.ids, own.weights);
    }
    launch_packed(stream, n, s.down, d.normed, last, s.latent, slot);
    if (s.fitq_experts) {
        HIP_CHECK(hipSetDevice(0));  // the launch finds its scratch by the current device
        HIP_CHECK(hipEventRecord(s.routed, stream));
        HIP_CHECK(hipStreamWaitEvent(s.expert_stream, s.routed, 0));
        for (int i = 0; i < n; ++i) {
            const Drafter& own = *parts[i].d;
            fitq::FitqExpertBatch batch{};
            batch.expert_table = s.fitq_experts;
            batch.max_experts = 512;
            batch.d_expert_ids = own.ids;
            batch.x_latent = s.latent + i * LATENT;
            batch.y_latent_out = own.expert_outputs;
            batch.T = 1;
            batch.topk = own.ROUTED;
            batch.m_l_hint = MOE_INTERMEDIATE;
            batch.code_id = s.fitq_code;
            if (const int code = fitq::fitq_experts_launch(&batch, 1, 0, s.expert_stream)) throw std::runtime_error("drafter experts: launch failed, code " + std::to_string(code));
        }
        HIP_CHECK(hipEventRecord(s.experts_done, s.expert_stream));
        HIP_CHECK(hipStreamWaitEvent(stream, s.experts_done, 0));
    }
    for (int i = 0; i < n; ++i) {
        const Drafter& own = *parts[i].d;
        float* latent = s.latent + i * LATENT;
        if (!s.fitq_experts) {
            choose_experts<<<1, 32, 0, stream>>>(own.experts, own.ids, own.tables, engine::exl3_table_bytes(own.ROUTED));
            engine::exl3_matmul(own.w1_products, latent, own.first_input, own.expert_hidden, nullptr, stream, scratch, engine::Exl3Output::Activated);
            engine::exl3_matmul(own.w2_products, own.expert_hidden, nullptr, own.expert_outputs, nullptr, stream, scratch, engine::Exl3Output::Bf16);
        }
        route_sum<<<LATENT / 256, 256, 0, stream>>>(own.expert_outputs, own.weights, own.sum, own.ROUTED, LATENT);
        rms_norm<<<1, 256, 0, stream>>>(own.sum, own.expert_norm, latent, LATENT);
    }
    launch_packed(stream, n, s.up, s.latent, slot, s.update, slot);
    launch_packed(stream, n, s.w1, d.normed, last, s.shared_hidden, slot, true);
    launch_packed(stream, n, s.w2, s.shared_hidden, slot, s.shared, slot);
    for (int i = 0; i < n; ++i) {
        add_bf16<<<H / 256, 256, 0, stream>>>(s.shared + i * H, s.update + i * H, H);
        add_bf16<<<H / 256, 256, 0, stream>>>(x(i), s.shared + i * H, H);
        rms_norm<<<1, 256, 0, stream>>>(x(i), d.norm, hidden + i * H, H);
    }
}
}
