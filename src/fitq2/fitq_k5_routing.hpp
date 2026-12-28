#pragma once
// K5c shared format-routing logic (header-only templates so the EXACT same code is exercised by host CallTrace tests
// and instantiated with the real engine backend inside engine_patch/full_model_k5.hip).
// Rules:
// - Format fixed per MoE layer (moe_layer_format from config/provider); never mix EXL3 and FITQ2 in one expert batch.
// - With null provider (or EXL3-format layer), original EXL3 calls and arguments execute unchanged.
// - Parallel FITQ2 tables only; Expert / exl3_table / mtp.hip untouched; no BAR P2P added (uses production lane buffers).
#include "fitq_common.hpp"
#include "fitq_runtime_budget.hpp"
#include "fitq_k5_loader.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace fitq {
namespace k5 {

struct CallRecord {
    std::string fn;
    std::vector<uint64_t> scalars;
    std::vector<const void*> pointers;
    bool operator==(const CallRecord& o) const { return fn == o.fn && scalars == o.scalars && pointers == o.pointers; }
    bool operator!=(const CallRecord& o) const { return !(*this == o); }
};

struct FitqExpertLayerTable {
    int layer_L = 0;
    bool active = false;
    int num_experts = 512;
    std::vector<int> owner_device;
};

struct FitqAttnLinear {
    fitq::FitqDeviceLinear dl{};
    bool active = false;
};
struct FitqAttnTable {
    bool active = false;
    FitqAttnLinear wq, wk, wv, wo, wo_gate, index_wq;
};
struct FitqMlpTable {
    bool active = false;
    FitqAttnLinear down, up, w1, w2;
};

inline std::vector<std::pair<int, int>> plan_token_subbatches(int T, int topk) {
    std::vector<std::pair<int, int>> out;
    if (T <= 0 || topk <= 0) return out;
    const int dt_cap = k4_subbatch_tokens(T, topk);
    for (int t0 = 0; t0 < T; t0 += dt_cap) {
        int dt = T - t0 < dt_cap ? (T - t0) : dt_cap;
        out.emplace_back(t0, dt);
    }
    return out;
}

constexpr int K5_ROUTING_PRODUCT_CHUNK = 10240;


struct LayerExpertLaunchView {
    int layer_L = 0, device = 0, tokens = 0;
    const int* route_ids_host = nullptr;     // [tokens * topk] global expert id within this layer [0,512)
    const int* slots_host = nullptr;         // pre-filtered slot indices for this `device` (size = num_products)
    int num_products = 0;
    int topk = 10;
    bool matrix = false;
    bool copy = false;
    const void* exl3_ctx = nullptr;
    const void* lane_latents_host = nullptr;
    void* outputs_ptr = nullptr;
};

// Backend interface for dispatch_layer_experts:
//   b.orig_launch_experts(const LayerExpertLaunchView&)
//   b.fitq_experts_products(int layer_L, int device, int nprod, const std::vector<int>& eids,
//                           const std::vector<int>& slot_ids, const LayerExpertLaunchView&)
//   b.record_format_reject(int code, int layer_L, int device)
template <class Backend>
int dispatch_layer_experts(Backend* b, const fitq::k5::FitqWeightProvider* provider, const LayerExpertLaunchView& v) {
    const bool layer_fitq = (provider != nullptr) && provider->has_expert_layer(v.layer_L) &&
                            (provider->moe_layer_format(v.layer_L) == LIN_FMT_FITQ2);
    if (!layer_fitq) {
        b->orig_launch_experts(v);
        return 0;
    }
    if (v.num_products <= 0) return 0;
    std::vector<int> all_eids(size_t(v.num_products)), all_slots(size_t(v.num_products));
    for (int i = 0; i < v.num_products; ++i) {
        int slot = v.slots_host[i];
        if (slot < 0 || slot >= v.tokens * v.topk) { b->record_format_reject(-10, v.layer_L, v.device); return -10; }
        int e = v.route_ids_host[slot];
        if (e < 0 || e >= 512) { b->record_format_reject(-11, v.layer_L, v.device); return -11; }
        if (provider->moe_layer_format(v.layer_L) != LIN_FMT_FITQ2) { b->record_format_reject(-12, v.layer_L, v.device); return -12; }
        if (provider->expert_owner_device(v.layer_L, e) != v.device) {
            b->record_format_reject(-13, v.layer_L, v.device);
            return -13;
        }
        fitq::FitqDeviceExpertPair pair;
        if (!provider->get_expert_pair(v.layer_L, e, pair)) { b->record_format_reject(-14, v.layer_L, v.device); return -14; }
        all_eids[size_t(i)] = e;
        all_slots[size_t(i)] = slot;
    }
    for (int begin = 0; begin < v.num_products; begin += K5_ROUTING_PRODUCT_CHUNK) {
        int end = begin + K5_ROUTING_PRODUCT_CHUNK < v.num_products ? begin + K5_ROUTING_PRODUCT_CHUNK : v.num_products;
        std::vector<int> ce(all_eids.begin() + begin, all_eids.begin() + end);
        std::vector<int> cs(all_slots.begin() + begin, all_slots.begin() + end);
        b->fitq_experts_products(v.layer_L, v.device, end - begin, ce, cs, v);
    }
    return 0;
}

// Mirrors engine attention linear/fan-out arguments exactly: linear(q, view, tokens, x, y) -> b.exl3_linear(view, tokens, x, y, stream).
struct AttnLaunchView {
    int tokens = 0, KV_cols = 512;
    bool dsa = false, indexer = false;
    void* stream = nullptr;
    const void* v_wq = nullptr; const void* v_wk = nullptr; const void* v_wv = nullptr; const void* v_wo = nullptr;
    const void* v_wo_gate = nullptr; const void* v_index_wq = nullptr;
    float *normed = nullptr, *qkv = nullptr, *keys_values = nullptr, *attention_out = nullptr, *update = nullptr, *iq = nullptr;
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *gdp_gate = nullptr, *q_norm = nullptr;
};

// Backend methods for dispatch_attention:
//   b.exl3_linear(const void* view, int tokens, const float* x, float* y, void* stream)
//   b.exl3_matmul_kv_pair(const void* wk, const void* wv, int tokens, const float* x, float* y, void* stream)
//   b.exl3_fan_out_4(const void* wq, const void* wk, const void* wv, const void* wog, float* yq, float* yk, float* yv, float* yog,
//                    int tokens, const float* x, void* stream)
//   b.mid_attention_op(int tokens, bool is_dsa, void* stream)
//   b.fitq_linear_on_view(const FitqDeviceLinear& dl, const void* view_id, int tokens, const float* x, float* y, void* stream)
template <class Backend>
void dispatch_attention(Backend* b, const AttnLaunchView& v, const FitqAttnTable* attn) {
    if (!attn || !attn->active) {
        if (v.dsa) {
            b->exl3_linear(v.v_wq, v.tokens, v.normed, v.qkv, v.stream);
            if (v.tokens <= 263) {
                b->exl3_matmul_kv_pair(v.v_wk, v.v_wv, v.tokens, v.normed, v.keys_values, v.stream);
            } else {
                b->exl3_linear(v.v_wk, v.tokens, v.normed, v.keys_values, v.stream);
                b->exl3_linear(v.v_wv, v.tokens, v.normed, v.keys_values + size_t(v.tokens) * size_t(v.KV_cols), v.stream);
            }
            if (v.indexer) b->exl3_linear(v.v_index_wq, v.tokens, v.q_norm, v.iq, v.stream);
            b->mid_attention_op(v.tokens, true, v.stream);
            b->exl3_linear(v.v_wo, v.tokens, v.attention_out, v.update, v.stream);
        } else {
            if (v.tokens < 8) {
                b->exl3_fan_out_4(v.v_wq, v.v_wk, v.v_wv, v.v_wo_gate, v.gq, v.gk, v.gv, v.gdp_gate, v.tokens, v.normed, v.stream);
            } else {
                b->exl3_linear(v.v_wq, v.tokens, v.normed, v.gq, v.stream);
                b->exl3_linear(v.v_wk, v.tokens, v.normed, v.gk, v.stream);
                b->exl3_linear(v.v_wv, v.tokens, v.normed, v.gv, v.stream);
                b->exl3_linear(v.v_wo_gate, v.tokens, v.normed, v.gdp_gate, v.stream);
            }
            b->mid_attention_op(v.tokens, false, v.stream);
            b->exl3_linear(v.v_wo, v.tokens, v.gdp_gate, v.update, v.stream);
        }
        return;
    }
    if (v.dsa) {
        if (attn->wq.active) b->fitq_linear_on_view(attn->wq.dl, v.v_wq, v.tokens, v.normed, v.qkv, v.stream);
        else b->exl3_linear(v.v_wq, v.tokens, v.normed, v.qkv, v.stream);
        if (attn->wk.active && attn->wv.active) {
            b->fitq_linear_on_view(attn->wk.dl, v.v_wk, v.tokens, v.normed, v.keys_values, v.stream);
            b->fitq_linear_on_view(attn->wv.dl, v.v_wv, v.tokens, v.normed, v.keys_values + size_t(v.tokens) * size_t(v.KV_cols), v.stream);
        } else if (v.tokens <= 263) {
            b->exl3_matmul_kv_pair(v.v_wk, v.v_wv, v.tokens, v.normed, v.keys_values, v.stream);
        } else {
            b->exl3_linear(v.v_wk, v.tokens, v.normed, v.keys_values, v.stream);
            b->exl3_linear(v.v_wv, v.tokens, v.normed, v.keys_values + size_t(v.tokens) * size_t(v.KV_cols), v.stream);
        }
        if (v.indexer) {
            if (attn->index_wq.active) b->fitq_linear_on_view(attn->index_wq.dl, v.v_index_wq, v.tokens, v.q_norm, v.iq, v.stream);
            else b->exl3_linear(v.v_index_wq, v.tokens, v.q_norm, v.iq, v.stream);
        }
        b->mid_attention_op(v.tokens, true, v.stream);
        if (attn->wo.active) b->fitq_linear_on_view(attn->wo.dl, v.v_wo, v.tokens, v.attention_out, v.update, v.stream);
        else b->exl3_linear(v.v_wo, v.tokens, v.attention_out, v.update, v.stream);
    } else {
        if (attn->wq.active && attn->wk.active && attn->wv.active && attn->wo_gate.active) {
            b->fitq_linear_on_view(attn->wq.dl, v.v_wq, v.tokens, v.normed, v.gq, v.stream);
            b->fitq_linear_on_view(attn->wk.dl, v.v_wk, v.tokens, v.normed, v.gk, v.stream);
            b->fitq_linear_on_view(attn->wv.dl, v.v_wv, v.tokens, v.normed, v.gv, v.stream);
            b->fitq_linear_on_view(attn->wo_gate.dl, v.v_wo_gate, v.tokens, v.normed, v.gdp_gate, v.stream);
        } else if (v.tokens < 8) {
            b->exl3_fan_out_4(v.v_wq, v.v_wk, v.v_wv, v.v_wo_gate, v.gq, v.gk, v.gv, v.gdp_gate, v.tokens, v.normed, v.stream);
        } else {
            b->exl3_linear(v.v_wq, v.tokens, v.normed, v.gq, v.stream);
            b->exl3_linear(v.v_wk, v.tokens, v.normed, v.gk, v.stream);
            b->exl3_linear(v.v_wv, v.tokens, v.normed, v.gv, v.stream);
            b->exl3_linear(v.v_wo_gate, v.tokens, v.normed, v.gdp_gate, v.stream);
        }
        b->mid_attention_op(v.tokens, false, v.stream);
        if (attn->wo.active) b->fitq_linear_on_view(attn->wo.dl, v.v_wo, v.tokens, v.gdp_gate, v.update, v.stream);
        else b->exl3_linear(v.v_wo, v.tokens, v.gdp_gate, v.update, v.stream);
    }
}

}  // namespace k5
}  // namespace fitq
