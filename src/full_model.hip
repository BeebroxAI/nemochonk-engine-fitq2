#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <set>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "exl3.hpp"
#include <map>
#include <hip/hip_bf16.h>
#include "fitq_common.hpp"
#include "fitq_k5_loader.hpp"
#include "fitq_k5_routing.hpp"
#include "full_tensor_io.h"
#include "model_kernels.hip"
#include "mtp_shared.hip"
#include "router_fast.hip"

extern "C" void nemochonk_gdp_drafts(hipStream_t, int, float*, float*, float*,
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*,
    const uint16_t*, const uint16_t*, const uint16_t*, float*, float*, float*, float*, float*, float*, ptrdiff_t, ptrdiff_t);

#ifdef K5_LOAD_SIM
static uint64_t g_sim_host_avail_override = 0;
#endif
namespace {
using namespace model;
struct Block { int id, attention, ffn; std::string mixer, ffn_type; bool indexer; };
struct DsaState { unsigned char *kv, *index_k; float* kv_scales; float* index_scales; };
struct GdpState { float *q_conv, *k_conv, *v_conv, *recurrent; };
struct Queue { hipStream_t stream; engine::Exl3Scratch scratch; };
struct Connection { const uint16_t *read, *norm, *write, *retention; };
using FitqAttnTable = fitq::k5::FitqAttnTable;
using FitqExpertLayerTable = fitq::k5::FitqExpertLayerTable;
struct Expert { int device; engine::Exl3View w1, w2; };
// Everything a token needs from one block, resolved once after loading.
// A second copy of a GDP block's key projection on the other R9700, for generation steps.
struct KeysCopy { fitq::FitqDeviceLinear dl{}; hipEvent_t input_ready = nullptr, done = nullptr; };
struct BlockPlan {
    int id, layer;
    std::shared_ptr<KeysCopy> keys;  // null: they run with the other projections
    bool dsa, indexer, moe, dense;
    Connection attention, ffn;
    engine::Exl3View wq, wk, wv, wo;
    // DSA mixer
    DsaState dsa_state;
    engine::Exl3View index_wq;
    const uint16_t *index_wk, *index_weights, *index_q_norm, *index_q_bias, *index_k_norm, *index_k_bias;
    // GDP mixer
    GdpState gdp_state;
    engine::Exl3View wo_gate;
    const uint16_t *w_decay, *w_beta, *q_conv, *k_conv, *v_conv, *a_log, *dt_bias, *o_norm;
    // Dense FFN, or the shared experts of a MoE block
    engine::Exl3View w1, w2;
    // MoE
    const uint16_t *moe_read, *moe_norm, *gate, *expert_norm;
    const float* router_biases;
    engine::Exl3View down, up;
    std::vector<Expert> experts;
    std::shared_ptr<FitqAttnTable> fitq_attn;
    std::shared_ptr<FitqExpertLayerTable> fitq_exp;
    std::shared_ptr<fitq::k5::FitqMlpTable> fitq_mlp;
};
int blocks(int n) { return (n + 255) / 256; }
int env_int(const char* name, int fallback) { const char* value = getenv(name); return value ? atoi(value) : fallback; }

engine::Exl3View projection_view(const FullDevice& d, const std::string& prefix, int k, int n) {
    int k2 = int(16 * d.weight_sizes.at(prefix + ".trellis") / (size_t(k) * n));
    return {d.weight(prefix + ".trellis"), d.weight(prefix + ".suh"), d.weight(prefix + ".svh"), k, n, k2};
}
// Products of many tokens run in slices, so that their scratch stays small. The
// last slice is never short enough to change the kernel, and with it the bits.
constexpr int LINEAR_SLICE = 256, LINEAR_TOKENS = LINEAR_SLICE + engine::MATRIX_VECTORS - 1;
int linear_slice(int remaining) { return remaining <= LINEAR_TOKENS ? remaining : LINEAR_SLICE; }
void linear(const Queue& q, const engine::Exl3View& view, int tokens, const float* x, engine::Exl3Result y,
            engine::Exl3Output kind = engine::Exl3Output::Bf16) {
    const size_t row_bytes = view.cols * (y.bf16 ? sizeof(uint16_t) : sizeof(float));
    char* output = static_cast<char*>(y.data);
    for (int first = 0, count; first < tokens; first += count) {
        count = linear_slice(tokens - first);
        y.data = output + first * row_bytes;
        engine::exl3_matmul(&view, 1, count, x + size_t(first) * view.rows, count, y, q.stream, q.scratch, kind);
    }
}
// y = w2 * activation(w1 * x). `hidden` holds LINEAR_TOKENS rows.
void feed_forward(const Queue& q, const engine::Exl3View& w1, const engine::Exl3View& w2, int tokens, const float* x, float* hidden, float* y) {
    for (int first = 0, count; first < tokens; first += count) {
        count = linear_slice(tokens - first);
        linear(q, w1, count, x + size_t(first) * w1.rows, hidden, engine::Exl3Output::Activated);
        linear(q, w2, count, hidden, y + size_t(first) * w2.cols);
    }
}
// y = x * w^T with F16 weights and H columns.
void dense(hipStream_t stream, int tokens, const uint16_t* w, const float* x, float* y, int rows) {
    if (tokens >= engine::MATRIX_VECTORS)
        dense_matrix<true><<<dim3((rows + 31) / 32, (tokens + 63) / 64), 256, 0, stream>>>(w, x, y, rows, H, tokens);
    else
        dense_f16<<<dim3(rows, tokens), 32, 0, stream>>>(w, x, y, rows, H);
}
size_t align8(size_t bytes) { return (bytes + 7) & ~size_t(7); }

extern "C" void fitq_input_a8_fused_launch(const float* x, const uint8_t* s_in_bits, float* x_rot_out,
                                           int rows, int K, int rot_in, int8_t* q8_out, float* sx_out, float* cb8_out,
                                           hipStream_t stream);
// ---------------- K5c device helpers (packed sign unpack, bf16 gather/scatter, EXL3-exact Activated, BF16 RNE) ----------------
__global__ __launch_bounds__(256) void k5_unpack_signs_pm1(const uint8_t* __restrict__ bits, float* __restrict__ out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = ((bits[i >> 3] >> (i & 7)) & 1u) ? -1.0f : 1.0f;
}
__global__ __launch_bounds__(128) void k5_gather_latents_f32_from_bf16(const uint16_t* __restrict__ lat_bf16,
                                                                       const int* __restrict__ tok_idx,
                                                                       float* __restrict__ x_f32, int nprod) {
    int p = blockIdx.x;
    if (p >= nprod) return;
    int t = tok_idx[p];
    for (int col = threadIdx.x; col < LATENT; col += 128) {
        uint16_t u = lat_bf16[size_t(t) * LATENT + size_t(col)];
        x_f32[size_t(p) * LATENT + size_t(col)] = __uint_as_float(uint32_t(u) << 16);
    }
}
__global__ __launch_bounds__(128) void k5_gather_tokens_seq_f32(const uint16_t* __restrict__ lat_bf16,
                                                                float* __restrict__ x_f32, int ntok) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    for (int col = threadIdx.x; col < LATENT; col += 128) {
        uint16_t u = lat_bf16[size_t(t) * LATENT + size_t(col)];
        x_f32[size_t(t) * LATENT + size_t(col)] = __uint_as_float(uint32_t(u) << 16);
    }
}
__global__ __launch_bounds__(128) void k5_scatter_f32_to_bf16(const float* __restrict__ y_f32, uint16_t* __restrict__ outputs,
                                                              const int* __restrict__ slot_idx, int nprod) {
    int p = blockIdx.x, col = blockIdx.y * 128 + threadIdx.x;
    if (p >= nprod || col >= LATENT) return;
    float v = y_f32[size_t(p) * LATENT + size_t(col)];
    outputs[size_t(slot_idx[p]) * LATENT + size_t(col)] = __bfloat16_as_ushort(__float2bfloat16(v));
}
__device__ __forceinline__ float k5_bf16f(float x) {
    return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16);
}
__global__ __launch_bounds__(256) void k5_activated_inplace(float* __restrict__ y, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    float v = k5_bf16f(y[i]);
    float c = fmaxf(k5_bf16f(16.0f * tanhf(v / 16.0f)), 0.0f);
    y[i] = k5_bf16f(c * c);
}
__global__ __launch_bounds__(256) void k5_f32_to_bf16_rne(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    dst[i] = __bfloat16_as_ushort(__float2bfloat16(src[i]));
}

// The largest logit of a group and the sum of exp(logit - largest) over it.
struct Mass { float top, sum; };
__global__ __launch_bounds__(256) void softmax_mass(const float* logits, int n, Mass* result) {
    __shared__ float values[256];
    const int share = n / gridDim.x, begin = blockIdx.x * share;
    float top = -INFINITY, sum = 0;
    for (int i = begin + threadIdx.x; i < begin + share; i += 256) top = fmaxf(top, logits[i]);
    values[threadIdx.x] = top;
    __syncthreads();
    for (int width = 128; width; width >>= 1) {
        if (threadIdx.x < width) values[threadIdx.x] = fmaxf(values[threadIdx.x], values[threadIdx.x + width]);
        __syncthreads();
    }
    top = values[0];
    __syncthreads();
    for (int i = begin + threadIdx.x; i < begin + share; i += 256) sum += expf(logits[i] - top);
    values[threadIdx.x] = sum;
    __syncthreads();
    for (int width = 128; width; width >>= 1) {
        if (threadIdx.x < width) values[threadIdx.x] += values[threadIdx.x + width];
        __syncthreads();
    }
    if (threadIdx.x == 0) result[blockIdx.x] = {top, values[0]};
}
struct Sampling { float temperature = 0, top_p = 1, min_p = 0; uint64_t seed = 0; };  // Temperature 0 is greedy.
// Draws from the smallest set of most likely tokens whose probability reaches
// top_p, without those less than min_p times as likely as the first.
int sample(const std::vector<float>& logits, const Sampling& sampling, std::mt19937_64& random) {
    const float highest = *std::max_element(logits.begin(), logits.end());
    std::vector<std::pair<float, int>> choices;
    choices.reserve(logits.size());
    double total = 0, kept = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        float weight = std::exp((logits[i] - highest) / sampling.temperature);
        total += weight;
        if (weight < sampling.min_p) continue;
        kept += weight;
        choices.push_back({weight, int(i)});
    }
    auto first = choices.begin();
    if (sampling.top_p < 1) {
        std::make_heap(choices.begin(), choices.end());
        first = choices.end();
        kept = 0;
        do {
            std::pop_heap(choices.begin(), first);
            kept += (--first)->first;
        } while (first != choices.begin() && kept < sampling.top_p * total);
    }
    double target = std::uniform_real_distribution<double>(0, kept)(random);
    for (; first != choices.end() - 1; ++first)
        if ((target -= first->first) < 0) break;
    return first->second;
}
// GENERATE COUNT [id=N] [reuse=1] [min_tokens=N] [temperature=T] [top_p=P] [min_p=P] [seed=N] TOKEN_ID...
// produces up to COUNT + 1 tokens.
struct Request {
    int count = -1, id = 0, min_tokens = 0;
    bool reuse = false;
    Sampling sampling;
    std::vector<int> ids;
    // Cache positions the request can fill; its last token is never run.
    int positions() const { return int(ids.size()) + count; }
    // False if the line is not a valid request.
    bool parse(const std::string& line, int vocabulary, int max_seq) {
        std::istringstream input(line);
        std::string word;
        if (!(input >> word >> count) || word != "GENERATE" || count < 0) return false;
        try {
            while (input >> word) {
                size_t equals = word.find('=');
                std::string name = word.substr(0, equals), value = equals == std::string::npos ? "" : word.substr(equals + 1);
                if (equals == std::string::npos) {
                    ids.push_back(std::stoi(word));
                    if (ids.back() < 0 || ids.back() >= vocabulary) return false;
                }
                else if (name == "id") id = std::stoi(value);
                else if (name == "reuse") reuse = value == "1";
                else if (name == "min_tokens") min_tokens = std::stoi(value);
                else if (name == "temperature") sampling.temperature = std::stof(value);
                else if (name == "top_p") sampling.top_p = std::stof(value);
                else if (name == "min_p") sampling.min_p = std::stof(value);
                else if (name == "seed") sampling.seed = std::stoull(value);
                else return false;
            }
        } catch (const std::logic_error&) { return false; }  // not a number, or out of range
        return sampling.temperature >= 0 && sampling.top_p >= 0 && sampling.min_p >= 0 && sampling.min_p <= 1 &&
               !ids.empty() && ids.size() + size_t(count) <= size_t(max_seq);
    }
};
// Host memory that kernels on every device read and write directly.
struct HostFree { void operator()(void* pointer) const { hipHostFree(pointer); } };
template<class T> using HostBuffer = std::unique_ptr<T[], HostFree>;
template<class T> HostBuffer<T> host_buffer(size_t count) {
    void* pointer;
    HIP_CHECK(hipHostMalloc(&pointer, count * sizeof(T), hipHostMallocCoherent | hipHostMallocMapped));
    return HostBuffer<T>(static_cast<T*>(pointer));
}
hipEvent_t event() {
    hipEvent_t result;
    HIP_CHECK(hipEventCreateWithFlags(&result, hipEventDisableTiming));
    return result;
}
template<class T> std::vector<T> download(const T* pointer, size_t count) {
    std::vector<T> result(count);
    HIP_CHECK(hipMemcpy(result.data(), pointer, result.size() * sizeof(T), hipMemcpyDeviceToHost));
    return result;
}

class FullModel {
public:
    static constexpr int VOCAB = 262144;
    FullModel(const std::string& manifest, const std::string& root, const std::string& block_file, int max_seq)
        : source_(manifest, root), max_seq_(max_seq) {
        devices_.emplace_back(std::make_unique<FullDevice>(0));
        devices_.emplace_back(std::make_unique<FullDevice>(1));
        devices_.emplace_back(std::make_unique<FullDevice>(2));
        std::ifstream input(block_file);
        std::string line;
        while (std::getline(input, line)) {
            Block b;
            char mixer[8], ffn[8];
            int indexed;
            if (sscanf(line.c_str(), "%d\t%d\t%d\t%7s\t%7s\t%d", &b.id, &b.attention, &b.ffn, mixer, ffn, &indexed) != 6)
                throw std::runtime_error("invalid block row");
            b.mixer = mixer; b.ffn_type = ffn; b.indexer = indexed;
            blocks_.push_back(b);
        }
        int limit = std::min(env_int("MAX_BLOCKS", int(blocks_.size())), int(blocks_.size()));
        blocks_.resize(limit);
        int only = env_int("ONLY_BLOCK", -1);
        block_only_ = only >= 0;
        if (only >= 0) {
            auto found = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& b) { return b.id == only; });
            if (found == blocks_.end()) throw std::runtime_error("ONLY_BLOCK is not present");
            blocks_ = std::vector<Block>{*found};
        }
        const char* k5_plan_env_check = std::getenv("K5_PLAN_JSON");
        if (blocks_.size() == 52 && !k5_plan_env_check) {
            auto sizes = source_.device_sizes();
            for (int i = 0; i < 3; ++i) {
                size_t bytes = sizes[i].first + sizes[i].second * 256;
                if (i == source_.at(TOKEN_TABLE).device) bytes -= source_.at(TOKEN_TABLE).size;
                std::cout << "reserve device " << i << " " << bytes / double(1ULL << 30) << " GiB\n";
                devices_[i]->reserve_slab(bytes);
            }
        }
        // Both logs would also get the rows of rejected drafts.
        const bool logging = logits_out_ || getenv("ROUTES_OUT");
        drafting_ = blocks_.size() == 52 && batch_ >= PICKS && !logging && env_int("DRAFT", 1) &&
                    source_.contains("mtp_linear.weight");
        if (const char* k5_json = std::getenv("K5_PLAN_JSON")) {
            const char* prep_json = std::getenv("K5_PREPARED_JSON");
            const char* fitq_ckpt = std::getenv("K5_FITQ_CKPT");
            if (!prep_json || !fitq_ckpt) throw std::runtime_error("K5_PLAN_JSON requires K5_PREPARED_JSON and K5_FITQ_CKPT env");
            init_fitq_provider(k5_json, prep_json, fitq_ckpt);
        }
        load();
        if (getenv("K5_PLAN_JSON")) { if (fitq_prepared_router_device_ != router_device_) throw std::runtime_error("data.router_device != router_device_ after load"); }
        allocate_state();
        build_plan();
        if (drafting_) build_drafter();
        if (const char* path = getenv("ROUTES_OUT")) {
            routes_out_.open(path);
            if (!routes_out_) throw std::runtime_error("cannot open ROUTES_OUT");
        }
    }
    ~FullModel() {
        destroy_fitq_idx_events();
        for (fitq::FitqDeviceExpertPair* tables : fitq_expert_tables_) (void)hipFree(tables);
        fitq_prov_ = nullptr;
        fitq_loader_.reset();
        fitq_pool_.reset();
        fitq_pinned_alloc_.reset();
        fitq_backend_.reset();
        fitq_memsrc_.reset();
        fitq_src_.reset();
        for (Session& session : sessions_)
            for (Snapshot& snapshot : session.snapshots) hipHostFree(snapshot.state);
    }
    struct Outcome { int id; const char* reason; int last, reused, drafted, accepted; };
    // Called for every part of the prompt with the tokens it ran and, from the
    // last part on, for every generated token `next` (otherwise -1) with the
    // token before it. Within a prompt, returning false ends the turn early.
    using Step = std::function<bool(const int* tokens, int count, int next)>;
    int current() const { return session_->request.id; }
    int running() const { return std::count_if(sessions_.begin(), sessions_.end(), [](const Session& s) { return s.running; }); }
    // Gives the request a session and starts it, with `reuse` from the longest
    // cached prefix. False if it has to wait until a running request ends.
    bool start(Request& request) {
        auto shared = [&](const Session& s) {
            return int(std::mismatch(s.cached.begin(), s.cached.end(), request.ids.begin(), request.ids.end()).first - s.cached.begin());
        };
        // The session that this request goes on with, or else the one unused for
        // longest. A short common beginning does not make it the same chat.
        Session* chosen = nullptr;
        int longest = 0;
        for (Session& s : sessions_) {
            const int common = s.running || !request.reuse ? 0 : shared(s);
            if (common > longest && common >= int(s.cached.size()) - common) chosen = &s, longest = common;
        }
        for (Session& s : sessions_)
            if (!longest && !s.running && (!chosen || s.used < chosen->used)) chosen = &s;
        if (!chosen) return false;
        Session &s = *chosen, &other = sessions_[1 - s.index];
        const int common = request.reuse ? shared(s) : 0;
        // One session has the first positions, the other at most half of them at
        // the end, so that the first can fill the rest.
        const bool occupied = other.running || !other.cached.empty();
        int base = s.base;
        if (common == 0) {
            base = 0;
            if (occupied && other.base == 0)
                base = std::max((max_seq_ + 1) / 2, other.running ? other.request.positions() : int(other.cached.size()));
        }
        const int room = base > 0 ? max_seq_ - base : occupied ? other.base : max_seq_;
        const bool alone = request.positions() > room;
        if (alone && other.running) return false;
        HIP_CHECK(hipSetDevice(0));
        if (common == 0) s.clear();
        if (alone) {
            other.clear();
            if (common > 0 && base > 0) move_rows(base, common);
            base = 0;
        }
        s.base = base;
        s.used = ++clock_;
        s.running = true;
        s.cancelled = false;
        s.common = common;
        s.produced = 0;
        s.seconds = other.running ? other.seconds : 0;
        s.random.seed(request.sampling.seed);
        s.request = std::move(request);
        session_ = &s;
        s.outcome = {s.request.id, nullptr, 0, resume(common, int(s.request.ids.size()) - 1), 0, 0};
        return true;
    }
    // Ends the request in its next turn. False if it is not running.
    bool cancel(int id) {
        for (Session& s : sessions_)
            if (s.running && s.request.id == id) return s.cancelled = true;
        return false;
    }
    // Ends a cancelled request, or else runs a part of the prompt or one
    // generation step for the session that has had the least time. Sessions that
    // both generate take their steps together. Returns the outcomes of the
    // requests that ended.
    std::vector<Outcome> turn(const Step& step) {
        cov_init_once();
        session_ = nullptr;
        auto order = [](const Session& s) { return std::pair(!s.cancelled, s.seconds); };
        for (Session& s : sessions_)
            if (s.running && (!session_ || order(s) < order(*session_))) session_ = &s;
        Session& chosen = *session_;
        // The logs describe the rows of one session.
        const bool together = batch_ >= MAX_PICKS * int(sessions_.size()) && !logits_out_ && !routes_out_.is_open() &&
            std::all_of(sessions_.begin(), sessions_.end(), [](const Session& s) { return s.running && !s.cancelled && s.generating(); });
        const auto started = std::chrono::steady_clock::now();
        std::vector<Part> parts;
        if (chosen.cancelled) {
            chosen.outcome.reason = "cancelled";
        } else if (chosen.generating()) {
            int row = 0;
            for (Session& s : sessions_) {
                if (&s != &chosen && !together) continue;
                if (together && s.picks > shared_picks_) {
                    s.picks = shared_picks_;
                    --s.outcome.drafted;
                }
                parts.push_back({&s, s.tokens, row, s.picks, int(s.cached.size())});
                row += s.picks;
            }
            run_tokens(parts, row);
        } else if (auto last = advance_prompt(step)) {
            parts.push_back(*last);
        }
        std::vector<Judged> judged;
        for (const Part& part : parts) {
            session_ = part.session;
            judged.push_back(judge(part, step));
            session_->outcome.reason = judged.back().end;
        }
        if (drafting_ && !judged.empty()) draft_together(judged);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::vector<Outcome> ended;
        for (Session& s : sessions_) {
            if (&s == &chosen || together) s.seconds += seconds;
            if (!s.running || !s.outcome.reason) continue;
            s.running = false;
            ended.push_back(s.outcome);
        }
        if (!ended.empty()) cov_finish_if_done();
        return ended;
    }
    int max_seq() const { return max_seq_; }
    // ---- execution counters (dedicated coverage session only via K5_COV_DIR) ----
    bool cov_active() const { return cov_enabled_ && !cov_done_; }
    void cov_init_once() {
        if (cov_checked_) return;
        cov_checked_ = true;
        const char* d = getenv("K5_COV_DIR");
        if (d && *d) { cov_dir_ = d; cov_enabled_ = true; }
    }
    void cov_note_fitq_linear(int L, const char* suffix) {
        if (!cov_active() || !suffix) return;
        std::string k = (L >= 0 ? (std::string("layers.") + std::to_string(L)) : std::string("")) + suffix;
        cov_nonexp_mks_.insert(k);
    }
    void cov_note_feed_keys(int L, const char* sub) {
        if (!cov_active() || !sub) return;
        std::string base = std::string("layers.") + std::to_string(L) + sub;
        cov_nonexp_mks_.insert(base + ".w1.weight");
        cov_nonexp_mks_.insert(base + ".w2.weight");
    }
    void cov_note_moe(int L, bool is_fitq) {
        if (!cov_active()) return;
        if (is_fitq) cov_fitq2_moe_.insert(L); else cov_exl3_moe_.insert(L);
    }
    void cov_note_exl3_replaced() {
        if (!cov_active()) return;
        ++cov_exl3_replaced_nonexp_;
    }
    void cov_finish_if_done() {
        if (!cov_active()) return;
        // Called at end of turn() when at least one session outcome ended -> write and disable immediately.
        nlohmann::json j;
        j["distinct_fitq2_nonexp_launched"] = int(cov_nonexp_mks_.size());
        j["fitq2_nonexp_mks"] = std::vector<std::string>(cov_nonexp_mks_.begin(), cov_nonexp_mks_.end());
        j["fitq2_expert_layers_launched"] = int(cov_fitq2_moe_.size());
        j["fitq2_moe_layers"] = std::vector<int>(cov_fitq2_moe_.begin(), cov_fitq2_moe_.end());
        j["exl3_expert_layers_launched"] = int(cov_exl3_moe_.size());
        j["exl3_moe_layers"] = std::vector<int>(cov_exl3_moe_.begin(), cov_exl3_moe_.end());
        j["exl3_replaced_nonexp_launches"] = cov_exl3_replaced_nonexp_;
        j["counters_disabled_after_request"] = true;
        {
            std::ofstream f(cov_dir_ + "/coverage_request.json");
            f << j.dump(2) << "\n";
            f.flush();
        }
        cov_done_ = true;
        cov_enabled_ = false;
        cov_nonexp_mks_.clear();
        cov_fitq2_moe_.clear();
        cov_exl3_moe_.clear();
    }
    int cached_positions() const {
        int total = 0;
        for (const Session& s : sessions_) total += s.cached.size();
        return total;
    }
    void print_profile() const {
        double gdp = 0, dsa = 0, moe = 0, dense = 0;
        for (const Block& b : blocks_) {
            double ms = profile_ms_[b.id];
            std::cout << "profile block=" << b.id << " mixer=" << b.mixer << " ffn=" << b.ffn_type << " ms=" << ms << "\n";
            if (b.mixer == "gdp") gdp += ms; else dsa += ms;
            if (b.ffn_type == "moe") moe += ms; else if (b.ffn_type == "dense") dense += ms;
        }
        std::cout << "profile_summary gdp_blocks_ms=" << gdp << " dsa_blocks_ms=" << dsa
                  << " moe_blocks_ms=" << moe << " dense_blocks_ms=" << dense << "\n";
    }
    void dump_streams(const std::string& path) {
        auto values = download(lanes_[0].streams, H * 3);
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        if (dump_gdp_) {
            std::ofstream file(dump_gdp_, std::ios::binary);
            for (float* pointer : {gdp_output_, gdp_gated_, debug_mixer_}) {
                auto part = download(pointer, pointer == debug_mixer_ ? H : 2560);
                file.write(reinterpret_cast<const char*>(part.data()), part.size() * sizeof(float));
            }
        }
    }
private:
    FullCheckpoint source_;
    std::vector<std::unique_ptr<FullDevice>> devices_;
    std::vector<Block> blocks_;
    int max_seq_;
    bool block_only_ = false;
    std::array<double, 52> profile_ms_{};
    std::ofstream routes_out_;  // ROUTES_OUT: "layer id*10" per MoE block and token
    static constexpr int ROUTED = 10, MAX_TOKENS = 1024, EOS = 2;
    static constexpr int EXPERT_SLICE = 128 * 5;  // products per expert launch slice, a multiple of the largest matrix size
    static constexpr int SCORE_TOKENS = 64;  // tokens per index score slice
    static constexpr int TOPK_ALONE = 32768;  // most positions select_topk handles without the tiled launches
    static constexpr int PICKS = 2;  // rows of logits per chat with one draft: the draft and the token before it
    static constexpr int MAX_PICKS = 3;  // with two drafts
    static constexpr const char* TOKEN_TABLE = "tok_embeddings.weight";  // in host memory, whatever the manifest says
    struct Snapshot { int position = -1; uint64_t used = 0; char* state = nullptr; };
    // A chat with its cached state and, while `running`, its request. Between
    // turns nothing else on the devices belongs to it.
    struct Session {
        int index = 0;
        // The tokens behind the current state. DSA rows are kept for each of them
        // and are written before they are read, so going back to an earlier
        // position only needs the recurrent GDP state from there.
        std::vector<int> cached;
        int base = 0;  // DSA row of its first token
        std::array<Snapshot, 4> snapshots;
        char *gdp_state = nullptr, *before_draft = nullptr, *before_two_drafts = nullptr;  // the last two only until the drafts' call has been judged
        Drafter drafter{};  // with its own rows
        uint64_t used = 0;
        bool running = false, cancelled = false;
        Request request;
        int common = 0;    // tokens the prompt shares with what was cached before
        int produced = 0;  // tokens generated so far
        int tokens[MAX_PICKS] = {}, picks = 0;  // for the next generation step
        double seconds = 0;  // had by this request; starts level with the other session's
        std::mt19937_64 random;
        Outcome outcome{};

        bool generating() const { return cached.size() >= request.ids.size(); }
        void clear() {
            cached.clear();
            for (Snapshot& snapshot : snapshots) snapshot.position = -1;
        }
    };
    // The tokens of one session in a call: `count` rows from `row` on, whose first
    // has this position. In generation the logits have the same rows; after a prompt
    // they have a single one, and so has the call a single part.
    struct Part { Session* session; const int* tokens; int row, count, position; };
    std::array<Session, 2> sessions_;
    Session* session_ = &sessions_[0];  // whose turn it is
    uint64_t clock_ = 0;
    char* gdp_state_ = nullptr;  // of each session
    size_t gdp_state_bytes_ = 0;
    std::set<int> keys_on_card1_;  // layers

    int position() const { return session_->cached.size(); }
    // Moves the first `count` DSA rows from row `base` on to row 0.
    void move_rows(int base, int count) {
        auto move = [&](auto* rows, size_t width) {
            HIP_CHECK(hipMemcpyAsync(rows, rows + base * width, count * width * sizeof(*rows), hipMemcpyDeviceToDevice, trunk_.stream));
        };
        for (const DsaState& state : dsa_states_) {
            move(state.kv, 512);
            move(state.index_k, 128);
            move(state.kv_scales, 4);
            move(state.index_scales, 1);
        }
    }
    // Runs a part of session_'s prompt. Returns its last call once it is complete.
    std::optional<Part> advance_prompt(const Step& step) {
        Session& s = *session_;
        const std::vector<int>& ids = s.request.ids;
        const int prompt = ids.size();
        // Snapshot where this prompt left the previous one, which other
        // prompts are likely to share too, and before the last token, so
        // that a retry or the next turn has at most that token to repeat.
        int stop = prompt;
        if (s.request.reuse) {
            if (position() > 0 && (position() == s.common || position() == prompt - 1)) save_snapshot();
            for (int at : {prompt - 1, s.common}) if (position() < at) stop = std::min(stop, at);
        }
        s.picks = 1;
        return run_prompt(ids, stop, step);
    }
    // A part whose tokens have been picked: its first `known` tokens stay, `next` follows them. `end`: why the request ended, or nullptr.
    struct Judged { Part part; int known, next; const char* end; };
    // Picks session_'s next tokens after a call with this part. Its next step starts with the last of them.
    Judged judge(const Part& part, const Step& step) {
        Session& s = *session_;
        const int max_tokens = s.request.count + 1;
        // The call left `picks` rows of logits; its tokens after the first were
        // drafts. A draft counts only if the row before it picks that very token,
        // so drafts never change what is generated.
        for (int row = 0;; ++row) {
            const int next = next_token(part.row + row, s.request.sampling, s.random);
            const int drafts = s.picks - 1 - row;  // not judged yet
            const bool confirmed = drafts && next == s.cached[position() - drafts];
            s.outcome.accepted += confirmed;
            s.outcome.last = next;
            const int count = ++s.produced == 1 ? part.count : 1;
            step(s.cached.data() + position() - (s.picks - row) - (count - 1), count, next);
            const char* end = nullptr;
            if (next == EOS && s.produced > s.request.min_tokens) end = "stop";
            else if (s.produced == max_tokens) end = "length";
            if (confirmed && !end) continue;
            if (drafts) drop_drafts(drafts);
            s.tokens[0] = next;
            s.picks = 1;
            return {part, part.count - drafts, next, end};
        }
    }
    // Stores the drafter's rows of all parts of the call that ended last and drafts for the requests that go on.
    void draft_together(std::span<const Judged> judged) {
        static_assert(DRAFT_ROWS >= 2 * MAX_PICKS && DRAFT_CHATS == 2);
        uint16_t* embeddings = last_lane_->draft_embeddings.get();
        const Part& last = judged.back().part;
        const int total = last.row + last.count;
        std::array<DraftPart, DRAFT_CHATS> parts;
        int n = 0;
        // Every token still cached from the last call has its successor now.
        for (const Judged& j : judged) {
            session_ = j.part.session;
            parts[n++] = {&session_->drafter, j.part.row, j.known, j.part.position};
            uint16_t* rows = embeddings + size_t(j.part.row) * H;
            copy_embeddings(session_->cached.data() + j.part.position + 1, j.known - 1, rows);
            copy_embeddings(&j.next, 1, rows + size_t(j.known - 1) * H);
        }
        if (total <= DRAFT_ROWS) draft_rows_shared(shared_drafter_, parts.data(), n, total, trunk_.stream, embeddings, head_input_);
        else draft_rows(*parts[0].d, trunk_.stream, embeddings, head_input_, parts[0].first, parts[0].count);  // the end of a prompt

        struct Drafting { Session* session; int most; double sure; };
        std::array<Drafting, DRAFT_CHATS> chats;
        n = 0;
        for (const Judged& j : judged) {
            Session& s = *(session_ = j.part.session);
            const bool alone = std::none_of(sessions_.begin(), sessions_.end(), [&](const Session& o) { return &o != &s && o.running && !o.cancelled && o.generating(); });
            const int most = batch_size(std::min(alone ? most_picks_ : shared_picks_, s.request.count + 1 - s.produced));
            if (j.end || most < PICKS) continue;
            parts[n] = {&s.drafter, j.part.row, j.known, j.part.position};
            chats[n++] = {&s, most, 1};
        }
        if (!n) return;
        std::array<Drafted, DRAFT_CHATS> drafted = draft_round(parts.data(), n);
        int first = 0, m = 0;  // chats that go for a second draft, and the first of them
        for (int i = 0; i < n; ++i) {
            Session& s = *chats[i].session;
            s.tokens[1] = drafted[i].token;
            s.picks = PICKS;
            ++s.outcome.drafted;
            if (chats[i].most <= PICKS || drafted[i].sure < second_draft_from_) continue;
            if (!m) first = i;
            // Row i of head_input_ has the hidden state that drafted this token. The next step writes this drafter row again.
            copy_embeddings(&s.tokens[1], 1, embeddings + size_t(i) * H);  // the first round has waited for the last reader
            parts[m] = {&s.drafter, m, 1, int(s.cached.size())};
            chats[m++] = {&s, chats[i].most, drafted[i].sure};
        }
        if (!m) return;
        draft_rows_shared(shared_drafter_, parts.data(), m, m, trunk_.stream, embeddings + size_t(first) * H, head_input_ + size_t(first) * H);
        drafted = draft_round(parts.data(), m);
        for (int i = 0; i < m; ++i) {
            if (chats[i].sure * drafted[i].sure < third_row_from_) continue;
            Session& s = *chats[i].session;
            s.tokens[2] = drafted[i].token;
            s.picks = MAX_PICKS;
            ++s.outcome.drafted;
        }
    }
    struct Drafted { int token; double sure; };  // with the drafter's probability for it
    // Drafts one token per part, whose drafter rows are stored. Overwrites the first rows of head_input_ and of the logits.
    std::array<Drafted, DRAFT_CHATS> draft_round(const DraftPart* parts, int n) {
        draft_last_shared(shared_drafter_, parts, n, trunk_.stream, trunk_.scratch, head_input_);
        compute_logits(head_input_, 0, n);
        for (int row = 0; row < n; ++row) launch_mass(row), launch_argmax(row);
        for (const HeadShare& share : head_) HIP_CHECK(hipStreamSynchronize(share.queue->stream));
        std::array<Drafted, DRAFT_CHATS> result{};
        for (int row = 0; row < n; ++row) result[row] = {greedy_token(row), top_probability(row)};
        return result;
    }
    // Undoes the last one or two drafts of session_'s part of the last call.
    void drop_drafts(int count) {
        session_->cached.resize(session_->cached.size() - count);
        const char* before = count == 1 ? session_->before_draft : session_->before_two_drafts;
        HIP_CHECK(hipMemcpyAsync(session_->gdp_state, before, gdp_state_bytes_, hipMemcpyDeviceToDevice, trunk_.stream));
    }
    struct Lane;
    // Stores the drafter's rows of `count` cached tokens from `first` on, which
    // the call that ended last had from `row` on; `next` follows them. After going
    // back to an earlier position, the row before it may still belong to another
    // next token. That can only make a draft worse.
    void add_draft_rows(Lane& lane, int row, int first, int count, int next) {
        // The lane's call since the last write to these rows waited for all work
        // launched before it.
        uint16_t* embeddings = lane.draft_embeddings.get() + size_t(row) * H;
        copy_embeddings(session_->cached.data() + first + 1, count - 1, embeddings);
        copy_embeddings(&next, 1, embeddings + size_t(count - 1) * H);
        draft_rows(session_->drafter, trunk_.stream, embeddings, head_input_ + size_t(row) * H, first, count);
    }
    void copy_embeddings(const int* tokens, int count, uint16_t* rows) const {
        auto table = reinterpret_cast<const uint16_t*>(token_table_.data());
        for (int i = 0; i < count; ++i) std::copy_n(table + size_t(tokens[i]) * H, H, rows + size_t(i) * H);
    }
    void launch_mass(int row) {
        constexpr int GROUP_COLS = VOCAB / ARGMAX_GROUPS;
        for (const HeadShare& share : head_) {
            const int cols = share.view.cols;
            HIP_CHECK(hipSetDevice(share.device));
            softmax_mass<<<cols / GROUP_COLS, 256, 0, share.queue->stream>>>(share.logits + size_t(row) * cols, cols, masses_.get() + row * ARGMAX_GROUPS + share.first / GROUP_COLS);
        }
        HIP_CHECK(hipSetDevice(0));
    }
    // Of a row that launch_mass read, once its streams are done.
    double top_probability(int row) const {
        const Mass* masses = masses_.get() + row * ARGMAX_GROUPS;
        float top = -INFINITY;
        double sum = 0;
        for (int i = 0; i < ARGMAX_GROUPS; ++i) top = std::max(top, masses[i].top);
        for (int i = 0; i < ARGMAX_GROUPS; ++i) sum += masses[i].sum * std::exp(double(masses[i].top - top));
        return 1 / sum;
    }
    // `slot`, below DRAFT_CHATS, says where the result goes.
    void launch_argmax(int row, int slot) {
        constexpr int GROUP_COLS = VOCAB / ARGMAX_GROUPS;
        for (const HeadShare& share : head_) {
            const int cols = share.view.cols;
            HIP_CHECK(hipSetDevice(share.device));
            argmax<<<cols / GROUP_COLS, 256, 0, share.queue->stream>>>(share.logits + size_t(row) * cols, cols, picks_.get() + slot * ARGMAX_GROUPS + share.first / GROUP_COLS);
        }
        HIP_CHECK(hipSetDevice(0));
    }
    void launch_argmax(int row) { launch_argmax(row, row); }
    // The token that launch_argmax found, once its streams are done.
    int greedy_token(int slot) {
        constexpr int GROUP_COLS = VOCAB / ARGMAX_GROUPS;
        Pick* picks = picks_.get() + slot * ARGMAX_GROUPS;
        // Each card counts from its own first column.
        for (const HeadShare& share : head_)
            for (int i = 0; i < share.view.cols / GROUP_COLS; ++i) {
                Pick& pick = picks[share.first / GROUP_COLS + i];
                if (pick.index >= 0) pick.index += share.first;
            }
        return best_pick(picks, ARGMAX_GROUPS);
    }
    // Goes back to the latest known state at or before `limit`, given that the
    // first `common` cached tokens are still wanted. Returns its position.
    int resume(int common, int limit) {
        char* state = session_->gdp_state;
        limit = std::min(limit, common);
        Snapshot* best = nullptr;
        for (Snapshot& snapshot : session_->snapshots) {
            if (snapshot.position > common) snapshot.position = -1;
            if (snapshot.position >= 0 && snapshot.position <= limit && (!best || snapshot.position > best->position)) best = &snapshot;
        }
        if (position() > 0 && position() <= limit) return position();
        if (best) {
            best->used = ++clock_;
            if (gdp_state_bytes_) HIP_CHECK(hipMemcpyAsync(state, best->state, gdp_state_bytes_, hipMemcpyHostToDevice, trunk_.stream));
        } else if (gdp_state_bytes_) {
            HIP_CHECK(hipMemsetAsync(state, 0, gdp_state_bytes_, trunk_.stream));
        }
        session_->cached.resize(best ? best->position : 0);
        return position();
    }
    // Replaces an unused snapshot, or else the one unused for longest.
    void save_snapshot() {
        Snapshot* target = &session_->snapshots[0];
        for (Snapshot& snapshot : session_->snapshots) {
            if (snapshot.position == position()) return;
            auto age = [](const Snapshot& s) { return s.position < 0 ? 0 : s.used; };
            if (age(snapshot) < age(*target)) target = &snapshot;
        }
        if (!target->state && gdp_state_bytes_)
            HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&target->state), gdp_state_bytes_, 0));
        target->position = position();
        target->used = ++clock_;
        if (gdp_state_bytes_) HIP_CHECK(hipMemcpyAsync(target->state, session_->gdp_state, gdp_state_bytes_, hipMemcpyDeviceToHost, trunk_.stream));
    }
    // How many of the next `remaining` tokens one call may take.
    // Tokens on both sides of TOPK attend differently and never share a call.
    int batch_size(int remaining) const {
        int count = std::min(batch_, remaining);
        return position() < TOPK ? std::min(count, TOPK - position()) : count;
    }
    // Runs ids[position()] up to `stop`. The calls overlap, each one block behind
    // the call before it, so that one uses the trunk while another uses the
    // experts. Every stream still runs a block's calls in order, so the results
    // are those of one call after the other. Once `step` returns false, only the
    // calls already begun are finished. Returns the call that ends the prompt.
    std::optional<Part> run_prompt(const std::vector<int>& ids, int stop, const Step& step) {
        struct Call { Lane* lane; Part part; size_t block; };
        std::deque<Call> calls;
        std::optional<Part> last;
        const int prompt = ids.size();
        bool going = true;
        for (size_t begun = 0; !calls.empty() || (going && position() < stop);) {
            if (going && position() < stop && calls.size() < lanes_.size()) {
                const Part part{session_, ids.data() + position(), 0, batch_size(stop - position()), position()};
                Call& call = calls.emplace_back(&lanes_[begun++ % lanes_.size()], part, 0);
                begin_call(*call.lane, {&call.part, 1}, part.count);
            }
            for (Call& call : calls) {
                if (call.block > 0) finish_block(*call.lane, plan_[call.block - 1], call.part.count);
                if (call.block < plan_.size()) start_block(*call.lane, plan_[call.block], {&call.part, 1}, call.part.count, false);
                ++call.block;
            }
            const Call call = calls.front();
            if (call.block <= plan_.size()) continue;
            calls.pop_front();
            const Part& part = call.part;
            const int end = part.position + part.count;
            end_call(*call.lane, part.count, end == prompt ? 1 : 0);
            if (end == prompt) {
                last = part;
                continue;
            }
            if (drafting_) add_draft_rows(*call.lane, 0, part.position, part.count, ids[end]);
            going = step(part.tokens, part.count, -1) && going;
        }
        return last;
    }
    // Runs the generation steps in `parts`, `count` tokens in total, in a single
    // call. Leaves the logits after each token, and what drop_drafts needs
    // for the parts with a draft.
    void run_tokens(std::span<const Part> parts, int count) {
        Lane& lane = lanes_[0];
        begin_call(lane, parts, count);
        for (const BlockPlan& block : plan_) {
            auto started = std::chrono::steady_clock::now();
            start_block(lane, block, parts, count, true);
            finish_block(lane, block, count);
            if (!profile_) continue;
            HIP_CHECK(hipStreamSynchronize(trunk_.stream));
            profile_ms_[block.id] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        }
        end_call(lane, count, count);
    }
    void begin_call(Lane& lane, std::span<const Part> parts, int count) {
        for (const Part& part : parts) part.session->cached.insert(part.session->cached.end(), part.tokens, part.tokens + part.count);
        hipStream_t stream = trunk_.stream;
        HIP_CHECK(hipSetDevice(0));
        if (block_only_) {
            const char* fixture = getenv("STREAMS_INPUT");
            std::vector<float> initial(size_t(count) * H * 3);
            std::ifstream input(fixture, std::ios::binary);
            input.seekg(size_t(parts[0].position) * H * 3 * sizeof(float));
            input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
            if (!input) throw std::runtime_error("invalid per-token STREAMS_INPUT fixture");
            HIP_CHECK(hipMemcpy(lane.streams, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        } else {
            // The lane's previous call has read its rows: it waited for the
            // routes of its MoE blocks, which come after them.
            for (const Part& part : parts) copy_embeddings(part.tokens, part.count, lane.embeddings.get() + size_t(part.row) * H);
            embedding<<<dim3(blocks(H), count), 256, 0, stream>>>(lane.embeddings.get(), lane.streams);
        }
    }
    void end_call(Lane& lane, int count, int picks) {
        last_lane_ = &lane;
        hipStream_t stream = trunk_.stream;
        if (block_only_ || (!picks && !drafting_ && !logits_out_)) return;
        wide_read_norm<<<count, 256, 0, stream>>>(lane.streams, head_read_, head_norm_, head_input_);
        if (!logits_out_) {
            if (picks) compute_logits(head_input_ + (count - picks) * H, 0, picks);
            return;
        }
        for (int t = 0; t < count; ++t) {
            compute_logits(head_input_ + t * H, 0, 1);
            const auto values = read_logits(0);
            std::ofstream file(logits_out_, std::ios::binary | std::ios::app);
            file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        }
    }
    // Computes `count` rows of logits, from `row` on, from as many rows of
    // `hidden` on R9700-0. The host must have waited for the previous ones.
    void compute_logits(const float* hidden, int row, int count) {
        if (head_.size() > 1) {
            for (const HeadShare& share : head_)
                if (share.device) copy_words<<<blocks(count * H), 256, 0, trunk_.stream>>>(hidden, share.input, count * H);
            HIP_CHECK(hipEventRecord(head_input_ready_, trunk_.stream));
        }
        for (size_t hi = 0; hi < head_.size(); ++hi) {
            const HeadShare& share = head_[hi];
            HIP_CHECK(hipSetDevice(share.device));
            if (share.device) HIP_CHECK(hipStreamWaitEvent(share.queue->stream, head_input_ready_, 0));
            if (hi < fitq_head_.size() && fitq_head_[hi].active) fitq_linear_exec(fitq_head_[hi].dl, count, share.device ? share.input : hidden, share.logits + size_t(row) * size_t(share.view.cols), false, share.device, share.queue->stream, false, true, -1, "output.weight");
            else { cov_note_exl3_replaced(); linear(*share.queue, share.view, count, share.device ? share.input : hidden, share.logits + size_t(row) * share.view.cols); }
        }
        HIP_CHECK(hipSetDevice(0));
    }
    std::vector<float> read_logits(int row) {
        std::vector<float> logits(VOCAB);
        for (const HeadShare& share : head_) {
            const size_t cols = share.view.cols;
            HIP_CHECK(hipSetDevice(share.device));
            HIP_CHECK(hipMemcpyAsync(logits.data() + share.first, share.logits + row * cols, cols * sizeof(float), hipMemcpyDeviceToHost,
                                     share.queue->stream));
        }
        for (const HeadShare& share : head_) HIP_CHECK(hipStreamSynchronize(share.queue->stream));
        HIP_CHECK(hipSetDevice(0));
        return logits;
    }
    // Picks a token from one row of logits.
    int next_token(int row, const Sampling& sampling, std::mt19937_64& random) {
        if (block_only_) {
            HIP_CHECK(hipStreamSynchronize(trunk_.stream));
            return 0;
        }
        if (sampling.temperature > 0) return sample(read_logits(row), sampling, random);
        launch_argmax(row, 0);
        for (const HeadShare& share : head_) HIP_CHECK(hipStreamSynchronize(share.queue->stream));
        return greedy_token(0);
    }
    const bool profile_ = getenv("PROFILE_BLOCKS") != nullptr;
    // Most drafts per step of a chat that generates alone, and of each of two that share their steps. The others are the least probabilities, in percent, of the first draft to
    // try a second one, and of both together to use it.
    const int most_picks_ = 1 + std::clamp(env_int("DRAFTS", 2), 1, MAX_PICKS - 1);
    const int shared_picks_ = 1 + std::clamp(env_int("DRAFTS_SHARED", 2), 1, MAX_PICKS - 1);
    const double second_draft_from_ = env_int("DRAFT_SECOND_FROM", 70) / 100.0, third_row_from_ = env_int("DRAFT_BOTH_FROM", 40) / 100.0;
    const char* const logits_out_ = getenv("LOGITS_OUT");
    const char* const dump_gdp_ = getenv("DUMP_GDP");
    const char* const dump_attention_ = getenv("DUMP_ATTENTION_STREAMS");
    const char* const dump_dense_ = getenv("DUMP_DENSE");
    // Tokens per call; the size of every buffer below. The dumps describe a
    // single token.
    const int batch_ = dump_gdp_ || dump_attention_ || dump_dense_ || getenv("DUMP_STREAMS")
        ? 1 : std::clamp(env_int("PREFILL_BATCH", MAX_TOKENS), 1, MAX_TOKENS);
    std::vector<DsaState> dsa_states_;  // the rows of both sessions
    std::vector<GdpState> gdp_states_;  // of the first session
    std::vector<BlockPlan> plan_;
    std::vector<uint8_t> token_table_;
    const uint16_t *head_read_ = nullptr, *head_norm_ = nullptr;
    // The output matrix, cut by columns if the manifest names several cards for
    // it. Each keeps its columns of the logits. The others than R9700-0 use their
    // expert queue, which is idle by then.
    struct HeadShare {
        engine::Exl3View view;
        const Queue* queue;
        float *input, *logits;  // input: nullptr on R9700-0
        int device, first;      // first column
    };
    std::vector<HeadShare> head_;
    hipEvent_t head_input_ready_;
    // RAII slab per (EXL3 layer, owner device) for relocated EXL3 expert weights.
    // Declared after devices_ so destroyed before devices_ on normal OR exception exit; removes interior pointers before ~Device.
    struct RelocSlab {
        void* ptr = nullptr;
        size_t cap = 0, used = 0;
        int device = -1, layer = -1;
        FullDevice* dev_obj = nullptr;
        std::vector<std::string> names;
        RelocSlab() = default;
        RelocSlab(const RelocSlab&) = delete;
        RelocSlab& operator=(const RelocSlab&) = delete;
        ~RelocSlab() {
            if (dev_obj) {
                for (const std::string& nm : names) {
                    dev_obj->weights.erase(nm);
                    dev_obj->weight_sizes.erase(nm);
                }
            }
            if (ptr) {
                (void)hipSetDevice(device);
                (void)hipFree(ptr);
                ptr = nullptr;
            }
        }
    };
    std::map<std::pair<int, int>, RelocSlab> reloc_slabs_;
    std::array<size_t, 3> reloc_slab_bytes_dev_{{0, 0, 0}};
    // K5c FITQ2 provider state (all empty/null by default; only allocated when K5_PLAN_JSON env is set)
    std::unique_ptr<fitq::k5::HipSlabBackend> fitq_backend_;
    std::unique_ptr<fitq::k5::HipPinnedAllocator> fitq_pinned_alloc_;
    std::unique_ptr<fitq::k5::PinnedPool> fitq_pool_;
    std::unique_ptr<fitq::k5::LinuxMemFloorSource> fitq_memsrc_;
    std::unique_ptr<fitq::SafetensorsSource> fitq_src_;
    std::unique_ptr<fitq::k5::WeightLoader> fitq_loader_;
    const fitq::k5::FitqWeightProvider* fitq_prov_ = nullptr;
    std::vector<int> fitq_exl3_layers_;
    std::vector<fitq::k5::FitqAttnLinear> fitq_head_;
    uintptr_t fitq_stream_bound_[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    std::array<HostBuffer<int>, 3> fitq_idx_host_;
    // Per device, the 512 expert pairs of every FITQ2 layer. Written once after loading, so launches never wait for a copy.
    std::array<fitq::FitqDeviceExpertPair*, 3> fitq_expert_tables_{};
    std::map<int, int> fitq_table_index_;  // layer -> its table
    std::array<std::array<hipEvent_t, 8>, 3> fitq_idx_h2d_ev_{}, fitq_idx_rtr_ev_{};
    std::array<std::array<bool, 8>, 3> fitq_idx_h2d_ok_{}, fitq_idx_rtr_ok_{};
    std::array<uint32_t, 3> fitq_idx_ring_{0, 0, 0};
    bool fitq_idx_events_created_ = false;
    int fitq_idx_rtr_ev_dev_ = 0;
    int fitq_prepared_router_device_ = -1;
    void destroy_fitq_idx_events() {
        if (!fitq_idx_events_created_) return;
        int prev_dev = -1;
        (void)hipGetDevice(&prev_dev);
        for (int d = 0; d < 3; ++d) {
            (void)hipSetDevice(d);
            for (int s = 0; s < 8; ++s) {
                if (fitq_idx_h2d_ev_[d][s]) { (void)hipEventDestroy(fitq_idx_h2d_ev_[d][s]); fitq_idx_h2d_ev_[d][s] = nullptr; }
                fitq_idx_h2d_ok_[d][s] = false;
            }
        }
        (void)hipSetDevice(fitq_idx_rtr_ev_dev_);
        for (int d = 0; d < 3; ++d) {
            for (int s = 0; s < 8; ++s) {
                if (fitq_idx_rtr_ev_[d][s]) { (void)hipEventDestroy(fitq_idx_rtr_ev_[d][s]); fitq_idx_rtr_ev_[d][s] = nullptr; }
                fitq_idx_rtr_ok_[d][s] = false;
            }
        }
        if (prev_dev >= 0) (void)hipSetDevice(prev_dev);
        fitq_idx_events_created_ = false;
    }
    Queue trunk_;
    // Drafts one token per step if the manifest has the multi-token-prediction
    // layer. DRAFT=0 turns it off.
    bool drafting_ = false;
    // Runs the routed path of every MoE block around the experts: gate, top 10,
    // down, sum, norm and up. The manifest names its device. On R9700-0 it
    // shares the trunk's stream, elsewhere it runs next to the mixer.
    int router_device_ = 0;
    bool cov_checked_ = false, cov_enabled_ = false, cov_done_ = false;
    std::string cov_dir_;
    std::set<std::string> cov_nonexp_mks_;
    std::set<int> cov_fitq2_moe_, cov_exl3_moe_;
    long long cov_exl3_replaced_nonexp_ = 0;
    Queue router_;
    std::array<Queue, 3> expert_queues_;
    // Device buffers on R9700-0, shared by all blocks. Those that depend on the
    // token hold one entry per token of the batch.
    float *normed_, *head_input_, *update_;
    static constexpr int ARGMAX_GROUPS = 64;
    HostBuffer<Pick> picks_;
    HostBuffer<Mass> masses_;
    SharedDrafter shared_drafter_{};
    float *qkv_, *q_norm_, *iq_, *kw_, *ik_, *index_weights_, *scores_, *q_scales_, *attention_, *attention_weights_, *attention_totals_;
    unsigned char* index_q_;
    int *selected_, *topk_counts_, *topk_histogram_;
    uint16_t* topk_offsets_;
    float *gq_, *gk_, *gv_, *decay_, *beta_, *gdp_gate_, *gdp_output_, *gdp_gated_, *debug_mixer_ = nullptr;
    float *ffn_hidden_, *moe_shortcut_;
    // Device buffers on the router's device.
    float *router_input_, *router_logits_, *latent_sum_, *latent_norm_;
    // The product lists of a device: the two weight tables, then the token and
    // the slot (token * ROUTED + route) of each product.
    struct ExpertBuffers {
        char* lists;
        float* hidden;
        std::vector<int> slots;
        std::vector<const engine::Exl3View*> w1, w2;
    };
    std::array<ExpertBuffers, 3> expert_buffers_;
    // What a call keeps while others run: its streams and whatever start_block
    // leaves for finish_block. Everything else is free again within one of them.
    //
    // This is how the devices exchange data, in the order of a block. Each
    // stream waits for the event before it reads:
    //   trunk    shortcut         shortcut_ready
    //   router   (none)           routing, shortly before the ids: wakes Strix Halo
    //   router   ids              routed (the host waits)
    //   router   latents          latents_ready
    //   experts  outputs by slot  experts_done, by device
    //   router   up               summed
    // The chain runs through every stream, so nothing uses a block's data any
    // more when the same call's next block overwrites it. The vectors are BF16
    // words. Those between the trunk and the router are on R9700-0, and the
    // router reaches them over the link, so that the trunk never waits for one.
    // The others are in host memory, as Strix Halo uses them too. In prefill
    // the expert outputs are collected in the router's memory: the R9700s write
    // there, and the router copies what Strix Halo wrote to host memory.
    struct Lane {
        float *streams, *shared;  // on R9700-0
        uint16_t *shortcut, *up;  // on R9700-0
        float* route_weights;     // on the router's device
        uint16_t* collected;      // on the router's device
        HostBuffer<uint16_t> embeddings, draft_embeddings;  // rows of the token table
        HostBuffer<uint16_t> latents, expert_outputs;
        HostBuffer<int> route_ids;
        std::array<HostBuffer<char>, 3> expert_lists;
        hipEvent_t shortcut_ready, routing, routed, latents_ready, summed;
        std::array<hipEvent_t, 3> experts_done;
    };
    static constexpr int MAX_LANES = 4;
    std::vector<Lane> lanes_;
    Lane* last_lane_ = nullptr;  // of the call that ended last

    static constexpr const char* DRAFT_TENSORS[] = {"w1.trellis", "w1.suh", "w1.svh", "w2.trellis", "w2.suh", "w2.svh"};
    static constexpr const char* DRAFT_INPUT_SIGNS = "mtp_layers.0.experts.gate_up.signs";
    static constexpr const char* FITQ_DRAFT_TENSORS[] = {"gate_up.streams", "gate_up.s_row", "gate_up.out_signs", "down.streams", "down.s_row", "down.out_signs", "down.signs"};
    static std::string draft_expert_name(int expert) { return "mtp_layers.0.experts." + std::to_string(expert) + "."; }
    void projection(const std::string& prefix, int device = 0) {
        for (const char* suffix : {".trellis", ".suh", ".svh"}) devices_[device]->load(source_, prefix + suffix);
    }
    bool fitq_active_provider() const { return fitq_prov_ && fitq_prov_->loaded(); }
    bool fitq_layer_experts_active(int L) const {
        return fitq_active_provider() && fitq_prov_->has_expert_layer(L) && fitq_prov_->moe_layer_format(L) == fitq::k5::LIN_FMT_FITQ2;
    }
    bool fitq_nonexp_item_active(const std::string& mk) const {
        return fitq_active_provider() && fitq_prov_->has_nonexp_linear(mk);
    }

    void init_fitq_provider(const std::string& plan_json_path, const std::string& prepared_json_path, const std::string& fitq_ckpt_dir) {
        nlohmann::json pj, prepj;
        { std::ifstream f(plan_json_path); if (!f) throw std::runtime_error("cannot open K5_PLAN_JSON " + plan_json_path); pj = nlohmann::json::parse(f); }
        { std::ifstream f(prepared_json_path); if (!f) throw std::runtime_error("cannot open K5_PREPARED_JSON"); prepj = nlohmann::json::parse(f); }
        fitq::k5::K5Data data = fitq::k5::K5Data::from_json(prepj);
        std::vector<int> exl3_layers = pj.at("exl3_moe_layers").get<std::vector<int>>();
        int64_t halo_cap_bytes = pj.at("halo_cap_bytes").get<int64_t>();
        auto rc = pj.at("routes_counts").get<std::vector<uint64_t>>();
        auto rt = pj.at("routes_tokens").get<std::vector<int>>();
        uint64_t t_slice = pj.value("t_slice", uint64_t(263));
        for (int layer : pj.value("keys_on_card1", std::vector<int>())) keys_on_card1_.insert(layer);
        const uint64_t ws_cap_dev = fitq::k5::K5_GIB / 4ull;
        double hcap_gib = double(halo_cap_bytes) / double(fitq::k5::K5_GIB);
        int64_t halo_ws_st_cap = int64_t(std::llround((data.halo_max_gib - hcap_gib) * double(fitq::k5::K5_GIB)));
        if (halo_ws_st_cap < 0) throw std::runtime_error("K5 halo staging cap negative (halo cap exceeds halo_max_gib)");
        const uint64_t pinned_reserve = 128ull * 1024ull * 1024ull;
        std::vector<int> fixed_owners;
        if (pj.value("fixed_owners", false)) fixed_owners = pj.at("owners_flat").get<std::vector<int>>();
        fitq::k5::K5SetPlan plan = fitq::k5::build_set_plan(data, exl3_layers, halo_cap_bytes, rc, rt, t_slice,
                                                           sizeof(fitq::FitqDeviceExpertPair), ws_cap_dev, halo_ws_st_cap,
                                                           pinned_reserve, true, pj.value("fixed_owners", false) ? &fixed_owners : nullptr);
        if (!plan.fit_ok) throw std::runtime_error("K5 placement plan fails cap/workspace/VRAM envelope on live rebuild");
        if (pj.contains("owners_flat")) {
            auto want_owners = pj.at("owners_flat").get<std::vector<int>>();
            if (want_owners != plan.owners_flat) throw std::runtime_error("K5 live rebuilt owners_flat != recorded owners_flat");
        }

        fitq_backend_ = std::make_unique<fitq::k5::HipSlabBackend>();
        fitq_pinned_alloc_ = std::make_unique<fitq::k5::HipPinnedAllocator>();
        fitq_pool_ = std::make_unique<fitq::k5::PinnedPool>(fitq_pinned_alloc_.get(), 128ull * 1024ull * 1024ull, 32ull * 1024ull * 1024ull);
        fitq_memsrc_ = std::make_unique<fitq::k5::LinuxMemFloorSource>();
        fitq_src_ = std::make_unique<fitq::SafetensorsSource>(fitq_ckpt_dir);
        fitq::k5::LoadConfig cfg;
        fitq_loader_ = std::make_unique<fitq::k5::WeightLoader>(fitq_backend_.get(), fitq_pool_.get(), fitq_memsrc_.get(), cfg);
        auto res = fitq_loader_->load(data, plan, *fitq_src_, exl3_layers);
        if (!res.ok) throw std::runtime_error("K5 live weight load failed: " + res.error_code + " stage=" + res.stage + " " + res.detail);
        if (res.pinned_after_load_bytes != 0) throw std::runtime_error("K5 pinned pool not zero after load");
        fitq_prov_ = fitq_loader_->provider();
        fitq_exl3_layers_ = exl3_layers;
        for (int d = 0; d < 3; ++d) fitq_idx_host_[d] = host_buffer<int>(393216);
        std::vector<fitq::FitqDeviceExpertPair> tables;
        for (int layer : data.moe_layers) {
            if (std::find(exl3_layers.begin(), exl3_layers.end(), layer) != exl3_layers.end()) continue;
            fitq_table_index_[layer] = int(tables.size() / 512);
            for (int e = 0; e < 512; ++e)
                if (!fitq_prov_->get_expert_pair(layer, e, tables.emplace_back()))
                    throw std::runtime_error("provider missing expert pair during table build");
        }
        if (!tables.empty()) {
            const size_t bytes = tables.size() * sizeof(tables[0]);
            int previous = 0;
            HIP_CHECK(hipGetDevice(&previous));
            for (int d = 0; d < 3; ++d) {
                HIP_CHECK(hipSetDevice(d));
                HIP_CHECK(hipMalloc(&fitq_expert_tables_[d], bytes));
                HIP_CHECK(hipMemcpy(fitq_expert_tables_[d], tables.data(), bytes, hipMemcpyHostToDevice));
            }
            HIP_CHECK(hipSetDevice(previous));
        }
        fitq_idx_rtr_ev_dev_ = data.router_device;
        fitq_prepared_router_device_ = data.router_device;
        int prev_dev_ev = 0;
        HIP_CHECK(hipGetDevice(&prev_dev_ev));
        fitq_idx_events_created_ = true;
        try {
            for (int d = 0; d < 3; ++d) {
                HIP_CHECK(hipSetDevice(d));
                for (int s = 0; s < 8; ++s) {
                    HIP_CHECK(hipEventCreateWithFlags(&fitq_idx_h2d_ev_[d][s], hipEventDisableTiming));
                    fitq_idx_h2d_ok_[d][s] = false;
                }
            }
            HIP_CHECK(hipSetDevice(fitq_idx_rtr_ev_dev_));
            for (int d = 0; d < 3; ++d) {
                for (int s = 0; s < 8; ++s) {
                    HIP_CHECK(hipEventCreateWithFlags(&fitq_idx_rtr_ev_[d][s], hipEventDisableTiming));
                    fitq_idx_rtr_ok_[d][s] = false;
                }
            }
            HIP_CHECK(hipSetDevice(prev_dev_ev));
        } catch (...) {
            destroy_fitq_idx_events();
            throw;
        }
        std::cout << "K5 FITQ2 provider loaded: fitq_slabs=" << res.slabs_loaded
                  << " nonshared_pieces=" << res.nonshared_loaded_count
                  << " nonexp_mk=" << fitq_loader_->provider()->nonexp_mks_.size() << " exl3_layers=" << exl3_layers.size()
                  << " nonexp_fitq2_linears=" << fitq_loader_->provider()->nonexp_mks_.size()
                  << " fitq2_expert_layers=" << (int(data.moe_layers.size()) - int(exl3_layers.size()))
                  << " exl3_expert_layers=" << exl3_layers.size()
                  << " pinned_peak_bytes=" << res.pinned_peak_bytes << "\n";
    }

    uint8_t* fitq_ws_base(int dev) const {
        if (!fitq_loader_) return nullptr;
        for (const auto& r : fitq_loader_->allocations())
            if (r.workspace && r.dev == dev) return reinterpret_cast<uint8_t*>(r.base);
        return nullptr;
    }

    fitq::k5::K5WsOffsets fitq_ws_offsets_for_dev(int dev) const {
        fitq::k5::K5WsOffsets wso = fitq::k5::compute_k5_ws_offsets(
            fitq_prov_->max_nonexp_k_for_dev(dev), fitq_prov_->max_bf16_n_for_dev(dev),
            fitq_prov_->linear_slice_tokens(), fitq::k5::K5_EXPERT_CALL_PRODUCTS, sizeof(fitq::FitqDeviceExpertPair));
        if (wso.total_used > fitq_prov_->workspace_budget_bytes(dev))
            throw std::runtime_error("FITQ2 workspace layout exceeds budget on dev " + std::to_string(dev));
        return wso;
    }

    // Matrices that share the input of a slice; launched reports whether one call ran all of them.
    struct FanCall { const fitq::FitqDeviceLinear* dls[fitq::K3_MAX_FAN]; float* ys[fitq::K3_MAX_FAN]; int n = 0; bool launched = false; };
    // Executes ONE linear slice (count <= linear_slice() and <= t_slice) on device dev stream stream.
    // y_out points to the destination slice start; when y_bf16 false, writes float32 directly into y_out.
    // reuse_input: the previous slice on this stream left the same input, rotated with the same signs, in the workspace.
    void fitq_linear_slice_exec(const fitq::FitqDeviceLinear& dl, int count, const float* x, void* y_out,
                                bool y_bf16, int dev, bool activated, hipStream_t stream, bool is_head = false, bool reuse_input = false, FanCall* fan = nullptr) {
        if (tokens_bad_check(count, dl)) throw std::runtime_error("bad FITQ2 slice dims/tokens");
        uint8_t* ws_base = fitq_ws_base(dev);
        if (!ws_base) throw std::runtime_error("missing FITQ2 workspace on device " + std::to_string(dev));
        fitq::k5::K5WsOffsets wso = fitq_ws_offsets_for_dev(dev);
        if (uint64_t(dl.K) > fitq_prov_->max_nonexp_k_for_dev(dev) || uint64_t(dl.N) > fitq_prov_->max_nonexp_n_for_dev(dev))
            throw std::runtime_error("FITQ2 linear K/N exceeds per-device workspace maxK/maxN");
        if (dev >= 0 && dev < 3) {
            uintptr_t stag = reinterpret_cast<uintptr_t>(stream); if (stag == 0) stag = 1;
            int slot = is_head ? 1 : 0;
            if (fitq_stream_bound_[dev][slot] == 0) fitq_stream_bound_[dev][slot] = stag;
            else if (fitq_stream_bound_[dev][slot] != stag) throw std::runtime_error("FITQ2 linear scratch region reused on a different stream (WS_SAFE)");
        }
        float* x_rot = reinterpret_cast<float*>(ws_base + (is_head ? wso.hx_rot : wso.x_rot));
        int8_t* q8 = reinterpret_cast<int8_t*>(ws_base + (is_head ? wso.hq8 : wso.q8));
        float* sx = reinterpret_cast<float*>(ws_base + (is_head ? wso.hsx : wso.sx));
        float* cb8 = reinterpret_cast<float*>(ws_base + (is_head ? wso.hcb8 : wso.cb8));
        float* sin_ws = reinterpret_cast<float*>(ws_base + (is_head ? wso.hsin : wso.sin_f32));
        { int kb_rc = fitq::fitq_ks_ws_bind(dev, stream, reinterpret_cast<void*>(ws_base + (is_head ? wso.hks_ws : wso.ks_ws)));
          if (kb_rc != 0) throw std::runtime_error("fitq_ks_ws_bind failed rc=" + std::to_string(kb_rc)); }
        (void)sin_ws;
        if (!dl.s_in_bits && !dl.s_in_pm1) throw std::runtime_error("FITQ2 linear missing input signs");
        if (y_bf16 && uint64_t(dl.N) > fitq_prov_->max_bf16_n_for_dev(dev))
            throw std::runtime_error("FITQ2 BF16 linear N exceeds per-device max_bf16_N workspace");
        float* y_f32 = y_bf16 ? reinterpret_cast<float*>(ws_base + (is_head ? wso.hy_f32 : wso.y_f32)) : static_cast<float*>(y_out);
        if (reuse_input) {
        } else if (dl.rot_in == 128 && dl.s_in_bits) {
            fitq_input_a8_fused_launch(x, dl.s_in_bits, nullptr, count, dl.K, dl.rot_in, q8, sx, cb8, stream);
        } else {
            const float* sin_ptr = dl.s_in_pm1;
            if (dl.s_in_bits) {
                k5_unpack_signs_pm1<<<unsigned((dl.K + 255) / 256), 256, 0, stream>>>(dl.s_in_bits, sin_ws, dl.K);
                sin_ptr = sin_ws;
            }
            fitq::launch_input_hadamard_f32(x, sin_ptr, x_rot, count, dl.K, dl.rot_in, stream);
            fitq::launch_a8_quant_128(x_rot, count, dl.K, q8, sx, cb8, stream);
        }
        fitq::FitqDeviceLinear dl_local = dl;
        const fitq::FitqDeviceActA8 act{q8, sx, cb8};
        if (fan) {  // the caller checked that all of them take this input
            const int rc_fan = fitq::fitq_linear_launch_fan(fan->dls, fan->ys, fan->n, act, count, stream);
            if (rc_fan < 0) throw std::runtime_error("fitq_linear_launch_fan failed rc=" + std::to_string(rc_fan));
            fan->launched = rc_fan == 0;
            if (fan->launched) return;
        }
        const bool fused = activated && dl.rot_out == 128;
        int rc = fused ? fitq::fitq_linear_launch_activated(&dl_local, act, count, y_f32, stream)
                       : fitq::fitq_linear_launch(&dl_local, 1, act, nullptr, count, y_f32, 0, stream);
        if (rc != 0) throw std::runtime_error("fitq_linear_launch failed rc=" + std::to_string(rc));
        if (activated && !fused) {
            size_t n = size_t(count) * size_t(dl.N);
            k5_activated_inplace<<<unsigned((n + 255) / 256), 256, 0, stream>>>(y_f32, n);
        }
        if (y_bf16) {
            // y_out is on the other R9700 or in mapped host memory; the router writes to both directly.
            size_t n = size_t(count) * size_t(dl.N);
            k5_f32_to_bf16_rne<<<unsigned((n + 255) / 256), 256, 0, stream>>>(y_f32, static_cast<uint16_t*>(y_out), n);
        }
        if (hipGetLastError() != hipSuccess) throw std::runtime_error("FITQ2 linear kernel launch error");
    }

    static bool tokens_bad_check(int count, const fitq::FitqDeviceLinear& dl) {
        return count <= 0 || count > 263 || dl.rot_in != 128 || (dl.K % 128) != 0 || (dl.N % 16) != 0 || !dl.streams || !dl.s_row;
    }

    void fitq_linear_exec(const fitq::FitqDeviceLinear& dl, int tokens, const float* x, void* y_out,
                          bool y_bf16, int dev, hipStream_t stream, bool activated = false, bool is_head = false,
                          int cov_L = -1, const char* cov_suffix = nullptr) {
        if (cov_active() && cov_suffix) cov_note_fitq_linear(cov_L, cov_suffix);
        if (tokens <= 0) return;
        int prev_dev = 0;
        HIP_CHECK(hipGetDevice(&prev_dev));
        try {
            HIP_CHECK(hipSetDevice(dev));
            size_t row_bytes = size_t(dl.N) * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
            char* y_bytes = static_cast<char*>(y_out);
            for (int first = 0, count; first < tokens; first += count) {
                count = linear_slice(tokens - first);
                fitq_linear_slice_exec(dl, count, x + size_t(first) * size_t(dl.K), y_bytes + size_t(first) * row_bytes,
                                       y_bf16, dev, activated, stream, is_head);
            }
        } catch (...) {
            (void)hipSetDevice(prev_dev);
            throw;
        }
        HIP_CHECK(hipSetDevice(prev_dev));
    }

    struct FitqFan { const fitq::FitqDeviceLinear& dl; float* y; const char* cov_suffix; };
    // Trunk projections of one input. Each slice is rotated once for all projections that share their input signs.
    void fitq_fan_exec(std::initializer_list<FitqFan> fan, int tokens, const float* x, hipStream_t stream, int cov_L) {
        if (cov_active()) for (const FitqFan& f : fan) cov_note_fitq_linear(cov_L, f.cov_suffix);
        HIP_CHECK(hipSetDevice(0));
        for (int first = 0, count; first < tokens; first += count) {
            count = linear_slice(tokens - first);
            const fitq::FitqDeviceLinear* last = nullptr;
            if (count <= fitq::K3_SMALL_STEP && fan.size() <= size_t(fitq::K3_MAX_FAN)) {
                FanCall call;
                const fitq::FitqDeviceLinear& head = fan.begin()->dl;
                bool shared = head.s_in_bits != nullptr;
                for (const FitqFan& f : fan) {
                    shared = shared && f.dl.s_in_bits == head.s_in_bits && f.dl.K == head.K && f.dl.rot_in == head.rot_in;
                    call.dls[call.n] = &f.dl;
                    call.ys[call.n++] = f.y + size_t(first) * f.dl.N;
                }
                if (shared) {
                    fitq_linear_slice_exec(head, count, x + size_t(first) * head.K, call.ys[0], false, 0, false, stream, false, false, &call);
                    if (call.launched) continue;
                    last = &head;  // its input is in the workspace and its own launch is done
                }
            }
            for (const FitqFan& f : fan) {
                if (&f.dl == last) continue;
                const bool reuse = last && f.dl.s_in_bits && f.dl.s_in_bits == last->s_in_bits && f.dl.K == last->K && f.dl.rot_in == last->rot_in;
                fitq_linear_slice_exec(f.dl, count, x + size_t(first) * f.dl.K, f.y + size_t(first) * f.dl.N, false, 0, false, stream, false, reuse);
                last = &f.dl;
            }
        }
    }

    void fitq_feed_forward(const fitq::FitqDeviceLinear& dl1, const fitq::FitqDeviceLinear& dl2, int tokens,
                           const float* x, float* hidden, float* y, hipStream_t stream,
                           int cov_L = -1, const char* cov_sub = nullptr) {
        if (cov_active() && cov_sub) cov_note_feed_keys(cov_L, cov_sub);
        if (tokens <= 0) return;
        int prev_dev = 0;
        HIP_CHECK(hipGetDevice(&prev_dev));
        try {
            HIP_CHECK(hipSetDevice(0));
            for (int first = 0, count; first < tokens; first += count) {
                count = linear_slice(tokens - first);
                fitq_linear_slice_exec(dl1, count, x + size_t(first) * size_t(dl1.K), hidden, false, 0, true, stream);
                fitq_linear_slice_exec(dl2, count, hidden, y + size_t(first) * size_t(dl2.N), false, 0, false, stream);
            }
        } catch (...) {
            (void)hipSetDevice(prev_dev);
            throw;
        }
        HIP_CHECK(hipSetDevice(prev_dev));
    }

    static size_t align256_sz(size_t x) { return (x + 255) & ~size_t(255); }

    void ensure_reloc_slab(int layer_L, int device) {
        const std::pair<int, int> key(layer_L, device);
        if (reloc_slabs_.count(key)) return;
        size_t cap = 0;
        const std::string lprefix = "layers." + std::to_string(layer_L) + ".experts.";
        for (int e = 0; e < 512; ++e) {
            std::string ep = lprefix + std::to_string(e) + ".";
            int owner_e = fitq_prov_->expert_owner_device(layer_L, e);
            if (owner_e != device || owner_e == source_.at(ep + "w1.trellis").device) continue;
            for (const char* w : {"w1", "w2"}) {
                for (const char* s : {".trellis", ".suh", ".svh"}) {
                    const std::string nm = ep + w + s;
                    if (!devices_[device]->weights.count(nm)) cap += align256_sz(source_.at(nm).size);
                }
            }
        }
        if (cap == 0) cap = 256;
        uint64_t avail_h = fitq_memsrc_ ? fitq_memsrc_->available_host_bytes() : 0;
#ifdef K5_LOAD_SIM
        if (g_sim_host_avail_override != 0) avail_h = g_sim_host_avail_override;
#endif
        if (avail_h < (8ull << 30)) throw std::runtime_error("relocation slab host memory floor (<8 GiB MemAvailable)");
        if (device == 0 || device == 1) {
            uint64_t fv = fitq_memsrc_ ? fitq_memsrc_->free_vram_bytes(device) : 0;
            if (fv < cap || (fv - cap) < (1ull << 29)) throw std::runtime_error("relocation slab R9700 free VRAM floor (<0.5 GiB free after slab)");
        }
        HIP_CHECK(hipSetDevice(device));
        void* sp = nullptr;
        HIP_CHECK(hipMalloc(&sp, cap));
        auto ins = reloc_slabs_.try_emplace(key);
        RelocSlab& rs = ins.first->second;
        rs.ptr = sp; rs.cap = cap; rs.used = 0; rs.device = device; rs.layer = layer_L;
        rs.dev_obj = devices_[device].get();
        reloc_slab_bytes_dev_[device] += cap;
    }

    // stem must end in w1 or w2. Called ONLY on provider-active relocation path (null path never enters here).
    void projection_on_device(const std::string& stem, int device, int layer_L) {
        ensure_reloc_slab(layer_L, device);
        RelocSlab& rs = reloc_slabs_.at({layer_L, device});
        for (const char* suffix : {".trellis", ".suh", ".svh"}) {
            std::string name = stem + suffix;
            if (devices_[device]->weights.count(name)) continue;
            const auto& info = source_.at(name);
            if (info.cut != 1 || info.cards != 1) throw std::runtime_error("unexpected multi-card EXL3 expert tensor " + name);
            size_t size = info.size;
            size_t off = align256_sz(rs.used);
            if (off + size > rs.cap) throw std::runtime_error("relocation slab capacity exceeded on layer " + std::to_string(layer_L));
            HIP_CHECK(hipSetDevice(device));
            void* ptr = static_cast<char*>(rs.ptr) + off;
            rs.used = off + size;
            devices_[device]->weights[name] = ptr;
            devices_[device]->weight_sizes[name] = size;
            rs.names.push_back(name);
            source_.copy(name, ptr, devices_[device]->compute, 0);
        }
    }

    struct K5LayerBackend {
        FullModel* m;
        Lane* lane;
        const BlockPlan* pblk;
        int last_reject = 0;

        void orig_launch_experts(const fitq::k5::LayerExpertLaunchView& v) {
            m->cov_note_moe(v.layer_L, false);
            m->launch_experts_exl3_original(*lane, v.device, *pblk, v.tokens);
        }
        void record_format_reject(int code, int, int) { last_reject = code; }

        void fitq_experts_products(int layer_L, int device, int nprod, const std::vector<int>& ce,
                                   const std::vector<int>& cs, const fitq::k5::LayerExpertLaunchView& v) {
            m->cov_note_moe(layer_L, true);
            if (nprod <= 0 || nprod > fitq::k5::K5_ROUTING_PRODUCT_CHUNK) throw std::runtime_error("K5 expert chunk nprod out of range");
            const Queue& queue = m->expert_queues_[device];
            hipStream_t stream = queue.stream;
            HIP_CHECK(hipSetDevice(device));
            uint8_t* ws_base = m->fitq_ws_base(device);
            if (!ws_base) throw std::runtime_error("missing FITQ2 workspace on expert device");
            fitq::k5::K5WsOffsets wso = m->fitq_ws_offsets_for_dev(device);
            float* x_f32 = reinterpret_cast<float*>(ws_base + wso.exp_xf32);
            float* y_f32 = reinterpret_cast<float*>(ws_base + wso.exp_yf32);
            int* d_eids = reinterpret_cast<int*>(ws_base + wso.exp_eids);
            int* d_tok = reinterpret_cast<int*>(ws_base + wso.exp_tok);
            int* d_slot = reinterpret_cast<int*>(ws_base + wso.exp_slot);
            const fitq::FitqDeviceExpertPair* d_table = m->fitq_expert_tables_[device] + size_t(m->fitq_table_index_.at(pblk->layer)) * 512;
            fitq::FitqDeviceExpertPair first;
            if (!m->fitq_prov_->get_expert_pair(pblk->layer, 0, first)) throw std::runtime_error("provider missing expert pair");
            const int m_hint_local = first.gate_up.N;  // the same for all experts of a layer

            HIP_CHECK(hipStreamWaitEvent(stream, lane->latents_ready, 0));
            // GROUP FIRST over the full routing chunk (nprod <= K5_ROUTING_PRODUCT_CHUNK = 10240).
            // H2D indices once per chunk; grouped entry groups all products before internal CCHUNK sub-tiling and
            // reads bf16 latents directly via d_tok / writes bf16 outputs directly via d_slot (no exp_xf32/exp_yf32 growth).
            const int hslot = int(m->fitq_idx_ring_[device] & 7u);
            m->fitq_idx_ring_[device]++;
            if (m->fitq_idx_h2d_ok_[device][hslot]) { HIP_CHECK(hipEventSynchronize(m->fitq_idx_h2d_ev_[device][hslot])); }
            if (m->fitq_idx_rtr_ok_[device][hslot]) { HIP_CHECK(hipEventSynchronize(m->fitq_idx_rtr_ev_[device][hslot])); }
            m->fitq_idx_rtr_ok_[device][hslot] = false;
            int* hbase = m->fitq_idx_host_[device].get() + hslot * 49152;
            int* h_eids = hbase;
            // Ids, tokens and slots lie one behind the other, so one copy brings all three to the GPU.
            int* h_tok = hbase + nprod;
            int* h_slot = h_tok + nprod;
            const int* idx_host = h_slot;
            d_tok = d_eids + nprod;
            d_slot = d_tok + nprod;
            for (int i = 0; i < nprod; ++i) {
                h_eids[i] = ce[size_t(i)];
                h_tok[i] = cs[size_t(i)] / ROUTED;
                h_slot[i] = cs[size_t(i)];
            }
            HIP_CHECK(hipMemcpyAsync(d_eids, h_eids, 3 * size_t(nprod) * sizeof(int), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipEventRecord(m->fitq_idx_h2d_ev_[device][hslot], stream));
            m->fitq_idx_h2d_ok_[device][hslot] = true;

            int rc_g = -6;
            if (fitq::fitq_experts_will_use_grouped(nprod, 1) != 0) {
                const uint16_t* x_bf16_direct = nullptr;
                if (v.tokens <= fitq::k5::K5_EXP_STAGE_PRODUCTS) {
                    k5_gather_tokens_seq_f32<<<unsigned(v.tokens), 128, 0, stream>>>(
                        static_cast<const uint16_t*>(v.lane_latents_host), x_f32, v.tokens);
                } else {
                    x_bf16_direct = static_cast<const uint16_t*>(v.lane_latents_host);
                }
                fitq::FitqExpertBatch fbg{};
                fbg.expert_table = d_table;
                fbg.expert_index_map = nullptr;
                fbg.max_experts = 512;
                fbg.d_expert_ids = d_eids;
                fbg.x_latent = x_f32;
                fbg.y_latent_out = nullptr;
                fbg.T = nprod;
                fbg.topk = 1;
                fbg.m_l_hint = m_hint_local;
                fbg.code_id = first.gate_up.code_id;
                fbg.h_expert_ids = h_eids;
                rc_g = fitq::fitq_experts_launch_grouped_bf16(&fbg, x_bf16_direct,
                                                              d_tok, static_cast<uint16_t*>(v.outputs_ptr), d_slot, 0, stream);
            }
            if (rc_g == -6) {
                // bf16-direct ungrouped small-P fallback (no gather/scatter staging kernels).
                fitq::FitqExpertBatch fb{};
                fb.expert_table = d_table;
                fb.expert_index_map = nullptr;
                fb.max_experts = 512;
                fb.d_expert_ids = d_eids;
                fb.x_latent = nullptr;
                fb.y_latent_out = nullptr;
                fb.T = nprod;
                fb.topk = 1;
                fb.m_l_hint = m_hint_local;
                fb.code_id = first.gate_up.code_id;
                int rc_u = fitq::fitq_experts_launch_bf16_direct(&fb, static_cast<const uint16_t*>(v.lane_latents_host),
                                                                 d_tok, static_cast<uint16_t*>(v.outputs_ptr), d_slot, 0, stream);
                if (rc_u != 0) throw std::runtime_error("fitq_experts_launch_bf16_direct failed rc=" + std::to_string(rc_u));
            } else if (rc_g != 0) {
                throw std::runtime_error("fitq_experts_launch_grouped_bf16 failed rc=" + std::to_string(rc_g));
            }

            if (v.copy) {
                HIP_CHECK(hipEventRecord(lane->experts_done[device], stream));
                HIP_CHECK(hipSetDevice(m->router_device_));
                HIP_CHECK(hipStreamWaitEvent(m->router_.stream, lane->experts_done[device], 0));
                copy_rows<<<dim3(blocks(LATENT / 2), unsigned(nprod)), 256, 0, m->router_.stream>>>(
                    static_cast<uint16_t*>(v.outputs_ptr), lane->collected, idx_host, LATENT);
                HIP_CHECK(hipEventRecord(m->fitq_idx_rtr_ev_[device][hslot], m->router_.stream));
                m->fitq_idx_rtr_ok_[device][hslot] = true;
                HIP_CHECK(hipSetDevice(device));
            }
        }
    };

    void load() {
        auto& r0 = *devices_[0];
        if (!block_only_) {
            token_table_ = source_.read(TOKEN_TABLE);
            // Every call reads it, so it must not be swapped out.
            if (mlock(token_table_.data(), token_table_.size())) std::cerr << "cannot lock the token table in memory\n";
            for (const char* name : {"norm.weight", "wide_residual_readout.read_logit"}) r0.load(source_, name);
            if (!fitq_nonexp_item_active("output.weight")) for (int card = 0; card < source_.at("output.trellis").cards; ++card) projection("output", card);
        }
        for (const Block& b : blocks_) {
            std::string a = "layers." + std::to_string(b.attention) + ".";
            for (const char* name : {"attention_norm.weight", "attention_connection.reader.read_logit",
                 "attention_connection.writer.write_logit", "attention_connection.writer.discount.retention_logit"}) r0.load(source_, a + name);
            if (b.mixer == "dsa") {
                for (const char* p : {"attention.wq", "attention.wk", "attention.wv", "attention.wo"}) { if (!fitq_nonexp_item_active(a + p + ".weight")) projection(a + p); }
                if (b.indexer) {
                    if (!fitq_nonexp_item_active(a + "attention.indexer.wq_b.weight")) projection(a + "attention.indexer.wq_b");
                    for (const char* name : {"attention.indexer.wk.weight", "attention.indexer.weights_proj.weight",
                         "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
                         "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias"}) r0.load(source_, a + name);
                }
            } else {
                for (const char* p : {"attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.wo_gate"}) { if (!fitq_nonexp_item_active(a + p + ".weight")) projection(a + p); }
                for (const char* name : {"attention.w_decay.weight", "attention.w_beta.weight", "attention.q_conv1d.weight",
                     "attention.k_conv1d.weight", "attention.v_conv1d.weight", "attention.decay.A_log",
                     "attention.decay.dt_bias", "attention.o_norm.weight"}) r0.load(source_, a + name);
            }
            if (b.ffn_type != "none") {
                std::string f = b.ffn_type == "moe" ? a : "layers." + std::to_string(b.ffn) + ".";
                for (const char* name : {"ffn_norm.weight", "ffn_connection.reader.read_logit",
                     "ffn_connection.writer.write_logit", "ffn_connection.writer.discount.retention_logit"}) r0.load(source_, f + name);
                if (b.ffn_type == "dense") {
                    if (!fitq_nonexp_item_active(f + "ffn.ffn.w1.weight")) projection(f + "ffn.ffn.w1"); if (!fitq_nonexp_item_active(f + "ffn.ffn.w2.weight")) projection(f + "ffn.ffn.w2");
                } else {
                    router_device_ = source_.at(f + "gate.weight").device;
                    for (const char* name : {"shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit"}) r0.load(source_, f + name);
                    for (const char* name : {"gate.weight", "router_biases", "routed_expert_norm.weight"})
                        devices_[router_device_]->load(source_, f + name);
                    if (!fitq_nonexp_item_active(f + "routed_expert_down_proj.weight")) projection(f + "routed_expert_down_proj", router_device_); if (!fitq_nonexp_item_active(f + "routed_expert_up_proj.weight")) projection(f + "routed_expert_up_proj", router_device_);
                    if (!fitq_nonexp_item_active(f + "shared_experts.w1.weight")) projection(f + "shared_experts.w1"); if (!fitq_nonexp_item_active(f + "shared_experts.w2.weight")) projection(f + "shared_experts.w2");
                    for (int expert = 0; expert < 512; ++expert) {
                        std::string prefix = f + "experts." + std::to_string(expert) + ".";
                        if (fitq_layer_experts_active(b.attention)) continue;
                        int owner = fitq_active_provider() ? fitq_prov_->expert_owner_device(b.attention, expert) : source_.at(prefix + "w1.trellis").device;
                        if (fitq_active_provider() && owner != source_.at(prefix + "w1.trellis").device) { projection_on_device(prefix + "w1", owner, b.attention); projection_on_device(prefix + "w2", owner, b.attention); }
                        else { projection(prefix + "w1", owner); projection(prefix + "w2", owner); }
                    }
                }
            }
            std::cout << "loaded block " << b.id << " " << b.mixer << " " << b.ffn_type << "\n";
        }
        if (fitq_active_provider()) {
            double av_gib = -1.0;
            { std::ifstream mf("/proc/meminfo"); std::string ml; while (std::getline(mf, ml)) { if (ml.rfind("MemAvailable:", 0) == 0) { av_gib = double(std::stoull(ml.substr(13))) / 1048576.0; break; } } }
            int prev_d = 0; (void)hipGetDevice(&prev_d);
            std::cout << "K5_BLOCK51_HOST_MEM memavail_gib=" << av_gib;
            for (int dd = 0; dd < 2; ++dd) { HIP_CHECK(hipSetDevice(dd)); size_t fb = 0, tb = 0; HIP_CHECK(hipMemGetInfo(&fb, &tb)); std::cout << " r9700_free_vram_gib_d" << dd << "=" << (double(fb) / double(1ULL << 30)); }
            HIP_CHECK(hipSetDevice(prev_d));
            std::cout << "\n";
        }
        if (!drafting_) return;
        std::vector<std::string> names;  // of the drafter's experts
        for (const char* name : {"mtp_linear.weight", "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight"}) r0.load(source_, name);
        for (const char* name : {"attention_norm.weight", "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
             "attention.wo.weight", "ffn_norm.weight", "gate.weight", "router_biases", "routed_expert_down_proj.weight",
             "routed_expert_up_proj.weight", "routed_expert_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight"})
            r0.load(source_, std::string("mtp_layers.0.") + name);
        for (int expert = 0; expert < 512; ++expert) {
            const std::string prefix = draft_expert_name(expert);
            if (source_.contains(prefix + "gate_up.streams")) {
                if (!expert) names.push_back(DRAFT_INPUT_SIGNS);
                for (const char* suffix : FITQ_DRAFT_TENSORS) names.push_back(prefix + suffix);
                continue;
            }
            if (!source_.contains(prefix + "w1.trellis")) continue;
            if (!r0.slab) { for (const char* suffix : DRAFT_TENSORS) names.push_back(prefix + suffix); continue; }
            projection(prefix + "w1"); projection(prefix + "w2");
        }
        size_t bytes = 0;
        for (const std::string& name : names) bytes += (source_.at(name).size + 255) & ~size_t(255);
        if (!bytes) return;
        char* space = reinterpret_cast<char*>(r0.buffer("draft_expert_weights", bytes / sizeof(float)));
        for (const std::string& name : names) {
            const size_t size = source_.at(name).size;
            source_.copy(name, space, r0.compute, 0);
            r0.weights[name] = space;
            r0.weight_sizes[name] = size;
            space += (size + 255) & ~size_t(255);
        }
    }
    void allocate_state() {
        auto& r0 = *devices_[0];
        const int T = batch_, products = T * ROUTED, slice_products = std::min(products, EXPERT_SLICE);
        const int linear_tokens = std::min(T, LINEAR_TOKENS);
        const size_t list_bytes = 2 * align8(engine::exl3_table_bytes(products)) + 2 * products * sizeof(int);
        auto queue = [](FullDevice& d, const char* name, hipStream_t stream, int rows, int cols) {
            return Queue{stream, {d.buffer(std::string(name) + "_rotated", rows), d.buffer(std::string(name) + "_partial", cols), rows, cols}};
        };
        const int picks = (drafting_ ? MAX_PICKS : 1) * sessions_.size();
        for (int i = 0; i < 3; ++i) {
            FullDevice& d = *devices_[i];
            const int expert_rows = slice_products * MOE_INTERMEDIATE;
            expert_queues_[i] = queue(d, "expert", d.experts, expert_rows, std::max(expert_rows, picks * VOCAB));
            ExpertBuffers& buffer = expert_buffers_[i];
            buffer.lists = reinterpret_cast<char*>(d.buffer("expert_lists", list_bytes / sizeof(float)));
            buffer.hidden = d.buffer("expert_hidden", slice_products * MOE_INTERMEDIATE);
        }
        // One dense FFN slice, the logits, or the drafter's experts.
        const int trunk_rows = std::max(linear_tokens * DENSE_INTERMEDIATE, ROUTED * MOE_INTERMEDIATE);
        trunk_ = queue(r0, "trunk", r0.compute, trunk_rows, std::max(trunk_rows, picks * VOCAB));
        FullDevice& router = *devices_[router_device_];
        for (int device : {0, 1}) {
            HIP_CHECK(hipSetDevice(device));
            HIP_CHECK(hipDeviceEnablePeerAccess(1 - device, 0));
        }
        router_ = router_device_ == 0 ? trunk_ : queue(router, "router", router.compute, linear_tokens * H, linear_tokens * H);
        router_input_ = router.buffer("router_input", T * H);
        router_logits_ = router.buffer("router_logits", T * 512);
        latent_sum_ = router.buffer("latent_sum", T * LATENT);
        latent_norm_ = router.buffer("latent_norm", T * LATENT);
        // The profile and the route log describe one call at a time.
        lanes_.resize(batch_ == 1 || profile_ || getenv("ROUTES_OUT") ? 1 : std::clamp(env_int("PREFILL_LANES", 2), 1, MAX_LANES));
        for (size_t i = 0; i < lanes_.size(); ++i) {
            Lane& lane = lanes_[i];
            const std::string name = "lane" + std::to_string(i);
            lane.streams = r0.buffer(name + "_streams", T * H * 3);
            lane.shared = r0.buffer(name + "_shared", T * H);
            lane.route_weights = router.buffer(name + "_route_weights", products);
            lane.collected = reinterpret_cast<uint16_t*>(router.buffer(name + "_collected", products * LATENT / 2));
            lane.shortcut = reinterpret_cast<uint16_t*>(r0.buffer(name + "_shortcut", T * H / 2));
            lane.latents = host_buffer<uint16_t>(T * LATENT);
            lane.expert_outputs = host_buffer<uint16_t>(products * LATENT);
            lane.up = reinterpret_cast<uint16_t*>(r0.buffer(name + "_up", T * H / 2));
            lane.route_ids = host_buffer<int>(products);
            lane.embeddings = host_buffer<uint16_t>(size_t(T) * H);
            if (drafting_) lane.draft_embeddings = host_buffer<uint16_t>(size_t(T) * H);
            for (int device = 0; device < 3; ++device) {
                lane.expert_lists[device] = host_buffer<char>(list_bytes);
                HIP_CHECK(hipSetDevice(device));
                lane.experts_done[device] = event();
            }
            HIP_CHECK(hipSetDevice(router_device_));
            lane.routing = event();
            lane.routed = event();
            lane.latents_ready = event();
            lane.summed = event();
            HIP_CHECK(hipSetDevice(0));
            lane.shortcut_ready = event();
        }
        normed_ = r0.buffer("normed", T * H);
        update_ = r0.buffer("mixer_update", T * H);
        head_input_ = r0.buffer("head_input", T * H);
        const int cards = block_only_ ? 0 : fitq_nonexp_item_active("output.weight") ? 2 : source_.at("output.trellis").cards;
        for (int card = 0; card < cards; ++card) {
            FullDevice& d = *devices_[card];
            const int cols = VOCAB / cards;
            head_.push_back({fitq_nonexp_item_active("output.weight") ? engine::Exl3View{nullptr, nullptr, nullptr, H, cols, 0} : projection_view(d, "output", H, cols), card ? &expert_queues_[card] : &trunk_,
                             card ? d.buffer("head_input", picks * H) : nullptr, d.buffer("logits", picks * cols), card, card * cols});
        }
        fitq_head_.assign(size_t(cards), fitq::k5::FitqAttnLinear{});
        for (int card = 0; card < cards; ++card) { fitq::FitqDeviceLinear dl; if (fitq_active_provider() && fitq_prov_->get_head_linear(card, dl)) { fitq_head_[size_t(card)].dl = dl; fitq_head_[size_t(card)].active = true; } }
        HIP_CHECK(hipSetDevice(0));
        head_input_ready_ = event();
        picks_ = host_buffer<Pick>(DRAFT_CHATS * ARGMAX_GROUPS);
        masses_ = host_buffer<Mass>(DRAFT_CHATS * ARGMAX_GROUPS);
        qkv_ = r0.buffer("qkv", T * (Q + 2 * KV));
        selected_ = reinterpret_cast<int*>(r0.buffer("selected", T * TOPK));
        q_norm_ = r0.buffer("q_norm", T * H);
        iq_ = r0.buffer("iq", T * INDEX_Q);
        kw_ = r0.buffer("kw", T * INDEX_DIM);
        ik_ = r0.buffer("ik", T * INDEX_DIM);
        index_weights_ = r0.buffer("index_weights", T * INDEX_HEADS);
        constexpr size_t GDP_STATE = (5120 + 15360 + 7680) * 4 + 40 * 64 * 128;
        const size_t gdp_state = std::count_if(blocks_.begin(), blocks_.end(), [](const Block& b) { return b.mixer == "gdp"; }) * GDP_STATE;
        gdp_state_bytes_ = gdp_state * sizeof(float);
        // A generation step scores at most MAX_PICKS tokens per chat. The states before
        // its drafts are in the rows behind them, which only prompts use.
        const size_t step_scores = MAX_PICKS * sessions_.size() * max_seq_;
        scores_ = r0.buffer("scores", std::max(size_t(std::min(T, SCORE_TOKENS)) * max_seq_,
                                               drafting_ ? step_scores + 2 * sessions_.size() * gdp_state : 0));
        topk_offsets_ = reinterpret_cast<uint16_t*>(r0.buffer("topk_offsets", (size_t(std::min(T, SCORE_TOKENS)) * max_seq_ + 1) / 2));
        topk_counts_ = reinterpret_cast<int*>(r0.buffer("topk_counts", std::min(T, SCORE_TOKENS) * (max_seq_ / TOPK_TILE + 1)));
        topk_histogram_ = reinterpret_cast<int*>(r0.buffer("topk_histogram", std::min(T, SCORE_TOKENS) * TOPK_BINS));
        HIP_CHECK(hipMemset(topk_histogram_, 0, size_t(std::min(T, SCORE_TOKENS)) * TOPK_BINS * sizeof(int)));
        index_q_ = reinterpret_cast<unsigned char*>(r0.buffer("index_q", T * INDEX_Q / 4));
        q_scales_ = r0.buffer("q_scales", T * INDEX_HEADS);
        attention_ = r0.buffer("attention", T * Q);
        attention_weights_ = r0.buffer("attention_weights", size_t(std::min(T, ATTENTION_TOKENS)) * HEADS * TOPK);
        attention_totals_ = r0.buffer("attention_totals", std::min(T, ATTENTION_TOKENS) * HEADS);
        gq_ = r0.buffer("gq", T * 5120);
        gk_ = r0.buffer("gk", T * 15360);
        gv_ = r0.buffer("gv", T * 7680);
        decay_ = r0.buffer("decay", T * 40);
        beta_ = r0.buffer("beta", T * 120);
        gdp_gate_ = r0.buffer("gdp_gate", T * 2560);
        gdp_output_ = r0.buffer("gdp_output", T * 2560);
        gdp_gated_ = r0.buffer("gdp_gated", std::max(T, 1024) * 2560);  // Also working memory of the GDP kernels.
        if (dump_gdp_) debug_mixer_ = r0.buffer("debug_mixer_store", H);
        ffn_hidden_ = r0.buffer("ffn_hidden", linear_tokens * DENSE_INTERMEDIATE);
        moe_shortcut_ = r0.buffer("moe_shortcut", T * H);
        HIP_CHECK(hipMemset(lanes_[0].streams, 0, H * 3 * sizeof(float)));
        if (block_only_) {
            const char* fixture = getenv("STREAMS_INPUT");
            if (!fixture) throw std::runtime_error("ONLY_BLOCK requires STREAMS_INPUT");
            std::vector<float> initial(H * 3);
            std::ifstream input(fixture, std::ios::binary);
            input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
            if (!input) throw std::runtime_error("invalid STREAMS_INPUT fixture");
            HIP_CHECK(hipMemcpy(lanes_[0].streams, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        }
        // One allocation, so that a snapshot is a single copy.
        HIP_CHECK(hipSetDevice(0));
        if (gdp_state_bytes_) HIP_CHECK(hipMalloc(&gdp_state_, gdp_state_bytes_ * sessions_.size()));
        for (size_t i = 0; i < sessions_.size(); ++i) {
            sessions_[i].index = i;
            sessions_[i].gdp_state = gdp_state_ + i * gdp_state_bytes_;
            if (drafting_) sessions_[i].before_draft = reinterpret_cast<char*>(scores_ + step_scores + i * gdp_state);
            if (drafting_) sessions_[i].before_two_drafts = reinterpret_cast<char*>(scores_ + step_scores + (sessions_.size() + i) * gdp_state);
        }
        for (const Block& b : blocks_) {
            if (b.mixer == "dsa") {
                DsaState state;
                HIP_CHECK(hipMalloc(&state.kv, size_t(max_seq_) * 512));
                HIP_CHECK(hipMalloc(&state.index_k, size_t(max_seq_) * 128));
                HIP_CHECK(hipMalloc(&state.kv_scales, max_seq_ * 4 * sizeof(float)));
                HIP_CHECK(hipMalloc(&state.index_scales, max_seq_ * sizeof(float)));
                dsa_states_.push_back(state);
            } else {
                float* state = reinterpret_cast<float*>(gdp_state_) + gdp_states_.size() * GDP_STATE;
                gdp_states_.push_back({state, state + 5120 * 4, state + (5120 + 15360) * 4, state + (5120 + 15360 + 7680) * 4});
            }
        }
    }
    // Fills the table of the drafter's FITQ2 experts, whose weights load() has put into one allocation.
    void load_fitq_drafter(FullDevice& r0) {
        if (!fitq_active_provider()) throw std::runtime_error("the drafter's FITQ2 experts need K5_PLAN_JSON");
        std::vector<fitq::FitqDeviceExpertPair> table(512);
        const auto at = [&](const std::string& name) { return r0.weights.at(name); };
        const size_t tiles = size_t(MOE_INTERMEDIATE / 16) * (LATENT / 16);
        const int words = int(r0.weight_sizes.at(draft_expert_name(0) + "gate_up.streams") / (tiles * 4));
        const fitq::CodeSpec* code = nullptr;
        for (int id : {fitq::CODE_FQ3P5, fitq::CODE_FQ3, fitq::CODE_FQ2}) if (fitq::code_spec_by_id(id)->W == words) code = fitq::code_spec_by_id(id);
        if (!code) throw std::runtime_error("no kernel for the code of the drafter's experts");
        for (int expert = 0; expert < 512; ++expert) {
            const std::string prefix = draft_expert_name(expert);
            const auto matrix = [&](const std::string& name, const std::string& signs, int n, int k) {
                const size_t want[] = {tiles * code->W * 4, size_t(n) * 4, size_t(n) / 8, size_t(k) / 8};
                const std::string parts[] = {prefix + name + ".streams", prefix + name + ".s_row", prefix + name + ".out_signs", signs};
                for (int i = 0; i < 4; ++i) if (r0.weight_sizes.at(parts[i]) != want[i]) throw std::runtime_error("wrong size: " + parts[i]);
                fitq::FitqDeviceLinear m{};
                m.streams = static_cast<const uint32_t*>(at(parts[0]));
                m.s_row = static_cast<const float*>(at(parts[1]));
                m.s_out_bits = static_cast<const uint8_t*>(at(parts[2]));
                m.s_in_bits = static_cast<const uint8_t*>(at(parts[3]));
                m.N = n; m.K = k; m.W = code->W; m.code_id = code->code_id;
                m.rot_in = m.rot_out = 128;
                m.unit = fitq::f32_from_hex(code->unit_hex);
                m.centre = code->centre;
                return m;
            };
            table[expert].gate_up = matrix("gate_up", DRAFT_INPUT_SIGNS, MOE_INTERMEDIATE, LATENT);
            table[expert].down = matrix("down", prefix + "down.signs", LATENT, MOE_INTERMEDIATE);
        }
        const size_t bytes = table.size() * sizeof(table[0]);
        float* target = r0.buffer("draft_fitq_experts", bytes / sizeof(float));
        HIP_CHECK(hipMemcpy(target, table.data(), bytes, hipMemcpyHostToDevice));
        SharedDrafter& s = shared_drafter_;
        s.fitq_experts = reinterpret_cast<const fitq::FitqDeviceExpertPair*>(target);
        s.fitq_code = code->code_id;
        s.expert_stream = expert_queues_[0].stream;
        HIP_CHECK(hipSetDevice(0));
        s.routed = event();
        s.experts_done = event();
    }
    void build_drafter() {
        FullDevice& r0 = *devices_[0];
        const int T = batch_;
        Drafter d{};
        const std::string layer = "mtp_layers.0.";
        d.linear = r0.weight("mtp_linear.weight");
        d.norm_e = r0.weight("mtp_norm_e.weight");
        d.norm_h = r0.weight("mtp_norm_h.weight");
        d.norm = r0.weight("mtp_norm.weight");
        d.attention_norm = r0.weight(layer + "attention_norm.weight");
        d.wq = r0.weight(layer + "attention.wq.weight");
        d.wk = r0.weight(layer + "attention.wk.weight");
        d.wv = r0.weight(layer + "attention.wv.weight");
        d.wo = r0.weight(layer + "attention.wo.weight");
        d.ffn_norm = r0.weight(layer + "ffn_norm.weight");
        d.gate = r0.weight(layer + "gate.weight");
        d.down = r0.weight(layer + "routed_expert_down_proj.weight");
        d.up = r0.weight(layer + "routed_expert_up_proj.weight");
        d.expert_norm = r0.weight(layer + "routed_expert_norm.weight");
        d.w1 = r0.weight(layer + "shared_experts.w1.weight");
        d.w2 = r0.weight(layer + "shared_experts.w2.weight");
        // The manifest may leave out rarely used experts; they are never routed to.
        std::vector<float> biases = download(r0.f32weight(layer + "router_biases"), 512);
        std::vector<DraftExpert> experts(512);
        DraftExpert shape{};
        const bool in_fitq = source_.contains(draft_expert_name(0) + "gate_up.streams");
        if (in_fitq) load_fitq_drafter(r0);
        for (int expert = 0; expert < 512; ++expert) {
            if (in_fitq) continue;
            const std::string prefix = draft_expert_name(expert);
            if (!source_.contains(prefix + "w1.trellis")) {
                biases[expert] = -INFINITY;
                continue;
            }
            shape = experts[expert] = {projection_view(r0, prefix + "w1", LATENT, MOE_INTERMEDIATE),
                                       projection_view(r0, prefix + "w2", MOE_INTERMEDIATE, LATENT)};
            if (!r0.slab) for (const char* suffix : DRAFT_TENSORS) r0.weights.erase(prefix + suffix);
        }
        auto upload = [&](const char* name, const auto& values) {
            const size_t bytes = values.size() * sizeof(values[0]);
            float* target = r0.buffer(name, bytes / sizeof(float));
            HIP_CHECK(hipMemcpy(target, values.data(), bytes, hipMemcpyHostToDevice));
            return target;
        };
        d.biases = upload("draft_biases", biases);
        d.experts = reinterpret_cast<const DraftExpert*>(upload("draft_experts", experts));
        // Each route is one product with its own weights. The pointers that this
        // writes are only placeholders for those of choose_experts.
        const size_t table_bytes = engine::exl3_table_bytes(ROUTED);
        std::vector<char> tables(2 * table_bytes);
        auto table = [&](const engine::Exl3View& view, size_t offset) {
            std::array<engine::Exl3View, ROUTED> views;
            std::array<const engine::Exl3View*, ROUTED> pointers;
            for (int i = 0; i < ROUTED; ++i) {
                views[i] = view;
                views[i].trellis += i;  // Different, so that no two products share a launch.
                pointers[i] = &views[i];
            }
            return engine::exl3_table(pointers.data(), ROUTED, false, tables.data() + offset, d.tables + offset);
        };
        d.first_input = reinterpret_cast<const int*>(upload("draft_first_input", std::vector<int>(ROUTED)));
        d.cached = std::min(max_seq_, Drafter::MAX_CACHED);
        d.kv = reinterpret_cast<unsigned char*>(r0.buffer("draft_kv", sessions_.size() * d.cached * (512 / sizeof(float))));
        d.kv_scales = r0.buffer("draft_kv_scales", sessions_.size() * d.cached * 4);
        d.input = r0.buffer("draft_input", T * 2 * H);
        d.x = r0.buffer("draft_x", T * H);
        d.normed = r0.buffer("draft_normed", T * H);
        d.keys_values = r0.buffer("draft_keys_values", T * 2 * KV);
        for (Session& session : sessions_) {
            auto own = [&](const char* name, size_t count) { return r0.buffer(std::string(name) + std::to_string(session.index), count); };
            d.tables = reinterpret_cast<char*>(own("draft_tables", tables.size() / sizeof(float)));
            if (!in_fitq) {
                d.w1_products = table(shape.w1, 0);
                d.w2_products = table(shape.w2, table_bytes);
            }
            HIP_CHECK(hipMemcpy(d.tables, tables.data(), tables.size(), hipMemcpyHostToDevice));
            d.router_logits = own("draft_router_logits", 512);
            d.weights = own("draft_weights", ROUTED);
            d.expert_hidden = own("draft_expert_hidden", ROUTED * MOE_INTERMEDIATE);
            d.expert_outputs = own("draft_expert_outputs", ROUTED * LATENT);
            d.sum = own("draft_sum", LATENT);
            d.ids = reinterpret_cast<int*>(own("draft_ids", ROUTED));
            d.attended = reinterpret_cast<int*>(own("draft_attended", TOPK));
            session.drafter = d;
            session.drafter.kv += size_t(session.index) * d.cached * 512;
            session.drafter.kv_scales += size_t(session.index) * d.cached * 4;
        }
        pack_drafter(r0, d);
    }
    // Packs the drafter's matrices into the memory of the BF16 ones that only generation steps use.
    void pack_drafter(FullDevice& r0, const Drafter& d) {
        struct Matrix { const char* name; const uint16_t* from; int rows, cols; Packed* to; int apart_from; const uint16_t* space; size_t offset; };
        SharedDrafter& s = shared_drafter_;
        const auto half = [](int rows, int cols) { return size_t(rows) * cols; };  // bytes of a packed matrix
        const Matrix matrices[] = {
            {"linear", d.linear, H, 2 * H, &s.linear, H, d.wq, 0},
            {"wk", d.wk, KV, H, &s.wk, -1, d.wq, half(H, 2 * H)},
            {"wv", d.wv, KV, H, &s.wv, -1, d.wq, half(H, 2 * H) + half(KV, H)},
            {"wq", d.wq, Q, H, &s.wq, -1, d.wo, 0},
            {"wo", d.wo, H, Q, &s.wo, -1, d.wo, half(Q, H)},
            {"down", d.down, LATENT, H, &s.down, -1, d.down, 0},
            {"up", d.up, H, LATENT, &s.up, -1, d.up, 0},
            {"w1", d.w1, MOE_INTERMEDIATE, H, &s.w1, -1, d.w1, 0},
            {"w2", d.w2, H, MOE_INTERMEDIATE, &s.w2, -1, d.w2, 0}};
        static_assert(size_t(H) * 2 * H + 2 * size_t(KV) * H <= size_t(Q) * H * 2);
        std::vector<PackedHost> packed;
        for (const Matrix& m : matrices) packed.push_back(pack_weights(download(m.from, size_t(m.rows) * m.cols), m.rows, m.cols, m.apart_from));
        for (size_t i = 0; i < packed.size(); ++i) {
            const Matrix& m = matrices[i];
            const PackedHost& p = packed[i];
            char* w = reinterpret_cast<char*>(const_cast<uint16_t*>(m.space)) + m.offset;
            HIP_CHECK(hipMemcpy(w, p.w.data(), p.w.size(), hipMemcpyHostToDevice));
            auto floats = [&](const char* kind, const std::vector<float>& values) {
                float* target = r0.buffer(std::string("draft_") + kind + m.name, values.size());
                HIP_CHECK(hipMemcpy(target, values.data(), values.size() * sizeof(float), hipMemcpyHostToDevice));
                return target;
            };
            *m.to = {reinterpret_cast<const int8_t*>(w), floats("scales_", p.scales), p.apart.empty() ? nullptr : floats("apart_", p.apart), m.rows, m.cols, m.apart_from};
        }
        for (Session& session : sessions_) for (const uint16_t** w : {&session.drafter.wq, &session.drafter.wo, &session.drafter.down, &session.drafter.up, &session.drafter.w1, &session.drafter.w2}) *w = nullptr;
        auto rows = [&](const char* name, int width) { return r0.buffer(std::string("draft_shared_") + name, DRAFT_CHATS * width); };
        s.query = rows("query", Q); s.attention = rows("attention", Q); s.update = rows("update", H);
        s.latent = rows("latent", LATENT); s.shared_hidden = rows("hidden", MOE_INTERMEDIATE); s.shared = rows("output", H);
    }
    std::shared_ptr<KeysCopy> copy_keys(const BlockPlan& p) {
        const fitq::FitqDeviceLinear& from = p.fitq_attn->wk.dl;
        if (router_device_ != 1 || p.dsa || !p.fitq_attn->wk.active || !from.s_in_bits || !from.s_out_bits) throw std::runtime_error("keys_on_card1: layer " + std::to_string(p.layer) + " cannot be split");
        auto keys = std::make_shared<KeysCopy>();
        keys->dl = from;
        const size_t sizes[] = {size_t(from.K / 16) * (from.N / 16) * from.W * 4, size_t(from.N) * 4, size_t(from.K) / 8, size_t(from.N) / 8};
        const void* parts[] = {from.streams, from.s_row, from.s_in_bits, from.s_out_bits};
        size_t offsets[4], bytes = 0;
        for (int i = 0; i < 4; ++i) offsets[i] = bytes, bytes += (sizes[i] + 255) & ~size_t(255);
        char* to = reinterpret_cast<char*>(devices_[1]->buffer("keys_copy_" + std::to_string(p.layer), bytes / sizeof(float)));
        std::vector<char> host;
        for (int i = 0; i < 4; ++i) {
            host.resize(sizes[i]);
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipMemcpy(host.data(), parts[i], sizes[i], hipMemcpyDeviceToHost));
            HIP_CHECK(hipSetDevice(1));
            HIP_CHECK(hipMemcpy(to + offsets[i], host.data(), sizes[i], hipMemcpyHostToDevice));
        }
        keys->dl.streams = reinterpret_cast<const uint32_t*>(to + offsets[0]);
        keys->dl.s_row = reinterpret_cast<const float*>(to + offsets[1]);
        keys->dl.s_in_bits = reinterpret_cast<const uint8_t*>(to + offsets[2]);
        keys->dl.s_out_bits = reinterpret_cast<const uint8_t*>(to + offsets[3]);
        keys->done = event();
        HIP_CHECK(hipSetDevice(0));
        keys->input_ready = event();
        return keys;
    }
    void build_plan() {
        const FullDevice& r0 = *devices_[0];
        if (!block_only_) {
            head_read_ = r0.weight("wide_residual_readout.read_logit");
            head_norm_ = r0.weight("norm.weight");
        }
        auto connection = [&](const std::string& layer, const std::string& kind) {
            std::string name = layer + kind + "_connection.";
            return Connection{r0.weight(name + "reader.read_logit"), r0.weight(layer + kind + "_norm.weight"),
                              r0.weight(name + "writer.write_logit"), r0.weight(name + "writer.discount.retention_logit")};
        };
        size_t dsa = 0, gdp = 0;
        plan_.reserve(blocks_.size());
        for (const Block& b : blocks_) {
            BlockPlan& p = plan_.emplace_back();
            std::string layer = "layers." + std::to_string(b.attention) + ".";
            std::string a = layer + "attention.";
            p.id = b.id;
            p.layer = b.attention;
            p.dsa = b.mixer == "dsa";
            p.indexer = b.indexer;
            p.moe = b.ffn_type == "moe";
            p.dense = b.ffn_type == "dense";
            p.attention = connection(layer, "attention");
            if (p.dsa) {
                p.dsa_state = dsa_states_[dsa++];
                auto av_dsa = [&](const char* pr, int k, int n) -> engine::Exl3View { return fitq_nonexp_item_active(a + pr + ".weight") ? engine::Exl3View{} : projection_view(r0, a + pr, k, n); };
                p.wq = av_dsa("wq", H, Q);
                p.wk = av_dsa("wk", H, KV);
                p.wv = av_dsa("wv", H, KV);
                p.wo = av_dsa("wo", Q, H);
                if (p.indexer) {
                    p.index_wq = fitq_nonexp_item_active(a + "indexer.wq_b.weight") ? engine::Exl3View{} : projection_view(r0, a + "indexer.wq_b", H, INDEX_Q);
                    p.index_wk = r0.weight(a + "indexer.wk.weight");
                    p.index_weights = r0.weight(a + "indexer.weights_proj.weight");
                    p.index_q_norm = r0.weight(a + "indexer.q_input_norm.weight");
                    p.index_q_bias = r0.weight(a + "indexer.q_input_norm.bias");
                    p.index_k_norm = r0.weight(a + "indexer.k_norm.weight");
                    p.index_k_bias = r0.weight(a + "indexer.k_norm.bias");
                }
            } else {
                p.gdp_state = gdp_states_[gdp++];
                auto av_gdp = [&](const char* pr, int k, int n) -> engine::Exl3View { return fitq_nonexp_item_active(a + pr + ".weight") ? engine::Exl3View{} : projection_view(r0, a + pr, k, n); };
                p.wq = av_gdp("wq", H, 5120);
                p.wk = av_gdp("wk", H, 15360);
                p.wv = av_gdp("wv", H, 7680);
                p.wo = av_gdp("wo", 2560, H);
                p.wo_gate = av_gdp("wo_gate", H, 2560);
                p.w_decay = r0.weight(a + "w_decay.weight");
                p.w_beta = r0.weight(a + "w_beta.weight");
                p.q_conv = r0.weight(a + "q_conv1d.weight");
                p.k_conv = r0.weight(a + "k_conv1d.weight");
                p.v_conv = r0.weight(a + "v_conv1d.weight");
                p.a_log = r0.weight(a + "decay.A_log");
                p.dt_bias = r0.weight(a + "decay.dt_bias");
                p.o_norm = r0.weight(a + "o_norm.weight");
            }
            if (fitq_active_provider()) {
                p.fitq_attn = std::make_shared<FitqAttnTable>();
                p.fitq_attn->active = true;
                auto reg_fa = [&](const char* nm, fitq::k5::FitqAttnLinear& dst) { fitq::FitqDeviceLinear dl; if (fitq_prov_->get_nonexp_linear(a + nm + ".weight", dl)) { dst.dl = dl; dst.active = true; } };
                reg_fa("wq", p.fitq_attn->wq); reg_fa("wk", p.fitq_attn->wk); reg_fa("wv", p.fitq_attn->wv); reg_fa("wo", p.fitq_attn->wo); reg_fa("wo_gate", p.fitq_attn->wo_gate); reg_fa("indexer.wq_b", p.fitq_attn->index_wq);
                if (keys_on_card1_.count(p.layer)) p.keys = copy_keys(p);
                p.fitq_mlp = std::make_shared<fitq::k5::FitqMlpTable>();
                p.fitq_mlp->active = true;
            }
            if (p.dense) {
                std::string f = "layers." + std::to_string(b.ffn) + ".";
                p.ffn = connection(f, "ffn");
                p.w1 = fitq_nonexp_item_active(f + "ffn.ffn.w1.weight") ? engine::Exl3View{} : projection_view(r0, f + "ffn.ffn.w1", H, DENSE_INTERMEDIATE);
                p.w2 = fitq_nonexp_item_active(f + "ffn.ffn.w2.weight") ? engine::Exl3View{} : projection_view(r0, f + "ffn.ffn.w2", DENSE_INTERMEDIATE, H);
                if (p.fitq_mlp) { fitq::FitqDeviceLinear d1, d2; if (fitq_prov_->get_nonexp_linear(f + "ffn.ffn.w1.weight", d1)) { p.fitq_mlp->w1.dl = d1; p.fitq_mlp->w1.active = true; } if (fitq_prov_->get_nonexp_linear(f + "ffn.ffn.w2.weight", d2)) { p.fitq_mlp->w2.dl = d2; p.fitq_mlp->w2.active = true; } }
            } else if (p.moe) {
                p.ffn = connection(layer, "ffn");
                p.w1 = fitq_nonexp_item_active(layer + "shared_experts.w1.weight") ? engine::Exl3View{} : projection_view(r0, layer + "shared_experts.w1", H, MOE_INTERMEDIATE);
                p.w2 = fitq_nonexp_item_active(layer + "shared_experts.w2.weight") ? engine::Exl3View{} : projection_view(r0, layer + "shared_experts.w2", MOE_INTERMEDIATE, H);
                if (p.fitq_mlp) { fitq::FitqDeviceLinear d1, d2; if (fitq_prov_->get_nonexp_linear(layer + "shared_experts.w1.weight", d1)) { p.fitq_mlp->w1.dl = d1; p.fitq_mlp->w1.active = true; } if (fitq_prov_->get_nonexp_linear(layer + "shared_experts.w2.weight", d2)) { p.fitq_mlp->w2.dl = d2; p.fitq_mlp->w2.active = true; } }
                p.moe_read = r0.weight(layer + "shortcut_moe_reader.read_logit");
                p.moe_norm = r0.weight(layer + "shortcut_moe_pre_norm.weight");
                const FullDevice& router = *devices_[router_device_];
                p.gate = router.weight(layer + "gate.weight");
                p.router_biases = router.f32weight(layer + "router_biases");
                p.expert_norm = router.weight(layer + "routed_expert_norm.weight");
                p.down = fitq_nonexp_item_active(layer + "routed_expert_down_proj.weight") ? engine::Exl3View{} : projection_view(router, layer + "routed_expert_down_proj", H, LATENT);
                p.up = fitq_nonexp_item_active(layer + "routed_expert_up_proj.weight") ? engine::Exl3View{} : projection_view(router, layer + "routed_expert_up_proj", LATENT, H);
                if (p.fitq_mlp) { fitq::FitqDeviceLinear dd, du; if (fitq_prov_->get_nonexp_linear(layer + "routed_expert_down_proj.weight", dd)) { p.fitq_mlp->down.dl = dd; p.fitq_mlp->down.active = true; } if (fitq_prov_->get_nonexp_linear(layer + "routed_expert_up_proj.weight", du)) { p.fitq_mlp->up.dl = du; p.fitq_mlp->up.active = true; } }
                p.experts.reserve(512);
                if (fitq_layer_experts_active(p.layer)) {
                    p.fitq_exp = std::make_shared<FitqExpertLayerTable>();
                    p.fitq_exp->layer_L = p.layer; p.fitq_exp->active = true; p.fitq_exp->num_experts = 512;
                    p.fitq_exp->owner_device.resize(512);
                    for (int expert = 0; expert < 512; ++expert) {
                        int owner = fitq_prov_->expert_owner_device(p.layer, expert);
                        p.fitq_exp->owner_device[size_t(expert)] = owner;
                        p.experts.push_back(Expert{owner, engine::Exl3View{}, engine::Exl3View{}});
                    }
                } else {
                    for (int expert = 0; expert < 512; ++expert) {
                        std::string prefix = layer + "experts." + std::to_string(expert) + ".";
                        int owner = fitq_active_provider() ? fitq_prov_->expert_owner_device(p.layer, expert) : source_.at(prefix + "w1.trellis").device;
                        p.experts.push_back({owner, projection_view(*devices_[owner], prefix + "w1", LATENT, MOE_INTERMEDIATE),
                                             projection_view(*devices_[owner], prefix + "w2", MOE_INTERMEDIATE, LATENT)});
                    }
                }
            }
        }
    }
    // Launches the routed experts that `device` owns and makes the router wait for them.
    void launch_experts_exl3_original(Lane& lane, int device, const BlockPlan& p, int tokens) {
        const int* route_ids = lane.route_ids.get();
        ExpertBuffers& buffer = expert_buffers_[device];
        std::vector<int>& slots = buffer.slots;
        slots.clear();
        for (int slot = 0; slot < tokens * ROUTED; ++slot)
            if (p.experts[route_ids[slot]].device == device) slots.push_back(slot);
        const int products = slots.size();
        if (products == 0) return;
        // Products of one expert must be adjacent to share its weights.
        std::sort(slots.begin(), slots.end(), [&](int a, int b) {
            return route_ids[a] != route_ids[b] ? route_ids[a] < route_ids[b] : a < b;
        });
        const bool matrix = tokens >= engine::MATRIX_VECTORS;
        const bool copy = matrix && device == 2;
        uint16_t* outputs = matrix && !copy ? lane.collected : lane.expert_outputs.get();
        HIP_CHECK(hipSetDevice(device));
        const Queue& queue = expert_queues_[device];
        size_t offset = 0;  // Each slice has its own part of the lists.
        for (int begin = 0; begin < products;) {
            int end = std::min(begin + EXPERT_SLICE, products);
            // Back to the start of an expert, unless it fills the whole slice.
            if (end < products) {
                int start = end;
                while (start > begin && route_ids[slots[start - 1]] == route_ids[slots[end]]) --start;
                if (start > begin) end = start;
            }
            const int count = end - begin;
            const size_t table_bytes = align8(engine::exl3_table_bytes(count)), index_offset = 2 * table_bytes;
            char* host = lane.expert_lists[device].get() + offset;
            char* device_lists = buffer.lists + offset;
            int* index = reinterpret_cast<int*>(host + index_offset);
            buffer.w1.clear();
            buffer.w2.clear();
            for (int i = 0; i < count; ++i) {
                const Expert& expert = p.experts[route_ids[slots[begin + i]]];
                buffer.w1.push_back(&expert.w1);
                buffer.w2.push_back(&expert.w2);
                index[i] = slots[begin + i] / ROUTED;
                index[count + i] = slots[begin + i];
            }
            auto w1 = engine::exl3_table(buffer.w1.data(), count, matrix, host, device_lists);
            auto w2 = engine::exl3_table(buffer.w2.data(), count, matrix, host + table_bytes, device_lists + table_bytes);
            const int words = int(index_offset / sizeof(int)) + 2 * count;
            const int* device_index = reinterpret_cast<const int*>(device_lists + index_offset);
            copy_words<<<blocks(words), 256, 0, queue.stream>>>(host, device_lists, words);
            if (begin == 0) HIP_CHECK(hipStreamWaitEvent(queue.stream, lane.latents_ready, 0));
            engine::exl3_matmul(w1, lane.latents.get(), device_index, buffer.hidden, nullptr, queue.stream, queue.scratch, engine::Exl3Output::Activated);
            engine::exl3_matmul(w2, buffer.hidden, nullptr, outputs, device_index + count, queue.stream, queue.scratch, engine::Exl3Output::Bf16);
            if (copy) {  // Slice by slice, while the next one is computed.
                HIP_CHECK(hipEventRecord(lane.experts_done[device], queue.stream));
                HIP_CHECK(hipSetDevice(router_device_));
                HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.experts_done[device], 0));
                copy_rows<<<dim3(blocks(LATENT / 2), count), 256, 0, router_.stream>>>(outputs, lane.collected, index + count, LATENT);
                HIP_CHECK(hipSetDevice(device));
            }
            offset += index_offset + 2 * count * sizeof(int);
            begin = end;
        }
        if (copy) return;
        HIP_CHECK(hipEventRecord(lane.experts_done[device], queue.stream));
        HIP_CHECK(hipSetDevice(router_device_));
        HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.experts_done[device], 0));
    }
    void launch_experts(Lane& lane, int device, const BlockPlan& p, int tokens) {
        if (!fitq_layer_experts_active(p.layer)) {
            cov_note_moe(p.layer, false);
            launch_experts_exl3_original(lane, device, p, tokens);
            return;
        }
        std::vector<int> slots;
        const int* rid = lane.route_ids.get();
        for (int slot = 0; slot < tokens * ROUTED; ++slot) if (p.experts[rid[slot]].device == device) slots.push_back(slot);
        if (slots.empty()) return;
        std::sort(slots.begin(), slots.end(), [&](int a, int b) {
            return rid[a] != rid[b] ? rid[a] < rid[b] : a < b;
        });
        const bool matrix = tokens >= engine::MATRIX_VECTORS;
        const bool copy = matrix && device == 2;
        fitq::k5::LayerExpertLaunchView v{};
        v.layer_L = p.layer; v.device = device; v.tokens = tokens;
        v.route_ids_host = rid; v.slots_host = slots.data(); v.num_products = int(slots.size()); v.topk = ROUTED;
        v.matrix = matrix; v.copy = copy;
        v.lane_latents_host = lane.latents.get();
        v.outputs_ptr = matrix && !copy ? static_cast<void*>(lane.collected) : static_cast<void*>(lane.expert_outputs.get());
        K5LayerBackend kb{this, &lane, &p, 0};
        int rc = fitq::k5::dispatch_layer_experts(&kb, fitq_prov_, v);
        if (rc != 0) throw std::runtime_error("K5 FITQ2 expert format/uniformity guard rejected batch rc=" + std::to_string(rc));
        hipStream_t qstream = expert_queues_[device].stream;
        if (copy) return;
        HIP_CHECK(hipEventRecord(lane.experts_done[device], qstream));
        HIP_CHECK(hipSetDevice(router_device_));
        HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.experts_done[device], 0));
    }

    // Launches a block up to the point where the host needs its routes. `tokens`
    // is the sum of all parts. With `drafts`, the second token of a part is one,
    // and the state before it is kept.
    void start_block(Lane& lane, const BlockPlan& p, std::span<const Part> parts, int tokens, bool drafts) {
        hipStream_t stream = trunk_.stream;
        // The router's input comes first: the block usually waits for its experts.
        if (p.moe) {
            wide_read_norm<<<tokens, 256, 0, stream>>>(lane.streams, p.moe_read, p.moe_norm, moe_shortcut_);
            if (router_device_ != 0) {
                pack_bf16<<<blocks(tokens * H / 2), 256, 0, stream>>>(moe_shortcut_, lane.shortcut, tokens * H);
                HIP_CHECK(hipEventRecord(lane.shortcut_ready, stream));
            }
        }
        wide_read_norm<<<tokens, 256, 0, stream>>>(lane.streams, p.attention.read, p.attention.norm, normed_);
        if (p.moe) {
            const float* input = moe_shortcut_;
            if (router_device_ != 0) {
                HIP_CHECK(hipSetDevice(router_device_));
                HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.shortcut_ready, 0));
                // The gate reads its input 512 times, too often for the link.
                unpack_bf16<<<blocks(tokens * H / 2), 256, 0, router_.stream>>>(lane.shortcut, router_input_, tokens * H);
                input = router_input_;
            }
            // An idle queue takes a while to start again. An empty kernel wakes
            // Strix Halo's just before its experts are known. In prefill the
            // queue is busy, and waiting here would hold up another call.
            const bool wake = tokens < engine::MATRIX_VECTORS;
            if (wake) HIP_CHECK(hipEventRecord(lane.routing, router_.stream));
            dense(router_.stream, tokens, p.gate, input, router_logits_, 512);
            route_top10_fast<<<tokens, 32, 0, router_.stream>>>(router_logits_, p.router_biases, lane.route_ids.get(), lane.route_weights);
            // The host prepares the experts while the router computes their input.
            HIP_CHECK(hipEventRecord(lane.routed, router_.stream));
            if (p.fitq_mlp && p.fitq_mlp->down.active) fitq_linear_exec(p.fitq_mlp->down.dl, tokens, input, lane.latents.get(), true, router_device_, router_.stream, false, false, p.layer, ".routed_expert_down_proj.weight");
            else { cov_note_exl3_replaced(); linear(router_, p.down, tokens, input, lane.latents.get()); }
            // The rest of the block up to the expert sum is launched before the
            // host waits for the routes, so that the trunk never runs dry.
            HIP_CHECK(hipEventRecord(lane.latents_ready, router_.stream));
            if (wake) {
                hipStream_t experts = expert_queues_[2].stream;
                HIP_CHECK(hipSetDevice(2));
                HIP_CHECK(hipStreamWaitEvent(experts, lane.routing, 0));
                nothing<<<1, 32, 0, experts>>>();
            }
            HIP_CHECK(hipSetDevice(0));
        }
        if (!(fitq_active_provider() && p.fitq_attn && p.fitq_attn->active)) {
            if (fitq_active_provider()) cov_note_exl3_replaced();
        if (p.dsa) {
            float* keys_values = qkv_ + tokens * Q;
            linear(trunk_, p.wq, tokens, normed_, qkv_);
            if (tokens <= LINEAR_TOKENS) {
                const engine::Exl3View kv[] = {p.wk, p.wv};
                engine::exl3_matmul(kv, 2, tokens, normed_, tokens, keys_values, stream, trunk_.scratch, engine::Exl3Output::Bf16);
            } else {
                cov_note_exl3_replaced();
                linear(trunk_, p.wk, tokens, normed_, keys_values);
                linear(trunk_, p.wv, tokens, normed_, keys_values + tokens * KV);
            }
            // Every position stores its index key; scoring only matters once
            // there are more positions than attention can take.
            dense(stream, tokens, p.index_wk, normed_, kw_, INDEX_DIM);
            layer_norm<<<tokens, 256, 0, stream>>>(kw_, p.index_k_norm, p.index_k_bias, ik_, INDEX_DIM);
            auto selects = [](const Part& part) { return part.position + 1 > TOPK; };
            if (std::any_of(parts.begin(), parts.end(), selects)) {
                layer_norm<<<tokens, 256, 0, stream>>>(normed_, p.index_q_norm, p.index_q_bias, q_norm_, H);
                linear(trunk_, p.index_wq, tokens, q_norm_, iq_);
                dense(stream, tokens, p.index_weights, normed_, index_weights_, INDEX_HEADS);
                cache_index_q<<<tokens * INDEX_HEADS, 32, 0, stream>>>(iq_, index_q_, q_scales_);
            }
            for (const Part& part : parts) attend_cached(p.dsa_state, part, tokens, keys_values, selects(part));
            linear(trunk_, p.wo, tokens, attention_, update_);
        } else {
            const engine::Exl3Fan fans[] = {{p.wq, gq_}, {p.wk, gk_}, {p.wv, gv_}, {p.wo_gate, gdp_gate_}};
            if (tokens < engine::MATRIX_VECTORS)
                engine::exl3_fan_out(fans, tokens, normed_, stream, trunk_.scratch, engine::Exl3Output::Bf16);
            else
                for (const engine::Exl3Fan& fan : fans) linear(trunk_, fan.view, tokens, normed_, fan.y);
            dense(stream, tokens, p.w_decay, normed_, decay_, 40);
            dense(stream, tokens, p.w_beta, normed_, beta_, 120);
            for (const Part& part : parts) {
                const Session& s = *part.session;
                const size_t own = s.index * (gdp_state_bytes_ / sizeof(float)), row = part.row;
                const GdpState& state = p.gdp_state;
                const ptrdiff_t checkpoint =
                    drafts && part.count > 1 ? reinterpret_cast<float*>(s.before_draft) - reinterpret_cast<float*>(s.gdp_state) : 0;
                const ptrdiff_t earlier =
                    drafts && part.count > 2 ? reinterpret_cast<float*>(s.before_two_drafts) - reinterpret_cast<float*>(s.gdp_state) : 0;
                nemochonk_gdp_drafts(stream, part.count, gq_ + row * 5120, gk_ + row * 15360, gv_ + row * 7680, decay_ + row * 40,
                                     beta_ + row * 120, gdp_gate_ + row * 2560, p.q_conv, p.k_conv, p.v_conv, p.a_log, p.dt_bias,
                                     p.o_norm, state.q_conv + own, state.k_conv + own, state.v_conv + own, state.recurrent + own,
                                     gdp_output_ + row * 2560, gdp_gated_ + row * 2560, checkpoint, earlier);
            }
            linear(trunk_, p.wo, tokens, gdp_gated_, update_);
            if (dump_gdp_) HIP_CHECK(hipMemcpyAsync(debug_mixer_, update_, H * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        } else {
        if (p.dsa) {
            float* keys_values = qkv_ + tokens * Q;
            if (p.fitq_attn->wq.active && p.fitq_attn->wk.active && p.fitq_attn->wv.active) {
                fitq_fan_exec({{p.fitq_attn->wq.dl, qkv_, ".attention.wq.weight"}, {p.fitq_attn->wk.dl, keys_values, ".attention.wk.weight"},
                               {p.fitq_attn->wv.dl, keys_values + tokens * KV, ".attention.wv.weight"}}, tokens, normed_, trunk_.stream, p.layer);
            } else {
                cov_note_exl3_replaced();
                linear(trunk_, p.wq, tokens, normed_, qkv_);
                linear(trunk_, p.wk, tokens, normed_, keys_values);
                linear(trunk_, p.wv, tokens, normed_, keys_values + tokens * KV);
            }
            // Every position stores its index key; scoring only matters once
            // there are more positions than attention can take.
            dense(stream, tokens, p.index_wk, normed_, kw_, INDEX_DIM);
            layer_norm<<<tokens, 256, 0, stream>>>(kw_, p.index_k_norm, p.index_k_bias, ik_, INDEX_DIM);
            auto selects = [](const Part& part) { return part.position + 1 > TOPK; };
            if (std::any_of(parts.begin(), parts.end(), selects)) {
                layer_norm<<<tokens, 256, 0, stream>>>(normed_, p.index_q_norm, p.index_q_bias, q_norm_, H);
                if (p.fitq_attn->index_wq.active) fitq_linear_exec(p.fitq_attn->index_wq.dl, tokens, q_norm_, iq_, false, 0, trunk_.stream, false, false, p.layer, ".attention.indexer.wq_b.weight");
                else { cov_note_exl3_replaced(); linear(trunk_, p.index_wq, tokens, q_norm_, iq_); }
                dense(stream, tokens, p.index_weights, normed_, index_weights_, INDEX_HEADS);
                cache_index_q<<<tokens * INDEX_HEADS, 32, 0, stream>>>(iq_, index_q_, q_scales_);
            }
            for (const Part& part : parts) attend_cached(p.dsa_state, part, tokens, keys_values, selects(part));
            if (p.fitq_attn->wo.active) fitq_linear_exec(p.fitq_attn->wo.dl, tokens, attention_, update_, false, 0, trunk_.stream, false, false, p.layer, ".attention.wo.weight");
            else { cov_note_exl3_replaced(); linear(trunk_, p.wo, tokens, attention_, update_); }
        } else {
            if (p.fitq_attn->wq.active && p.fitq_attn->wk.active && p.fitq_attn->wv.active && p.fitq_attn->wo_gate.active) {
                const bool split = p.keys && tokens <= fitq::K3_SMALL_STEP;
                if (split) {
                    HIP_CHECK(hipEventRecord(p.keys->input_ready, stream));
                    HIP_CHECK(hipSetDevice(1));
                    HIP_CHECK(hipStreamWaitEvent(router_.stream, p.keys->input_ready, 0));
                    fitq_linear_exec(p.keys->dl, tokens, normed_, gk_, false, 1, router_.stream, false, false, p.layer, ".attention.wk.weight");
                    HIP_CHECK(hipEventRecord(p.keys->done, router_.stream));
                    HIP_CHECK(hipSetDevice(0));
                    fitq_fan_exec({{p.fitq_attn->wq.dl, gq_, ".attention.wq.weight"}, {p.fitq_attn->wv.dl, gv_, ".attention.wv.weight"},
                                   {p.fitq_attn->wo_gate.dl, gdp_gate_, ".attention.wo_gate.weight"}}, tokens, normed_, trunk_.stream, p.layer);
                } else
                fitq_fan_exec({{p.fitq_attn->wq.dl, gq_, ".attention.wq.weight"}, {p.fitq_attn->wk.dl, gk_, ".attention.wk.weight"},
                               {p.fitq_attn->wv.dl, gv_, ".attention.wv.weight"}, {p.fitq_attn->wo_gate.dl, gdp_gate_, ".attention.wo_gate.weight"}},
                              tokens, normed_, trunk_.stream, p.layer);
            } else {
                cov_note_exl3_replaced();
                const engine::Exl3Fan fans[] = {{p.wq, gq_}, {p.wk, gk_}, {p.wv, gv_}, {p.wo_gate, gdp_gate_}};
                if (tokens < engine::MATRIX_VECTORS)
                    engine::exl3_fan_out(fans, tokens, normed_, stream, trunk_.scratch, engine::Exl3Output::Bf16);
                else
                    for (const engine::Exl3Fan& fan : fans) linear(trunk_, fan.view, tokens, normed_, fan.y);
            }
            dense(stream, tokens, p.w_decay, normed_, decay_, 40);
            dense(stream, tokens, p.w_beta, normed_, beta_, 120);
            if (p.keys && tokens <= fitq::K3_SMALL_STEP) HIP_CHECK(hipStreamWaitEvent(stream, p.keys->done, 0));
            for (const Part& part : parts) {
                const Session& s = *part.session;
                const size_t own = s.index * (gdp_state_bytes_ / sizeof(float)), row = part.row;
                const GdpState& state = p.gdp_state;
                const ptrdiff_t checkpoint =
                    drafts && part.count > 1 ? reinterpret_cast<float*>(s.before_draft) - reinterpret_cast<float*>(s.gdp_state) : 0;
                const ptrdiff_t earlier =
                    drafts && part.count > 2 ? reinterpret_cast<float*>(s.before_two_drafts) - reinterpret_cast<float*>(s.gdp_state) : 0;
                nemochonk_gdp_drafts(stream, part.count, gq_ + row * 5120, gk_ + row * 15360, gv_ + row * 7680, decay_ + row * 40,
                                     beta_ + row * 120, gdp_gate_ + row * 2560, p.q_conv, p.k_conv, p.v_conv, p.a_log, p.dt_bias,
                                     p.o_norm, state.q_conv + own, state.k_conv + own, state.v_conv + own, state.recurrent + own,
                                     gdp_output_ + row * 2560, gdp_gated_ + row * 2560, checkpoint, earlier);
            }
            if (p.fitq_attn->wo.active) fitq_linear_exec(p.fitq_attn->wo.dl, tokens, gdp_gated_, update_, false, 0, trunk_.stream, false, false, p.layer, ".attention.wo.weight");
            else { cov_note_exl3_replaced(); linear(trunk_, p.wo, tokens, gdp_gated_, update_); }
            if (dump_gdp_) HIP_CHECK(hipMemcpyAsync(debug_mixer_, update_, H * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        }
        wide_write<<<dim3(blocks(H * 3), tokens), 256, 0, stream>>>(lane.streams, update_, p.attention.write, p.attention.retention);
        if (dump_attention_) {
            HIP_CHECK(hipStreamSynchronize(stream));
            auto values = download(lane.streams, H * 3);
            std::ofstream file(dump_attention_, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        }
        if (!p.dense && !p.moe) return;
        wide_read_norm<<<tokens, 256, 0, stream>>>(lane.streams, p.ffn.read, p.ffn.norm, normed_);
        if (p.dense) {
            if (p.fitq_mlp && p.fitq_mlp->w1.active && p.fitq_mlp->w2.active) fitq_feed_forward(p.fitq_mlp->w1.dl, p.fitq_mlp->w2.dl, tokens, normed_, ffn_hidden_, update_, trunk_.stream, p.layer, ".ffn.ffn");
            else { cov_note_exl3_replaced(); feed_forward(trunk_, p.w1, p.w2, tokens, normed_, ffn_hidden_, update_); }
            if (dump_dense_) {
                HIP_CHECK(hipStreamSynchronize(stream));
                auto values = download(update_, H);
                std::ofstream file(dump_dense_, std::ios::binary);
                file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
            }
            wide_write<<<dim3(blocks(H * 3), tokens), 256, 0, stream>>>(lane.streams, update_, p.ffn.write, p.ffn.retention);
        } else {
            if (p.fitq_mlp && p.fitq_mlp->w1.active && p.fitq_mlp->w2.active) fitq_feed_forward(p.fitq_mlp->w1.dl, p.fitq_mlp->w2.dl, tokens, normed_, ffn_hidden_, lane.shared, trunk_.stream, p.layer, ".shared_experts");
            else { cov_note_exl3_replaced(); feed_forward(trunk_, p.w1, p.w2, tokens, normed_, ffn_hidden_, lane.shared); }
        }
    }
    // Caches the keys and values of one part of a call with `tokens` rows and
    // launches its attention, with `select` over the TOPK best positions only.
    void attend_cached(DsaState state, const Part& part, int tokens, const float* keys_values, bool select) {
        hipStream_t stream = trunk_.stream;
        const size_t base = part.session->base, row = part.row;
        const int count = part.count, position = part.position;
        state.kv += base * 512;
        state.index_k += base * 128;
        state.kv_scales += base * 4;
        state.index_scales += base;
        cache_kv<<<dim3(count, 2), 256, 0, stream>>>(keys_values + row * KV, tokens, state.kv, state.kv_scales, position, max_seq_);
        cache_index_k<<<count, 32, 0, stream>>>(ik_ + row * INDEX_DIM, state.index_k + position * 128, state.index_scales + position);
        // Positions the first token attends to; each later token has one more.
        const int first_total = position + 1, last_total = position + count;
        int* selected = select ? selected_ + row * TOPK : nullptr;
        for (int offset = 0; select && offset < count; offset += SCORE_TOKENS) {
            const int slice = std::min(SCORE_TOKENS, count - offset);
            const size_t first = row + offset;
            index_scores_matrix<<<dim3(blocks(last_total), (slice + 7) / 8), 256, 0, stream>>>(
                index_q_ + first * INDEX_Q, q_scales_ + first * INDEX_HEADS, index_weights_ + first * INDEX_HEADS,
                state.index_k, state.index_scales, scores_, last_total, slice);
            const int tiles = last_total > TOPK_ALONE ? (last_total + TOPK_TILE - 1) / TOPK_TILE : 0;
            if (tiles) {
                topk_histogram<<<dim3(tiles, slice), 256, 0, stream>>>(scores_, last_total, first_total + offset, topk_histogram_);
                topk_candidates<<<dim3(tiles, slice), 256, 0, stream>>>(scores_, last_total, first_total + offset, TOPK,
                                                                       topk_histogram_, topk_offsets_, topk_counts_);
            }
            select_topk<<<slice, 256, 0, stream>>>(scores_, last_total, first_total + offset, TOPK, selected + offset * TOPK,
                                                   tiles, topk_offsets_, topk_counts_, topk_histogram_);
        }
        const float* query = qkv_ + row * Q;
        float* output = attention_ + row * Q;
        const int rows = select ? TOPK : first_total;
        if (count >= engine::MATRIX_VECTORS)
            attend(stream, count, query, state.kv, state.kv_scales, selected, rows, attention_weights_, attention_totals_, output);
        else
            sparse_attention_rows<<<dim3(32, count), 256, 0, stream>>>(query, state.kv, state.kv_scales, selected, rows, output);
    }
    // Launches the rest of the block that start_block began: the routed experts.
    void finish_block(Lane& lane, const BlockPlan& p, int tokens) {
        if (!p.moe) return;
        hipStream_t stream = trunk_.stream;
        HIP_CHECK(hipEventSynchronize(lane.routed));
        if (routes_out_.is_open()) {
            for (int t = 0; t < tokens; ++t) {
                routes_out_ << p.layer;
                for (int i = 0; i < ROUTED; ++i) routes_out_ << ' ' << lane.route_ids[t * ROUTED + i];
                routes_out_ << '\n';
            }
        }
        for (int device : {2, 1, 0}) launch_experts(lane, device, p, tokens);  // Slowest first.
        HIP_CHECK(hipSetDevice(router_device_));
        // Sum in route order on one device, so the result does not depend on
        // which device owns which expert.
        const uint16_t* outputs = tokens >= engine::MATRIX_VECTORS ? lane.collected : lane.expert_outputs.get();
        route_sum<<<dim3(blocks(LATENT), tokens), 256, 0, router_.stream>>>(outputs, lane.route_weights, latent_sum_, ROUTED, LATENT);
        rms_norm<<<tokens, 256, 0, router_.stream>>>(latent_sum_, p.expert_norm, latent_norm_, LATENT);
        if (p.fitq_mlp && p.fitq_mlp->up.active) fitq_linear_exec(p.fitq_mlp->up.dl, tokens, latent_norm_, lane.up, true, router_device_, router_.stream, false, false, p.layer, ".routed_expert_up_proj.weight");
        else { cov_note_exl3_replaced(); linear(router_, p.up, tokens, latent_norm_, lane.up); }
        HIP_CHECK(hipEventRecord(lane.summed, router_.stream));
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipStreamWaitEvent(stream, lane.summed, 0));
        add_bf16<<<blocks(tokens * H), 256, 0, stream>>>(lane.shared, lane.up, tokens * H);
        wide_write<<<dim3(blocks(H * 3), tokens), 256, 0, stream>>>(lane.streams, lane.shared, p.ffn.write, p.ffn.retention);
    }
};

// Lines from a file descriptor. Can be read without waiting, so that CANCEL
// gets through while a request runs.
class Input {
public:
    explicit Input(int file) : file_(file) {}
    bool closed() const { return closed_; }
    // False at the end of input, or without `wait` if no line has begun yet.
    bool next(std::string& line, bool wait) {
        for (;;) {
            size_t end = buffer_.find('\n');
            if (end != std::string::npos) {
                line = buffer_.substr(0, end);
                buffer_.erase(0, end + 1);
                return true;
            }
            pollfd ready{file_, POLLIN, 0};
            if (closed_ || (!wait && buffer_.empty() && poll(&ready, 1, 0) <= 0)) return false;
            char chunk[65536];
            ssize_t bytes = read(file_, chunk, sizeof(chunk));
            if (bytes > 0) {
                buffer_.append(chunk, bytes);
            } else {
                closed_ = true;
                if (!buffer_.empty()) buffer_ += '\n';
            }
        }
    }
private:
    int file_;
    std::string buffer_;
    bool closed_ = false;
};

// Serves GENERATE lines, two at a time, and CANCEL ID until QUIT or the end of
// input. Answers TOKEN lines and one DONE or ERROR line per request, each with
// the request's id.
void serve(FullModel& model, int commands, int replies) {
    Input input(commands);
    std::deque<Request> waiting;
    std::string line;
    bool quit = false;
    // Shorter than PIPE_BUF, so a pipe takes the line whole.
    auto reply = [&](const std::string& text) {
        if (write(replies, text.data(), text.size()) != ssize_t(text.size())) throw std::runtime_error("cannot write a reply");
    };
    auto done = [&](const FullModel::Outcome& outcome) {
        std::ostringstream text;
        text << "DONE " << outcome.last << " " << outcome.reason << " reused=" << outcome.reused << " drafted=" << outcome.drafted
             << " accepted=" << outcome.accepted << " cached=" << model.cached_positions() << " id=" << outcome.id << "\n";
        reply(text.str());
    };
    // Reads the lines that are there. True if one of them may change whose turn it is.
    auto read = [&](bool wait) {
        bool changed = false;
        for (; !quit && input.next(line, wait); wait = false) {
            if (line == "QUIT") {
                quit = true;
            } else if (line.rfind("CANCEL ", 0) == 0) {
                const int id = atoi(line.c_str() + 7);
                auto found = std::find_if(waiting.begin(), waiting.end(), [&](const Request& r) { return r.id == id; });
                if (found != waiting.end()) {
                    waiting.erase(found);
                    done({id, "cancelled", 0, 0, 0, 0});
                } else {
                    changed |= model.cancel(id);  // otherwise it had already finished
                }
            } else {
                Request request;
                if (request.parse(line, FullModel::VOCAB, model.max_seq())) {
                    waiting.push_back(std::move(request));
                    changed = true;
                } else {
                    reply("ERROR invalid request id=" + std::to_string(request.id) + "\n");
                }
            }
        }
        quit |= input.closed();  // nobody is listening any more
        return changed || quit;
    };
    std::cout << std::flush;  // the loading messages come first
    reply("READY\n");
    for (;;) {
        read(waiting.empty() && !model.running());
        if (quit) return;
        while (!waiting.empty() && model.start(waiting.front())) waiting.pop_front();
        if (!model.running()) continue;
        auto outcomes = model.turn([&](const int*, int, int next) {
            if (next < 0) return !read(false) && model.running() == 1;
            reply("TOKEN " + std::to_string(next) + " id=" + std::to_string(model.current()) + "\n");
            return true;
        });
        for (const FullModel::Outcome& outcome : outcomes) done(outcome);
    }
}
}

// The engine inside another program: loads the model and serves until QUIT or
// the end of `commands`. Closes both descriptors. Returns 0, or 1 after an error.
extern "C" int nemochonk_serve(const char* manifest, const char* checkpoint, const char* blocks, int max_seq, int commands, int replies) {
    // Signals are for the program's own threads; here they would interrupt read().
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, nullptr);
    int code = 0;
    try {
        FullModel model(manifest, checkpoint, blocks, max_seq);
        serve(model, commands, replies);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        code = 1;
    }
    std::cout << std::flush;
    close(commands);
    close(replies);
    return code;
}

int main(int argc, char** argv) {
    bool interactive = argc > 5 && std::string(argv[5]) == "--interactive";
    if (argc < 5 || (argc < 6 && !interactive)) {
        std::cerr << "usage: full_model MANIFEST CKPT_DIR BLOCKS_TSV MAX_SEQ [--interactive|TOKEN_ID...]\n";
        return 2;
    }
    try {
        FullModel model(argv[1], argv[2], argv[3], atoi(argv[4]));
        if (interactive) {
            serve(model, STDIN_FILENO, STDOUT_FILENO);
            return 0;
        }
        Request request;
        request.count = env_int("GENERATE", 0);
        for (int i = 5; i < argc; ++i) request.ids.push_back(atoi(argv[i]));
        int position = 0, last = 0;
        auto started = std::chrono::steady_clock::now();
        // Reports the last token of each call; elapsed_ms covers all `count` tokens.
        const FullModel::Step report = [&](const int* tokens, int count, int next) {
            auto now = std::chrono::steady_clock::now();
            position += count;
            last = std::max(next, 0);
            std::cout << "token " << position - 1 << " input=" << tokens[count - 1] << " next=" << last
                      << " elapsed_ms=" << std::chrono::duration<double, std::milli>(now - started).count() << " batch=" << count << "\n";
            started = std::chrono::steady_clock::now();
            return true;
        };
        model.start(request);
        while (model.turn(report).empty()) {}
        std::cout << "last_token " << last << "\n";
        if (const char* dump = getenv("DUMP_STREAMS")) model.dump_streams(dump);
        if (getenv("PROFILE_BLOCKS")) model.print_profile();
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
