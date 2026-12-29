#pragma once
// Frozen shared K1-K4 contract (lead-owned; do NOT edit in K1-K4 worker slices).
// Verified against official fitq_codec.py and real Nemochonk-FITQ2 manifest/slices on 2026-12-26.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

namespace fitq {

enum CodeId : int { CODE_FQ3P5 = 0, CODE_FQ5 = 1, CODE_FQ6 = 2, CODE_FQ3 = 3, CODE_FQ2 = 4 };

struct CodeSpec {
    const char* name;
    int code_id;      // CodeId
    int W;            // uint32 words per 16x16 tile (one ring of 256 values, ns=64 steps, V=4)
    int V;            // 4 values per ring step
    int L;            // coarse state bits (24 for fq3p5, 32 for fq5/fq6)
    int kS_c;         // coarse state bits per step (6 for fq3p5, 8 for fq5/fq6)
    int f_bits;       // fine bits per step (2 for fq3p5, 3 for fq5, 4 for fq6)
    int sc;           // fine multiplier (1, 4, 3)
    int delta;        // fine additive multiplier (4, 7, 4)
    const char* family; // "Q2" (fq3p5), "Q3" (fq5), "Q4" (fq6)
    float centre;     // 21.0f, 114.5f, 120.0f (= c256/256.0)
    uint32_t unit_hex;// default fp32 unit bits; manifest record "unit" overrides per tensor
    int c256;
};

inline const CodeSpec* all_code_specs(int& count) {
    static const CodeSpec s[5] = {
        {"fq3p5", CODE_FQ3P5, 28, 4, 24,  6, 2, 1, 4, "Q2",  21.0f, 0x3E14F4B8u,  5376},
        {"fq5",   CODE_FQ5,   40, 4, 32,  8, 3, 4, 7, "Q3", 114.5f, 0x3D073D59u, 29312},
        {"fq6",   CODE_FQ6,   48, 4, 32,  8, 4, 3, 4, "Q4", 120.0f, 0x3D116618u, 30720},
        {"fq3",   CODE_FQ3,   24, 4, 32,  8, 1, 1, 8, "Q2",  19.0f, 0x3E18A01Cu,  4864},
        {"fq2",   CODE_FQ2,   16, 4, 32,  8, 0, 1, 0, "Q3",  22.5f, 0x3E004030u,  5760},
    };
    count = 5;
    return s;
}
inline float f32_from_hex(uint32_t h) { float f; std::memcpy(&f, &h, 4); return f; }
inline const CodeSpec* code_spec_by_id(int code_id) {
    int n = 0; const CodeSpec* s = all_code_specs(n);
    for (int i = 0; i < n; ++i) if (s[i].code_id == code_id) return &s[i];
    return nullptr;
}
inline const CodeSpec* code_spec_by_name(const std::string& name) {
    int n = 0; const CodeSpec* s = all_code_specs(n);
    for (int i = 0; i < n; ++i) if (name == s[i].name) return &s[i];
    return nullptr;
}

// Abstract random-access tensor byte source (safetensors shards or fixture files).
class TensorSource {
public:
    virtual ~TensorSource() = default;
    virtual bool tensor_info(const std::string& phys, uint64_t& nbytes, std::string& dtype,
                             std::vector<int64_t>& shape) const = 0;
    virtual bool read_bytes(const std::string& phys, uint64_t offset, uint64_t nbytes,
                            void* dst, std::string& err) const = 0;
};

// Host-loaded packed linear raw parts (FITQ manifest kind == "packed").
// streams on disk: input-major uint32 [K/16, N/16, W] (outer index kt = column-block, inner nt = row-block).
struct LoadedPacked {
    std::string manifest_key, code_name, role, sign_in_key;
    int code_id = -1;
    int N = 0;             // output rows of W~ (matrix shape [N, K])
    int K = 0;             // input cols of W~
    int W = 0;             // words per tile
    int rot_in = 1;        // Hadamard block size on input (128 when rotated, 1 = identity)
    int rot_out = 1;       // Hadamard block size on output (128 or 1; head output.weight has rot_out=1 and no out_signs)
    float unit = 0.0f;     // from manifest record "unit" (verified equal to f32_from_hex(unit_hex))
    float centre = 0.0f;   // code centre (21.0, 114.5, 120.0)
    std::vector<uint32_t> streams;       // (K/16)*(N/16)*W uint32 words, input-major [kt, nt, W]
    std::vector<float> s_row;            // [N] non-zero row scales
    std::vector<uint8_t> out_signs_raw;  // [N/8] packed little-endian sign bits (empty if rot_out==1)
    std::vector<uint8_t> sign_in_raw;    // [K/8] packed little-endian sign bits from sign_in .signs tensor
};

// ---------------- K1 API (defined in src/fitq_loader.cpp; ring decode inline in include/fitq_ring_decode.hpp) ----------------
class SafetensorsSource : public TensorSource {
public:
    explicit SafetensorsSource(const std::string& ckpt_dir);  // expects model.safetensors.index.json (or single-file safetensors)
    ~SafetensorsSource() override;
    SafetensorsSource(const SafetensorsSource&) = delete;
    SafetensorsSource& operator=(const SafetensorsSource&) = delete;
    bool tensor_info(const std::string& phys, uint64_t& nbytes, std::string& dtype,
                     std::vector<int64_t>& shape) const override;
    bool read_bytes(const std::string& phys, uint64_t offset, uint64_t nbytes,
                    void* dst, std::string& err) const override;
private:
    void* impl_ = nullptr;  // K1-owned pimpl
};

// Exact C++ port of fitq_codec.decode_rings + check_ring_pad_bits. words: [n_rings, W] uint32 (one ring per tile, nvals=256).
// q_out: [n_rings * nvals] uint8 ring order (idx = t*V + v, step t in 0..63).
bool decode_rings_cpu(const uint32_t* words, int n_rings, int nvals, const CodeSpec& spec,
                      std::vector<uint8_t>& q_out, bool check_pad = true, std::string* err = nullptr);

// Loads all parts of a packed manifest entry by kind/role/parts/shape (NEVER substring on key).
// Verifies: shape [N,K], streams header shape [K/16, N/16, W], byte sizes, s_row N floats non-zero finite,
// out_signs N/8 bytes iff rot_out>1, sign_in signs K/8 bytes (unused pad bits zero), check_ring_pad_bits on all tiles.
bool load_packed_tensor_cpu(const TensorSource& src, const nlohmann::json& tensors_obj,
                            const std::string& manifest_key, LoadedPacked& out, std::string& err);

// Decodes q codes into row-major matrix q_mat[N*K] uint8 (official tiles_to_matrix mapping):
// tile for (kt, nt) is at input-major streams index (kt*(N/16) + nt)*W; its ring output idx -> (r_local = idx/16, c_local = idx%16),
// global matrix position r = nt*16 + r_local, c = kt*16 + c_local, i.e. q_mat[r*K + c] = ring_q[rloc*16 + cloc].
bool packed_q_matrix_cpu(const LoadedPacked& lp, std::vector<uint8_t>& q_mat_out, std::string& err);

// W_tilde = ((q.astype(f32) - centre) * unit) * s_row[:, None] (official q_to_weight).
bool decode_weight_tilde_cpu(const LoadedPacked& lp, const std::vector<uint8_t>& q_mat,
                             std::vector<float>& wt_out, std::string& err);

// ---------------- K2 API (defined in src/fitq_hadamard.cpp and src/fitq_hadamard.hip) ----------------
// Exact port of fitq_codec._fwht: Sylvester butterflies on blocks of size `block` (n % block == 0), then multiply 1/sqrt(block).
void fwht_f64_cpu(double* x, int n, int block);
void fwht_f32_cpu(float* x, int n, int block);
// Exact A8 block-128 quant: s = peak>0 ? (double(peak)/32512.0) : 1.0; q16 = llround via std::rint(blk/s) clipped [-32512,32512];
// q8 = int8((q16+128) >> 8); sx = float(s*256.0); cb8 = float(sx * double(sum(q8))) stored as float. K % 128 == 0.
void a8_quant_128_cpu(const float* x_rot, int K, int8_t* q8_out, float* sx_out, float* cb8_out);
// x_rot = float(fwht_f64((x * s_in_pm1) in f64, block=rot_in)) when rot_in > 1 else x.
void input_rotate_f32_cpu(const float* x, int K, int rot_in, const float* s_in_pm1, float* x_rot_out);
// y = s_out_pm1 * fwht_f64(y_pre, rot_out) cast to f32 when rot_out > 1 else y unchanged.
void output_unrotate_f32_cpu(float* y_pre, int N, int rot_out, const float* s_out_pm1);
// Sign bit unpack helper for tests/loaders: bit b of byte (b/8) (little-endian) == 1 -> -1.0f else +1.0f, length n.
void unpack_signs_pm1_cpu(const uint8_t* raw, int n, float* out_pm1);

// GPU entry points (implemented in src/fitq_hadamard.hip):
// Applies in-sign multiply + block-`block` Hadamard (block=128 typical) row-wise for `rows` vectors of width `K` (K % block == 0).
void launch_input_hadamard_f32(const float* x, const float* s_in_pm1, float* x_rot_out, int rows, int K, int block, hipStream_t stream);
void launch_a8_quant_128(const float* x_rot, int rows, int K, int8_t* q8_out, float* sx_out, float* cb8_out, hipStream_t stream);

// ---------------- K3 / K4 GPU POD parameter structs and C-linkage launch wrappers ----------------
// Device-resident non-expert packed linear. streams on device in original on-disk input-major [kt, nt, W] order.
struct FitqDeviceLinear {
    const uint32_t* streams;  // device ptr [kt_n*nt_n*W]
    const float* s_row;       // device ptr [N]
    const float* s_in_pm1;    // device ptr [K] (+1/-1 unpacked)
    const float* s_out_pm1;   // device ptr [N] (+1/-1, or all +1 if rot_out==1)
    int N, K, W, code_id, rot_in, rot_out;
    float unit, centre;
    // Optional packed little-endian sign bits (bit i&7 of byte i>>3: 1 -> -1, 0 -> +1) for K5 slab economy.
    // When non-null, kernels read bits instead of s_in_pm1 / s_out_pm1 float arrays. Default nullptr = K1-K4 float path unchanged.
    const uint8_t* s_in_bits = nullptr;
    const uint8_t* s_out_bits = nullptr;
};
// Pre-quantized A8 activation blocks: q8 [T, K], sx [T, K/128], cb8 [T, K/128] (all device ptrs).
struct FitqDeviceActA8 {
    const int8_t* q8;
    const float* sx;
    const float* cb8;
};

// K3 non-expert linear / head launch: computes y_rot_pre = W~ @ act (act is A8 dot if use_a8 else fp32 x_rot_f32),
// then if rot_out > 1 applies s_out_pm1 * Hadamard_{rot_out}(y_pre) (in-kernel or fused via output buffer), writes y [T, N] fp32.
// When use_a8 != 0, act_a8.q8/sx/cb8 are used; otherwise x_f32_rot (already input-rotated x_rot [T, K] fp32) is used.
// Returns 0 on success, nonzero on invalid args/launch config error (does NOT call hipDeviceSynchronize internally unless flag set).
extern "C" int fitq_linear_launch(const FitqDeviceLinear* dl, int use_a8, FitqDeviceActA8 act_a8,
                                  const float* x_f32_rot, int T, float* y_out, int sync_after, hipStream_t stream);
// Like fitq_linear_launch with A8 inputs, followed by the engine's squared, clamped activation in BF16 steps.
extern "C" int fitq_linear_launch_activated(const FitqDeviceLinear* dl, FitqDeviceActA8 act_a8, int T, float* y_out, hipStream_t stream);
// Up to four matrices of one rotated input for steps of up to 4 tokens, with one output rotation for all of them.
// The bound workspace must hold k3_ks_ws_alloc_bytes(). Returns 1, without launching anything, if the fan does not qualify.
extern "C" int fitq_linear_launch_fan(const FitqDeviceLinear* const* dls, float* const* ys, int n, FitqDeviceActA8 act_a8, int T, hipStream_t stream);
// Pre-bind the buffer for the partial sums of small steps (preallocated during loading) for (dev, stream).
// Rejects sharing the same ks_ws pointer across two different streams on the same device (returns -2).
extern "C" int fitq_ks_ws_bind(int dev, hipStream_t stream, void* ks_ws_ptr);
extern "C" void fitq_ks_ws_unbind_all();
extern "C" int fitq_experts_bind_device_workspaces(int dev, uintptr_t expert_slab_base, uint64_t expert_slab_bytes,
                                                   const uint64_t* four_offsets);
extern "C" void fitq_experts_unbind_all_workspaces();
extern "C" int fitq_experts_preallocate_standalone_ws(int dev, uint64_t min_free_vram_bytes, uint64_t min_host_avail_bytes);
extern "C" int fitq_experts_ws_slot_info(int dev, uint64_t* exp0, uint64_t* grp0, uint64_t* exp1, uint64_t* grp1, uint64_t* max_buf_bytes);
extern "C" void fitq_experts_set_grouped_threshold(int min_products);

// K4 routed expert POD (all device pointers). Each product p in [0, T*topk) routes token (p / topk) to expert expert_ids[p],
// with expert weight matrices gate_up (N = M_l rows, K = 1536 latent input) and down (N_out = 1536, K = M_l).
// gate_up and down for expert id e are looked up in arrays gate_up[e], down[e] indexed by global expert id (0..511, stride = max_experts).
struct FitqDeviceExpertPair {
    FitqDeviceLinear gate_up;  // N = M_l, K = 1536, code fq3p5
    FitqDeviceLinear down;     // N = 1536, K = M_l, code fq3p5
};
struct FitqExpertBatch {
    const FitqDeviceExpertPair* expert_table;  // device array indexed by global expert id (or via expert_index_map)
    const int* expert_index_map;               // if non-null, table index for global expert id e; else identity (pass nullptr)
    int max_experts;                           // expert_table stride (e.g. 512)
    const int* d_expert_ids;                   // [T*topk] global expert id per product
    const float* x_latent;                     // [T, 1536] input latent vectors BEFORE gate_up input rotation
    float* y_latent_out;                       // [T*topk, 1536] per-product expert output latent (caller applies routing weights/sum)
    int T, topk;                               // topk <= 16, T in {1,2,4,8,16}
    int m_l_hint = 0;                          // optional gate_up.N == down.K multiple-of-128 hint (0 = safe max grids)
    const int* h_expert_ids = nullptr;         // optional host copy of d_expert_ids: the grouped path then never waits for the GPU
    int code_id = CODE_FQ3P5;                  // of all experts in the table: CODE_FQ3P5, CODE_FQ3 or CODE_FQ2 (small batches only)
};
// Executes for each product p: x_rot = input_hadamard(x_latent[tok], gate_up.s_in_pm1, K=1536);
// h = gate_up(x_rot) in rotated intermediate basis -> output_unrotate via gate_up s_out/rot_out? NOTE for expert feed-forward:
// reference contract in SPEC_K1_K4.md section K4 (read before implementing!). Returns 0 ok, nonzero on error.
extern "C" int fitq_experts_launch(const FitqExpertBatch* batch, int use_a8, int sync_after, hipStream_t stream);
// ungrouped small-P path with direct bf16 token-latent read and direct bf16 output scatter
// (skips separate k5_gather/k5_scatter kernels while preserving exact ungrouped A8 codes and epilogue math).
extern "C" int fitq_experts_launch_bf16_direct(const FitqExpertBatch* batch, const uint16_t* x_bf16, const int* d_tok_map,
                                              uint16_t* y_bf16_out, const int* d_slot_map, int sync_after, hipStream_t stream);
extern "C" int fitq_experts_will_use_grouped(int nprod, int use_a8);
// group-first engine entry: groups ALL P=T*topk products once (no 1024-product pre-split), reads bf16 token
// latents via d_tok_map[orig_p] and scatters bf16 results directly to y_bf16_out[d_slot_map[orig_p]] with identical float epilogue
// values + identical __float2bfloat16 rounding. Returns -6 if grouped path not selected (caller runs ungrouped small-P fallback);
// returns -4 if a second expert stream on the same device tries to use workspaces (1 preallocated expert slot per device).
extern "C" int fitq_experts_launch_grouped_bf16(const FitqExpertBatch* batch, const uint16_t* x_bf16, const int* d_tok_map,
                                                uint16_t* y_bf16_out, const int* d_slot_map, int sync_after, hipStream_t stream);

}  // namespace fitq
