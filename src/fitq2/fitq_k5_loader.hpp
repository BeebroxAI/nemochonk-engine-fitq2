#pragma once
// K5b slab store + FitqWeightProvider + host-staged weight loader with memory-floor guards and clean rollback.
// Host tests instantiate ONLY mock backends/pools/guards (never call HIP runtime allocation or kernels).
#include "fitq_common.hpp"
#include "fitq_k5_placement.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace fitq {
namespace k5 {

enum LinFmt : int { LIN_FMT_EXL3 = 0, LIN_FMT_FITQ2 = 1 };

class SlabBackend {
public:
    virtual ~SlabBackend() = default;
    virtual void* allocate(int dev, uint64_t bytes, bool is_workspace, std::string& err) = 0;
    virtual void free(void* handle) = 0;
    virtual uintptr_t device_base(void* handle) const = 0;
    virtual bool write(void* handle, uint64_t slab_offset, const void* src, uint64_t bytes, std::string& err) = 0;
    virtual uint64_t allocated_slab_bytes(int dev) const = 0;
    virtual uint64_t allocated_workspace_bytes(int dev) const = 0;
    virtual uint64_t live_slab_count() const = 0;
    virtual uint64_t overlap_write_bytes() const { return 0; }
    virtual bool is_real_hip_backend() const { return false; }
    virtual uint64_t underfilled_slab_count() const { return 0; }
};

class PinnedAllocator {
public:
    virtual ~PinnedAllocator() = default;
    virtual void* allocate(uint64_t bytes) = 0;
    virtual void free(void* p) = 0;
    virtual uint64_t allocated_bytes() const = 0;
};

class PinnedPool {
public:
    PinnedPool(PinnedAllocator* alloc, uint64_t max_pool_bytes, uint64_t chunk_bytes);
    ~PinnedPool();
    void* acquire(uint64_t request_bytes, uint64_t& out_bytes);
    void release(void* p);
    void free_all();
    uint64_t allocated_bytes() const { return alloc_->allocated_bytes(); }
    uint64_t peak_allocated_bytes() const { return peak_bytes_; }
    uint64_t pool_cap() const { return max_pool_bytes_; }
    uint64_t chunk_bytes() const { return chunk_bytes_; }
private:
    struct Slot { void* p; uint64_t bytes; bool busy; };
    PinnedAllocator* alloc_;
    uint64_t max_pool_bytes_, chunk_bytes_, pool_bytes_owned_ = 0, peak_bytes_ = 0;
    std::vector<Slot> slots_;
};

class MemFloorSource {
public:
    virtual ~MemFloorSource() = default;
    virtual uint64_t available_host_bytes() const = 0;
    virtual uint64_t free_vram_bytes(int dev) const = 0;
};

struct LoadConfig {
    uint64_t host_floor_bytes = 8ull * K5_GIB;
    uint64_t vram_floor_bytes = K5_GIB / 2ull;
    uint64_t max_pinned_bytes = 128ull * 1024ull * 1024ull;
    std::array<uint64_t, 3> device_slab_cap_bytes{0, 0, 0};
    bool device_slab_cap_explicit = false;
    bool check_full_coverage = true;
};

struct LoadResult {
    bool ok = false;
    std::string error_code, stage, detail;
    int slabs_loaded = 0, slabs_allocated_before_abort = 0, workspace_buffers_allocated = 0;
    std::array<uint64_t, 3> slab_bytes{0, 0, 0}, workspace_bytes{0, 0, 0};
    uint64_t pinned_peak_bytes = 0, pinned_after_load_bytes = 0;
    uint64_t nonshared_loaded_count = 0, shared_sign_copy_count = 0;
    std::map<std::string, int> tensor_device_owner;
};

class FitqWeightProvider {
public:
    virtual ~FitqWeightProvider() = default;
    virtual bool loaded() const = 0;
    virtual int moe_layer_format(int L) const = 0;  // 0 = EXL3, 1 = FITQ2 (fixed per MoE layer from config)
    virtual bool has_attention_linear(const std::string& mk) const = 0;
    virtual bool get_attention_linear(const std::string& mk, fitq::FitqDeviceLinear& out) const = 0;
    virtual bool has_expert_layer(int L) const = 0;
    virtual bool get_expert_pair(int L, int E, fitq::FitqDeviceExpertPair& out) const = 0;
    virtual int expert_owner_device(int L, int E) const = 0;
    virtual uint64_t workspace_budget_bytes(int dev) const = 0;
    virtual uint64_t linear_slice_tokens() const = 0;
    virtual uint64_t max_nonexp_k_dev0() const = 0;
    virtual bool has_nonexp_linear(const std::string& mk) const { (void)mk; return false; }
    virtual bool get_nonexp_linear(const std::string& mk, fitq::FitqDeviceLinear& out) const { (void)mk; (void)out; return false; }
    virtual bool get_head_linear(int card, fitq::FitqDeviceLinear& out) const { (void)card; (void)out; return false; }
    virtual uint64_t max_nonexp_k_for_dev(int dev) const { (void)dev; return 0; }
    virtual uint64_t max_nonexp_n_for_dev(int dev) const { (void)dev; return 0; }
    virtual uint64_t max_bf16_n_for_dev(int dev) const { (void)dev; return 0; }
};

inline int moe_layer_format_from_config(int L, const std::vector<int>& moe_layers, const std::vector<int>& exl3_layers) {
    if (std::find(moe_layers.begin(), moe_layers.end(), L) == moe_layers.end()) return LIN_FMT_EXL3;
    return std::find(exl3_layers.begin(), exl3_layers.end(), L) != exl3_layers.end() ? LIN_FMT_EXL3 : LIN_FMT_FITQ2;
}

class K5WeightProvider : public FitqWeightProvider {
public:
    bool loaded_ = false;
    std::vector<int> moe_layers_, exl3_layers_;
    std::map<std::string, fitq::FitqDeviceLinear> attn_;
    std::map<int, std::vector<fitq::FitqDeviceExpertPair>> experts_;
    std::map<int, std::vector<int>> expert_dev_, all_expert_dev_;
    uint64_t ws_budget_[3] = {0, 0, 0}, t_slice_ = 263, max_k0_ = 0;
    std::map<int, fitq::FitqDeviceLinear> head_dl_;
    std::set<std::string> nonexp_mks_;
    uint64_t max_k_dev_[3] = {0, 0, 0}, max_n_dev_[3] = {0, 0, 0};
    uint64_t max_bf16_n_dev_[3] = {0, 0, 0};

    bool loaded() const override { return loaded_; }
    int moe_layer_format(int L) const override {
        return moe_layer_format_from_config(L, moe_layers_, exl3_layers_);
    }
    bool has_attention_linear(const std::string& mk) const override {
        return loaded_ && attn_.find(mk) != attn_.end();
    }
    bool get_attention_linear(const std::string& mk, fitq::FitqDeviceLinear& out) const override {
        auto it = attn_.find(mk);
        if (!loaded_ || it == attn_.end()) return false;
        out = it->second; return true;
    }
    bool has_expert_layer(int L) const override { return loaded_ && experts_.count(L) > 0; }
    bool get_expert_pair(int L, int E, fitq::FitqDeviceExpertPair& out) const override {
        auto it = experts_.find(L);
        if (!loaded_ || it == experts_.end() || E < 0 || E >= int(it->second.size())) return false;
        out = it->second[size_t(E)]; return true;
    }
    int expert_owner_device(int L, int E) const override {
        auto it = all_expert_dev_.find(L);
        if (!loaded_ || it == all_expert_dev_.end() || E < 0 || E >= int(it->second.size())) return -1;
        return it->second[size_t(E)];
    }
    uint64_t workspace_budget_bytes(int dev) const override {
        return (dev >= 0 && dev < 3) ? ws_budget_[dev] : 0;
    }
    uint64_t linear_slice_tokens() const override { return t_slice_; }
    uint64_t max_nonexp_k_dev0() const override { return max_k0_; }
    bool has_nonexp_linear(const std::string& mk) const override { return loaded_ && nonexp_mks_.count(mk) > 0; }
    bool get_nonexp_linear(const std::string& mk, fitq::FitqDeviceLinear& out) const override {
        auto it = attn_.find(mk);
        if (!loaded_ || it == attn_.end()) return false;
        out = it->second; return true;
    }
    bool get_head_linear(int card, fitq::FitqDeviceLinear& out) const override {
        auto it = head_dl_.find(card);
        if (!loaded_ || it == head_dl_.end()) return false;
        out = it->second; return true;
    }
    uint64_t max_nonexp_k_for_dev(int dev) const override { return (dev >= 0 && dev < 3) ? max_k_dev_[dev] : 0; }
    uint64_t max_nonexp_n_for_dev(int dev) const override { return (dev >= 0 && dev < 3) ? max_n_dev_[dev] : 0; }
    uint64_t max_bf16_n_for_dev(int dev) const override { return (dev >= 0 && dev < 3) ? max_bf16_n_dev_[dev] : 0; }

    void clear_state() {
        loaded_ = false; attn_.clear(); experts_.clear(); expert_dev_.clear(); all_expert_dev_.clear();
        moe_layers_.clear(); exl3_layers_.clear();
        head_dl_.clear(); nonexp_mks_.clear();
        for (int i = 0; i < 3; ++i) { max_k_dev_[i] = 0; max_n_dev_[i] = 0; max_bf16_n_dev_[i] = 0; }
        for (auto& b : ws_budget_) b = 0;
    }
};

class WeightLoader {
public:
    struct AllocRec { void* handle = nullptr; int dev = -1; uintptr_t base = 0; uint64_t bytes = 0; bool workspace = false; };

    WeightLoader(SlabBackend* backend, PinnedPool* pool, MemFloorSource* memsrc, LoadConfig cfg);
    ~WeightLoader();
    WeightLoader(const WeightLoader&) = delete;
    WeightLoader& operator=(const WeightLoader&) = delete;

    LoadResult load(const K5Data& data, const K5SetPlan& plan, const TensorSource& source,
                    const std::vector<int>& config_exl3_layers);
    void unload();
    void rollback() { unload(); }

    const K5WeightProvider* provider() const { return &provider_; }
    K5WeightProvider* mutable_provider() { return &provider_; }
    const std::vector<AllocRec>& allocations() const { return allocs_; }
    bool range_in_slab_on_device(int dev, uint64_t addr, uint64_t bytes) const;

    static std::map<std::string, int> expected_nonshared_owner_map(const K5Data& data, const K5SetPlan& plan);

private:
    SlabBackend* backend_;
    PinnedPool* pool_;
    MemFloorSource* memsrc_;
    LoadConfig cfg_;
    std::vector<AllocRec> allocs_;
    K5WeightProvider provider_;
};

// ---------------- Real HIP backends (compiled for engine use; NEVER instantiated in host tests) ----------------
class HipSlabBackend : public SlabBackend {
public:
    bool is_real_hip_backend() const override { return true; }
    HipSlabBackend() = default;
    ~HipSlabBackend() override;
    void* allocate(int dev, uint64_t bytes, bool is_workspace, std::string& err) override;
    void free(void* handle) override;
    uintptr_t device_base(void* handle) const override;
    bool write(void* handle, uint64_t slab_offset, const void* src, uint64_t bytes, std::string& err) override;
    uint64_t allocated_slab_bytes(int dev) const override;
    uint64_t allocated_workspace_bytes(int dev) const override;
    uint64_t live_slab_count() const override;
private:
    struct Rec { void* ptr; int dev; uint64_t bytes; bool ws; };
    std::vector<Rec> recs_;
    uint64_t slab_bytes_[3] = {0, 0, 0}, ws_bytes_[3] = {0, 0, 0};
    Rec* find(void* h) const;
};

class HipPinnedAllocator : public PinnedAllocator {
public:
    void* allocate(uint64_t bytes) override;
    void free(void* p) override;
    uint64_t allocated_bytes() const override { return bytes_; }
private:
    uint64_t bytes_ = 0;
    std::map<void*, uint64_t> sizes_;
};

class LinuxMemFloorSource : public MemFloorSource {
public:
    uint64_t available_host_bytes() const override;
    uint64_t free_vram_bytes(int dev) const override;
};

}  // namespace k5
}  // namespace fitq
