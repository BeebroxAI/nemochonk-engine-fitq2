// K1: FITQ2 loader (manifest-driven, kind/role/parts/shape based; never substring on keys).
#include "fitq_cpu_common.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

namespace fitq {
namespace {

size_t dtype_bytes(const std::string& dt) {
    if (dt == "U8" || dt == "I8" || dt == "BOOL") return 1;
    if (dt == "U16" || dt == "I16" || dt == "F16" || dt == "BF16") return 2;
    if (dt == "U32" || dt == "I32" || dt == "F32") return 4;
    if (dt == "U64" || dt == "I64" || dt == "F64") return 8;
    throw std::runtime_error("unsupported safetensors dtype " + dt);
}

uint64_t prod_shape(const std::vector<int64_t>& sh) {
    uint64_t p = 1;
    for (int64_t d : sh) {
        if (d < 0) throw std::runtime_error("negative dim");
        p *= uint64_t(d);
    }
    return p;
}

struct TEntry {
    uint64_t start = 0, end = 0;  // offsets relative to data buffer start (after 8+H)
    std::string dtype;
    std::vector<int64_t> shape;
};

struct ShardInfo {
    int fd = -1;
    uint64_t base = 0;  // byte offset of data buffer from file start = 8 + H
    std::map<std::string, TEntry> entries;
    ~ShardInfo() { if (fd >= 0) ::close(fd); }
};

}  // namespace

struct SafetensorsImpl {
    std::string dir;
    std::map<std::string, std::string> weight_map;  // phys -> shard filename
    mutable std::mutex mu;
    mutable std::map<std::string, std::shared_ptr<ShardInfo>> shard_cache;

    explicit SafetensorsImpl(const std::string& d) : dir(d) {
        std::string idx_path = dir + "/model.safetensors.index.json";
        FILE* f = std::fopen(idx_path.c_str(), "rb");
        if (f) {
            std::fseek(f, 0, SEEK_END);
            long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string s(size_t(n), '\0');
            if (n > 0 && std::fread(s.data(), 1, size_t(n), f) != size_t(n)) {
                std::fclose(f);
                throw std::runtime_error("failed reading index json " + idx_path);
            }
            std::fclose(f);
            auto j = nlohmann::json::parse(s);
            for (auto it = j.at("weight_map").begin(); it != j.at("weight_map").end(); ++it)
                weight_map[it.key()] = it.value().get<std::string>();
            return;
        }
        // Fallback: single *.safetensors file in dir (map keys learned from its header lazily)
        std::string single;
        for (const char* cand : {"model-00001-of-00001.safetensors", "model.safetensors"}) {
            std::string p = dir + "/" + cand;
            if (access(p.c_str(), R_OK) == 0) { single = cand; break; }
        }
        if (single.empty()) throw std::runtime_error("no safetensors index or single model.safetensors in " + dir);
        auto si = load_shard(single);
        for (auto& kv : si->entries) weight_map[kv.first] = single;
    }

    std::shared_ptr<ShardInfo> load_shard(const std::string& sh) const {
        std::lock_guard<std::mutex> lk(mu);
        auto it = shard_cache.find(sh);
        if (it != shard_cache.end()) return it->second;
        std::string path = dir + "/" + sh;
        auto info = std::make_shared<ShardInfo>();
        info->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (info->fd < 0) throw std::runtime_error("cannot open shard " + path);
        uint64_t H = 0;
        ssize_t r = ::pread(info->fd, &H, 8, 0);
        if (r != 8 || H == 0 || H > (1ull << 32)) throw std::runtime_error("bad safetensors header length in " + path);
        std::string hbuf(size_t(H), '\0');
        size_t got = 0;
        while (got < H) {
            ssize_t n = ::pread(info->fd, hbuf.data() + got, H - got, 8 + off_t(got));
            if (n <= 0) throw std::runtime_error("short header read in " + path);
            got += size_t(n);
        }
        info->base = 8 + H;
        auto j = nlohmann::json::parse(hbuf);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            TEntry e;
            e.dtype = v.at("dtype").get<std::string>();
            e.shape = v.at("shape").get<std::vector<int64_t>>();
            e.start = v.at("data_offsets").at(0).get<uint64_t>();
            e.end = v.at("data_offsets").at(1).get<uint64_t>();
            uint64_t expect_bytes = prod_shape(e.shape) * dtype_bytes(e.dtype);
            if (e.end - e.start != expect_bytes)
                throw std::runtime_error("data_offsets byte span mismatch for " + it.key());
            info->entries[it.key()] = e;
        }
        shard_cache[sh] = info;
        return info;
    }

    std::shared_ptr<ShardInfo> shard_for(const std::string& phys) const {
        auto it = weight_map.find(phys);
        if (it == weight_map.end()) throw std::runtime_error("physical tensor not in weight_map: " + phys);
        return load_shard(it->second);
    }

    bool tensor_info_impl(const std::string& phys, uint64_t& nbytes, std::string& dtype,
                          std::vector<int64_t>& shape) const {
        try {
            auto sh = shard_for(phys);
            auto it = sh->entries.find(phys);
            if (it == sh->entries.end()) return false;
            nbytes = it->second.end - it->second.start;
            dtype = it->second.dtype;
            shape = it->second.shape;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool read_impl(const std::string& phys, uint64_t offset, uint64_t nbytes, void* dst, std::string& err) const {
        try {
            auto sh = shard_for(phys);
            auto it = sh->entries.find(phys);
            if (it == sh->entries.end()) { err = "missing tensor " + phys; return false; }
            uint64_t total = it->second.end - it->second.start;
            if (offset > total || nbytes > total - offset) {
                err = "read out of range for " + phys + ": off=" + std::to_string(offset) + " len=" + std::to_string(nbytes) + " total=" + std::to_string(total);
                return false;
            }
            uint64_t foff = sh->base + it->second.start + offset;
            uint8_t* p = static_cast<uint8_t*>(dst);
            uint64_t done = 0;
            while (done < nbytes) {
                ssize_t r = ::pread(sh->fd, p + done, nbytes - done, off_t(foff + done));
                if (r <= 0) { err = "pread failed for " + phys; return false; }
                done += uint64_t(r);
            }
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }
};

SafetensorsSource::SafetensorsSource(const std::string& ckpt_dir) : impl_(new SafetensorsImpl(ckpt_dir)) {}
SafetensorsSource::~SafetensorsSource() { delete static_cast<SafetensorsImpl*>(impl_); impl_ = nullptr; }

bool SafetensorsSource::tensor_info(const std::string& phys, uint64_t& nbytes, std::string& dtype,
                                    std::vector<int64_t>& shape) const {
    return static_cast<SafetensorsImpl*>(impl_)->tensor_info_impl(phys, nbytes, dtype, shape);
}

bool SafetensorsSource::read_bytes(const std::string& phys, uint64_t offset, uint64_t nbytes,
                                   void* dst, std::string& err) const {
    return static_cast<SafetensorsImpl*>(impl_)->read_impl(phys, offset, nbytes, dst, err);
}

bool decode_rings_cpu(const uint32_t* words, int n_rings, int nvals, const CodeSpec& spec,
                      std::vector<uint8_t>& q_out, bool check_pad, std::string* err) {
    RingParams rp = ring_params_for(spec);
    int wc = 0, wf = 0;
    ring_word_counts(nvals / rp.V, rp, wc, wf);
    if (wc + wf != spec.W) {
        if (err) *err = "ring word count mismatch vs spec.W";
        return false;
    }
    q_out.resize(size_t(n_rings) * size_t(nvals));
    for (int r = 0; r < n_rings; ++r) {
        const uint32_t* w = words + size_t(r) * spec.W;
        if (check_pad && !check_ring_pad_bits_dev(w, nvals, rp)) {
            if (err) *err = "ring pad bits nonzero at ring " + std::to_string(r);
            return false;
        }
        if (!decode_one_ring(w, nvals, rp, q_out.data() + size_t(r) * nvals)) {
            if (err) *err = "decode_one_ring failed at ring " + std::to_string(r);
            return false;
        }
    }
    return true;
}

namespace {
bool verify_bits_padding_zero(const uint8_t* raw, int nbytes, int nbits) {
    // nbits may be non-multiple of 8: bits nbits..nbytes*8 must be zero (little-endian bit order within byte).
    for (int b = 0; b < nbytes; ++b) {
        int base_bit = b * 8;
        for (int k = 0; k < 8; ++k) {
            int bit_pos = base_bit + k;
            if (bit_pos >= nbits && ((raw[b] >> k) & 1)) return false;
        }
    }
    return true;
}
}  // namespace

bool load_packed_tensor_cpu(const TensorSource& src, const nlohmann::json& tensors_obj,
                            const std::string& manifest_key, LoadedPacked& out, std::string& err) {
    try {
        if (!tensors_obj.is_object() || !tensors_obj.contains(manifest_key)) {
            err = "manifest_key not in tensors: " + manifest_key;
            return false;
        }
        const auto& rec = tensors_obj.at(manifest_key);
        if (rec.value("kind", std::string()) != "packed") {
            err = manifest_key + " kind is not packed: " + rec.value("kind", std::string("<missing>"));
            return false;
        }
        std::vector<int64_t> sh64 = rec.at("shape").get<std::vector<int64_t>>();
        if (sh64.size() != 2 || sh64[0] <= 0 || sh64[1] <= 0 || (sh64[0] % 16) || (sh64[1] % 16)) {
            err = "invalid packed shape for " + manifest_key;
            return false;
        }
        int N = int(sh64[0]), K = int(sh64[1]);
        std::string code_name = rec.at("code").get<std::string>();
        const CodeSpec* cs = code_spec_by_name(code_name);
        if (!cs) { err = "unsupported code " + code_name; return false; }
        if (rec.contains("tile_order") && rec["tile_order"].get<std::string>() != "input_major") {
            err = "unsupported tile_order for " + manifest_key;
            return false;
        }
        int rot_in = rec.value("rot_in", 1);
        int rot_out = rec.value("rot_out", 1);
        if (rot_in <= 0 || (rot_in > 1 && (rot_in & (rot_in - 1)))) { err = "bad rot_in"; return false; }
        if (rot_out <= 0 || (rot_out > 1 && (rot_out & (rot_out - 1)))) { err = "bad rot_out"; return false; }

        const auto& parts = rec.at("parts");
        std::string streams_phys = parts.at("streams").get<std::string>();
        std::string srow_phys = parts.at("s_row").get<std::string>();
        uint64_t nb = 0; std::string dt; std::vector<int64_t> tsh;

        if (!src.tensor_info(streams_phys, nb, dt, tsh)) { err = "missing streams tensor " + streams_phys; return false; }
        std::vector<int64_t> exp_sh = {K / 16, N / 16, cs->W};
        if (tsh != exp_sh || nb != uint64_t(K / 16) * uint64_t(N / 16) * uint64_t(cs->W) * 4ull) {
            err = "streams shape/bytes mismatch for " + streams_phys;
            return false;
        }
        out = LoadedPacked{};
        out.manifest_key = manifest_key;
        out.code_name = code_name;
        out.code_id = cs->code_id;
        out.role = rec.value("role", std::string());
        out.N = N; out.K = K; out.W = cs->W;
        out.rot_in = rot_in; out.rot_out = rot_out;
        out.unit = rec.value("unit", f32_from_hex(cs->unit_hex));
        out.centre = cs->centre;
        if (!(out.unit > 0.0f) || !std::isfinite(out.unit)) { err = "bad unit"; return false; }

        out.streams.resize(size_t(K / 16) * size_t(N / 16) * size_t(cs->W));
        if (!src.read_bytes(streams_phys, 0, nb, out.streams.data(), err)) return false;

        if (!src.tensor_info(srow_phys, nb, dt, tsh)) { err = "missing s_row tensor " + srow_phys; return false; }
        if (nb != uint64_t(N) * 4ull || tsh != std::vector<int64_t>{N} || dt != "F32") {
            err = "s_row shape/bytes/dtype mismatch for " + srow_phys;
            return false;
        }
        out.s_row.resize(size_t(N));
        if (!src.read_bytes(srow_phys, 0, nb, out.s_row.data(), err)) return false;
        for (int i = 0; i < N; ++i) {
            if (!std::isfinite(out.s_row[i]) || out.s_row[i] == 0.0f) { err = "zero/nonfinite s_row"; return false; }
        }

        bool has_os = parts.contains("out_signs");
        if (rot_out > 1) {
            if (!has_os) { err = "rot_out > 1 requires out_signs part"; return false; }
            std::string os_phys = parts.at("out_signs").get<std::string>();
            if (!src.tensor_info(os_phys, nb, dt, tsh)) { err = "missing out_signs " + os_phys; return false; }
            if (nb != uint64_t(N / 8)) { err = "out_signs byte size != N/8"; return false; }
            out.out_signs_raw.resize(size_t(N / 8));
            if (!src.read_bytes(os_phys, 0, nb, out.out_signs_raw.data(), err)) return false;
            if (!verify_bits_padding_zero(out.out_signs_raw.data(), N / 8, N)) { err = "out_signs pad bits nonzero"; return false; }
        } else if (has_os) {
            err = "rot_out == 1 but out_signs part present";
            return false;
        }

        out.sign_in_key = rec.contains("sign_in") && !rec["sign_in"].is_null() ? rec["sign_in"].get<std::string>() : "";
        if (rot_in > 1) {
            if (out.sign_in_key.empty() || !tensors_obj.contains(out.sign_in_key)) {
                err = "missing sign_in record " + out.sign_in_key;
                return false;
            }
            const auto& srec = tensors_obj.at(out.sign_in_key);
            if (srec.value("kind", std::string()) != "signs") { err = "sign_in record kind != signs"; return false; }
            int sn = srec.value("n", K);
            if (sn != K) { err = "sign_in n != K"; return false; }
            std::string sbits = srec.at("parts").at("bits").get<std::string>();
            if (!src.tensor_info(sbits, nb, dt, tsh)) { err = "missing sign bits tensor " + sbits; return false; }
            if (nb != uint64_t((K + 7) / 8)) { err = "sign_in bits byte size mismatch"; return false; }
            out.sign_in_raw.resize(size_t(nb));
            if (!src.read_bytes(sbits, 0, nb, out.sign_in_raw.data(), err)) return false;
            if (!verify_bits_padding_zero(out.sign_in_raw.data(), int(nb), K)) { err = "sign_in pad bits nonzero"; return false; }
        }

        // Verify ring pad bits on all tiles of streams.
        RingParams rp = ring_params_for(*cs);
        int n_tiles = (K / 16) * (N / 16);
        for (int t = 0; t < n_tiles; ++t) {
            if (!check_ring_pad_bits_dev(out.streams.data() + size_t(t) * cs->W, 256, rp)) {
                err = "check_ring_pad_bits failed at tile " + std::to_string(t) + " of " + manifest_key;
                return false;
            }
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("exception in load_packed_tensor_cpu: ") + ex.what();
        return false;
    }
}

bool packed_q_matrix_cpu(const LoadedPacked& lp, std::vector<uint8_t>& q_mat_out, std::string& err) {
    const CodeSpec* cs = code_spec_by_id(lp.code_id);
    if (!cs || int(std::string(cs->name).size()) <= 0 || cs->W != lp.W || lp.N % 16 || lp.K % 16) {
        err = "bad LoadedPacked metadata";
        return false;
    }
    RingParams rp = ring_params_for(*cs);
    int kt_n = lp.K / 16, nt_n = lp.N / 16;
    q_mat_out.resize(size_t(lp.N) * size_t(lp.K));
    uint8_t qr[256];
    for (int nt = 0; nt < nt_n; ++nt) {
        for (int kt = 0; kt < kt_n; ++kt) {
            size_t tile_idx = size_t(kt) * size_t(nt_n) + size_t(nt);  // input-major [kt, nt, W]
            if (!decode_one_ring(lp.streams.data() + tile_idx * lp.W, 256, rp, qr)) {
                err = "ring decode failed at tile " + std::to_string(tile_idx);
                return false;
            }
            for (int rloc = 0; rloc < 16; ++rloc) {
                int gr = nt * 16 + rloc;
                uint8_t* dst = q_mat_out.data() + size_t(gr) * lp.K + size_t(kt) * 16;
                for (int cloc = 0; cloc < 16; ++cloc) dst[cloc] = qr[rloc * 16 + cloc];
            }
        }
    }
    return true;
}

bool decode_weight_tilde_cpu(const LoadedPacked& lp, const std::vector<uint8_t>& q_mat,
                             std::vector<float>& wt_out, std::string& err) {
    if (q_mat.size() != size_t(lp.N) * size_t(lp.K) || lp.s_row.size() != size_t(lp.N)) {
        err = "q_mat/s_row size mismatch in decode_weight_tilde_cpu";
        return false;
    }
    wt_out.resize(q_mat.size());
    float centre_f = lp.centre, unit_f = lp.unit;
    for (int r = 0; r < lp.N; ++r) {
        float sr = lp.s_row[r];
        const uint8_t* qr = q_mat.data() + size_t(r) * lp.K;
        float* wr = wt_out.data() + size_t(r) * lp.K;
        for (int c = 0; c < lp.K; ++c) wr[c] = ((float(qr[c]) - centre_f) * unit_f) * sr;
    }
    return true;
}

}  // namespace fitq
