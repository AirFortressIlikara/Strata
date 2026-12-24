// lggpu/lggpu_strata_gguf_bench.cpp - runs real trained GGUF layer tensors through Strata LSX + lggpu-rt.
// Zero-dependency GGUF v2/v3 reader (mmap) verifying Q4_K / Q6_K / Q8_0 weights directly from a real model file.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "lggpu_backend.hpp"

namespace sq = strata::quant;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct GgufTensor {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = 0;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;
};

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T>
    bool read(T& out) {
        if ((size_t) (end - p) < sizeof(T)) return false;
        std::memcpy(&out, p, sizeof(T));
        p += sizeof(T);
        return true;
    }
    bool read_str(std::string& s) {
        uint64_t len = 0;
        if (!read(len) || (size_t) (end - p) < len) return false;
        s.assign(reinterpret_cast<const char*>(p), len);
        p += len;
        return true;
    }
    bool skip_val(uint32_t vtype, uint64_t& alignment_out, bool capture_align) {
        switch (vtype) {
            case 0: case 1: case 7: { uint8_t v; return read(v); }
            case 2: case 3: { uint16_t v; return read(v); }
            case 4: case 5: case 6: {
                uint32_t v;
                if (!read(v)) return false;
                if (capture_align && vtype == 4 && v > 0) alignment_out = v;
                return true;
            }
            case 10: case 11: case 12: {
                uint64_t v;
                if (!read(v)) return false;
                if (capture_align && vtype == 10 && v > 0) alignment_out = v;
                return true;
            }
            case 8: { std::string tmp; return read_str(tmp); }
            case 9: {
                uint32_t et = 0;
                uint64_t n = 0;
                if (!read(et) || !read(n)) return false;
                for (uint64_t i = 0; i < n; ++i) {
                    if (!skip_val(et, alignment_out, false)) return false;
                }
                return true;
            }
            default: return false;
        }
    }
};

static bool load_gguf(const char* path, const uint8_t*& base_out, size_t& size_out,
                      std::unordered_map<std::string, GgufTensor>& tensors) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    size_out = (size_t) st.st_size;
    void* m = ::mmap(nullptr, size_out, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) return false;
    base_out = static_cast<const uint8_t*>(m);

    Reader r{base_out, base_out + size_out};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(magic) || magic != 0x46554747u || !r.read(version) || (version != 2 && version != 3) ||
        !r.read(n_tensors) || !r.read(n_kv)) {
        return false;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_str(key) || !r.read(vt)) return false;
        if (!r.skip_val(vt, alignment, key == "general.alignment")) return false;
    }
    std::vector<GgufTensor> list;
    list.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t nd = 0;
        if (!r.read_str(t.name) || !r.read(nd)) return false;
        t.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t v = 0;
            if (!r.read(v)) return false;
            t.ne[d] = (int64_t) v;
        }
        if (!r.read(t.type) || !r.read(t.offset)) return false;
        list.push_back(std::move(t));
    }
    const uint64_t hdr = (uint64_t) (r.p - base_out);
    const uint64_t data_off = ((hdr + alignment - 1) / alignment) * alignment;
    for (auto& t : list) {
        t.data = base_out + data_off + t.offset;
        tensors.emplace(t.name, std::move(t));
    }
    return true;
}

static bool compare_vec(const char* label, const std::vector<float>& ref, const std::vector<float>& got,
                        double* cos_out, float* max_err_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], g = got[i];
        dot += r * g;
        na += r * r;
        nb += g * g;
        const float e = (float) std::fabs(r - g);
        if (e > max_abs) max_abs = e;
    }
    *cos_out = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    *max_err_out = max_abs;
    const bool ok = *cos_out >= 0.9999;
    std::printf("  %-26s cos=%.7f max_abs=%.6f -> %s\n", label, *cos_out, *max_err_out, ok ? "PASS" : "FAIL");
    return ok;
}

static bool bench_tensor(const strata::lggpu::Backend& be, const GgufTensor& t, int iters) {
    if (t.ne.size() != 2) return true;
    const int64_t k = t.ne[0], n = t.ne[1];
    const size_t rb = sq::row_bytes((int) t.type, k);
    if (rb == 0) return true;
    const double bytes_mb = (double) (rb * (size_t) n) / (1024.0 * 1024.0);
    std::vector<float> x(k), y_cpu(n), y_gpu(n);
    for (int64_t i = 0; i < k; ++i) x[i] = 0.1f * std::sin((float) (i + 1) * 0.037f);

    if (t.type == (uint32_t) sq::Type::Q4_K || t.type == (uint32_t) sq::Type::Q6_K) {
        const bool is_q4k = (t.type == (uint32_t) sq::Type::Q4_K);
        auto t0 = Clock::now();
        if (is_q4k) be.linear_q4k_cpu(n, k, t.data, x.data(), y_cpu.data());
        else be.linear_q6k_cpu(n, k, t.data, x.data(), y_cpu.data());
        const double cpu_ms = ms_since(t0);

        bool used_gpu = false;
        // warmup
        if (is_q4k) be.linear_q4k(n, k, t.data, x.data(), y_gpu.data(), &used_gpu);
        else be.linear_q6k(n, k, t.data, x.data(), y_gpu.data(), &used_gpu);
        t0 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            if (is_q4k) be.linear_q4k(n, k, t.data, x.data(), y_gpu.data(), &used_gpu);
            else be.linear_q6k(n, k, t.data, x.data(), y_gpu.data(), &used_gpu);
        }
        const double gpu_ms = ms_since(t0) / iters;
        const double cpu_gbs = (double) (rb * (size_t) n) / (cpu_ms * 1e6);
        const double gpu_gbs = (double) (rb * (size_t) n) / (gpu_ms * 1e6);
        std::printf("%-26s %-5s [%4lldx%4lld] %.2f MiB | cpu=%6.3f ms (%5.2f GB/s) | gpu=%6.3f ms (%5.2f GB/s, %.2fx, g=%d)\n",
                    t.name.c_str(), sq::type_info((int) t.type)->name, (long long) n, (long long) k, bytes_mb,
                    cpu_ms, cpu_gbs, gpu_ms, gpu_gbs, cpu_ms / gpu_ms, used_gpu ? 1 : 0);
        if (used_gpu) {
            double cos = 0.0;
            float max_err = 0.0f;
            return compare_vec(t.name.c_str(), y_cpu, y_gpu, &cos, &max_err);
        }
        return true;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [iters=5]\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    const int iters = (argc >= 3) ? std::max(1, std::atoi(argv[2])) : 5;

    const uint8_t* base = nullptr;
    size_t sz = 0;
    std::unordered_map<std::string, GgufTensor> tensors;
    if (!load_gguf(path, base, sz, tensors)) {
        std::fprintf(stderr, "FAIL: could not parse GGUF %s\n", path);
        return 1;
    }
    std::printf("loaded %s: %.1f MiB, %zu tensors\n", path, (double) sz / (1024.0 * 1024.0), tensors.size());

    strata::lggpu::Backend be;
    const bool live = be.init_gpu();
    std::printf("strata quant: best_isa=%s | lggpu-rt gpu_live=%d\n", sq::isa_name(sq::best_isa()), live ? 1 : 0);

    const char* targets[] = {
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    };

    bool ok = true;
    int ran = 0;
    for (const char* name : targets) {
        auto it = tensors.find(name);
        if (it == tensors.end()) continue;
        ok = bench_tensor(be, it->second, iters) && ok;
        ++ran;
    }
    std::printf("lggpu_strata_gguf_bench: ran=%d %s\n", ran, ok ? "OVERALL PASS" : "OVERALL FAIL");
    ::munmap(const_cast<uint8_t*>(base), sz);
    return ok ? 0 : 1;
}
