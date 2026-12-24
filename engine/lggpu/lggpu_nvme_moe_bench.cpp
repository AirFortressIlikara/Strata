// lggpu/lggpu_nvme_moe_bench.cpp - benchmarks 16 KiB-aligned NVMe expert offload + LRU + LG200 GPU MoE.
// Models Qwen4-35B-A3B-style Q4_K gate/up + Q6_K down expert slabs streamed via pread() / O_DIRECT.
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "lggpu_backend.hpp"
#include "lggpu_nvme_store.hpp"
#include "strata/quant/fp16.hpp"
#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"

namespace sq = strata::quant;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static size_t align_up(size_t v, size_t a) { return ((v + a - 1) / a) * a; }

static bool write_slab_file(const char* path, size_t n_experts, size_t gate_bytes, size_t up_bytes, size_t down_bytes,
                            size_t slab_bytes, int64_t dim, int64_t ffn) {
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    void* raw = nullptr;
    if (::posix_memalign(&raw, strata::lggpu::NvmeExpertStore::kAlign, slab_bytes) != 0 || !raw) {
        ::close(fd);
        return false;
    }
    uint8_t* buf = static_cast<uint8_t*>(raw);
    std::memset(buf, 0, slab_bytes);

    uint32_t s = 0x51A7A001u;
    auto rnd = [&] {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };

    const size_t q4_blocks = (size_t) (ffn * (dim / QK_K));
    const size_t q6_blocks = (size_t) (dim * (ffn / QK_K));
    const size_t off_up = gate_bytes;
    const size_t off_down = gate_bytes + up_bytes;

    for (size_t e = 0; e < n_experts; ++e) {
        auto* bg = reinterpret_cast<block_q4_K*>(buf);
        auto* bu = reinterpret_cast<block_q4_K*>(buf + off_up);
        auto* bd = reinterpret_cast<block_q6_K*>(buf + off_down);
        for (size_t b = 0; b < q4_blocks; ++b) {
            bg[b].d = sq::fp32_to_fp16(0.03125f);
            bg[b].dmin = sq::fp32_to_fp16(0.015625f);
            bu[b].d = sq::fp32_to_fp16(0.03125f);
            bu[b].dmin = sq::fp32_to_fp16(0.015625f);
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                bg[b].scales[j] = (uint8_t) (rnd() & 0x3Fu);
                bu[b].scales[j] = (uint8_t) (rnd() & 0x3Fu);
            }
            for (int j = 0; j < QK_K / 2; ++j) {
                bg[b].qs[j] = (uint8_t) (rnd() & 0xFFu);
                bu[b].qs[j] = (uint8_t) (rnd() & 0xFFu);
            }
        }
        for (size_t b = 0; b < q6_blocks; ++b) {
            bd[b].d = sq::fp32_to_fp16(0.03125f);
            for (int j = 0; j < QK_K / 16; ++j) bd[b].scales[j] = (int8_t) ((int) (rnd() % 15) - 7);
            for (int j = 0; j < QK_K / 2; ++j) bd[b].ql[j] = (uint8_t) (rnd() & 0xFFu);
            for (int j = 0; j < QK_K / 4; ++j) bd[b].qh[j] = (uint8_t) (rnd() & 0xFFu);
        }
        size_t done = 0;
        while (done < slab_bytes) {
            const ssize_t n = ::write(fd, buf + done, slab_bytes - done);
            if (n <= 0) {
                std::free(raw);
                ::close(fd);
                return false;
            }
            done += (size_t) n;
        }
    }
    ::fsync(fd);
    std::free(raw);
    ::close(fd);
    return true;
}

static bool run_mode(const char* label, const char* path, bool use_direct, size_t n_experts, size_t slab_bytes,
                     size_t gate_bytes, size_t up_bytes, size_t cache_slots, int64_t dim, int64_t ffn,
                     const strata::lggpu::Backend& be, const std::vector<float>& x) {
    strata::lggpu::NvmeExpertStore store;
    if (!store.open(path, slab_bytes, cache_slots, use_direct)) {
        std::printf("FAIL: store.open(%s, direct=%d)\n", label, use_direct ? 1 : 0);
        return false;
    }

    // 1. Cold streaming read across all experts (no cache reuse)
    auto t0 = Clock::now();
    for (size_t e = 0; e < n_experts; ++e) {
        if (!store.get((uint32_t) e)) return false;
    }
    const double cold_ms = ms_since(t0);
    const double cold_mb = (double) (n_experts * slab_bytes) / (1024.0 * 1024.0);
    const double cold_gbs = (double) (n_experts * slab_bytes) / (cold_ms * 1e6);

    // 2. Cold MoE top-2 layer (read from NVMe + execute on LG200 GPU)
    const uint32_t cold_sel[2] = {(uint32_t) (n_experts / 2), (uint32_t) (n_experts / 2 + 1)};
    const float rw[2] = {0.6f, 0.4f};
    std::vector<float> out(dim, 0.0f);
    // Evict by touching from index 0..cache_slots-1
    for (size_t i = 0; i < cache_slots; ++i) store.get((uint32_t) i);

    const uint64_t miss_before = store.stats().misses;
    t0 = Clock::now();
    const uint8_t* p0 = store.get(cold_sel[0]);
    const uint8_t* p1 = store.get(cold_sel[1]);
    if (!p0 || !p1) return false;
    const double t_io_ms = ms_since(t0);
    const void* wg[2] = {p0, p1};
    const void* wu[2] = {p0 + gate_bytes, p1 + gate_bytes};
    const void* wd[2] = {p0 + gate_bytes + up_bytes, p1 + gate_bytes + up_bytes};
    if (!be.moe_ffn_q4k_q6k(2, dim, ffn, rw, wg, wu, wd, x.data(), out.data(), false)) return false;
    const double cold_layer_ms = ms_since(t0);
    const uint64_t cold_misses = store.stats().misses - miss_before;

    // 3. Warm MoE top-2 layer (LRU cache hit)
    t0 = Clock::now();
    p0 = store.get(cold_sel[0]);
    p1 = store.get(cold_sel[1]);
    wg[0] = p0; wg[1] = p1;
    wu[0] = p0 + gate_bytes; wu[1] = p1 + gate_bytes;
    wd[0] = p0 + gate_bytes + up_bytes; wd[1] = p1 + gate_bytes + up_bytes;
    if (!be.moe_ffn_q4k_q6k(2, dim, ffn, rw, wg, wu, wd, x.data(), out.data(), false)) return false;
    const double warm_layer_ms = ms_since(t0);

    std::printf("%-10s direct=%d | stream %.1f MiB: %6.2f ms (%5.2f GB/s) | cold_top2=%6.3f ms (io=%6.3f ms, miss=%llu) | warm_top2=%6.3f ms\n",
                label, store.stats().direct_io ? 1 : 0, cold_mb, cold_ms, cold_gbs,
                cold_layer_ms, t_io_ms, (unsigned long long) cold_misses, warm_layer_ms);
    return true;
}

int main(int argc, char** argv) {
    const char* path = (argc >= 2) ? argv[1] : "q4lite_nvme_slab.bin";
    const size_t n_experts = (argc >= 3) ? (size_t) std::max(8, std::atoi(argv[2])) : 32;
    const int64_t dim = 2048;
    const int64_t ffn = 1024;  // ~6.25 MiB per Q4_K gate/up + Q6_K down expert (aligned to 16 KiB)

    const size_t gate_bytes = sq::row_bytes((int) sq::Type::Q4_K, dim) * (size_t) ffn;
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = sq::row_bytes((int) sq::Type::Q6_K, ffn) * (size_t) dim;
    const size_t slab_bytes = align_up(gate_bytes + up_bytes + down_bytes, strata::lggpu::NvmeExpertStore::kAlign);

    std::printf("creating NVMe slab: %s (%zu experts x %.2f MiB = %.1f MiB, dim=%lld, ffn=%lld)\n",
                path, n_experts, (double) slab_bytes / (1024.0 * 1024.0),
                (double) (n_experts * slab_bytes) / (1024.0 * 1024.0), (long long) dim, (long long) ffn);
    if (!write_slab_file(path, n_experts, gate_bytes, up_bytes, down_bytes, slab_bytes, dim, ffn)) {
        std::fprintf(stderr, "FAIL: write_slab_file failed\n");
        return 1;
    }

    strata::lggpu::Backend be;
    const bool live = be.init_gpu();
    std::printf("lggpu-rt gpu_live=%d | cache_slots=4 (%.1f MiB LRU)\n",
                live ? 1 : 0, (double) (4 * slab_bytes) / (1024.0 * 1024.0));

    std::vector<float> x(dim);
    for (int64_t i = 0; i < dim; ++i) x[i] = 0.05f * std::sin((float) (i + 1) * 0.017f);

    bool ok = true;
    ok = run_mode("O_DIRECT", path, true, n_experts, slab_bytes, gate_bytes, up_bytes, 4, dim, ffn, be, x) && ok;
    ok = run_mode("pread", path, false, n_experts, slab_bytes, gate_bytes, up_bytes, 4, dim, ffn, be, x) && ok;

    // Clean up temporary slab file so board disk is untouched.
    ::unlink(path);
    std::printf("lggpu_nvme_moe_bench: %s\n", ok ? "OVERALL PASS" : "OVERALL FAIL");
    return ok ? 0 : 1;
}
