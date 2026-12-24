// lggpu/lggpu_strata_probe.cpp - end-to-end Strata <-> lggpu-rt backend probe & Transformer layer benchmark.
// Exercises:
//   1. Strata's quant layer with the LoongArch64 LSX tier (9 dot kernels + 3 act kernels)
//   2. lggpu-rt FP32 math/NN ops (rmsnorm, swiglu, rope, softmax, add)
//   3. Optional GPU path (--gpu): GEMM + Q4_K/Q6_K single & multi GEMV + synthetic Transformer layer
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "lggpu_backend.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"

namespace sq = strata::quant;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static bool compare_vec(const char* name, const std::vector<float>& ref, const std::vector<float>& got, float min_cos) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = ref[i], g = got[i];
        dot += (double) r * (double) g;
        na += (double) r * (double) r;
        nb += (double) g * (double) g;
        const float e = std::fabs(r - g);
        if (e > max_abs) max_abs = e;
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    const bool ok = cos >= (double) min_cos;
    std::printf("  %-14s: cos=%.7f max_abs=%.6f -> %s\n", name, cos, max_abs, ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_strata_lsx_tier() {
    std::printf("strata quant: best_isa=%s default_arith=%s lsx=%d\n",
                sq::isa_name(sq::best_isa()), sq::arith_name(sq::default_arith()), sq::caps().lsx ? 1 : 0);
    bool ok = true;
    const sq::Type dot_types[] = {
        sq::Type::Q8_0, sq::Type::Q4_0, sq::Type::Q4_1, sq::Type::Q5_0,
        sq::Type::IQ4_NL, sq::Type::MXFP4, sq::Type::IQ4_XS,
        sq::Type::Q2_K, sq::Type::Q3_K, sq::Type::Q4_K, sq::Type::Q5_K, sq::Type::Q6_K,
    };
    for (sq::Type t : dot_types) {
        const sq::DotKernel* k = sq::dot_kernel(t, sq::Arith::Generic);
        if (!k) {
            std::printf("FAIL: no dot kernel for %s\n", sq::type_info(t)->name);
            ok = false;
            continue;
        }
        std::string why;
        const bool pass = sq::selfcheck(*k, &why);
        std::printf("  dot %-6s -> %-16s (%s): %s\n",
                    sq::type_info(t)->name, k->name, sq::isa_name(k->isa), pass ? "PASS" : why.c_str());
        ok = ok && pass;
    }
    for (sq::Type t : {sq::Type::Q8_0, sq::Type::Q8_1, sq::Type::Q8_K}) {
        const sq::ActKernel* ak = sq::act_kernel(t, sq::Arith::Generic);
        if (!ak) {
            std::printf("FAIL: no act kernel for %s\n", sq::type_info(t)->name);
            ok = false;
            continue;
        }
        std::string why;
        const bool apass = sq::selfcheck(*ak, &why);
        std::printf("  act %-6s -> %-16s (%s): %s\n",
                    sq::type_info(t)->name, ak->name, sq::isa_name(ak->isa), apass ? "PASS" : why.c_str());
        ok = ok && apass;
    }
    return ok;
}

static bool check_math_ops(const strata::lggpu::Backend& be) {
    constexpr int64_t rows = 2, cols = 256;
    std::vector<float> src(rows * cols), w(cols, 1.0f), dst(rows * cols), gate(cols), up(cols), sw(cols);
    for (int64_t i = 0; i < rows * cols; ++i) src[i] = std::sin((float) (i + 1) * 0.1f);
    for (int64_t i = 0; i < cols; ++i) {
        gate[i] = 0.25f * std::cos((float) i * 0.05f);
        up[i] = 0.5f * std::sin((float) i * 0.07f);
    }
    if (!be.rmsnorm(dst.data(), src.data(), w.data(), rows, cols, 1e-5f) ||
        !be.swiglu(sw.data(), gate.data(), up.data(), cols)) {
        std::printf("FAIL: rmsnorm/swiglu returned false\n");
        return false;
    }
    double sq_sum = 0.0;
    for (int64_t j = 0; j < cols; ++j) sq_sum += (double) dst[j] * (double) dst[j];
    const double rms = std::sqrt(sq_sum / (double) cols);
    const float expected_sw0 = (gate[0] / (1.0f + std::exp(-gate[0]))) * up[0];

    std::vector<float> sm(cols);
    if (!be.softmax(sm.data(), src.data(), 1, cols)) return false;
    double sm_sum = 0.0;
    for (float v : sm) sm_sum += v;

    std::vector<float> rx(4 * 64, 1.0f);
    if (!be.rope(rx.data(), 5, 4, 64, 64, 10000.0f)) return false;

    const bool ok = std::fabs(rms - 1.0) <= 1e-3 && std::fabs(sw[0] - expected_sw0) <= 1e-4f &&
                    std::fabs(sm_sum - 1.0) <= 1e-5 && std::isfinite(rx[0]);
    std::printf("lggpu-rt ops: rmsnorm(rms=%.6f) swiglu(0=%.6f) softmax(sum=%.6f) rope(0=%.4f) -> %s\n",
                rms, sw[0], sm_sum, rx[0], ok ? "PASS" : "FAIL");
    return ok;
}

static std::vector<uint8_t> make_q4k_matrix(int64_t n, int64_t k, uint32_t seed) {
    const int64_t nb = k / QK_K;
    std::vector<uint8_t> buf((size_t) (n * nb) * sizeof(block_q4_K));
    auto* blk = reinterpret_cast<block_q4_K*>(buf.data());
    uint32_t s = seed;
    auto rnd = [&] {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            block_q4_K& x = blk[r * nb + b];
            x.d = sq::fp32_to_fp16(0.03125f);
            x.dmin = sq::fp32_to_fp16(0.015625f);
            for (int j = 0; j < K_SCALE_SIZE; ++j) x.scales[j] = (uint8_t) (rnd() & 0x3Fu);
            for (int j = 0; j < QK_K / 2; ++j) x.qs[j] = (uint8_t) (rnd() & 0xFFu);
        }
    }
    return buf;
}

static std::vector<uint8_t> make_q6k_matrix(int64_t n, int64_t k, uint32_t seed) {
    const int64_t nb = k / QK_K;
    std::vector<uint8_t> buf((size_t) (n * nb) * sizeof(block_q6_K));
    auto* blk = reinterpret_cast<block_q6_K*>(buf.data());
    uint32_t s = seed;
    auto rnd = [&] {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            block_q6_K& x = blk[r * nb + b];
            x.d = sq::fp32_to_fp16(0.03125f);
            for (int j = 0; j < QK_K / 16; ++j) x.scales[j] = (int8_t) ((int) (rnd() % 15) - 7);
            for (int j = 0; j < QK_K / 2; ++j) x.ql[j] = (uint8_t) (rnd() & 0xFFu);
            for (int j = 0; j < QK_K / 4; ++j) x.qh[j] = (uint8_t) (rnd() & 0xFFu);
        }
    }
    return buf;
}

static bool run_synth_layer(const strata::lggpu::Backend& be, bool use_gpu, const std::vector<float>& x_in,
                            const std::vector<float>& norm_w, const std::vector<uint8_t>& wq,
                            const std::vector<uint8_t>& wk, const std::vector<uint8_t>& wv,
                            const std::vector<uint8_t>& wg, const std::vector<uint8_t>& wu,
                            const std::vector<uint8_t>& wd, std::vector<float>& out, double* elapsed_ms) {
    constexpr int64_t dim = 1024, ffn = 512, n_heads = 16, head_dim = 64;
    std::vector<float> h(dim), q(dim), k(dim), v(dim), g(ffn), u(ffn), sw(ffn), d(dim), attn_w(n_heads);
    auto t0 = Clock::now();
    if (!be.rmsnorm(h.data(), x_in.data(), norm_w.data(), 1, dim, 1e-5f)) return false;

    const int64_t qkv_n[3] = {dim, dim, dim};
    const void* qkv_w[3] = {wq.data(), wk.data(), wv.data()};
    float* qkv_y[3] = {q.data(), k.data(), v.data()};
    if (use_gpu) {
        if (!be.linear_q4k_multi(3, qkv_n, dim, qkv_w, h.data(), qkv_y)) return false;
    } else {
        for (int i = 0; i < 3; ++i)
            if (!be.linear_q4k_cpu(qkv_n[i], dim, qkv_w[i], h.data(), qkv_y[i])) return false;
    }

    if (!be.rope(q.data(), 7, n_heads, head_dim, head_dim, 10000.0f) ||
        !be.rope(k.data(), 7, n_heads, head_dim, head_dim, 10000.0f))
        return false;
    if (!be.softmax(attn_w.data(), q.data(), 1, n_heads)) return false;

    const int64_t gu_n[2] = {ffn, ffn};
    const void* gu_w[2] = {wg.data(), wu.data()};
    float* gu_y[2] = {g.data(), u.data()};
    if (use_gpu) {
        if (!be.linear_q4k_multi(2, gu_n, dim, gu_w, h.data(), gu_y)) return false;
    } else {
        for (int i = 0; i < 2; ++i)
            if (!be.linear_q4k_cpu(gu_n[i], dim, gu_w[i], h.data(), gu_y[i])) return false;
    }

    if (!be.swiglu(sw.data(), g.data(), u.data(), ffn)) return false;
    if (use_gpu) {
        if (!be.linear_q6k(dim, ffn, wd.data(), sw.data(), d.data())) return false;
    } else {
        if (!be.linear_q6k_cpu(dim, ffn, wd.data(), sw.data(), d.data())) return false;
    }
    if (!be.add(out.data(), x_in.data(), d.data(), dim)) return false;
    *elapsed_ms = ms_since(t0);
    return true;
}

static bool check_gpu_paths(strata::lggpu::Backend& be) {
    if (!be.init_gpu()) {
        std::printf("FAIL: lggpu_rt_init failed: %s\n", lggpu_rt_last_error());
        return false;
    }
    lggpu_rt_info info{};
    lggpu_rt_get_info(&info);
    std::printf("lggpu-rt GPU: live=%d gpu_id=%u embedded_kernels=%zu\n",
                info.live ? 1 : 0, info.gpu_id, info.embedded_kernel_count);

    bool ok = true;
    // 1. FP32 GEMM sanity
    constexpr int64_t M = 64, N = 64, K = 64;
    std::vector<float> A(M * K, 1.0f), B(K * N, 0.5f), C(M * N, 0.0f);
    if (!be.gemm_f32(M, N, K, A.data(), B.data(), C.data())) return false;
    float max_err = 0.0f;
    for (float v : C) max_err = std::max(max_err, std::fabs(v - 32.0f));
    std::printf("  gemm 64x64x64  : max_err=%.6f -> %s\n", max_err, max_err < 1e-3f ? "PASS" : "FAIL");
    ok = ok && (max_err < 1e-3f);

    // 2. Q4_K / Q6_K GEMV GPU vs Strata LSX CPU
    constexpr int64_t gn = 512, gk = 1024;
    std::vector<float> x(gk);
    for (int64_t i = 0; i < gk; ++i) x[i] = std::sin((float) (i + 1) * 0.013f);

    const std::vector<uint8_t> w4 = make_q4k_matrix(gn, gk, 0x12345678u);
    std::vector<float> y4_cpu(gn), y4_gpu(gn);
    auto t0 = Clock::now();
    be.linear_q4k_cpu(gn, gk, w4.data(), x.data(), y4_cpu.data());
    const double t4_cpu = ms_since(t0);
    bool used_gpu4 = false;
    be.linear_q4k(gn, gk, w4.data(), x.data(), y4_gpu.data(), &used_gpu4);
    t0 = Clock::now();
    be.linear_q4k(gn, gk, w4.data(), x.data(), y4_gpu.data(), &used_gpu4);
    const double t4_gpu = ms_since(t0);
    std::printf("  q4k 512x1024   : cpu=%.3f ms gpu=%.3f ms (%.2fx, used_gpu=%d)\n",
                t4_cpu, t4_gpu, t4_cpu / t4_gpu, used_gpu4 ? 1 : 0);
    ok = ok && compare_vec("q4k_gemv", y4_cpu, y4_gpu, 0.9999f);

    const std::vector<uint8_t> w6 = make_q6k_matrix(gn, gk, 0x87654321u);
    std::vector<float> y6_cpu(gn), y6_gpu(gn);
    t0 = Clock::now();
    be.linear_q6k_cpu(gn, gk, w6.data(), x.data(), y6_cpu.data());
    const double t6_cpu = ms_since(t0);
    bool used_gpu6 = false;
    be.linear_q6k(gn, gk, w6.data(), x.data(), y6_gpu.data(), &used_gpu6);
    t0 = Clock::now();
    be.linear_q6k(gn, gk, w6.data(), x.data(), y6_gpu.data(), &used_gpu6);
    const double t6_gpu = ms_since(t0);
    std::printf("  q6k 512x1024   : cpu=%.3f ms gpu=%.3f ms (%.2fx, used_gpu=%d)\n",
                t6_cpu, t6_gpu, t6_cpu / t6_gpu, used_gpu6 ? 1 : 0);
    ok = ok && compare_vec("q6k_gemv", y6_cpu, y6_gpu, 0.9999f);

    // 3. Synthetic Transformer layer: rmsnorm -> QKV(q4k_multi) -> rope -> softmax -> gate+up(q4k_multi) -> swiglu -> down(q6k) -> add
    constexpr int64_t dim = 1024, ffn = 512;
    std::vector<float> norm_w(dim, 1.0f), out_cpu(dim), out_gpu(dim);
    const auto wq = make_q4k_matrix(dim, dim, 0x11111111u);
    const auto wk = make_q4k_matrix(dim, dim, 0x22222222u);
    const auto wv = make_q4k_matrix(dim, dim, 0x33333333u);
    const auto wg = make_q4k_matrix(ffn, dim, 0x44444444u);
    const auto wu = make_q4k_matrix(ffn, dim, 0x55555555u);
    const auto wd = make_q6k_matrix(dim, ffn, 0x66666666u);

    double ms_cpu = 0.0, ms_gpu = 0.0;
    run_synth_layer(be, false, x, norm_w, wq, wk, wv, wg, wu, wd, out_cpu, &ms_cpu);
    run_synth_layer(be, true, x, norm_w, wq, wk, wv, wg, wu, wd, out_gpu, &ms_gpu);  // warmup
    run_synth_layer(be, true, x, norm_w, wq, wk, wv, wg, wu, wd, out_gpu, &ms_gpu);
    std::printf("  synth_layer    : cpu=%.3f ms gpu=%.3f ms (%.2fx)\n", ms_cpu, ms_gpu, ms_cpu / ms_gpu);
    ok = ok && compare_vec("synth_layer", out_cpu, out_gpu, 0.9999f);

    // 4. Top-2 MoE FFN expert routing (Q4_K gate/up + Q6_K down)
    const auto wg2 = make_q4k_matrix(ffn, dim, 0x77777777u);
    const auto wu2 = make_q4k_matrix(ffn, dim, 0x88888888u);
    const auto wd2 = make_q6k_matrix(dim, ffn, 0x99999999u);
    const float rw[2] = {0.6f, 0.4f};
    const void* e_gate[2] = {wg.data(), wg2.data()};
    const void* e_up[2] = {wu.data(), wu2.data()};
    const void* e_down[2] = {wd.data(), wd2.data()};
    std::vector<float> moe_cpu(dim), moe_gpu(dim);
    t0 = Clock::now();
    be.moe_ffn_q4k_q6k(2, dim, ffn, rw, e_gate, e_up, e_down, x.data(), moe_cpu.data(), true);
    const double t_moe_cpu = ms_since(t0);
    be.moe_ffn_q4k_q6k(2, dim, ffn, rw, e_gate, e_up, e_down, x.data(), moe_gpu.data(), false);  // warmup
    t0 = Clock::now();
    be.moe_ffn_q4k_q6k(2, dim, ffn, rw, e_gate, e_up, e_down, x.data(), moe_gpu.data(), false);
    const double t_moe_gpu = ms_since(t0);
    std::printf("  moe_top2_ffn   : cpu=%.3f ms gpu=%.3f ms (%.2fx)\n", t_moe_cpu, t_moe_gpu, t_moe_cpu / t_moe_gpu);
    ok = ok && compare_vec("moe_top2_ffn", moe_cpu, moe_gpu, 0.9999f);
    return ok;
}

int main(int argc, char** argv) {
    bool run_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) run_gpu = true;
    }

    strata::lggpu::Backend be;
    bool ok = true;
    ok = check_strata_lsx_tier() && ok;
    ok = check_math_ops(be) && ok;
    if (run_gpu) ok = check_gpu_paths(be) && ok;

    std::printf("lggpu_strata_probe: %s\n", ok ? "OVERALL PASS" : "OVERALL FAIL");
    return ok ? 0 : 1;
}
