// lggpu/lggpu_backend.hpp - reusable Strata <-> lggpu-rt backend adapter.
// Dispatches Q4_K / Q6_K GEMV (single & fused multi) and FP32 GEMM to LG200 GPU via lggpu-rt
// when available, with automatic fallback to Strata's LoongArch64 LSX quant kernels on CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "lggpu_blas.h"
#include "lggpu_rt.h"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/types.hpp"

namespace strata::lggpu {

class Backend {
  public:
    bool init_gpu() noexcept {
        if (lggpu_rt_init() != 0 || !lggpu_rt_is_live()) {
            gpu_live_ = false;
            return false;
        }
        gpu_live_ = true;
        return true;
    }

    bool gpu_live() const noexcept { return gpu_live_; }

    bool add(float* dst, const float* a, const float* b, int64_t n) const { return lggpu_add_f32(dst, a, b, n); }

    bool rmsnorm(float* dst, const float* src, const float* weight, int64_t rows, int64_t cols, float eps) const {
        return lggpu_rmsnorm_f32(dst, src, weight, rows, cols, eps);
    }

    bool swiglu(float* dst, const float* gate, const float* up, int64_t n) const {
        return lggpu_swiglu_f32(dst, gate, up, n);
    }

    bool softmax(float* dst, const float* src, int64_t rows, int64_t cols) const {
        return lggpu_softmax_f32(dst, src, rows, cols);
    }

    bool rope(float* x, int64_t pos, int64_t n_heads, int64_t head_dim, int64_t rope_dim, float freq_base) const {
        return lggpu_rope_f32(x, pos, n_heads, head_dim, rope_dim, freq_base);
    }

    bool gemm_f32(int64_t m, int64_t n, int64_t k, const float* a, const float* b, float* c) const {
        if (!gpu_live_) return false;
        return lggpu_gemm_f32_ex(m, n, k, 1.0f, a, k, false, b, n, false, 0.0f, nullptr, 0, false, c, n, nullptr,
                                 false);
    }

    bool linear_q4k_cpu(int64_t n, int64_t k, const void* w_q4k, const float* x, float* y) const {
        return linear_quant_cpu(quant::Type::Q4_K, n, k, w_q4k, x, y);
    }

    bool linear_q6k_cpu(int64_t n, int64_t k, const void* w_q6k, const float* x, float* y) const {
        return linear_quant_cpu(quant::Type::Q6_K, n, k, w_q6k, x, y);
    }

    bool linear_q4k(int64_t n, int64_t k, const void* w_q4k, const float* x, float* y, bool* used_gpu = nullptr) const {
        if (gpu_live_ && lggpu_gemv_q4k_preferred(n, k) && lggpu_gemv_q4k(n, k, w_q4k, x, y, nullptr, 0)) {
            if (used_gpu) *used_gpu = true;
            return true;
        }
        if (used_gpu) *used_gpu = false;
        return linear_q4k_cpu(n, k, w_q4k, x, y);
    }

    bool linear_q6k(int64_t n, int64_t k, const void* w_q6k, const float* x, float* y, bool* used_gpu = nullptr) const {
        if (gpu_live_ && lggpu_gemv_q6k_preferred(n, k) && lggpu_gemv_q6k(n, k, w_q6k, x, y, nullptr, 0)) {
            if (used_gpu) *used_gpu = true;
            return true;
        }
        if (used_gpu) *used_gpu = false;
        return linear_q6k_cpu(n, k, w_q6k, x, y);
    }

    bool linear_q4k_multi(int count, const int64_t* n_list, int64_t k, const void* const* w_list, const float* x,
                          float* const* y_list, bool* used_gpu = nullptr) const {
        if (gpu_live_ && lggpu_gemv_q4k_multi(count, n_list, k, w_list, x, y_list, nullptr)) {
            if (used_gpu) *used_gpu = true;
            return true;
        }
        if (used_gpu) *used_gpu = false;
        for (int i = 0; i < count; ++i) {
            if (!linear_q4k_cpu(n_list[i], k, w_list[i], x, y_list[i])) return false;
        }
        return true;
    }

    bool linear_q6k_multi(int count, const int64_t* n_list, int64_t k, const void* const* w_list, const float* x,
                          float* const* y_list, bool* used_gpu = nullptr) const {
        if (gpu_live_ && lggpu_gemv_q6k_multi(count, n_list, k, w_list, x, y_list, nullptr)) {
            if (used_gpu) *used_gpu = true;
            return true;
        }
        if (used_gpu) *used_gpu = false;
        for (int i = 0; i < count; ++i) {
            if (!linear_q6k_cpu(n_list[i], k, w_list[i], x, y_list[i])) return false;
        }
        return true;
    }

    // Weighted MoE FFN for selected experts: out[dim] = sum_e w_e * down_e(swiglu(gate_e(x), up_e(x))).
    bool moe_ffn_q4k_q6k(int n_sel, int64_t dim, int64_t ffn, const float* router_w, const void* const* w_gate,
                         const void* const* w_up, const void* const* w_down, const float* x, float* out,
                         bool force_cpu = false) const {
        if (n_sel <= 0 || dim <= 0 || ffn <= 0) return false;
        std::vector<float> g(ffn), u(ffn), sw(ffn), d(dim), acc((size_t) dim, 0.0f);
        const bool use_gpu = !force_cpu && gpu_live_;
        for (int e = 0; e < n_sel; ++e) {
            const int64_t gu_n[2] = {ffn, ffn};
            const void* gu_w[2] = {w_gate[e], w_up[e]};
            float* gu_y[2] = {g.data(), u.data()};
            if (use_gpu) {
                if (!linear_q4k_multi(2, gu_n, dim, gu_w, x, gu_y)) return false;
            } else {
                if (!linear_q4k_cpu(ffn, dim, w_gate[e], x, g.data()) ||
                    !linear_q4k_cpu(ffn, dim, w_up[e], x, u.data()))
                    return false;
            }
            if (!swiglu(sw.data(), g.data(), u.data(), ffn)) return false;
            if (use_gpu) {
                if (!linear_q6k(dim, ffn, w_down[e], sw.data(), d.data())) return false;
            } else {
                if (!linear_q6k_cpu(dim, ffn, w_down[e], sw.data(), d.data())) return false;
            }
            if (!lggpu_axpy_f32(acc.data(), d.data(), router_w[e], dim)) return false;
        }
        std::copy(acc.begin(), acc.end(), out);
        return true;
    }

  private:
    bool gpu_live_ = false;

    static bool linear_quant_cpu(quant::Type wt, int64_t n, int64_t k, const void* w, const float* x, float* y) {
        const quant::DotKernel* dk = quant::dot_kernel(wt, quant::Arith::Generic);
        const quant::ActKernel* ak = quant::act_kernel(quant::Type::Q8_K, quant::Arith::Generic);
        if (!dk || !ak) return false;
        const size_t w_row = quant::row_bytes((int) wt, k);
        const size_t a_row = quant::row_bytes((int) quant::Type::Q8_K, k);
        if (w_row == 0 || a_row == 0) return false;

        std::vector<uint8_t> act_buf(a_row);
        ak->fn(x, act_buf.data(), k);

        const uint8_t* wb = static_cast<const uint8_t*>(w);
        for (int64_t r = 0; r < n; ++r) {
            dk->fn((int) k, &y[r], wb + (size_t) r * w_row, act_buf.data());
        }
        return true;
    }
};

}  // namespace strata::lggpu
