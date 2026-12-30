// lggpu/q4_prefill_batch.hpp - Batched chunked prefill for Strata q4lite on LG200.
// Uses lggpu_gemm_w8a8 (~1.45 TOPS) for dense S6_K/S8_K projections,
// grouped-by-eid MoE expert execution (1 NVMe read per unique expert per chunk),
// and chunked causal full-attention (reads prefix KV once per chunk instead of B times).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "lggpu_blas.h"
#include "q4_expert_dot_fast.hpp"
#include "q4lite_ref.hpp"
#include "strata/q4lite/q4_file.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/sk_codecs.hpp"

namespace strata::lggpu::q4prefill {

namespace sk = strata::quant::sk;
namespace sq = strata::quant;
namespace q4r = strata::lggpu::q4ref;
namespace q4f = strata::lggpu::q4fast;

struct ProjScratch {
    std::vector<int8_t> w_i8;
    std::vector<float> w_scale;
    std::vector<float> a_pad;
    std::vector<float> y_pad;
    std::vector<sk::BlockQ8_1_G64> qx_tmp;

    void ensure_w(int64_t n, int64_t k) {
        if ((int64_t) w_i8.size() < n * k) w_i8.resize((size_t) n * k);
        if ((int64_t) w_scale.size() < n) w_scale.resize((size_t) n);
    }
};

// Dequantize raw S6_K/S8_K matrix [n, k] -> row-major int8 w_nk[n, k] + per-row float w_scale[n].
inline void dequant_sk_to_i8(const uint8_t* ptr, int code, int rows, int cols, size_t rb, ProjScratch& sc) {
    sc.ensure_w(rows, cols);
    const sk::SkCode skc = (code == 6) ? sk::SkCode::S6_K : sk::SkCode::S8_K;
#pragma omp parallel for schedule(static) if (rows >= 32)
    for (int r = 0; r < rows; ++r) {
        float row_f[16384];
        std::vector<float> row_vec;
        float* rp = (cols <= 16384) ? row_f : (row_vec.resize((size_t) cols), row_vec.data());
        sk::dequant_sk_row(ptr + (size_t) r * rb, skc, rp, (size_t) cols);
        float amax = 0.0f;
#if defined(__loongarch_sx)
        const __m128i absm = __lsx_vreplgr2vr_w(0x7fffffff);
        __m128 vm = (__m128) __lsx_vreplgr2vr_w(0);
        int j = 0;
        for (; j + 4 <= cols; j += 4) {
            const __m128 v = (__m128) __lsx_vand_v(__lsx_vld(rp + j, 0), absm);
            vm = __lsx_vfmax_s(vm, v);
        }
        float tmp4[4];
        __lsx_vst((__m128i) vm, tmp4, 0);
        amax = std::max(std::max(tmp4[0], tmp4[1]), std::max(tmp4[2], tmp4[3]));
        for (; j < cols; ++j) amax = std::max(amax, std::fabs(rp[j]));
#else
        for (int j = 0; j < cols; ++j) amax = std::max(amax, std::fabs(rp[j]));
#endif
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sc.w_scale[r] = d;
        int8_t* dst = sc.w_i8.data() + (size_t) r * cols;
#if defined(__loongarch_sx)
        int32_t inv_b;
        std::memcpy(&inv_b, &inv, 4);
        const __m128 vinv = (__m128) __lsx_vreplgr2vr_w(inv_b);
        const __m128i cmin = __lsx_vreplgr2vr_w(-127);
        const __m128i cmax = __lsx_vreplgr2vr_w(127);
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            const __m128i q0 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 0, 0), vinv)), cmin), cmax);
            const __m128i q1 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 4, 0), vinv)), cmin), cmax);
            const __m128i q2 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 8, 0), vinv)), cmin), cmax);
            const __m128i q3 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 12, 0), vinv)), cmin), cmax);
            const __m128i h01 = __lsx_vpickev_h(q1, q0);
            const __m128i h23 = __lsx_vpickev_h(q3, q2);
            __lsx_vst(__lsx_vpickev_b(h23, h01), dst + c, 0);
        }
        for (; c < cols; ++c) {
            long qi = std::lrintf(rp[c] * inv);
            dst[c] = (int8_t) std::max(-127L, std::min(127L, qi));
        }
#else
        for (int c = 0; c < cols; ++c) {
            long qi = std::lrintf(rp[c] * inv);
            dst[c] = (int8_t) std::max(-127L, std::min(127L, qi));
        }
#endif
    }
}

// Batched matrix multiply: Y[B, rows] = X[B, cols] * W[rows, cols]^T.
// Uses LG200 GPU lggpu_gemm_w8a8 when B >= 32 and rows/cols % 64 == 0.
inline void sk_mm_batch(const uint8_t* w_ptr, int code, int rows, int cols, size_t rb,
                        int B, const float* X, float* Y, ProjScratch& sc,
                        double* t_dq = nullptr, double* t_gemm = nullptr) {
    if ((code == 6 || code == 8) && B >= 32 && rows >= 64 && (rows % 64) == 0 && (cols % 64) == 0) {
        const int mp = ((B + 63) / 64) * 64;
        auto td0 = std::chrono::steady_clock::now();
        dequant_sk_to_i8(w_ptr, code, rows, cols, rb, sc);
        if (t_dq) *t_dq += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const float* xp = X;
        float* yp = Y;
        if (mp != B) {
            sc.a_pad.assign((size_t) mp * cols, 0.0f);
            std::memcpy(sc.a_pad.data(), X, (size_t) B * cols * 4);
            sc.y_pad.resize((size_t) mp * rows);
            xp = sc.a_pad.data();
            yp = sc.y_pad.data();
        }
        auto tg0 = std::chrono::steady_clock::now();
        const bool ok = lggpu_gemm_w8a8(mp, rows, cols, xp, sc.w_i8.data(), sc.w_scale.data(), yp, nullptr, 0, false);
        if (t_gemm) *t_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        if (ok) {
            if (mp != B) {
                std::memcpy(Y, yp, (size_t) B * rows * 4);
            }
            return;
        }
    }
    if ((int) sc.qx_tmp.size() < cols / sk::SUB_G) sc.qx_tmp.resize((size_t) cols / sk::SUB_G);
    for (int t = 0; t < B; ++t) {
        q4f::quantize_q8_1_g64_fast(X + (size_t) t * cols, sc.qx_tmp.data(), (size_t) cols);
        if (code == 6) {
            q4f::mv_s6k_q8_fast(w_ptr, rb, rows, cols, sc.qx_tmp.data(), Y + (size_t) t * rows);
        } else {
            q4f::mv_s8k_q8_fast(w_ptr, rb, rows, cols, sc.qx_tmp.data(), Y + (size_t) t * rows);
        }
    }
}

// Batched bf16 matmul: Y[B, rows] = X[B, cols] * W[rows, cols]^T.
// Offloads 64-aligned matrices (e.g. router_w [256, 2048]) to LG200 GPU lggpu_gemm_w8a8 when B >= 64.
inline void bf16_mm_batch(const uint8_t* raw, int rows, int cols, int B, const float* X, float* Y,
                          ProjScratch* sc = nullptr, double* t_dq = nullptr, double* t_gemm = nullptr) {
    const auto* w = reinterpret_cast<const uint16_t*>(raw);
    if (sc && B >= 64 && rows >= 64 && (rows % 64) == 0 && (cols % 64) == 0) {
        const int mp = ((B + 63) / 64) * 64;
        auto td0 = std::chrono::steady_clock::now();
        sc->ensure_w(rows, cols);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * cols;
            float row_f[4096];
            std::vector<float> row_vec;
            float* rp = (cols <= 4096) ? row_f : (row_vec.resize((size_t) cols), row_vec.data());
            float amax = 0.0f;
#if defined(__loongarch_sx)
            const __m128i z = __lsx_vreplgr2vr_w(0);
            const __m128i absm = __lsx_vreplgr2vr_w(0x7fffffff);
            __m128 vm = (__m128) z;
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m128i u = __lsx_vld(wr + c, 0);
                const __m128 f0 = (__m128) __lsx_vslli_w(__lsx_vilvl_h(z, u), 16);
                const __m128 f1 = (__m128) __lsx_vslli_w(__lsx_vilvh_h(z, u), 16);
                __lsx_vst((__m128i) f0, rp + c, 0);
                __lsx_vst((__m128i) f1, rp + c + 4, 0);
                vm = __lsx_vfmax_s(vm, (__m128) __lsx_vand_v((__m128i) f0, absm));
                vm = __lsx_vfmax_s(vm, (__m128) __lsx_vand_v((__m128i) f1, absm));
            }
            float tmp4[4];
            __lsx_vst((__m128i) vm, tmp4, 0);
            amax = std::max(std::max(tmp4[0], tmp4[1]), std::max(tmp4[2], tmp4[3]));
            for (; c < cols; ++c) {
                uint32_t u = (uint32_t) wr[c] << 16;
                float wf;
                std::memcpy(&wf, &u, 4);
                rp[c] = wf;
                amax = std::max(amax, std::fabs(wf));
            }
#else
            for (int c = 0; c < cols; ++c) {
                uint32_t u = (uint32_t) wr[c] << 16;
                float wf;
                std::memcpy(&wf, &u, 4);
                rp[c] = wf;
                amax = std::max(amax, std::fabs(wf));
            }
#endif
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sc->w_scale[r] = d;
            int8_t* dst = sc->w_i8.data() + (size_t) r * cols;
#if defined(__loongarch_sx)
            int32_t inv_b;
            std::memcpy(&inv_b, &inv, 4);
            const __m128 vinv = (__m128) __lsx_vreplgr2vr_w(inv_b);
            const __m128i cmin = __lsx_vreplgr2vr_w(-127);
            const __m128i cmax = __lsx_vreplgr2vr_w(127);
            int c2 = 0;
            for (; c2 + 16 <= cols; c2 += 16) {
                const __m128i q0 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c2 + 0, 0), vinv)), cmin), cmax);
                const __m128i q1 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c2 + 4, 0), vinv)), cmin), cmax);
                const __m128i q2 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c2 + 8, 0), vinv)), cmin), cmax);
                const __m128i q3 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c2 + 12, 0), vinv)), cmin), cmax);
                __lsx_vst(__lsx_vpickev_b(__lsx_vpickev_h(q3, q2), __lsx_vpickev_h(q1, q0)), dst + c2, 0);
            }
            for (; c2 < cols; ++c2) {
                dst[c2] = (int8_t) std::max(-127L, std::min(127L, std::lrintf(rp[c2] * inv)));
            }
#else
            for (int c2 = 0; c2 < cols; ++c2) {
                dst[c2] = (int8_t) std::max(-127L, std::min(127L, std::lrintf(rp[c2] * inv)));
            }
#endif
        }
        if (t_dq) *t_dq += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const float* xp = X;
        float* yp = Y;
        if (mp != B) {
            sc->a_pad.assign((size_t) mp * cols, 0.0f);
            std::memcpy(sc->a_pad.data(), X, (size_t) B * cols * 4);
            sc->y_pad.resize((size_t) mp * rows);
            xp = sc->a_pad.data();
            yp = sc->y_pad.data();
        }
        auto tg0 = std::chrono::steady_clock::now();
        const bool ok = lggpu_gemm_w8a8(mp, rows, cols, xp, sc->w_i8.data(), sc->w_scale.data(), yp, nullptr, 0, false);
        if (t_gemm) *t_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        if (ok) {
            if (mp != B) std::memcpy(Y, yp, (size_t) B * rows * 4);
            return;
        }
    }
#pragma omp parallel for schedule(static) if (rows >= 32)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * cols;
        for (int t = 0; t < B; ++t) {
            const float* xt = X + (size_t) t * cols;
#if defined(__loongarch_sx)
            __m128 acc0 = (__m128) __lsx_vreplgr2vr_w(0);
            __m128 acc1 = (__m128) __lsx_vreplgr2vr_w(0);
            const __m128i z = __lsx_vreplgr2vr_w(0);
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m128i u = __lsx_vld(wr + c, 0);
                acc0 = __lsx_vfmadd_s((__m128) __lsx_vslli_w(__lsx_vilvl_h(z, u), 16),
                                      (__m128) __lsx_vld(xt + c, 0), acc0);
                acc1 = __lsx_vfmadd_s((__m128) __lsx_vslli_w(__lsx_vilvh_h(z, u), 16),
                                      (__m128) __lsx_vld(xt + c + 4, 0), acc1);
            }
            float tmp4[4];
            __lsx_vst((__m128i) __lsx_vfadd_s(acc0, acc1), tmp4, 0);
            float acc = (tmp4[0] + tmp4[1]) + (tmp4[2] + tmp4[3]);
            for (; c < cols; ++c) {
                uint32_t u = (uint32_t) wr[c] << 16;
                float wf;
                std::memcpy(&wf, &u, 4);
                acc += wf * xt[c];
            }
            Y[(size_t) t * rows + r] = acc;
#else
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) {
                uint32_t u = (uint32_t) wr[c] << 16;
                float wf;
                std::memcpy(&wf, &u, 4);
                acc += wf * xt[c];
            }
            Y[(size_t) t * rows + r] = acc;
#endif
        }
    }
}

// Batched MoE expert matmul: unpack each compressed weight superblock ONCE and dot against nt <= 8 tokens.
// Exact same int16 accumulation order as mv_expert_q8_fast (bit-for-bit identical to single-token decode).
inline void mm_s15_q8_batch(const uint8_t* w, size_t rb, int rows, int cols,
                            const sk::BlockQ8_1_G64* const* qx_ptrs, float* const* y_ptrs, int nt) {
    if (nt <= 1) {
        if (nt == 1) q4f::mv_s15_q8_fast(w, rb, rows, cols, qx_ptrs[0], y_ptrs[0]);
        return;
    }
#if defined(__loongarch_sx)
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(1);
    const auto& lut15 = q4f::s15_lut();
    auto pack_v16 = [](uint64_t lo, uint64_t hi) -> __m128i {
        __m128i v = __lsx_vreplgr2vr_d((int64_t) lo);
        return __lsx_vinsgr2vr_d(v, (int64_t) hi, 1);
    };
    auto unpack8 = [&](const uint8_t* p, uint64_t& r0, uint64_t& r1, uint64_t& r2,
                       uint64_t& r3, uint64_t& r4) {
        r0 = lut15.sh[0][p[0]] | lut15.sh[5][p[1]];
        r1 = lut15.rsh[0][p[1]] | lut15.sh[2][p[2]] | lut15.sh[7][p[3]];
        r2 = lut15.rsh[1][p[3]] | lut15.sh[4][p[4]];
        r3 = lut15.rsh[2][p[4]] | lut15.sh[1][p[5]] | lut15.sh[6][p[6]];
        r4 = lut15.rsh[3][p[6]] | lut15.sh[3][p[7]];
    };
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf[8] = {};
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const float sc0 = d0 * (float) blk[2];
            const float sc1 = d0 * (float) blk[3];
            const float sc2 = d0 * (float) blk[4];
            const float sc3 = d0 * (float) blk[5];
            const uint8_t* pl = blk + 6;
            uint64_t a0, a1, a2, a3, a4, b0, b1, b2, b3, b4;

            unpack8(pl + 0, a0, a1, a2, a3, a4);
            const __m128i w00 = pack_v16(a0, a1);
            const __m128i w01 = pack_v16(a2, a3);
            unpack8(pl + 8, b0, b1, b2, b3, b4);
            const __m128i w02 = pack_v16(a4, b0);
            const __m128i w03 = pack_v16(b1, b2);
            const __m128i w10 = pack_v16(b3, b4);
            unpack8(pl + 16, a0, a1, a2, a3, a4);
            const __m128i w11 = pack_v16(a0, a1);
            const __m128i w12 = pack_v16(a2, a3);
            unpack8(pl + 24, b0, b1, b2, b3, b4);
            const __m128i w13 = pack_v16(a4, b0);
            for (int k = 0; k < nt; ++k) {
                const sk::BlockQ8_1_G64* xg = qx_ptrs[k] + (size_t) sb * 4;
                __m128i h0 = q4f::dot16_i8_h_init(w00, __lsx_vld(xg[0].qs, 0));
                h0 = q4f::dot16_i8_h_acc(h0, w01, __lsx_vld(xg[0].qs, 16));
                h0 = q4f::dot16_i8_h_acc(h0, w02, __lsx_vld(xg[0].qs, 32));
                h0 = q4f::dot16_i8_h_acc(h0, w03, __lsx_vld(xg[0].qs, 48));
                __m128i h1 = q4f::dot16_i8_h_init(w10, __lsx_vld(xg[1].qs, 0));
                h1 = q4f::dot16_i8_h_acc(h1, w11, __lsx_vld(xg[1].qs, 16));
                h1 = q4f::dot16_i8_h_acc(h1, w12, __lsx_vld(xg[1].qs, 32));
                h1 = q4f::dot16_i8_h_acc(h1, w13, __lsx_vld(xg[1].qs, 48));
                sumf[k] += (sc0 * xg[0].d) * (float) q4f::hsum_i16(h0);
                sumf[k] += (sc1 * xg[1].d) * (float) q4f::hsum_i16(h1);
            }

            const __m128i w20 = pack_v16(b1, b2);
            const __m128i w21 = pack_v16(b3, b4);
            unpack8(pl + 32, a0, a1, a2, a3, a4);
            const __m128i w22 = pack_v16(a0, a1);
            const __m128i w23 = pack_v16(a2, a3);
            unpack8(pl + 40, b0, b1, b2, b3, b4);
            const __m128i w30 = pack_v16(a4, b0);
            const __m128i w31 = pack_v16(b1, b2);
            const __m128i w32 = pack_v16(b3, b4);
            const __m128i w33 = pack_v16(lut15.sh[0][pl[48]] | lut15.sh[5][pl[49]],
                                         lut15.rsh[0][pl[49]] | lut15.sh[2][pl[50]] | lut15.sh[7][pl[51]]);

            for (int k = 0; k < nt; ++k) {
                const sk::BlockQ8_1_G64* xg = qx_ptrs[k] + (size_t) sb * 4;
                __m128i h2 = q4f::dot16_i8_h_init(w20, __lsx_vld(xg[2].qs, 0));
                h2 = q4f::dot16_i8_h_acc(h2, w21, __lsx_vld(xg[2].qs, 16));
                h2 = q4f::dot16_i8_h_acc(h2, w22, __lsx_vld(xg[2].qs, 32));
                h2 = q4f::dot16_i8_h_acc(h2, w23, __lsx_vld(xg[2].qs, 48));
                __m128i h3 = q4f::dot16_i8_h_init(w30, __lsx_vld(xg[3].qs, 0));
                h3 = q4f::dot16_i8_h_acc(h3, w31, __lsx_vld(xg[3].qs, 16));
                h3 = q4f::dot16_i8_h_acc(h3, w32, __lsx_vld(xg[3].qs, 32));
                h3 = q4f::dot16_i8_h_acc(h3, w33, __lsx_vld(xg[3].qs, 48));
                sumf[k] += (sc2 * xg[2].d) * (float) q4f::hsum_i16(h2);
                sumf[k] += (sc3 * xg[3].d) * (float) q4f::hsum_i16(h3);
            }
        }
        for (int k = 0; k < nt; ++k) y_ptrs[k][r] = sumf[k];
    }
#else
    for (int k = 0; k < nt; ++k) q4f::mv_s15_q8_fast(w, rb, rows, cols, qx_ptrs[k], y_ptrs[k]);
#endif
}

inline void mm_s2e8p_q8_batch(const uint8_t* w, size_t rb, int rows, int cols,
                              const sk::BlockQ8_1_G64* const* qx_ptrs, const uint8_t* e8p_tab,
                              float* const* y_ptrs, int nt) {
    if (nt <= 1) {
        if (nt == 1) q4f::mv_s2e8p_q8_fast(w, rb, rows, cols, qx_ptrs[0], e8p_tab, y_ptrs[0]);
        return;
    }
#if defined(__loongarch_sx)
    static const uint64_t* const k_sign_mask = []() -> const uint64_t* {
        static uint64_t tab[256];
        for (int b = 0; b < 256; ++b) {
            uint64_t m = 0;
            for (int j = 0; j < 8; ++j) {
                if (b & (1 << j)) m |= 0xFFull << (j * 8);
            }
            tab[b] = m;
        }
        return tab;
    }();
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(7);
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf[8] = {};
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            for (int g = 0; g < 4; ++g) {
                const uint8_t* gp = pl + g * 16;
                const float sc = d0 * (float) blk[2 + g];
                auto load_e8p16 = [&](const uint8_t* p) -> __m128i {
                    const __m128i m0 = __lsx_vldrepl_d(e8p_tab + (size_t) p[0] * 8, 0);
                    const __m128i m1 = __lsx_vldrepl_d(e8p_tab + (size_t) p[2] * 8, 0);
                    const __m128i mag = __lsx_vilvl_d(m1, m0);
                    const __m128i s0 = __lsx_vldrepl_d(&k_sign_mask[p[1]], 0);
                    const __m128i s1 = __lsx_vldrepl_d(&k_sign_mask[p[3]], 0);
                    const __m128i sm = __lsx_vilvl_d(s1, s0);
                    return __lsx_vsub_b(__lsx_vxor_v(mag, sm), sm);
                };
                const __m128i q0 = load_e8p16(gp + 0);
                const __m128i q1 = load_e8p16(gp + 4);
                const __m128i q2 = load_e8p16(gp + 8);
                const __m128i q3 = load_e8p16(gp + 12);
                for (int k = 0; k < nt; ++k) {
                    const sk::BlockQ8_1_G64& xg = qx_ptrs[k][(size_t) sb * 4 + g];
                    __m128i acc = q4f::dot16_i8_h_init(q0, __lsx_vld(xg.qs, 0));
                    acc = q4f::dot16_i8_h_acc(acc, q1, __lsx_vld(xg.qs, 16));
                    acc = q4f::dot16_i8_h_acc(acc, q2, __lsx_vld(xg.qs, 32));
                    acc = q4f::dot16_i8_h_acc(acc, q3, __lsx_vld(xg.qs, 48));
                    sumf[k] += (sc * xg.d) * (float) q4f::hsum_i16(acc);
                }
            }
        }
        for (int k = 0; k < nt; ++k) y_ptrs[k][r] = sumf[k];
    }
#else
    for (int k = 0; k < nt; ++k) q4f::mv_s2e8p_q8_fast(w, rb, rows, cols, qx_ptrs[k], e8p_tab, y_ptrs[k]);
#endif
}

inline void mm_s3k_q8_batch(const uint8_t* w, size_t rb, int rows, int cols,
                            const sk::BlockQ8_1_G64* const* qx_ptrs, float* const* y_ptrs, int nt) {
    if (nt <= 1) {
        if (nt == 1) q4f::mv_s3k_q8_fast(w, rb, rows, cols, qx_ptrs[0], y_ptrs[0]);
        return;
    }
#if defined(__loongarch_sx)
    static const uint64_t* const k_bit4_mask = []() -> const uint64_t* {
        static uint64_t tab[256];
        for (int b = 0; b < 256; ++b) {
            uint64_t m = 0;
            for (int j = 0; j < 8; ++j) {
                if (b & (1 << j)) m |= 0x04ull << (j * 8);
            }
            tab[b] = m;
        }
        return tab;
    }();
    const __m128i m2 = __lsx_vreplgr2vr_b(0x03);
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(3);
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf[8] = {};
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            for (int g = 0; g < 4; ++g) {
                const float sc = d0 * (float) blk[2 + g];
                const __m128i v = __lsx_vld(pl + g * 16, 0);
                const __m128i b0 = __lsx_vand_v(v, m2);
                const __m128i b1 = __lsx_vand_v(__lsx_vsrli_b(v, 2), m2);
                const __m128i b2 = __lsx_vand_v(__lsx_vsrli_b(v, 4), m2);
                const __m128i b3 = __lsx_vsrli_b(v, 6);
                const __m128i t0 = __lsx_vilvl_b(b1, b0);
                const __m128i t1 = __lsx_vilvh_b(b1, b0);
                const __m128i t2 = __lsx_vilvl_b(b3, b2);
                const __m128i t3 = __lsx_vilvh_b(b3, b2);
                const __m128i u0 = __lsx_vilvl_h(t2, t0);
                const __m128i u1 = __lsx_vilvh_h(t2, t0);
                const __m128i u2 = __lsx_vilvl_h(t3, t1);
                const __m128i u3 = __lsx_vilvh_h(t3, t1);
                const uint8_t* hp = pl + 64 + g * 8;
                const __m128i q0 = __lsx_vor_v(u0, __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[1]], 0), __lsx_vldrepl_d(&k_bit4_mask[hp[0]], 0)));
                const __m128i q1 = __lsx_vor_v(u1, __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[3]], 0), __lsx_vldrepl_d(&k_bit4_mask[hp[2]], 0)));
                const __m128i q2 = __lsx_vor_v(u2, __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[5]], 0), __lsx_vldrepl_d(&k_bit4_mask[hp[4]], 0)));
                const __m128i q3 = __lsx_vor_v(u3, __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[7]], 0), __lsx_vldrepl_d(&k_bit4_mask[hp[6]], 0)));
                for (int k = 0; k < nt; ++k) {
                    const sk::BlockQ8_1_G64& xg = qx_ptrs[k][(size_t) sb * 4 + g];
                    __m128i h = q4f::dot16_i8_h_init(q0, __lsx_vld(xg.qs, 0));
                    h = q4f::dot16_i8_h_acc(h, q1, __lsx_vld(xg.qs, 16));
                    h = q4f::dot16_i8_h_acc(h, q2, __lsx_vld(xg.qs, 32));
                    h = q4f::dot16_i8_h_acc(h, q3, __lsx_vld(xg.qs, 48));
                    sumf[k] += sc * ((float) q4f::hsum_i16(h) * xg.d - 3.5f * xg.s);
                }
            }
        }
        for (int k = 0; k < nt; ++k) y_ptrs[k][r] = sumf[k];
    }
#else
    for (int k = 0; k < nt; ++k) q4f::mv_s3k_q8_fast(w, rb, rows, cols, qx_ptrs[k], y_ptrs[k]);
#endif
}

inline void mm_s4k_q8_batch(const uint8_t* w, size_t rb, int rows, int cols,
                            const sk::BlockQ8_1_G64* const* qx_ptrs, float* const* y_ptrs, int nt) {
    if (nt <= 1) {
        if (nt == 1) q4f::mv_s4k_q8_fast(w, rb, rows, cols, qx_ptrs[0], y_ptrs[0]);
        return;
    }
#if defined(__loongarch_sx)
    const __m128i m4 = __lsx_vreplgr2vr_b(0x0F);
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(4);
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf[8] = {};
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            for (int g = 0; g < 4; ++g) {
                const float sc = d0 * (float) blk[2 + g];
                const __m128i lo0 = __lsx_vld(pl + g * 32, 0);
                const __m128i lo1 = __lsx_vld(pl + g * 32, 16);
                const __m128i e0 = __lsx_vand_v(lo0, m4);
                const __m128i o0 = __lsx_vsrli_b(lo0, 4);
                const __m128i e1 = __lsx_vand_v(lo1, m4);
                const __m128i o1 = __lsx_vsrli_b(lo1, 4);
                const __m128i q0 = __lsx_vilvl_b(o0, e0);
                const __m128i q1 = __lsx_vilvh_b(o0, e0);
                const __m128i q2 = __lsx_vilvl_b(o1, e1);
                const __m128i q3 = __lsx_vilvh_b(o1, e1);
                for (int k = 0; k < nt; ++k) {
                    const sk::BlockQ8_1_G64& xg = qx_ptrs[k][(size_t) sb * 4 + g];
                    __m128i h = q4f::dot16_i8_h_init(q0, __lsx_vld(xg.qs, 0));
                    h = q4f::dot16_i8_h_acc(h, q1, __lsx_vld(xg.qs, 16));
                    h = q4f::dot16_i8_h_acc(h, q2, __lsx_vld(xg.qs, 32));
                    h = q4f::dot16_i8_h_acc(h, q3, __lsx_vld(xg.qs, 48));
                    sumf[k] += sc * ((float) q4f::hsum_i16(h) * xg.d - 7.5f * xg.s);
                }
            }
        }
        for (int k = 0; k < nt; ++k) y_ptrs[k][r] = sumf[k];
    }
#else
    for (int k = 0; k < nt; ++k) q4f::mv_s4k_q8_fast(w, rb, rows, cols, qx_ptrs[k], y_ptrs[k]);
#endif
}

inline void mm_expert_q8_batch(int code, const uint8_t* w, size_t rb, int rows, int cols,
                               const sk::BlockQ8_1_G64* const* qx_ptrs, const uint8_t* e8p_tab,
                               float* const* y_ptrs, int nt) {
    switch (code) {
        case 1: mm_s15_q8_batch(w, rb, rows, cols, qx_ptrs, y_ptrs, nt); return;
        case 3: mm_s3k_q8_batch(w, rb, rows, cols, qx_ptrs, y_ptrs, nt); return;
        case 4: mm_s4k_q8_batch(w, rb, rows, cols, qx_ptrs, y_ptrs, nt); return;
        case 7: mm_s2e8p_q8_batch(w, rb, rows, cols, qx_ptrs, e8p_tab, y_ptrs, nt); return;
        default:
            for (int k = 0; k < nt; ++k) {
                q4f::mv_expert_q8_fast(code, w, rb, rows, cols, qx_ptrs[k], e8p_tab, y_ptrs[k]);
            }
            return;
    }
}

// Dequantize a compressed MoE expert matrix (S1.5 / S2_E8P / S2_K..S8_K) [rows, cols]
// -> row-major int8 w_i8[rows, cols] + per-row float w_scale[rows] for lggpu_gemm_w8a8.
inline void dequant_expert_to_i8(int code, const uint8_t* w, size_t rb, int rows, int cols,
                                 const uint8_t* e8p_tab, ProjScratch& sc) {
    sc.ensure_w(rows, cols);
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(code);
    const auto& lut15 = q4f::s15_lut();
#pragma omp parallel for schedule(static) if (rows >= 32)
    for (int r = 0; r < rows; ++r) {
        float row_f[4096];
        std::vector<float> row_vec;
        float* rp = (cols <= 4096) ? row_f : (row_vec.resize((size_t) cols), row_vec.data());
        const uint8_t* row = w + (size_t) r * rb;
        if (code == 1) {
            for (int sb = 0; sb < n_sb; ++sb) {
                const uint8_t* blk = row + (size_t) sb * sbb;
                const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
                const uint8_t* pl = blk + 6;
                uint64_t q64[33];
                int o = 0;
                for (int bi = 0; bi < 48; bi += 8) {
                    const uint64_t w0 = lut15.w[pl[bi + 0]], w1 = lut15.w[pl[bi + 1]];
                    const uint64_t w2 = lut15.w[pl[bi + 2]], w3 = lut15.w[pl[bi + 3]];
                    const uint64_t w4 = lut15.w[pl[bi + 4]], w5 = lut15.w[pl[bi + 5]];
                    const uint64_t w6 = lut15.w[pl[bi + 6]], w7 = lut15.w[pl[bi + 7]];
                    q64[o + 0] = w0 | (w1 << 40);
                    q64[o + 1] = (w1 >> 24) | (w2 << 16) | (w3 << 56);
                    q64[o + 2] = (w3 >> 8) | (w4 << 32);
                    q64[o + 3] = (w4 >> 32) | (w5 << 8) | (w6 << 48);
                    q64[o + 4] = (w6 >> 16) | (w7 << 24);
                    o += 5;
                }
                const uint64_t w0 = lut15.w[pl[48]], w1 = lut15.w[pl[49]], w2 = lut15.w[pl[50]], w3 = lut15.w[pl[51]];
                q64[30] = w0 | (w1 << 40);
                q64[31] = (w1 >> 24) | (w2 << 16) | (w3 << 56);
                q64[32] = (w3 >> 8);
                const int8_t* q = reinterpret_cast<const int8_t*>(q64);
                float* dst = rp + (size_t) sb * 256;
                for (int g = 0; g < 4; ++g) {
                    const float eff = d0 * (float) blk[2 + g];
                    for (int i = 0; i < 64; ++i) dst[g * 64 + i] = eff * (float) q[g * 64 + i];
                }
            }
        } else if (code == 7 && e8p_tab) {
            for (int sb = 0; sb < n_sb; ++sb) {
                const uint8_t* blk = row + (size_t) sb * sbb;
                const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
                const uint8_t* pl = blk + 6;
                float* dst = rp + (size_t) sb * 256;
                for (int g = 0; g < 4; ++g) {
                    const float eff = d0 * (float) blk[2 + g];
                    const uint8_t* gp = pl + g * 16;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t* mag = e8p_tab + (size_t) gp[j * 2] * 8;
                        const uint8_t sgn = gp[j * 2 + 1];
                        for (int b = 0; b < 8; ++b) {
                            const float v = (float) mag[b];
                            dst[g * 64 + j * 8 + b] = eff * ((sgn & (1u << b)) ? -v : v);
                        }
                    }
                }
            }
        } else {
            sk::dequant_sk_row(row, static_cast<sk::SkCode>(code), rp, (size_t) cols);
        }
        float amax = 0.0f;
#if defined(__loongarch_sx)
        const __m128i absm = __lsx_vreplgr2vr_w(0x7fffffff);
        __m128 vm = (__m128) __lsx_vreplgr2vr_w(0);
        int j = 0;
        for (; j + 4 <= cols; j += 4) {
            const __m128 v = (__m128) __lsx_vand_v(__lsx_vld(rp + j, 0), absm);
            vm = __lsx_vfmax_s(vm, v);
        }
        float tmp4[4];
        __lsx_vst((__m128i) vm, tmp4, 0);
        amax = std::max(std::max(tmp4[0], tmp4[1]), std::max(tmp4[2], tmp4[3]));
        for (; j < cols; ++j) amax = std::max(amax, std::fabs(rp[j]));
#else
        for (int j = 0; j < cols; ++j) amax = std::max(amax, std::fabs(rp[j]));
#endif
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sc.w_scale[r] = d;
        int8_t* dst = sc.w_i8.data() + (size_t) r * cols;
#if defined(__loongarch_sx)
        int32_t inv_b;
        std::memcpy(&inv_b, &inv, 4);
        const __m128 vinv = (__m128) __lsx_vreplgr2vr_w(inv_b);
        const __m128i cmin = __lsx_vreplgr2vr_w(-127);
        const __m128i cmax = __lsx_vreplgr2vr_w(127);
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            const __m128i q0 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 0, 0), vinv)), cmin), cmax);
            const __m128i q1 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 4, 0), vinv)), cmin), cmax);
            const __m128i q2 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 8, 0), vinv)), cmin), cmax);
            const __m128i q3 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(rp + c + 12, 0), vinv)), cmin), cmax);
            const __m128i h01 = __lsx_vpickev_h(q1, q0);
            const __m128i h23 = __lsx_vpickev_h(q3, q2);
            __lsx_vst(__lsx_vpickev_b(h23, h01), dst + c, 0);
        }
        for (; c < cols; ++c) {
            long qi = std::lrintf(rp[c] * inv);
            dst[c] = (int8_t) std::max(-127L, std::min(127L, qi));
        }
#else
        for (int c = 0; c < cols; ++c) {
            long qi = std::lrintf(rp[c] * inv);
            dst[c] = (int8_t) std::max(-127L, std::min(127L, qi));
        }
#endif
    }
}

// Run a single MoE expert on m_e tokens via LG200 GPU lggpu_gemm_w8a8.
inline bool exp_gpu_mm(int code, const uint8_t* w, size_t rb, int rows, int cols,
                       const uint8_t* e8p_tab, int m_e, const float* X, float* Y, ProjScratch& sc,
                       double* t_dq = nullptr, double* t_gemm = nullptr) {
    if (m_e < 16 || (rows % 64) != 0 || (cols % 64) != 0) return false;
    const int mp = ((m_e + 63) / 64) * 64;
    auto td0 = std::chrono::steady_clock::now();
    dequant_expert_to_i8(code, w, rb, rows, cols, e8p_tab, sc);
    if (t_dq) *t_dq += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const float* xp = X;
    float* yp = Y;
    if (mp != m_e) {
        sc.a_pad.assign((size_t) mp * cols, 0.0f);
        std::memcpy(sc.a_pad.data(), X, (size_t) m_e * cols * 4);
        sc.y_pad.resize((size_t) mp * rows);
        xp = sc.a_pad.data();
        yp = sc.y_pad.data();
    }
    auto tg0 = std::chrono::steady_clock::now();
    const bool ok = lggpu_gemm_w8a8(mp, rows, cols, xp, sc.w_i8.data(), sc.w_scale.data(), yp, nullptr, 0, false);
    if (t_gemm) *t_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    if (!ok) {
        return false;
    }
    if (mp != m_e) {
        std::memcpy(Y, yp, (size_t) m_e * rows * 4);
    }
    return true;
}

// Chunked causal batched Full Attention: loads each K[p]/V[p] ONCE per tile of QT=16 queries
// (and across all GQA sibling heads), cutting prefix KV DRAM traffic by ~128x vs per-token decode.
// When use_gpu=true (and hd%64==0, B>=64), uses LG200 W8A8 MMA (lggpu_gemm_w8a8_prequant_a / _ex)
// with online softmax over KV blocks of NB=512 (~10x faster at ctx=16384).
inline void full_attn_batch(const q4r::Cfg& c, int pos0, int B,
                            const float* Q_raw_b, const float* K_raw_b, const float* V_raw_b,
                            const float* q_norm, const float* k_norm, q4r::AttnState& st,
                            float* Y_out_b, std::vector<float>& q_buf, std::vector<float>& gate_buf,
                            bool use_gpu = false) {
    const int hd = c.head_dim;
    const int group = c.n_head / c.n_kv;
    const int qdim = c.q_dim();
    const int kvdim = c.kv_dim();
    const size_t kv_stride = (size_t) st.max_seq * hd;

    q_buf.resize((size_t) B * qdim);
    gate_buf.resize((size_t) B * qdim);

    // 1. q_norm, k_norm, RoPE, and store K/V into cache.
#pragma omp parallel for schedule(static)
    for (int t = 0; t < B; ++t) {
        const float* qr = Q_raw_b + (size_t) t * c.n_head * 2 * hd;
        const float* kr = K_raw_b + (size_t) t * kvdim;
        const float* vr = V_raw_b + (size_t) t * kvdim;
        float* qt = q_buf.data() + (size_t) t * qdim;
        float* gt = gate_buf.data() + (size_t) t * qdim;
        float k_tmp[1024];
        for (int h = 0; h < c.n_head; ++h) {
            q4r::rmsnorm_1pw(qt + (size_t) h * hd, qr + (size_t) h * 2 * hd, q_norm, hd, c.eps);
            std::memcpy(gt + (size_t) h * hd, qr + (size_t) h * 2 * hd + hd, (size_t) hd * 4);
        }
        for (int h = 0; h < c.n_kv; ++h) {
            q4r::rmsnorm_1pw(k_tmp + (size_t) h * hd, kr + (size_t) h * hd, k_norm, hd, c.eps);
        }
        lggpu_rope_f32(qt, pos0 + t, c.n_head, hd, c.rope_dim, c.rope_theta);
        lggpu_rope_f32(k_tmp, pos0 + t, c.n_kv, hd, c.rope_dim, c.rope_theta);
        const int pos = pos0 + t;
        if (st.kv_fp16) {
            for (int kh = 0; kh < c.n_kv; ++kh) {
                uint16_t* kd = st.k_cache_f16.data() + (size_t) kh * kv_stride + (size_t) pos * hd;
                uint16_t* vd = st.v_cache_f16.data() + (size_t) kh * kv_stride + (size_t) pos * hd;
                for (int i = 0; i < hd; ++i) {
                    kd[i] = sq::fp32_to_fp16(k_tmp[(size_t) kh * hd + i]);
                    vd[i] = sq::fp32_to_fp16(vr[(size_t) kh * hd + i]);
                }
            }
        } else {
            for (int kh = 0; kh < c.n_kv; ++kh) {
                std::memcpy(st.k_cache.data() + (size_t) kh * kv_stride + (size_t) pos * hd,
                            k_tmp + (size_t) kh * hd, (size_t) hd * 4);
                std::memcpy(st.v_cache.data() + (size_t) kh * kv_stride + (size_t) pos * hd,
                            vr + (size_t) kh * hd, (size_t) hd * 4);
            }
        }
    }

    // 2. GPU Flash-style W8A8 MMA causal attention (pre-quantized Q, KV block size NB=512).
    if (use_gpu && B >= 64 && (hd % 64) == 0 && (group >= 1)) {
        const float scale = 1.0f / std::sqrt((float) hd);
        auto fast_expf = [](float x) noexcept -> float {
            if (x < -87.0f) return 0.0f;
            if (x > 88.0f) x = 88.0f;
            const float t = x * 1.44269504f;
            const int ki = (int) std::lrintf(t);
            const float kf = (float) ki;
            const float r = (x - kf * 0.69314575f) - kf * 1.4286068e-6f;
            float p = 0.0083333338f;
            p = p * r + 0.041666668f;
            p = p * r + 0.16666667f;
            p = p * r + 0.5f;
            p = p * r + 1.0f;
            p = p * r + 1.0f;
            const uint32_t bits = (uint32_t) (ki + 127) << 23;
            float pow2;
            std::memcpy(&pow2, &bits, 4);
            return p * pow2;
        };
        auto quant_row_i8 = [](const float* src, int8_t* dst, int n) -> float {
            float amax = 0.0f;
#if defined(__loongarch_sx)
            const __m128i absm = __lsx_vreplgr2vr_w(0x7fffffff);
            __m128 vm = (__m128) __lsx_vreplgr2vr_w(0);
            int j = 0;
            for (; j + 4 <= n; j += 4) {
                vm = __lsx_vfmax_s(vm, (__m128) __lsx_vand_v(__lsx_vld(src + j, 0), absm));
            }
            float tmp4[4];
            __lsx_vst((__m128i) vm, tmp4, 0);
            amax = std::max(std::max(tmp4[0], tmp4[1]), std::max(tmp4[2], tmp4[3]));
            for (; j < n; ++j) amax = std::max(amax, std::fabs(src[j]));
#else
            for (int j = 0; j < n; ++j) amax = std::max(amax, std::fabs(src[j]));
#endif
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#if defined(__loongarch_sx)
            int32_t inv_b;
            std::memcpy(&inv_b, &inv, 4);
            const __m128 vinv = (__m128) __lsx_vreplgr2vr_w(inv_b);
            const __m128i cmin = __lsx_vreplgr2vr_w(-127);
            const __m128i cmax = __lsx_vreplgr2vr_w(127);
            j = 0;
            for (; j + 16 <= n; j += 16) {
                const __m128i q0 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(src + j + 0, 0), vinv)), cmin), cmax);
                const __m128i q1 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(src + j + 4, 0), vinv)), cmin), cmax);
                const __m128i q2 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(src + j + 8, 0), vinv)), cmin), cmax);
                const __m128i q3 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(src + j + 12, 0), vinv)), cmin), cmax);
                __lsx_vst(__lsx_vpickev_b(__lsx_vpickev_h(q3, q2), __lsx_vpickev_h(q1, q0)), dst + j, 0);
            }
            for (; j < n; ++j) {
                dst[j] = (int8_t) std::max(-127L, std::min(127L, std::lrintf(src[j] * inv)));
            }
#else
            for (int j = 0; j < n; ++j) {
                dst[j] = (int8_t) std::max(-127L, std::min(127L, std::lrintf(src[j] * inv)));
            }
#endif
            return d;
        };

        constexpr int kNB = 1024;
        constexpr int kBM = 128;  // 128 * 8 = 1024 query rows per tile (S_blk = 4 MiB, halves KV blocks & launches)
        const int M_tot = B * group;
        const int M_pad = ((M_tot + 63) / 64) * 64;
        const int total_k = pos0 + B;

        static std::vector<int8_t> q_i8, k_i8, vt_i8;
        static std::vector<float> q_sc, k_sc, vt_sc, o_acc, o_blk, s_blk, p_blk, m_acc, l_acc, v_tmp;
        q_i8.resize((size_t) M_pad * hd);
        q_sc.assign((size_t) M_pad, 0.0f);
        o_acc.resize((size_t) M_tot * hd);
        m_acc.resize((size_t) M_tot);
        l_acc.resize((size_t) M_tot);
        k_i8.resize((size_t) kNB * hd);
        k_sc.resize((size_t) kNB);
        vt_i8.resize((size_t) hd * kNB);
        vt_sc.resize((size_t) hd);
        v_tmp.resize((size_t) hd * kNB);
        const int max_mq = std::min(M_pad, kBM * group);
        const int max_mq_pad = ((max_mq + 63) / 64) * 64;
        s_blk.resize((size_t) max_mq_pad * kNB);
        p_blk.resize((size_t) max_mq_pad * kNB);
        o_blk.resize((size_t) max_mq_pad * hd);

        bool gpu_ok = true;
        for (int kh = 0; kh < c.n_kv && gpu_ok; ++kh) {
            // Quantize Q_grp [B*group, hd] once for this kv_head (fuse attention scale into q_sc).
#pragma omp parallel for schedule(static)
            for (int t = 0; t < B; ++t) {
                const float* qb = q_buf.data() + (size_t) t * qdim + (size_t) (kh * group) * hd;
                for (int g = 0; g < group; ++g) {
                    const int r = t * group + g;
                    q_sc[r] = quant_row_i8(qb + (size_t) g * hd, q_i8.data() + (size_t) r * hd, hd) * scale;
                }
            }
            if (M_pad > M_tot) {
                std::memset(q_i8.data() + (size_t) M_tot * hd, 0, (size_t) (M_pad - M_tot) * hd);
            }
            std::fill(o_acc.begin(), o_acc.end(), 0.0f);
            std::fill(m_acc.begin(), m_acc.end(), -1e30f);
            std::fill(l_acc.begin(), l_acc.end(), 0.0f);

            for (int p0 = 0; p0 < total_k && gpu_ok; p0 += kNB) {
                const int nb_valid = std::min(kNB, total_k - p0);
                const int nb_pad = ((nb_valid + 63) / 64) * 64;

                // Quantize K_blk [nb_pad, hd] and transposed V_t [hd, nb_pad] once per KV block.
#pragma omp parallel for schedule(static)
                for (int j = 0; j < nb_pad; ++j) {
                    if (j < nb_valid) {
                        const int p = p0 + j;
                        if (st.kv_fp16) {
                            float kf[512];
                            const uint16_t* ks = st.k_cache_f16.data() + (size_t) kh * kv_stride + (size_t) p * hd;
                            for (int d = 0; d < hd; ++d) kf[d] = sq::fp16_to_fp32(ks[d]);
                            k_sc[j] = quant_row_i8(kf, k_i8.data() + (size_t) j * hd, hd);
                        } else {
                            k_sc[j] = quant_row_i8(st.k_cache.data() + (size_t) kh * kv_stride + (size_t) p * hd,
                                                   k_i8.data() + (size_t) j * hd, hd);
                        }
                    } else {
                        k_sc[j] = 0.0f;
                        std::memset(k_i8.data() + (size_t) j * hd, 0, (size_t) hd);
                    }
                }
#pragma omp parallel for schedule(static)
                for (int d = 0; d < hd; ++d) {
                    float* vd = v_tmp.data() + (size_t) d * nb_pad;
                    if (st.kv_fp16) {
                        for (int j = 0; j < nb_valid; ++j) {
                            vd[j] = sq::fp16_to_fp32(st.v_cache_f16[(size_t) kh * kv_stride + (size_t) (p0 + j) * hd + d]);
                        }
                    } else {
                        for (int j = 0; j < nb_valid; ++j) {
                            vd[j] = st.v_cache[(size_t) kh * kv_stride + (size_t) (p0 + j) * hd + d];
                        }
                    }
                    for (int j = nb_valid; j < nb_pad; ++j) vd[j] = 0.0f;
                    vt_sc[d] = quant_row_i8(vd, vt_i8.data() + (size_t) d * nb_pad, nb_pad);
                }

                // Query tiles [t0 .. t1)
                for (int t0 = 0; t0 < B && gpu_ok; t0 += kBM) {
                    const int t1 = std::min(B, t0 + kBM);
                    // Skip strictly causal-empty tiles (all queries t < t1 satisfy pos0+t < p0).
                    if (pos0 + t1 - 1 < p0) continue;
                    const int r0 = t0 * group;
                    const int mq_valid = (t1 - t0) * group;
                    const int mq_pad = ((mq_valid + 63) / 64) * 64;

                    // Stage 1: S_blk[mq_pad, nb_pad] = Q_i8[r0.., :] * K_i8^T
                    if (!lggpu_gemm_w8a8_prequant_a(mq_pad, nb_pad, hd,
                                                    q_i8.data() + (size_t) r0 * hd, q_sc.data() + r0,
                                                    k_i8.data(), k_sc.data(),
                                                    s_blk.data(), nullptr, 0, false)) {
                        gpu_ok = false;
                        break;
                    }

                    // Stage 1.5: Online softmax per query row (causal mask + rescale o_acc/l_acc)
#pragma omp parallel for schedule(static)
                    for (int ri = 0; ri < mq_valid; ++ri) {
                        const int r = r0 + ri;
                        const int t = r / group;
                        const int j_end = std::min(nb_valid, pos0 + t - p0 + 1);
                        float* sr = s_blk.data() + (size_t) ri * nb_pad;
                        float* pr = p_blk.data() + (size_t) ri * nb_pad;
                        if (j_end <= 0) {
                            std::memset(pr, 0, (size_t) nb_pad * 4);
                            continue;
                        }
                        float m_new = m_acc[r];
                        for (int j = 0; j < j_end; ++j) {
                            if (sr[j] > m_new) m_new = sr[j];
                        }
                        const float alpha = (m_acc[r] <= -1e29f) ? 0.0f : fast_expf(m_acc[r] - m_new);
                        float l_new = l_acc[r] * alpha;
                        for (int j = 0; j < j_end; ++j) {
                            const float e = fast_expf(sr[j] - m_new);
                            pr[j] = e;
                            l_new += e;
                        }
                        for (int j = j_end; j < nb_pad; ++j) pr[j] = 0.0f;
                        m_acc[r] = m_new;
                        l_acc[r] = l_new;
                        if (alpha != 1.0f) {
                            float* oa = o_acc.data() + (size_t) r * hd;
#if defined(__loongarch_sx)
                            int32_t ab;
                            std::memcpy(&ab, &alpha, 4);
                            const __m128 va = (__m128) __lsx_vreplgr2vr_w(ab);
                            int d = 0;
                            for (; d + 4 <= hd; d += 4) {
                                __lsx_vst((__m128i) __lsx_vfmul_s((__m128) __lsx_vld(oa + d, 0), va), oa + d, 0);
                            }
                            for (; d < hd; ++d) oa[d] *= alpha;
#else
                            for (int d = 0; d < hd; ++d) oa[d] *= alpha;
#endif
                        }
                    }
                    for (int ri = mq_valid; ri < mq_pad; ++ri) {
                        std::memset(p_blk.data() + (size_t) ri * nb_pad, 0, (size_t) nb_pad * 4);
                    }

                    // Stage 2: O_blk[mq_pad, hd] = P_blk[mq_pad, nb_pad] * V_t_i8^T (skip_outlier_guard=true)
                    if (!lggpu_gemm_w8a8_ex(mq_pad, hd, nb_pad,
                                            p_blk.data(), vt_i8.data(), vt_sc.data(),
                                            o_blk.data(), nullptr, 0, false, true)) {
                        gpu_ok = false;
                        break;
                    }
#pragma omp parallel for schedule(static)
                    for (int ri = 0; ri < mq_valid; ++ri) {
                        const int r = r0 + ri;
                        float* oa = o_acc.data() + (size_t) r * hd;
                        const float* ob = o_blk.data() + (size_t) ri * hd;
#if defined(__loongarch_sx)
                        int d = 0;
                        for (; d + 4 <= hd; d += 4) {
                            __lsx_vst((__m128i) __lsx_vfadd_s((__m128) __lsx_vld(oa + d, 0), (__m128) __lsx_vld(ob + d, 0)), oa + d, 0);
                        }
                        for (; d < hd; ++d) oa[d] += ob[d];
#else
                        for (int d = 0; d < hd; ++d) oa[d] += ob[d];
#endif
                    }
                }
            }

            if (gpu_ok) {
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    for (int g = 0; g < group; ++g) {
                        const int r = t * group + g;
                        const float inv_l = (l_acc[r] > 0.0f) ? (1.0f / l_acc[r]) : 0.0f;
                        const float* oa = o_acc.data() + (size_t) r * hd;
                        const float* gt = gate_buf.data() + (size_t) t * qdim + (size_t) (kh * group + g) * hd;
                        float* yo = Y_out_b + (size_t) t * qdim + (size_t) (kh * group + g) * hd;
                        for (int d = 0; d < hd; ++d) {
                            yo[d] = oa[d] * inv_l * q4r::sigmoidf(gt[d]);
                        }
                    }
                }
            }
        }
        if (gpu_ok) return;
    }

    // 3. CPU fallback: parallel tiled causal attention with online softmax.
    const float scale = 1.0f / std::sqrt((float) hd);
    constexpr int kQT = 16;
    const int n_qt = (B + kQT - 1) / kQT;
    const int n_tasks = c.n_kv * n_qt;
    auto fast_expf = [](float x) noexcept -> float {
        if (x < -87.0f) return 0.0f;
        if (x > 88.0f) x = 88.0f;
        const float log2e = 1.44269504f;
        const float t = x * log2e;
        const int ki = (int) std::lrintf(t);
        const float kf = (float) ki;
        const float r = (x - kf * 0.69314575f) - kf * 1.4286068e-6f;
        float p = 0.0083333338f;
        p = p * r + 0.041666668f;
        p = p * r + 0.16666667f;
        p = p * r + 0.5f;
        p = p * r + 1.0f;
        p = p * r + 1.0f;
        const uint32_t bits = (uint32_t) (ki + 127) << 23;
        float pow2;
        std::memcpy(&pow2, &bits, 4);
        return p * pow2;
    };

#if defined(__loongarch_sx)
    auto hsum4 = [](__m128 v) -> float {
        __m128i vi;
        std::memcpy(&vi, &v, 16);
        __m128 t;
        __m128i ti = __lsx_vshuf4i_w(vi, 0b01001110);
        std::memcpy(&t, &ti, 16);
        v = __lsx_vfadd_s(v, t);
        std::memcpy(&vi, &v, 16);
        ti = __lsx_vshuf4i_w(vi, 0b10110001);
        std::memcpy(&t, &ti, 16);
        v = __lsx_vfadd_s(v, t);
        float out;
        std::memcpy(&out, &v, 4);
        return out;
    };
    auto lsx_f16_to_f32 = [](const uint16_t* src, float* dst, int n) {
        const __m128i z = __lsx_vreplgr2vr_w(0);
        const __m128i m_sign = __lsx_vreplgr2vr_w((int32_t) 0x80000000u);
        const __m128i m_em = __lsx_vreplgr2vr_w(0x00007FFFu);
        const __m128i m_exp = __lsx_vreplgr2vr_w(0x00007C00u);
        const __m128i c_bias = __lsx_vreplgr2vr_w(112 << 23);
        auto cvt4 = [&](__m128i w) -> __m128 {
            const __m128i sgn = __lsx_vand_v(__lsx_vslli_w(w, 16), m_sign);
            const __m128i is_zero_exp = __lsx_vseq_w(__lsx_vand_v(w, m_exp), z);
            const __m128i norm = __lsx_vadd_w(__lsx_vslli_w(__lsx_vand_v(w, m_em), 13), c_bias);
            return (__m128) __lsx_vor_v(sgn, __lsx_vandn_v(is_zero_exp, norm));
        };
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m128i u = __lsx_vld(src + i, 0);
            __lsx_vst((__m128i) cvt4(__lsx_vilvl_h(z, u)), dst + i, 0);
            __lsx_vst((__m128i) cvt4(__lsx_vilvh_h(z, u)), dst + i + 4, 0);
        }
        for (; i < n; ++i) dst[i] = sq::fp16_to_fp32(src[i]);
    };
#endif

#pragma omp parallel for schedule(static)
    for (int task = 0; task < n_tasks; ++task) {
        const int kh = task / n_qt;
        const int qi = task % n_qt;
        const int t0 = qi * kQT;
        const int t1 = std::min(B, t0 + kQT);
        const int nt = t1 - t0;
        const int p_end = pos0 + t1;
        const int p_full = pos0 + t0;

        float m_acc[kQT * 16];
        float l_acc[kQT * 16];
        std::vector<float> o_acc((size_t) nt * group * hd, 0.0f);
        for (int i = 0; i < nt * group; ++i) {
            m_acc[i] = -1e30f;
            l_acc[i] = 0.0f;
        }
        float kf_tmp[512];
        float vf_tmp[512];

        for (int p = 0; p < p_end; ++p) {
            const float* kp;
            const float* vp;
            if (st.kv_fp16) {
#if defined(__loongarch_sx)
                lsx_f16_to_f32(st.k_cache_f16.data() + (size_t) kh * kv_stride + (size_t) p * hd, kf_tmp, hd);
                lsx_f16_to_f32(st.v_cache_f16.data() + (size_t) kh * kv_stride + (size_t) p * hd, vf_tmp, hd);
#else
                for (int i = 0; i < hd; ++i) {
                    kf_tmp[i] = sq::fp16_to_fp32(st.k_cache_f16[(size_t) kh * kv_stride + (size_t) p * hd + i]);
                    vf_tmp[i] = sq::fp16_to_fp32(st.v_cache_f16[(size_t) kh * kv_stride + (size_t) p * hd + i]);
                }
#endif
                kp = kf_tmp;
                vp = vf_tmp;
            } else {
                kp = st.k_cache.data() + (size_t) kh * kv_stride + (size_t) p * hd;
                vp = st.v_cache.data() + (size_t) kh * kv_stride + (size_t) p * hd;
            }
            const int t_start = (p < p_full) ? 0 : (p - p_full);
            for (int ti = t_start; ti < nt; ++ti) {
                const float* qt_base = q_buf.data() + (size_t) (t0 + ti) * qdim + (size_t) (kh * group) * hd;
                for (int g = 0; g < group; ++g) {
                    const float* qh = qt_base + (size_t) g * hd;
                    const int idx = ti * group + g;
                    float* oa = o_acc.data() + (size_t) idx * hd;
                    float score = 0.0f;
#if defined(__loongarch_sx)
                    __m128 acc0 = (__m128) __lsx_vreplgr2vr_w(0);
                    __m128 acc1 = (__m128) __lsx_vreplgr2vr_w(0);
                    int d = 0;
                    for (; d + 8 <= hd; d += 8) {
                        acc0 = __lsx_vfmadd_s((__m128) __lsx_vld(qh + d, 0), (__m128) __lsx_vld(kp + d, 0), acc0);
                        acc1 = __lsx_vfmadd_s((__m128) __lsx_vld(qh + d + 4, 0), (__m128) __lsx_vld(kp + d + 4, 0), acc1);
                    }
                    score = hsum4(__lsx_vfadd_s(acc0, acc1));
                    for (; d < hd; ++d) score += qh[d] * kp[d];
#else
                    for (int d = 0; d < hd; ++d) score += qh[d] * kp[d];
#endif
                    score *= scale;
                    const float mp = m_acc[idx];
                    if (score > mp) {
                        const float e = fast_expf(mp - score);
                        l_acc[idx] = l_acc[idx] * e + 1.0f;
                        m_acc[idx] = score;
#if defined(__loongarch_sx)
                        int32_t eb;
                        std::memcpy(&eb, &e, 4);
                        const __m128 ve = (__m128) __lsx_vreplgr2vr_w(eb);
                        int d = 0;
                        for (; d + 4 <= hd; d += 4) {
                            const __m128 nv = __lsx_vfmadd_s((__m128) __lsx_vld(oa + d, 0), ve, (__m128) __lsx_vld(vp + d, 0));
                            __lsx_vst((__m128i) nv, oa + d, 0);
                        }
                        for (; d < hd; ++d) oa[d] = oa[d] * e + vp[d];
#else
                        for (int d = 0; d < hd; ++d) oa[d] = oa[d] * e + vp[d];
#endif
                    } else {
                        const float e = fast_expf(score - mp);
                        l_acc[idx] += e;
#if defined(__loongarch_sx)
                        int32_t eb;
                        std::memcpy(&eb, &e, 4);
                        const __m128 ve = (__m128) __lsx_vreplgr2vr_w(eb);
                        int d = 0;
                        for (; d + 4 <= hd; d += 4) {
                            const __m128 nv = __lsx_vfmadd_s((__m128) __lsx_vld(vp + d, 0), ve, (__m128) __lsx_vld(oa + d, 0));
                            __lsx_vst((__m128i) nv, oa + d, 0);
                        }
                        for (; d < hd; ++d) oa[d] += vp[d] * e;
#else
                        for (int d = 0; d < hd; ++d) oa[d] += vp[d] * e;
#endif
                    }
                }
            }
        }

        for (int ti = 0; ti < nt; ++ti) {
            for (int g = 0; g < group; ++g) {
                const int idx = ti * group + g;
                const float inv_l = 1.0f / l_acc[idx];
                const float* oa = o_acc.data() + (size_t) idx * hd;
                const float* gt = gate_buf.data() + (size_t) (t0 + ti) * qdim + (size_t) (kh * group + g) * hd;
                float* yo = Y_out_b + (size_t) (t0 + ti) * qdim + (size_t) (kh * group + g) * hd;
                for (int d = 0; d < hd; ++d) {
                    yo[d] = oa[d] * inv_l * q4r::sigmoidf(gt[d]);
                }
            }
        }
    }
}

}  // namespace strata::lggpu::q4prefill
