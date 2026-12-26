// src/quant/loongarch/dot_lsx.cpp - LoongArch64 128-bit LSX dot products (Arith::Generic, Isa::Lsx).
// Covers q8_0, q4_0, q4_1, q5_0, q4_K, q5_K, and q6_K using exact integer accumulation and block-order float sums.
#include <lsxintrin.h>

#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define STRATA_QUANT_TABLES
#include "../internal.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace lsx {

static inline int32_t hsum_i32(__m128i v) {
    __m128i t = __lsx_vadd_w(v, __lsx_vshuf4i_w(v, 0b01001110));
    t = __lsx_vadd_w(t, __lsx_vshuf4i_w(t, 0b10110001));
    return __lsx_vpickve2gr_w(t, 0);
}

// Overflow-safe int8 x int8 -> v4i32 accumulate for 16 signed bytes.
static inline __m128i dot16_i8_acc(__m128i acc, __m128i a, __m128i b) {
    const __m128i ev = __lsx_vmulwev_h_b(a, b);
    const __m128i od = __lsx_vmulwod_h_b(a, b);
    acc = __lsx_vadd_w(acc, __lsx_vaddwev_w_h(ev, od));
    acc = __lsx_vadd_w(acc, __lsx_vaddwod_w_h(ev, od));
    return acc;
}

static inline __m128i dot16_i8_small_pair(__m128i a, __m128i b) {
    const __m128i p = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(a, b), a, b);
    return __lsx_vhaddw_w_h(p, p);
}

// Build a 16-byte mask where byte j is 0xFF if bit (j + bit_off) of `bits32` is 1, else 0x00.
static inline __m128i bitmask16_to_bytes(uint32_t bits32, int bit_off, const __m128i byte_idx, const __m128i bit_pos) {
    const uint32_t b16 = (bits32 >> bit_off) & 0xFFFFu;
    const __m128i bvec = __lsx_vshuf_b(__lsx_vreplgr2vr_h((int) b16), __lsx_vreplgr2vr_h((int) b16), byte_idx);
    const __m128i masked = __lsx_vand_v(bvec, bit_pos);
    return __lsx_vslt_bu(__lsx_vreplgr2vr_b(0), masked);
}

void dot_q8_0_q8_0_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    assert(n % qk == 0);

    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i zero = __lsx_vreplgr2vr_w(0);
        const __m128i a0 = dot16_i8_acc(dot16_i8_acc(zero, __lsx_vld(x[ib + 0].qs, 0), __lsx_vld(y[ib + 0].qs, 0)),
                                        __lsx_vld(x[ib + 0].qs, 16), __lsx_vld(y[ib + 0].qs, 16));
        const __m128i a1 = dot16_i8_acc(dot16_i8_acc(zero, __lsx_vld(x[ib + 1].qs, 0), __lsx_vld(y[ib + 1].qs, 0)),
                                        __lsx_vld(x[ib + 1].qs, 16), __lsx_vld(y[ib + 1].qs, 16));
        const __m128i a2 = dot16_i8_acc(dot16_i8_acc(zero, __lsx_vld(x[ib + 2].qs, 0), __lsx_vld(y[ib + 2].qs, 0)),
                                        __lsx_vld(x[ib + 2].qs, 16), __lsx_vld(y[ib + 2].qs, 16));
        const __m128i a3 = dot16_i8_acc(dot16_i8_acc(zero, __lsx_vld(x[ib + 3].qs, 0), __lsx_vld(y[ib + 3].qs, 0)),
                                        __lsx_vld(x[ib + 3].qs, 16), __lsx_vld(y[ib + 3].qs, 16));
        const float d0 = fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d);
        const float d1 = fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d);
        const float d2 = fp16_to_fp32(x[ib + 2].d) * fp16_to_fp32(y[ib + 2].d);
        const float d3 = fp16_to_fp32(x[ib + 3].d) * fp16_to_fp32(y[ib + 3].d);
        sumf = (((sumf + hsum_i32(a0) * d0) + hsum_i32(a1) * d1) + hsum_i32(a2) * d2) + hsum_i32(a3) * d3;
    }
    for (; ib < nb; ++ib) {
        const __m128i x0 = __lsx_vld(x[ib].qs, 0);
        const __m128i x1 = __lsx_vld(x[ib].qs, 16);
        const __m128i y0 = __lsx_vld(y[ib].qs, 0);
        const __m128i y1 = __lsx_vld(y[ib].qs, 16);

        __m128i acc = __lsx_vreplgr2vr_w(0);
        acc = dot16_i8_acc(acc, x0, y0);
        acc = dot16_i8_acc(acc, x1, y1);
        sumf += hsum_i32(acc) * (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d));
    }
    *s = sumf;
}

void dot_q4_0_q8_0_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    assert(n % qk == 0);

    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);
    const __m128i bias = __lsx_vreplgr2vr_b(8);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        const __m128i a0 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vsub_b(__lsx_vand_v(q0, mask), bias), __lsx_vld(y[ib + 0].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vsub_b(__lsx_vsrli_b(q0, 4), bias), __lsx_vld(y[ib + 0].qs, 16)));
        const __m128i a1 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vsub_b(__lsx_vand_v(q1, mask), bias), __lsx_vld(y[ib + 1].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vsub_b(__lsx_vsrli_b(q1, 4), bias), __lsx_vld(y[ib + 1].qs, 16)));
        const __m128i a2 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vsub_b(__lsx_vand_v(q2, mask), bias), __lsx_vld(y[ib + 2].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vsub_b(__lsx_vsrli_b(q2, 4), bias), __lsx_vld(y[ib + 2].qs, 16)));
        const __m128i a3 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vsub_b(__lsx_vand_v(q3, mask), bias), __lsx_vld(y[ib + 3].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vsub_b(__lsx_vsrli_b(q3, 4), bias), __lsx_vld(y[ib + 3].qs, 16)));
        const float t0 = hsum_i32(a0) * fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d);
        const float t1 = hsum_i32(a1) * fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d);
        const float t2 = hsum_i32(a2) * fp16_to_fp32(x[ib + 2].d) * fp16_to_fp32(y[ib + 2].d);
        const float t3 = hsum_i32(a3) * fp16_to_fp32(x[ib + 3].d) * fp16_to_fp32(y[ib + 3].d);
        sumf = (((sumf + t0) + t1) + t2) + t3;
    }
    for (; ib < nb; ++ib) {
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m128i qlo = __lsx_vsub_b(__lsx_vand_v(q, mask), bias);
        const __m128i qhi = __lsx_vsub_b(__lsx_vsrli_b(q, 4), bias);
        const __m128i acc = __lsx_vadd_w(dot16_i8_small_pair(qlo, __lsx_vld(y[ib].qs, 0)),
                                         dot16_i8_small_pair(qhi, __lsx_vld(y[ib].qs, 16)));
        sumf += hsum_i32(acc) * fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d);
    }
    *s = sumf;
}

void dot_q4_1_q8_1_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_1;
    const int nb = n / qk;
    assert(n % qk == 0);

    const block_q4_1* STRATA_RESTRICT x = (const block_q4_1*) vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*) vy;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i a0 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vand_v(q0, mask), __lsx_vld(y[ib + 0].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vsrli_b(q0, 4), __lsx_vld(y[ib + 0].qs, 16)));
        const __m128i a1 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vand_v(q1, mask), __lsx_vld(y[ib + 1].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vsrli_b(q1, 4), __lsx_vld(y[ib + 1].qs, 16)));
        const float t0 = (fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d)) * hsum_i32(a0) + fp16_to_fp32(x[ib + 0].m) * fp16_to_fp32(y[ib + 0].s);
        const float t1 = (fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d)) * hsum_i32(a1) + fp16_to_fp32(x[ib + 1].m) * fp16_to_fp32(y[ib + 1].s);
        sumf = (sumf + t0) + t1;
    }
    for (; ib < nb; ++ib) {
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m128i acc = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vand_v(q, mask), __lsx_vld(y[ib].qs, 0)),
                                         dot16_i8_small_pair(__lsx_vsrli_b(q, 4), __lsx_vld(y[ib].qs, 16)));
        sumf += (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d)) * hsum_i32(acc) +
                fp16_to_fp32(x[ib].m) * fp16_to_fp32(y[ib].s);
    }
    *s = sumf;
}

void dot_q5_0_q8_0_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    assert(n % qk == 0);
    assert(qk == QK5_0);

    const block_q5_0* STRATA_RESTRICT x = (const block_q5_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);
    const __m128i bias = __lsx_vreplgr2vr_b(16);
    const __m128i bit16 = __lsx_vreplgr2vr_b(16);
    static const uint8_t k_byte_idx[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t k_bit_pos[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const __m128i byte_idx = __lsx_vld(k_byte_idx, 0);
    const __m128i bit_pos = __lsx_vld(k_bit_pos, 0);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        uint32_t qh0, qh1, qh2, qh3;
        std::memcpy(&qh0, x[ib + 0].qh, sizeof(qh0));
        std::memcpy(&qh1, x[ib + 1].qh, sizeof(qh1));
        std::memcpy(&qh2, x[ib + 2].qh, sizeof(qh2));
        std::memcpy(&qh3, x[ib + 3].qh, sizeof(qh3));
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        const __m128i a0 = __lsx_vadd_w(
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(q0, mask), __lsx_vand_v(bitmask16_to_bytes(qh0, 0, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 0].qs, 0)),
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(q0, 4), __lsx_vand_v(bitmask16_to_bytes(qh0, 16, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 0].qs, 16)));
        const __m128i a1 = __lsx_vadd_w(
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(q1, mask), __lsx_vand_v(bitmask16_to_bytes(qh1, 0, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 1].qs, 0)),
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(q1, 4), __lsx_vand_v(bitmask16_to_bytes(qh1, 16, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 1].qs, 16)));
        const __m128i a2 = __lsx_vadd_w(
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(q2, mask), __lsx_vand_v(bitmask16_to_bytes(qh2, 0, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 2].qs, 0)),
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(q2, 4), __lsx_vand_v(bitmask16_to_bytes(qh2, 16, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 2].qs, 16)));
        const __m128i a3 = __lsx_vadd_w(
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(q3, mask), __lsx_vand_v(bitmask16_to_bytes(qh3, 0, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 3].qs, 0)),
            dot16_i8_small_pair(__lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(q3, 4), __lsx_vand_v(bitmask16_to_bytes(qh3, 16, byte_idx, bit_pos), bit16)), bias), __lsx_vld(y[ib + 3].qs, 16)));
        const float t0 = (fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d)) * hsum_i32(a0);
        const float t1 = (fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d)) * hsum_i32(a1);
        const float t2 = (fp16_to_fp32(x[ib + 2].d) * fp16_to_fp32(y[ib + 2].d)) * hsum_i32(a2);
        const float t3 = (fp16_to_fp32(x[ib + 3].d) * fp16_to_fp32(y[ib + 3].d)) * hsum_i32(a3);
        sumf = (((sumf + t0) + t1) + t2) + t3;
    }
    for (; ib < nb; ++ib) {
        uint32_t qh = 0;
        std::memcpy(&qh, x[ib].qh, sizeof(qh));

        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m128i h0 = __lsx_vand_v(bitmask16_to_bytes(qh, 0, byte_idx, bit_pos), bit16);
        const __m128i h1 = __lsx_vand_v(bitmask16_to_bytes(qh, 16, byte_idx, bit_pos), bit16);

        const __m128i x0 = __lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(q, mask), h0), bias);
        const __m128i x1 = __lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(q, 4), h1), bias);

        const __m128i acc = __lsx_vadd_w(dot16_i8_small_pair(x0, __lsx_vld(y[ib].qs, 0)),
                                         dot16_i8_small_pair(x1, __lsx_vld(y[ib].qs, 16)));
        sumf += (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d)) * hsum_i32(acc);
    }
    *s = sumf;
}

void dot_q4_K_q8_K_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q4_K* STRATA_RESTRICT x = (const block_q4_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    static constexpr uint32_t kmask3 = 0x03030303u;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
        const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);

        const int16_t* bs = y[i].bsums;
        const int32_t sumi_mins =
            (bs[0] + bs[1]) * mins[0] + (bs[2] + bs[3]) * mins[1] +
            (bs[4] + bs[5]) * mins[2] + (bs[6] + bs[7]) * mins[3] +
            (bs[8] + bs[9]) * mins[4] + (bs[10] + bs[11]) * mins[5] +
            (bs[12] + bs[13]) * mins[6] + (bs[14] + bs[15]) * mins[7];

        const uint8_t* STRATA_RESTRICT q4 = x[i].qs;
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        __m128i sumi_v0 = __lsx_vreplgr2vr_w(0);
        __m128i sumi_v1 = sumi_v0;

        auto q4_step = [&](int j) {
            const __m128i q0 = __lsx_vld(q4 + j * 32, 0);
            const __m128i q1 = __lsx_vld(q4 + j * 32, 16);
            const int8_t* qp = q8 + j * 64;
            const __m128i acc_lo = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vand_v(q0, mask), __lsx_vld(qp, 0)),
                                                dot16_i8_small_pair(__lsx_vand_v(q1, mask), __lsx_vld(qp, 16)));
            const __m128i acc_hi = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vsrli_b(q0, 4), __lsx_vld(qp, 32)),
                                                dot16_i8_small_pair(__lsx_vsrli_b(q1, 4), __lsx_vld(qp, 48)));
            sumi_v0 = __lsx_vmadd_w(sumi_v0, acc_lo, __lsx_vreplgr2vr_w(scales[j * 2 + 0]));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, acc_hi, __lsx_vreplgr2vr_w(scales[j * 2 + 1]));
        };
        q4_step(0);
        q4_step(1);
        q4_step(2);
        q4_step(3);

        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf += d * hsum_i32(__lsx_vadd_w(sumi_v0, sumi_v1)) - dmin * sumi_mins;
    }

    *s = sumf;
}

void dot_q5_K_q8_K_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q5_K* STRATA_RESTRICT x = (const block_q5_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    static constexpr uint32_t kmask3 = 0x03030303u;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);
    const __m128i bit16 = __lsx_vreplgr2vr_b(16);
    const __m128i zero = __lsx_vreplgr2vr_b(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
        const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);

        const int16_t* bs = y[i].bsums;
        const int32_t sumi_mins =
            (bs[0] + bs[1]) * mins[0] + (bs[2] + bs[3]) * mins[1] +
            (bs[4] + bs[5]) * mins[2] + (bs[6] + bs[7]) * mins[3] +
            (bs[8] + bs[9]) * mins[4] + (bs[10] + bs[11]) * mins[5] +
            (bs[12] + bs[13]) * mins[6] + (bs[14] + bs[15]) * mins[7];

        const uint8_t* STRATA_RESTRICT q4 = x[i].qs;
        const __m128i h0 = __lsx_vld(x[i].qh, 0);
        const __m128i h1 = __lsx_vld(x[i].qh, 16);
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        __m128i sumi_v0 = __lsx_vreplgr2vr_w(0);
        __m128i sumi_v1 = sumi_v0;
        uint8_t m = 1;

        for (int j = 0; j < QK_K / 64; ++j) {
            const __m128i q0 = __lsx_vld(q4, 0);
            const __m128i q1 = __lsx_vld(q4, 16);

            const __m128i mlo = __lsx_vreplgr2vr_b(m);
            const __m128i hb0 = __lsx_vand_v(__lsx_vslt_bu(zero, __lsx_vand_v(h0, mlo)), bit16);
            const __m128i hb1 = __lsx_vand_v(__lsx_vslt_bu(zero, __lsx_vand_v(h1, mlo)), bit16);
            m <<= 1;

            const __m128i mhi = __lsx_vreplgr2vr_b(m);
            const __m128i hb2 = __lsx_vand_v(__lsx_vslt_bu(zero, __lsx_vand_v(h0, mhi)), bit16);
            const __m128i hb3 = __lsx_vand_v(__lsx_vslt_bu(zero, __lsx_vand_v(h1, mhi)), bit16);
            m <<= 1;

            const __m128i acc_lo = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vor_v(__lsx_vand_v(q0, mask), hb0), __lsx_vld(q8, 0)),
                                                dot16_i8_small_pair(__lsx_vor_v(__lsx_vand_v(q1, mask), hb1), __lsx_vld(q8, 16)));
            const __m128i acc_hi = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vor_v(__lsx_vsrli_b(q0, 4), hb2), __lsx_vld(q8, 32)),
                                                dot16_i8_small_pair(__lsx_vor_v(__lsx_vsrli_b(q1, 4), hb3), __lsx_vld(q8, 48)));

            sumi_v0 = __lsx_vmadd_w(sumi_v0, acc_lo, __lsx_vreplgr2vr_w(scales[j * 2 + 0]));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, acc_hi, __lsx_vreplgr2vr_w(scales[j * 2 + 1]));

            q4 += 32;
            q8 += 64;
        }

        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf += d * hsum_i32(__lsx_vadd_w(sumi_v0, sumi_v1)) - dmin * sumi_mins;
    }

    *s = sumf;
}

void dot_q6_K_q8_K_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q6_K* STRATA_RESTRICT x = (const block_q6_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m128i mask4 = __lsx_vreplgr2vr_b(0x0F);
    const __m128i mask2 = __lsx_vreplgr2vr_b(0x03);
    const __m128i bias32 = __lsx_vreplgr2vr_b(32);
    const __m128i zero = __lsx_vreplgr2vr_w(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* STRATA_RESTRICT ql = x[i].ql;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        const int8_t* STRATA_RESTRICT sc = x[i].scales;
        __m128i sumi_v0 = zero;
        __m128i sumi_v1 = zero;

        for (int j = 0; j < QK_K; j += 128) {
            const __m128i ql0 = __lsx_vld(ql, 0);
            const __m128i ql1 = __lsx_vld(ql, 16);
            const __m128i ql2 = __lsx_vld(ql, 32);
            const __m128i ql3 = __lsx_vld(ql, 48);
            const __m128i qh0 = __lsx_vld(qh, 0);
            const __m128i qh1 = __lsx_vld(qh, 16);

            const __m128i a0 = __lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(ql0, mask4), __lsx_vslli_b(__lsx_vand_v(qh0, mask2), 4)), bias32);
            const __m128i a1 = __lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(ql1, mask4), __lsx_vslli_b(__lsx_vand_v(qh1, mask2), 4)), bias32);
            const __m128i a2 = __lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(ql2, mask4), __lsx_vslli_b(__lsx_vand_v(__lsx_vsrli_b(qh0, 2), mask2), 4)), bias32);
            const __m128i a3 = __lsx_vsub_b(__lsx_vor_v(__lsx_vand_v(ql3, mask4), __lsx_vslli_b(__lsx_vand_v(__lsx_vsrli_b(qh1, 2), mask2), 4)), bias32);
            const __m128i a4 = __lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(ql0, 4), __lsx_vslli_b(__lsx_vand_v(__lsx_vsrli_b(qh0, 4), mask2), 4)), bias32);
            const __m128i a5 = __lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(ql1, 4), __lsx_vslli_b(__lsx_vand_v(__lsx_vsrli_b(qh1, 4), mask2), 4)), bias32);
            const __m128i a6 = __lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(ql2, 4), __lsx_vslli_b(__lsx_vand_v(__lsx_vsrli_b(qh0, 6), mask2), 4)), bias32);
            const __m128i a7 = __lsx_vsub_b(__lsx_vor_v(__lsx_vsrli_b(ql3, 4), __lsx_vslli_b(__lsx_vand_v(__lsx_vsrli_b(qh1, 6), mask2), 4)), bias32);

            sumi_v0 = __lsx_vmadd_w(sumi_v0, dot16_i8_small_pair(a0, __lsx_vld(q8, 0)), __lsx_vreplgr2vr_w(sc[0]));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, dot16_i8_small_pair(a1, __lsx_vld(q8, 16)), __lsx_vreplgr2vr_w(sc[1]));
            sumi_v0 = __lsx_vmadd_w(sumi_v0, dot16_i8_small_pair(a2, __lsx_vld(q8, 32)), __lsx_vreplgr2vr_w(sc[2]));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, dot16_i8_small_pair(a3, __lsx_vld(q8, 48)), __lsx_vreplgr2vr_w(sc[3]));
            sumi_v0 = __lsx_vmadd_w(sumi_v0, dot16_i8_small_pair(a4, __lsx_vld(q8, 64)), __lsx_vreplgr2vr_w(sc[4]));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, dot16_i8_small_pair(a5, __lsx_vld(q8, 80)), __lsx_vreplgr2vr_w(sc[5]));
            sumi_v0 = __lsx_vmadd_w(sumi_v0, dot16_i8_small_pair(a6, __lsx_vld(q8, 96)), __lsx_vreplgr2vr_w(sc[6]));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, dot16_i8_small_pair(a7, __lsx_vld(q8, 112)), __lsx_vreplgr2vr_w(sc[7]));

            ql += 64;
            qh += 32;
            q8 += 128;
            sc += 8;
        }

        sumf += fp16_to_fp32(x[i].d) * y[i].d * hsum_i32(__lsx_vadd_w(sumi_v0, sumi_v1));
    }

    *s = sumf;
}

void dot_q2_K_q8_K_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q2_K* STRATA_RESTRICT x = (const block_q2_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m128i mask2 = __lsx_vreplgr2vr_b(0x03);
    const __m128i zero = __lsx_vreplgr2vr_w(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* STRATA_RESTRICT q2 = x[i].qs;
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        const uint8_t* STRATA_RESTRICT sc = x[i].scales;

        int32_t summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        __m128i isum_v0 = zero;
        __m128i isum_v1 = zero;
        int is = 0;
        for (int k = 0; k < QK_K / 128; ++k) {
            const __m128i q0 = __lsx_vld(q2, 0);
            const __m128i q1 = __lsx_vld(q2, 16);

            isum_v0 = __lsx_vmadd_w(isum_v0, dot16_i8_small_pair(__lsx_vand_v(q0, mask2), __lsx_vld(q8, 0)), __lsx_vreplgr2vr_w(sc[is + 0] & 0xF));
            isum_v1 = __lsx_vmadd_w(isum_v1, dot16_i8_small_pair(__lsx_vand_v(q1, mask2), __lsx_vld(q8, 16)), __lsx_vreplgr2vr_w(sc[is + 1] & 0xF));
            isum_v0 = __lsx_vmadd_w(isum_v0, dot16_i8_small_pair(__lsx_vand_v(__lsx_vsrli_b(q0, 2), mask2), __lsx_vld(q8, 32)), __lsx_vreplgr2vr_w(sc[is + 2] & 0xF));
            isum_v1 = __lsx_vmadd_w(isum_v1, dot16_i8_small_pair(__lsx_vand_v(__lsx_vsrli_b(q1, 2), mask2), __lsx_vld(q8, 48)), __lsx_vreplgr2vr_w(sc[is + 3] & 0xF));
            isum_v0 = __lsx_vmadd_w(isum_v0, dot16_i8_small_pair(__lsx_vand_v(__lsx_vsrli_b(q0, 4), mask2), __lsx_vld(q8, 64)), __lsx_vreplgr2vr_w(sc[is + 4] & 0xF));
            isum_v1 = __lsx_vmadd_w(isum_v1, dot16_i8_small_pair(__lsx_vand_v(__lsx_vsrli_b(q1, 4), mask2), __lsx_vld(q8, 80)), __lsx_vreplgr2vr_w(sc[is + 5] & 0xF));
            isum_v0 = __lsx_vmadd_w(isum_v0, dot16_i8_small_pair(__lsx_vsrli_b(q0, 6), __lsx_vld(q8, 96)), __lsx_vreplgr2vr_w(sc[is + 6] & 0xF));
            isum_v1 = __lsx_vmadd_w(isum_v1, dot16_i8_small_pair(__lsx_vsrli_b(q1, 6), __lsx_vld(q8, 112)), __lsx_vreplgr2vr_w(sc[is + 7] & 0xF));

            is += 8;
            q2 += 32;
            q8 += 128;
        }

        const float dall = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);
        sumf += dall * hsum_i32(__lsx_vadd_w(isum_v0, isum_v1)) - dmin * summs;
    }

    *s = sumf;
}

void dot_q3_K_q8_K_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q3_K* STRATA_RESTRICT x = (const block_q3_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x03030303u;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;

    const __m128i mask2 = __lsx_vreplgr2vr_b(0x03);
    const __m128i four = __lsx_vreplgr2vr_b(4);
    const __m128i zero_b = __lsx_vreplgr2vr_b(0);
    const __m128i zero_w = __lsx_vreplgr2vr_w(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        uint32_t auxs[4];
        std::memcpy(auxs, x[i].scales, 12);
        const uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(auxs);

        const uint8_t* STRATA_RESTRICT q3 = x[i].qs;
        const __m128i hm0 = __lsx_vld(x[i].hmask, 0);
        const __m128i hm1 = __lsx_vld(x[i].hmask, 16);
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;

        __m128i sumi_v0 = zero_w;
        __m128i sumi_v1 = zero_w;
        int is = 0;
        uint8_t m = 1;
        for (int k = 0; k < QK_K / 128; ++k) {
            const __m128i q0 = __lsx_vld(q3, 0);
            const __m128i q1 = __lsx_vld(q3, 16);

            auto q3_step = [&](auto shift_c) {
                constexpr int shift = shift_c;
                const __m128i mv = __lsx_vreplgr2vr_b(m);
                const __m128i sub0 = __lsx_vand_v(__lsx_vseq_b(__lsx_vand_v(hm0, mv), zero_b), four);
                const __m128i sub1 = __lsx_vand_v(__lsx_vseq_b(__lsx_vand_v(hm1, mv), zero_b), four);

                const __m128i w0 = __lsx_vsub_b(__lsx_vand_v(__lsx_vsrli_b(q0, shift), mask2), sub0);
                const __m128i w1 = __lsx_vsub_b(__lsx_vand_v(__lsx_vsrli_b(q1, shift), mask2), sub1);

                sumi_v0 = __lsx_vmadd_w(sumi_v0, dot16_i8_small_pair(w0, __lsx_vld(q8, 0)), __lsx_vreplgr2vr_w(scales[is + 0] - 32));
                sumi_v1 = __lsx_vmadd_w(sumi_v1, dot16_i8_small_pair(w1, __lsx_vld(q8, 16)), __lsx_vreplgr2vr_w(scales[is + 1] - 32));

                m <<= 1;
                is += 2;
                q8 += 32;
            };
            q3_step(std::integral_constant<int, 0>{});
            q3_step(std::integral_constant<int, 2>{});
            q3_step(std::integral_constant<int, 4>{});
            q3_step(std::integral_constant<int, 6>{});
            q3 += 32;
        }

        sumf += (fp16_to_fp32(x[i].d) * y[i].d) * hsum_i32(__lsx_vadd_w(sumi_v0, sumi_v1));
    }

    *s = sumf;
}

void dot_iq4_nl_q8_0_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl* STRATA_RESTRICT x = (const block_iq4_nl*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const int nb = n / QK4_NL;

    const __m128i lut = __lsx_vld(kvalues_iq4nl, 0);
    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        // max |kvalues_iq4nl| = 127 => 127*128*2 = 32512 <= 32767 (int16 pairwise sum never overflows)
        const __m128i a0 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q0, mask)), __lsx_vld(y[ib + 0].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q0, 4)), __lsx_vld(y[ib + 0].qs, 16)));
        const __m128i a1 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q1, mask)), __lsx_vld(y[ib + 1].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q1, 4)), __lsx_vld(y[ib + 1].qs, 16)));
        const __m128i a2 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q2, mask)), __lsx_vld(y[ib + 2].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q2, 4)), __lsx_vld(y[ib + 2].qs, 16)));
        const __m128i a3 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q3, mask)), __lsx_vld(y[ib + 3].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q3, 4)), __lsx_vld(y[ib + 3].qs, 16)));
        const float d0 = fp16_to_fp32(y[ib + 0].d) * fp16_to_fp32(x[ib + 0].d);
        const float d1 = fp16_to_fp32(y[ib + 1].d) * fp16_to_fp32(x[ib + 1].d);
        const float d2 = fp16_to_fp32(y[ib + 2].d) * fp16_to_fp32(x[ib + 2].d);
        const float d3 = fp16_to_fp32(y[ib + 3].d) * fp16_to_fp32(x[ib + 3].d);
        sumf = (((sumf + d0 * hsum_i32(a0)) + d1 * hsum_i32(a1)) + d2 * hsum_i32(a2)) + d3 * hsum_i32(a3);
    }
    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32(y[ib].d) * fp16_to_fp32(x[ib].d);
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m128i acc = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q, mask)), __lsx_vld(y[ib].qs, 0)),
                                         dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q, 4)), __lsx_vld(y[ib].qs, 16)));
        sumf += d * hsum_i32(acc);
    }
    *s = sumf;
}

void dot_mxfp4_q8_0_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const int nb = n / QK_MXFP4;

    const __m128i lut = __lsx_vld(kvalues_mxfp4, 0);
    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        const __m128i a0 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q0, mask)), __lsx_vld(y[ib + 0].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q0, 4)), __lsx_vld(y[ib + 0].qs, 16)));
        const __m128i a1 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q1, mask)), __lsx_vld(y[ib + 1].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q1, 4)), __lsx_vld(y[ib + 1].qs, 16)));
        const __m128i a2 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q2, mask)), __lsx_vld(y[ib + 2].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q2, 4)), __lsx_vld(y[ib + 2].qs, 16)));
        const __m128i a3 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q3, mask)), __lsx_vld(y[ib + 3].qs, 0)),
                                        dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q3, 4)), __lsx_vld(y[ib + 3].qs, 16)));
        const float d0 = fp16_to_fp32(y[ib + 0].d) * e8m0_to_fp32_half(x[ib + 0].e);
        const float d1 = fp16_to_fp32(y[ib + 1].d) * e8m0_to_fp32_half(x[ib + 1].e);
        const float d2 = fp16_to_fp32(y[ib + 2].d) * e8m0_to_fp32_half(x[ib + 2].e);
        const float d3 = fp16_to_fp32(y[ib + 3].d) * e8m0_to_fp32_half(x[ib + 3].e);
        sumf = (((sumf + d0 * hsum_i32(a0)) + d1 * hsum_i32(a1)) + d2 * hsum_i32(a2)) + d3 * hsum_i32(a3);
    }
    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32(y[ib].d) * e8m0_to_fp32_half(x[ib].e);
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m128i acc = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q, mask)), __lsx_vld(y[ib].qs, 0)),
                                         dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q, 4)), __lsx_vld(y[ib].qs, 16)));
        sumf += d * hsum_i32(acc);
    }
    *s = sumf;
}

void dot_iq4_xs_q8_K_lsx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m128i lut = __lsx_vld(kvalues_iq4nl, 0);
    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = fp16_to_fp32(x[ibl].d) * y[ibl].d;
        const uint16_t h = x[ibl].scales_h;
        const uint8_t* STRATA_RESTRICT qs = x[ibl].qs;
        const int8_t* STRATA_RESTRICT q8 = y[ibl].qs;
        __m128i sumi_v0 = __lsx_vreplgr2vr_w(0);
        __m128i sumi_v1 = sumi_v0;

        auto iq4xs_pair = [&](int p, int hsh) {
            const uint8_t sl = x[ibl].scales_l[p];
            const int ls1 = (int) ((sl & 0xF) | (((h >> hsh) << 4) & 0x30)) - 32;
            const int ls2 = (int) ((sl >> 4) | (((h >> hsh) << 2) & 0x30)) - 32;
            const __m128i q0 = __lsx_vld(qs + p * 32, 0);
            const __m128i q1 = __lsx_vld(qs + p * 32, 16);
            const int8_t* qp = q8 + p * 64;
            const __m128i a0 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q0, mask)), __lsx_vld(qp, 0)),
                                            dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q0, 4)), __lsx_vld(qp, 16)));
            const __m128i a1 = __lsx_vadd_w(dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vand_v(q1, mask)), __lsx_vld(qp, 32)),
                                            dot16_i8_small_pair(__lsx_vshuf_b(lut, lut, __lsx_vsrli_b(q1, 4)), __lsx_vld(qp, 48)));
            sumi_v0 = __lsx_vmadd_w(sumi_v0, a0, __lsx_vreplgr2vr_w(ls1));
            sumi_v1 = __lsx_vmadd_w(sumi_v1, a1, __lsx_vreplgr2vr_w(ls2));
        };
        iq4xs_pair(0, 0);
        iq4xs_pair(1, 4);
        iq4xs_pair(2, 8);
        iq4xs_pair(3, 12);
        sumf += d4d8 * hsum_i32(__lsx_vadd_w(sumi_v0, sumi_v1));
    }
    *s = sumf;
}

}  // namespace lsx

DotTable lsx_dot_table() noexcept {
    static const DotKernel k[] = {
        {lsx::dot_q8_0_q8_0_lsx, Type::Q8_0, Type::Q8_0, Arith::Generic, Isa::Lsx, "lsx_q8_0_q8_0"},
        {lsx::dot_q4_0_q8_0_lsx, Type::Q4_0, Type::Q8_0, Arith::Generic, Isa::Lsx, "lsx_q4_0_q8_0"},
        {lsx::dot_q4_1_q8_1_lsx, Type::Q4_1, Type::Q8_1, Arith::Generic, Isa::Lsx, "lsx_q4_1_q8_1"},
        {lsx::dot_q5_0_q8_0_lsx, Type::Q5_0, Type::Q8_0, Arith::Generic, Isa::Lsx, "lsx_q5_0_q8_0"},
        {lsx::dot_iq4_nl_q8_0_lsx, Type::IQ4_NL, Type::Q8_0, Arith::Generic, Isa::Lsx, "lsx_iq4_nl_q8_0"},
        {lsx::dot_mxfp4_q8_0_lsx, Type::MXFP4, Type::Q8_0, Arith::Generic, Isa::Lsx, "lsx_mxfp4_q8_0"},
        {lsx::dot_iq4_xs_q8_K_lsx, Type::IQ4_XS, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_iq4_xs_q8_K"},
        {lsx::dot_q2_K_q8_K_lsx, Type::Q2_K, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_q2_K_q8_K"},
        {lsx::dot_q3_K_q8_K_lsx, Type::Q3_K, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_q3_K_q8_K"},
        {lsx::dot_q4_K_q8_K_lsx, Type::Q4_K, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_q4_K_q8_K"},
        {lsx::dot_q5_K_q8_K_lsx, Type::Q5_K, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_q5_K_q8_K"},
        {lsx::dot_q6_K_q8_K_lsx, Type::Q6_K, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_q6_K_q8_K"},
    };
    return {k, (int) (sizeof k / sizeof k[0])};
}

}  // namespace strata::quant
