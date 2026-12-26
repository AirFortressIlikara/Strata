// src/quant/loongarch/dot_lasx.cpp - LoongArch64 256-bit LASX dot products (Arith::Generic, Isa::Lasx).
// Covers q8_0, q4_0, q4_1, q5_0, iq4_nl, mxfp4, iq4_xs, q2_K, q3_K, q4_K, q5_K, and q6_K using exact integer accumulation and block-order float sums.
#include <lasxintrin.h>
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
namespace lasx {

static inline __m256i combine128(__m128i lo, __m128i hi) {
    // Combine two 128-bit LSX registers into one 256-bit LASX register in-register
    // (avoiding stack store-to-load forwarding stalls).
    __m256i vlo, vhi;
    __asm__("" : "=f"(vlo) : "0"(lo));
    __asm__("" : "=f"(vhi) : "0"(hi));
    return __lasx_xvpermi_q(vhi, vlo, 0x20);
}

static inline __m256i dup16(const void* ptr) {
    const __m128i v = __lsx_vld(ptr, 0);
    return combine128(v, v);
}

static inline void hsum_lanes_i32(__m256i v, int32_t* out_lo, int32_t* out_hi) {
    __m256i t = __lasx_xvadd_w(v, __lasx_xvshuf4i_w(v, 0b01001110));
    t = __lasx_xvadd_w(t, __lasx_xvshuf4i_w(t, 0b10110001));
    *out_lo = __lasx_xvpickve2gr_w(t, 0);
    *out_hi = __lasx_xvpickve2gr_w(t, 4);
}

static inline int32_t hsum_i32(__m256i v) {
    int32_t lo, hi;
    hsum_lanes_i32(v, &lo, &hi);
    return lo + hi;
}

// Overflow-safe int8 x int8 -> v8i32 accumulate for 32 signed bytes.
static inline __m256i dot32_i8_acc(__m256i acc, __m256i a, __m256i b) {
    const __m256i ev = __lasx_xvmulwev_h_b(a, b);
    const __m256i od = __lasx_xvmulwod_h_b(a, b);
    acc = __lasx_xvadd_w(acc, __lasx_xvaddwev_w_h(ev, od));
    acc = __lasx_xvadd_w(acc, __lasx_xvaddwod_w_h(ev, od));
    return acc;
}

// Fast int8 x int8 -> v8i32 accumulate when max |a[i]| <= 32 (pairwise sum <= 8192 << 32767).
static inline __m256i dot32_i8_small_acc(__m256i acc, __m256i a, __m256i b) {
    const __m256i p = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(a, b), a, b);
    acc = __lasx_xvadd_w(acc, __lasx_xvhaddw_w_h(p, p));
    return acc;
}

// Build a 32-byte mask where byte j is 0xFF if bit j of `bits32` is 1, else 0x00.
static inline __m256i bitmask32_to_bytes(uint32_t bits32, const __m256i byte_idx, const __m256i bit_pos) {
    const __m256i bvec = combine128(__lsx_vreplgr2vr_h((int) (bits32 & 0xFFFFu)),
                                    __lsx_vreplgr2vr_h((int) ((bits32 >> 16) & 0xFFFFu)));
    const __m256i shuf = __lasx_xvshuf_b(bvec, bvec, byte_idx);
    const __m256i masked = __lasx_xvand_v(shuf, bit_pos);
    return __lasx_xvslt_bu(__lasx_xvreplgr2vr_b(0), masked);
}

static inline __m256i dot32_i8_small_pair(__m256i a, __m256i b) {
    const __m256i p = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(a, b), a, b);
    return __lasx_xvhaddw_w_h(p, p);
}

static inline __m256i scale_lanes_i32(int32_t s_lo, int32_t s_hi) {
    return combine128(__lsx_vreplgr2vr_w(s_lo), __lsx_vreplgr2vr_w(s_hi));
}

void dot_q8_0_q8_0_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    assert(n % qk == 0);

    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const __m256i zero = __lasx_xvreplgr2vr_w(0);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m256i a0 = dot32_i8_acc(zero, __lasx_xvld(x[ib + 0].qs, 0), __lasx_xvld(y[ib + 0].qs, 0));
        const __m256i a1 = dot32_i8_acc(zero, __lasx_xvld(x[ib + 1].qs, 0), __lasx_xvld(y[ib + 1].qs, 0));
        const __m256i a2 = dot32_i8_acc(zero, __lasx_xvld(x[ib + 2].qs, 0), __lasx_xvld(y[ib + 2].qs, 0));
        const __m256i a3 = dot32_i8_acc(zero, __lasx_xvld(x[ib + 3].qs, 0), __lasx_xvld(y[ib + 3].qs, 0));
        const float d0 = fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d);
        const float d1 = fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d);
        const float d2 = fp16_to_fp32(x[ib + 2].d) * fp16_to_fp32(y[ib + 2].d);
        const float d3 = fp16_to_fp32(x[ib + 3].d) * fp16_to_fp32(y[ib + 3].d);
        sumf = (((sumf + hsum_i32(a0) * d0) + hsum_i32(a1) * d1) + hsum_i32(a2) * d2) + hsum_i32(a3) * d3;
    }
    for (; ib < nb; ++ib) {
        const __m256i acc = dot32_i8_acc(zero, __lasx_xvld(x[ib].qs, 0), __lasx_xvld(y[ib].qs, 0));
        sumf += hsum_i32(acc) * (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d));
    }
    *s = sumf;
}

void dot_q4_0_q8_0_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    assert(n % qk == 0);

    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);
    const __m256i bias = __lasx_xvreplgr2vr_b(8);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        const __m256i a0 = dot32_i8_small_pair(__lasx_xvsub_b(combine128(__lsx_vand_v(q0, mask), __lsx_vsrli_b(q0, 4)), bias), __lasx_xvld(y[ib + 0].qs, 0));
        const __m256i a1 = dot32_i8_small_pair(__lasx_xvsub_b(combine128(__lsx_vand_v(q1, mask), __lsx_vsrli_b(q1, 4)), bias), __lasx_xvld(y[ib + 1].qs, 0));
        const __m256i a2 = dot32_i8_small_pair(__lasx_xvsub_b(combine128(__lsx_vand_v(q2, mask), __lsx_vsrli_b(q2, 4)), bias), __lasx_xvld(y[ib + 2].qs, 0));
        const __m256i a3 = dot32_i8_small_pair(__lasx_xvsub_b(combine128(__lsx_vand_v(q3, mask), __lsx_vsrli_b(q3, 4)), bias), __lasx_xvld(y[ib + 3].qs, 0));
        const float t0 = hsum_i32(a0) * fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d);
        const float t1 = hsum_i32(a1) * fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d);
        const float t2 = hsum_i32(a2) * fp16_to_fp32(x[ib + 2].d) * fp16_to_fp32(y[ib + 2].d);
        const float t3 = hsum_i32(a3) * fp16_to_fp32(x[ib + 3].d) * fp16_to_fp32(y[ib + 3].d);
        sumf = (((sumf + t0) + t1) + t2) + t3;
    }
    for (; ib < nb; ++ib) {
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m256i qvec = __lasx_xvsub_b(combine128(__lsx_vand_v(q, mask), __lsx_vsrli_b(q, 4)), bias);
        const __m256i acc = dot32_i8_small_pair(qvec, __lasx_xvld(y[ib].qs, 0));
        sumf += hsum_i32(acc) * fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d);
    }
    *s = sumf;
}

void dot_q4_1_q8_1_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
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
        const __m256i a0 = dot32_i8_small_pair(combine128(__lsx_vand_v(q0, mask), __lsx_vsrli_b(q0, 4)), __lasx_xvld(y[ib + 0].qs, 0));
        const __m256i a1 = dot32_i8_small_pair(combine128(__lsx_vand_v(q1, mask), __lsx_vsrli_b(q1, 4)), __lasx_xvld(y[ib + 1].qs, 0));
        const float t0 = (fp16_to_fp32(x[ib + 0].d) * fp16_to_fp32(y[ib + 0].d)) * hsum_i32(a0) + fp16_to_fp32(x[ib + 0].m) * fp16_to_fp32(y[ib + 0].s);
        const float t1 = (fp16_to_fp32(x[ib + 1].d) * fp16_to_fp32(y[ib + 1].d)) * hsum_i32(a1) + fp16_to_fp32(x[ib + 1].m) * fp16_to_fp32(y[ib + 1].s);
        sumf = (sumf + t0) + t1;
    }
    for (; ib < nb; ++ib) {
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m256i qvec = combine128(__lsx_vand_v(q, mask), __lsx_vsrli_b(q, 4));
        const __m256i acc = dot32_i8_small_pair(qvec, __lasx_xvld(y[ib].qs, 0));
        sumf += (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d)) * hsum_i32(acc) +
                fp16_to_fp32(x[ib].m) * fp16_to_fp32(y[ib].s);
    }
    *s = sumf;
}

void dot_q5_0_q8_0_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    assert(n % qk == 0);
    assert(qk == QK5_0);

    const block_q5_0* STRATA_RESTRICT x = (const block_q5_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);
    const __m256i bias = __lasx_xvreplgr2vr_b(16);
    const __m256i bit16 = __lasx_xvreplgr2vr_b(16);
    static const uint8_t k_byte_idx[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t k_bit_pos[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const __m256i byte_idx = dup16(k_byte_idx);
    const __m256i bit_pos = dup16(k_bit_pos);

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
        const __m256i x0 = __lasx_xvsub_b(__lasx_xvor_v(combine128(__lsx_vand_v(q0, mask), __lsx_vsrli_b(q0, 4)), __lasx_xvand_v(bitmask32_to_bytes(qh0, byte_idx, bit_pos), bit16)), bias);
        const __m256i x1 = __lasx_xvsub_b(__lasx_xvor_v(combine128(__lsx_vand_v(q1, mask), __lsx_vsrli_b(q1, 4)), __lasx_xvand_v(bitmask32_to_bytes(qh1, byte_idx, bit_pos), bit16)), bias);
        const __m256i x2 = __lasx_xvsub_b(__lasx_xvor_v(combine128(__lsx_vand_v(q2, mask), __lsx_vsrli_b(q2, 4)), __lasx_xvand_v(bitmask32_to_bytes(qh2, byte_idx, bit_pos), bit16)), bias);
        const __m256i x3 = __lasx_xvsub_b(__lasx_xvor_v(combine128(__lsx_vand_v(q3, mask), __lsx_vsrli_b(q3, 4)), __lasx_xvand_v(bitmask32_to_bytes(qh3, byte_idx, bit_pos), bit16)), bias);
        const __m256i a0 = dot32_i8_small_pair(x0, __lasx_xvld(y[ib + 0].qs, 0));
        const __m256i a1 = dot32_i8_small_pair(x1, __lasx_xvld(y[ib + 1].qs, 0));
        const __m256i a2 = dot32_i8_small_pair(x2, __lasx_xvld(y[ib + 2].qs, 0));
        const __m256i a3 = dot32_i8_small_pair(x3, __lasx_xvld(y[ib + 3].qs, 0));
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
        const __m256i qvec = combine128(__lsx_vand_v(q, mask), __lsx_vsrli_b(q, 4));
        const __m256i h = __lasx_xvand_v(bitmask32_to_bytes(qh, byte_idx, bit_pos), bit16);
        const __m256i xv = __lasx_xvsub_b(__lasx_xvor_v(qvec, h), bias);
        const __m256i acc = dot32_i8_small_pair(xv, __lasx_xvld(y[ib].qs, 0));
        sumf += (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d)) * hsum_i32(acc);
    }
    *s = sumf;
}

void dot_q4_K_q8_K_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q4_K* STRATA_RESTRICT x = (const block_q4_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    static constexpr uint32_t kmask3 = 0x03030303u;

    const __m256i mask = __lasx_xvreplgr2vr_b(0x0F);
    const __m256i zero = __lasx_xvreplgr2vr_w(0);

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
        __m256i sumi_v0 = zero;
        __m256i sumi_v1 = zero;

        const __m256i q0 = __lasx_xvld(q4, 0);
        const __m256i q1 = __lasx_xvld(q4, 32);
        const __m256i q2 = __lasx_xvld(q4, 64);
        const __m256i q3 = __lasx_xvld(q4, 96);

        sumi_v0 = __lasx_xvmadd_w(sumi_v0, dot32_i8_small_pair(__lasx_xvand_v(q0, mask), __lasx_xvld(q8, 0)), __lasx_xvreplgr2vr_w(scales[0]));
        sumi_v1 = __lasx_xvmadd_w(sumi_v1, dot32_i8_small_pair(__lasx_xvsrli_b(q0, 4), __lasx_xvld(q8, 32)), __lasx_xvreplgr2vr_w(scales[1]));
        sumi_v0 = __lasx_xvmadd_w(sumi_v0, dot32_i8_small_pair(__lasx_xvand_v(q1, mask), __lasx_xvld(q8, 64)), __lasx_xvreplgr2vr_w(scales[2]));
        sumi_v1 = __lasx_xvmadd_w(sumi_v1, dot32_i8_small_pair(__lasx_xvsrli_b(q1, 4), __lasx_xvld(q8, 96)), __lasx_xvreplgr2vr_w(scales[3]));
        sumi_v0 = __lasx_xvmadd_w(sumi_v0, dot32_i8_small_pair(__lasx_xvand_v(q2, mask), __lasx_xvld(q8, 128)), __lasx_xvreplgr2vr_w(scales[4]));
        sumi_v1 = __lasx_xvmadd_w(sumi_v1, dot32_i8_small_pair(__lasx_xvsrli_b(q2, 4), __lasx_xvld(q8, 160)), __lasx_xvreplgr2vr_w(scales[5]));
        sumi_v0 = __lasx_xvmadd_w(sumi_v0, dot32_i8_small_pair(__lasx_xvand_v(q3, mask), __lasx_xvld(q8, 192)), __lasx_xvreplgr2vr_w(scales[6]));
        sumi_v1 = __lasx_xvmadd_w(sumi_v1, dot32_i8_small_pair(__lasx_xvsrli_b(q3, 4), __lasx_xvld(q8, 224)), __lasx_xvreplgr2vr_w(scales[7]));

        const int32_t sumi_scales = hsum_i32(__lasx_xvadd_w(sumi_v0, sumi_v1));
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf += d * sumi_scales - dmin * sumi_mins;
    }

    *s = sumf;
}

void dot_q5_K_q8_K_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q5_K* STRATA_RESTRICT x = (const block_q5_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    static constexpr uint32_t kmask3 = 0x03030303u;

    const __m256i mask = __lasx_xvreplgr2vr_b(0x0F);
    const __m256i bit16 = __lasx_xvreplgr2vr_b(16);
    const __m256i zero_b = __lasx_xvreplgr2vr_b(0);
    const __m256i zero_w = __lasx_xvreplgr2vr_w(0);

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
        const __m256i h = __lasx_xvld(x[i].qh, 0);
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        __m256i sumi_v0 = zero_w;
        __m256i sumi_v1 = zero_w;

        auto q5_step = [&](int j, uint8_t mlo_b, uint8_t mhi_b) {
            const __m256i q = __lasx_xvld(q4 + j * 32, 0);
            const __m256i hb0 = __lasx_xvand_v(__lasx_xvslt_bu(zero_b, __lasx_xvand_v(h, __lasx_xvreplgr2vr_b(mlo_b))), bit16);
            const __m256i hb1 = __lasx_xvand_v(__lasx_xvslt_bu(zero_b, __lasx_xvand_v(h, __lasx_xvreplgr2vr_b(mhi_b))), bit16);
            const __m256i acc_lo = dot32_i8_small_pair(__lasx_xvor_v(__lasx_xvand_v(q, mask), hb0), __lasx_xvld(q8 + j * 64, 0));
            const __m256i acc_hi = dot32_i8_small_pair(__lasx_xvor_v(__lasx_xvsrli_b(q, 4), hb1), __lasx_xvld(q8 + j * 64 + 32, 0));
            sumi_v0 = __lasx_xvmadd_w(sumi_v0, acc_lo, __lasx_xvreplgr2vr_w(scales[j * 2 + 0]));
            sumi_v1 = __lasx_xvmadd_w(sumi_v1, acc_hi, __lasx_xvreplgr2vr_w(scales[j * 2 + 1]));
        };
        q5_step(0, 1, 2);
        q5_step(1, 4, 8);
        q5_step(2, 16, 32);
        q5_step(3, 64, 128);

        const int32_t sumi_scales = hsum_i32(__lasx_xvadd_w(sumi_v0, sumi_v1));
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf += d * sumi_scales - dmin * sumi_mins;
    }

    *s = sumf;
}

void dot_q6_K_q8_K_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q6_K* STRATA_RESTRICT x = (const block_q6_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m256i mask4 = __lasx_xvreplgr2vr_b(0x0F);
    const __m256i mask2 = __lasx_xvreplgr2vr_b(0x03);
    const __m256i bias32 = __lasx_xvreplgr2vr_b(32);
    const __m256i zero = __lasx_xvreplgr2vr_w(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* STRATA_RESTRICT ql = x[i].ql;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        const int8_t* STRATA_RESTRICT sc = x[i].scales;
        __m256i sumi_v = zero;

        for (int j = 0; j < QK_K; j += 128) {
            const __m256i ql0 = __lasx_xvld(ql, 0);
            const __m256i ql1 = __lasx_xvld(ql, 32);
            const __m256i qh0 = __lasx_xvld(qh, 0);

            const __m256i a0 = __lasx_xvsub_b(__lasx_xvor_v(__lasx_xvand_v(ql0, mask4), __lasx_xvslli_b(__lasx_xvand_v(qh0, mask2), 4)), bias32);
            const __m256i a1 = __lasx_xvsub_b(__lasx_xvor_v(__lasx_xvand_v(ql1, mask4), __lasx_xvslli_b(__lasx_xvand_v(__lasx_xvsrli_b(qh0, 2), mask2), 4)), bias32);
            const __m256i a2 = __lasx_xvsub_b(__lasx_xvor_v(__lasx_xvsrli_b(ql0, 4), __lasx_xvslli_b(__lasx_xvand_v(__lasx_xvsrli_b(qh0, 4), mask2), 4)), bias32);
            const __m256i a3 = __lasx_xvsub_b(__lasx_xvor_v(__lasx_xvsrli_b(ql1, 4), __lasx_xvslli_b(__lasx_xvand_v(__lasx_xvsrli_b(qh0, 6), mask2), 4)), bias32);

            sumi_v = __lasx_xvmadd_w(sumi_v, dot32_i8_small_pair(a0, __lasx_xvld(q8, 0)), scale_lanes_i32(sc[0], sc[1]));
            sumi_v = __lasx_xvmadd_w(sumi_v, dot32_i8_small_pair(a1, __lasx_xvld(q8, 32)), scale_lanes_i32(sc[2], sc[3]));
            sumi_v = __lasx_xvmadd_w(sumi_v, dot32_i8_small_pair(a2, __lasx_xvld(q8, 64)), scale_lanes_i32(sc[4], sc[5]));
            sumi_v = __lasx_xvmadd_w(sumi_v, dot32_i8_small_pair(a3, __lasx_xvld(q8, 96)), scale_lanes_i32(sc[6], sc[7]));

            ql += 64;
            qh += 32;
            q8 += 128;
            sc += 8;
        }

        sumf += fp16_to_fp32(x[i].d) * y[i].d * hsum_i32(sumi_v);
    }

    *s = sumf;
}

void dot_q2_K_q8_K_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q2_K* STRATA_RESTRICT x = (const block_q2_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m256i mask2 = __lasx_xvreplgr2vr_b(0x03);
    const __m256i zero = __lasx_xvreplgr2vr_w(0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* STRATA_RESTRICT q2 = x[i].qs;
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;
        const uint8_t* STRATA_RESTRICT sc = x[i].scales;

        int32_t summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        __m256i isum_v = zero;
        int is = 0;
        for (int k = 0; k < QK_K / 128; ++k) {
            const __m256i q = __lasx_xvld(q2, 0);

            isum_v = __lasx_xvmadd_w(isum_v, dot32_i8_small_pair(__lasx_xvand_v(q, mask2), __lasx_xvld(q8, 0)),
                                     scale_lanes_i32(sc[is + 0] & 0xF, sc[is + 1] & 0xF));
            isum_v = __lasx_xvmadd_w(isum_v, dot32_i8_small_pair(__lasx_xvand_v(__lasx_xvsrli_b(q, 2), mask2), __lasx_xvld(q8, 32)),
                                     scale_lanes_i32(sc[is + 2] & 0xF, sc[is + 3] & 0xF));
            isum_v = __lasx_xvmadd_w(isum_v, dot32_i8_small_pair(__lasx_xvand_v(__lasx_xvsrli_b(q, 4), mask2), __lasx_xvld(q8, 64)),
                                     scale_lanes_i32(sc[is + 4] & 0xF, sc[is + 5] & 0xF));
            isum_v = __lasx_xvmadd_w(isum_v, dot32_i8_small_pair(__lasx_xvsrli_b(q, 6), __lasx_xvld(q8, 96)),
                                     scale_lanes_i32(sc[is + 6] & 0xF, sc[is + 7] & 0xF));

            is += 8;
            q2 += 32;
            q8 += 128;
        }

        const float dall = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);
        sumf += dall * hsum_i32(isum_v) - dmin * summs;
    }

    *s = sumf;
}

void dot_q3_K_q8_K_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q3_K* STRATA_RESTRICT x = (const block_q3_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x03030303u;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;

    const __m256i mask2 = __lasx_xvreplgr2vr_b(0x03);
    const __m256i four = __lasx_xvreplgr2vr_b(4);
    const __m256i zero_b = __lasx_xvreplgr2vr_b(0);
    const __m256i zero_w = __lasx_xvreplgr2vr_w(0);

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
        const __m256i hm = __lasx_xvld(x[i].hmask, 0);
        const int8_t* STRATA_RESTRICT q8 = y[i].qs;

        __m256i sumi_v = zero_w;
        int is = 0;
        uint8_t m = 1;
        for (int k = 0; k < QK_K / 128; ++k) {
            const __m256i q = __lasx_xvld(q3, 0);

            auto q3_step = [&](auto shift_c) {
                constexpr int shift = shift_c;
                const __m256i mv = __lasx_xvreplgr2vr_b(m);
                const __m256i sub = __lasx_xvand_v(__lasx_xvseq_b(__lasx_xvand_v(hm, mv), zero_b), four);
                const __m256i w = __lasx_xvsub_b(__lasx_xvand_v(__lasx_xvsrli_b(q, shift), mask2), sub);

                sumi_v = __lasx_xvmadd_w(sumi_v, dot32_i8_small_pair(w, __lasx_xvld(q8, 0)),
                                         scale_lanes_i32(scales[is + 0] - 32, scales[is + 1] - 32));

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

        sumf += (fp16_to_fp32(x[i].d) * y[i].d) * hsum_i32(sumi_v);
    }

    *s = sumf;
}

void dot_iq4_nl_q8_0_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl* STRATA_RESTRICT x = (const block_iq4_nl*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const int nb = n / QK4_NL;

    const __m256i lut = dup16(kvalues_iq4nl);
    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        // max |kvalues_iq4nl| = 127 => 127*128*2 = 32512 <= 32767 (int16 pairwise sum never overflows)
        const __m256i a0 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q0, mask), __lsx_vsrli_b(q0, 4))), __lasx_xvld(y[ib + 0].qs, 0));
        const __m256i a1 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q1, mask), __lsx_vsrli_b(q1, 4))), __lasx_xvld(y[ib + 1].qs, 0));
        const __m256i a2 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q2, mask), __lsx_vsrli_b(q2, 4))), __lasx_xvld(y[ib + 2].qs, 0));
        const __m256i a3 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q3, mask), __lsx_vsrli_b(q3, 4))), __lasx_xvld(y[ib + 3].qs, 0));
        const float d0 = fp16_to_fp32(y[ib + 0].d) * fp16_to_fp32(x[ib + 0].d);
        const float d1 = fp16_to_fp32(y[ib + 1].d) * fp16_to_fp32(x[ib + 1].d);
        const float d2 = fp16_to_fp32(y[ib + 2].d) * fp16_to_fp32(x[ib + 2].d);
        const float d3 = fp16_to_fp32(y[ib + 3].d) * fp16_to_fp32(x[ib + 3].d);
        sumf = (((sumf + d0 * hsum_i32(a0)) + d1 * hsum_i32(a1)) + d2 * hsum_i32(a2)) + d3 * hsum_i32(a3);
    }
    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32(y[ib].d) * fp16_to_fp32(x[ib].d);
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m256i idx = combine128(__lsx_vand_v(q, mask), __lsx_vsrli_b(q, 4));
        const __m256i w = __lasx_xvshuf_b(lut, lut, idx);
        const __m256i acc = dot32_i8_small_pair(w, __lasx_xvld(y[ib].qs, 0));
        sumf += d * hsum_i32(acc);
    }
    *s = sumf;
}

void dot_mxfp4_q8_0_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const int nb = n / QK_MXFP4;

    const __m256i lut = dup16(kvalues_mxfp4);
    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const __m128i q0 = __lsx_vld(x[ib + 0].qs, 0);
        const __m128i q1 = __lsx_vld(x[ib + 1].qs, 0);
        const __m128i q2 = __lsx_vld(x[ib + 2].qs, 0);
        const __m128i q3 = __lsx_vld(x[ib + 3].qs, 0);
        const __m256i a0 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q0, mask), __lsx_vsrli_b(q0, 4))), __lasx_xvld(y[ib + 0].qs, 0));
        const __m256i a1 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q1, mask), __lsx_vsrli_b(q1, 4))), __lasx_xvld(y[ib + 1].qs, 0));
        const __m256i a2 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q2, mask), __lsx_vsrli_b(q2, 4))), __lasx_xvld(y[ib + 2].qs, 0));
        const __m256i a3 = dot32_i8_small_pair(__lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q3, mask), __lsx_vsrli_b(q3, 4))), __lasx_xvld(y[ib + 3].qs, 0));
        const float d0 = fp16_to_fp32(y[ib + 0].d) * e8m0_to_fp32_half(x[ib + 0].e);
        const float d1 = fp16_to_fp32(y[ib + 1].d) * e8m0_to_fp32_half(x[ib + 1].e);
        const float d2 = fp16_to_fp32(y[ib + 2].d) * e8m0_to_fp32_half(x[ib + 2].e);
        const float d3 = fp16_to_fp32(y[ib + 3].d) * e8m0_to_fp32_half(x[ib + 3].e);
        sumf = (((sumf + d0 * hsum_i32(a0)) + d1 * hsum_i32(a1)) + d2 * hsum_i32(a2)) + d3 * hsum_i32(a3);
    }
    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32(y[ib].d) * e8m0_to_fp32_half(x[ib].e);
        const __m128i q = __lsx_vld(x[ib].qs, 0);
        const __m256i idx = combine128(__lsx_vand_v(q, mask), __lsx_vsrli_b(q, 4));
        const __m256i w = __lasx_xvshuf_b(lut, lut, idx);
        const __m256i acc = dot32_i8_small_pair(w, __lasx_xvld(y[ib].qs, 0));
        sumf += d * hsum_i32(acc);
    }
    *s = sumf;
}

void dot_iq4_xs_q8_K_lasx(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m256i lut = dup16(kvalues_iq4nl);
    const __m128i mask = __lsx_vreplgr2vr_b(0x0F);

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = fp16_to_fp32(x[ibl].d) * y[ibl].d;
        const uint16_t h = x[ibl].scales_h;
        const uint8_t* STRATA_RESTRICT qs = x[ibl].qs;
        const int8_t* STRATA_RESTRICT q8 = y[ibl].qs;
        __m256i sumi_v0 = __lasx_xvreplgr2vr_w(0);
        __m256i sumi_v1 = sumi_v0;

        auto iq4xs_pair = [&](int p, int hsh) {
            const uint8_t sl = x[ibl].scales_l[p];
            const int ls1 = (int) ((sl & 0xF) | (((h >> hsh) << 4) & 0x30)) - 32;
            const int ls2 = (int) ((sl >> 4) | (((h >> hsh) << 2) & 0x30)) - 32;
            const __m128i q0 = __lsx_vld(qs + p * 32, 0);
            const __m128i q1 = __lsx_vld(qs + p * 32, 16);
            const __m256i w0 = __lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q0, mask), __lsx_vsrli_b(q0, 4)));
            const __m256i w1 = __lasx_xvshuf_b(lut, lut, combine128(__lsx_vand_v(q1, mask), __lsx_vsrli_b(q1, 4)));
            sumi_v0 = __lasx_xvmadd_w(sumi_v0, dot32_i8_small_pair(w0, __lasx_xvld(q8 + p * 64, 0)), __lasx_xvreplgr2vr_w(ls1));
            sumi_v1 = __lasx_xvmadd_w(sumi_v1, dot32_i8_small_pair(w1, __lasx_xvld(q8 + p * 64, 32)), __lasx_xvreplgr2vr_w(ls2));
        };
        iq4xs_pair(0, 0);
        iq4xs_pair(1, 4);
        iq4xs_pair(2, 8);
        iq4xs_pair(3, 12);
        sumf += d4d8 * hsum_i32(__lasx_xvadd_w(sumi_v0, sumi_v1));
    }
    *s = sumf;
}

}  // namespace lasx

DotTable lasx_dot_table() noexcept {
    static const DotKernel k[] = {
        {lasx::dot_q8_0_q8_0_lasx, Type::Q8_0, Type::Q8_0, Arith::Generic, Isa::Lasx, "lasx_q8_0_q8_0"},
        {lasx::dot_q4_0_q8_0_lasx, Type::Q4_0, Type::Q8_0, Arith::Generic, Isa::Lasx, "lasx_q4_0_q8_0"},
        {lasx::dot_q4_1_q8_1_lasx, Type::Q4_1, Type::Q8_1, Arith::Generic, Isa::Lasx, "lasx_q4_1_q8_1"},
        {lasx::dot_q5_0_q8_0_lasx, Type::Q5_0, Type::Q8_0, Arith::Generic, Isa::Lasx, "lasx_q5_0_q8_0"},
        {lasx::dot_iq4_nl_q8_0_lasx, Type::IQ4_NL, Type::Q8_0, Arith::Generic, Isa::Lasx, "lasx_iq4_nl_q8_0"},
        {lasx::dot_mxfp4_q8_0_lasx, Type::MXFP4, Type::Q8_0, Arith::Generic, Isa::Lasx, "lasx_mxfp4_q8_0"},
        {lasx::dot_iq4_xs_q8_K_lasx, Type::IQ4_XS, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_iq4_xs_q8_K"},
        {lasx::dot_q2_K_q8_K_lasx, Type::Q2_K, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_q2_K_q8_K"},
        {lasx::dot_q3_K_q8_K_lasx, Type::Q3_K, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_q3_K_q8_K"},
        {lasx::dot_q4_K_q8_K_lasx, Type::Q4_K, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_q4_K_q8_K"},
        {lasx::dot_q5_K_q8_K_lasx, Type::Q5_K, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_q5_K_q8_K"},
        {lasx::dot_q6_K_q8_K_lasx, Type::Q6_K, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_q6_K_q8_K"},
    };
    return {k, (int) (sizeof k / sizeof k[0])};
}

}  // namespace strata::quant
