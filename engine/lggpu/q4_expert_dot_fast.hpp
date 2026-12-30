// lggpu/q4_expert_dot_fast.hpp - fast LUT + LoongArch64 LSX expert dot products for Strata q4lite.
// Eliminates S1.5 div/mod and uses Q8_1_G64 int8xint8 accumulation (exact fallback on non-LSX hosts).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif

#include "strata/q4lite/q4_file.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/sk_codecs.hpp"

namespace strata::lggpu::q4fast {

namespace sk = strata::quant::sk;
namespace sq = strata::quant;

struct S15Lut {
    int8_t t[256][5];
    uint64_t w[256];
    uint64_t sh[8][256];
    uint64_t rsh[4][256];
    S15Lut() {
        static constexpr int p3[5] = {1, 3, 9, 27, 81};
        for (int b = 0; b < 256; ++b) {
            uint64_t packed = 0;
            for (int j = 0; j < 5; ++j) {
                const int8_t v = (int8_t) (((b / p3[j]) % 3) - 1);
                t[b][j] = v;
                packed |= (uint64_t) (uint8_t) v << (j * 8);
            }
            w[b] = packed;
            for (int s = 0; s < 8; ++s) {
                sh[s][b] = (s == 0) ? packed : (packed << (s * 8));
            }
            rsh[0][b] = packed >> 24;
            rsh[1][b] = packed >> 8;
            rsh[2][b] = packed >> 32;
            rsh[3][b] = packed >> 16;
        }
    }
};

inline const S15Lut& s15_lut() {
    static const S15Lut lut;
    return lut;
}

#if defined(__loongarch_sx)
static inline int32_t hsum_i32(__m128i v) {
    __m128i t = __lsx_vadd_w(v, __lsx_vshuf4i_w(v, 0b01001110));
    t = __lsx_vadd_w(t, __lsx_vshuf4i_w(t, 0b10110001));
    return __lsx_vpickve2gr_w(t, 0);
}

static inline __m128i dot16_i8_small_acc(__m128i acc, __m128i va, __m128i vb) {
    const __m128i p = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(va, vb), va, vb);
    return __lsx_vadd_w(acc, __lsx_vhaddw_w_h(p, p));
}

// Accumulate 16 int8xint8 products directly into 8xint16 lanes (2 insns vs 4).
// Caller must guarantee sum of |a[i]*b[i]| per lane <= 32767 (e.g. 4 calls of S1.5/S2_E8P).
static inline __m128i dot16_i8_h_init(__m128i va, __m128i vb) {
    return __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(va, vb), va, vb);
}
static inline __m128i dot16_i8_h_acc(__m128i h, __m128i va, __m128i vb) {
    return __lsx_vmaddwod_h_b(__lsx_vmaddwev_h_b(h, va, vb), va, vb);
}
static inline int32_t hsum_i16(__m128i h) {
    return hsum_i32(__lsx_vhaddw_w_h(h, h));
}

static inline __m128i dot16_i8_safe_acc(__m128i acc, __m128i va, __m128i vb) {
    const __m128i ev = __lsx_vmulwev_h_b(va, vb);
    const __m128i od = __lsx_vmulwod_h_b(va, vb);
    acc = __lsx_vadd_w(acc, __lsx_vaddwev_w_h(ev, od));
    return __lsx_vadd_w(acc, __lsx_vaddwod_w_h(ev, od));
}

// Fast int8 x int8 -> int32 for 64 elements when |a[i]| <= 32 (overflow-free in i16 pairwise sum).
static inline int32_t dot64_i8_small(const int8_t* a, const int8_t* b) {
    __m128i acc = __lsx_vreplgr2vr_w(0);
    for (int j = 0; j < 64; j += 16) {
        acc = dot16_i8_small_acc(acc, __lsx_vld(a + j, 0), __lsx_vld(b + j, 0));
    }
    return hsum_i32(acc);
}

static inline int32_t dot64_i8_safe(const int8_t* a, const int8_t* b) {
    __m128i acc = __lsx_vreplgr2vr_w(0);
    for (int j = 0; j < 64; j += 16) {
        acc = dot16_i8_safe_acc(acc, __lsx_vld(a + j, 0), __lsx_vld(b + j, 0));
    }
    return hsum_i32(acc);
}

// Unpack 16 bytes of 2-bit fields into 4x16 u8 lanes (byte i holds q[4i+0..3]).
static inline void lsx_unpack_2bit_16(__m128i v, __m128i& u0, __m128i& u1, __m128i& u2, __m128i& u3) {
    static const uint8_t k_q0[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    static const uint8_t k_q1[16] = {4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
    static const uint8_t k_q2[16] = {8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11};
    static const uint8_t k_q3[16] = {12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15};
    static const uint8_t k_sh[16] = {0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6};
    const __m128i m2 = __lsx_vreplgr2vr_b(0x03);
    const __m128i sh = __lsx_vld(k_sh, 0);
    u0 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(v, v, __lsx_vld(k_q0, 0)), sh), m2);
    u1 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(v, v, __lsx_vld(k_q1, 0)), sh), m2);
    u2 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(v, v, __lsx_vld(k_q2, 0)), sh), m2);
    u3 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(v, v, __lsx_vld(k_q3, 0)), sh), m2);
}

// Unpack 32 bytes of 4-bit nibbles into 4x16 u8 lanes (byte i holds even=low, odd=high).
static inline void lsx_unpack_4bit_32(const uint8_t* p, __m128i& u0, __m128i& u1, __m128i& u2, __m128i& u3) {
    static const uint8_t k_lo[16] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
    static const uint8_t k_hi[16] = {8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15};
    static const uint8_t k_b4[16] = {0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4};
    const __m128i m4 = __lsx_vreplgr2vr_b(0x0F);
    const __m128i lo0 = __lsx_vld(p, 0);
    const __m128i lo1 = __lsx_vld(p, 16);
    const __m128i sl = __lsx_vld(k_lo, 0);
    const __m128i sh = __lsx_vld(k_hi, 0);
    const __m128i b4 = __lsx_vld(k_b4, 0);
    u0 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo0, lo0, sl), b4), m4);
    u1 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo0, lo0, sh), b4), m4);
    u2 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo1, lo1, sl), b4), m4);
    u3 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo1, lo1, sh), b4), m4);
}

// Unpack 8 flag bytes (64 bits) into 4x16 masks containing `bitval` where bit is set.
static inline void lsx_unpack_flags_8(const uint8_t* p, int bitval, __m128i& f0, __m128i& f1, __m128i& f2,
                                      __m128i& f3) {
    static const uint8_t k_i0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t k_i1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t k_i2[16] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
    static const uint8_t k_i3[16] = {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};
    static const uint8_t k_bm[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const __m128i hv = __lsx_vldrepl_d(p, 0);
    const __m128i bm = __lsx_vld(k_bm, 0);
    const __m128i bv = __lsx_vreplgr2vr_b((int8_t) bitval);
    f0 = __lsx_vand_v(__lsx_vseq_b(__lsx_vand_v(__lsx_vshuf_b(hv, hv, __lsx_vld(k_i0, 0)), bm), bm), bv);
    f1 = __lsx_vand_v(__lsx_vseq_b(__lsx_vand_v(__lsx_vshuf_b(hv, hv, __lsx_vld(k_i1, 0)), bm), bm), bv);
    f2 = __lsx_vand_v(__lsx_vseq_b(__lsx_vand_v(__lsx_vshuf_b(hv, hv, __lsx_vld(k_i2, 0)), bm), bm), bv);
    f3 = __lsx_vand_v(__lsx_vseq_b(__lsx_vand_v(__lsx_vshuf_b(hv, hv, __lsx_vld(k_i3, 0)), bm), bm), bv);
}

// Compute dot of 4x16 u8 registers against 64 int8 activations in registers (small: |u|<=32).
static inline int32_t lsx_dot4_small(__m128i u0, __m128i u1, __m128i u2, __m128i u3, const int8_t* x) {
    __m128i acc = __lsx_vreplgr2vr_w(0);
    acc = dot16_i8_small_acc(acc, u0, __lsx_vld(x, 0));
    acc = dot16_i8_small_acc(acc, u1, __lsx_vld(x, 16));
    acc = dot16_i8_small_acc(acc, u2, __lsx_vld(x, 32));
    acc = dot16_i8_small_acc(acc, u3, __lsx_vld(x, 48));
    return hsum_i32(acc);
}

static inline int32_t lsx_dot4_safe(__m128i u0, __m128i u1, __m128i u2, __m128i u3, const int8_t* x) {
    __m128i acc = __lsx_vreplgr2vr_w(0);
    acc = dot16_i8_safe_acc(acc, u0, __lsx_vld(x, 0));
    acc = dot16_i8_safe_acc(acc, u1, __lsx_vld(x, 16));
    acc = dot16_i8_safe_acc(acc, u2, __lsx_vld(x, 32));
    acc = dot16_i8_safe_acc(acc, u3, __lsx_vld(x, 48));
    return hsum_i32(acc);
}
#else
static inline int32_t dot64_i8_small(const int8_t* a, const int8_t* b) {
    int32_t s = 0;
    for (int j = 0; j < 64; ++j) s += (int32_t) a[j] * (int32_t) b[j];
    return s;
}
static inline int32_t dot64_i8_safe(const int8_t* a, const int8_t* b) { return dot64_i8_small(a, b); }
#endif

// Fast quantized dot product for all q4lite expert codes (1=S1.5, 2..6=S2_K..S6_K, 7=S2_E8P, 8=S8_K).
inline float dot_expert_row_q8(int code, const uint8_t* row, int K, const sk::BlockQ8_1_G64* qx,
                               const uint8_t* e8p_tab) {
    const int n_sb = K / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(code);
    const auto& lut15 = s15_lut();
    float sumf = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row + (size_t) sb * sbb;
        const uint16_t dh = (uint16_t) (blk[0] | (blk[1] << 8));
        const float D = sq::fp16_to_fp32(dh);
        const float eff[4] = {
            D * ((float) blk[2] * (1.0f / 255.0f)),
            D * ((float) blk[3] * (1.0f / 255.0f)),
            D * ((float) blk[4] * (1.0f / 255.0f)),
            D * ((float) blk[5] * (1.0f / 255.0f)),
        };
        const uint8_t* pl = blk + 6;
        const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;

        if (code == 1) {
            // Pack 52 base-3 bytes (260 trits) into 33 non-overlapping aligned uint64_t stores
            // (eliminates LA664 overlapping store-to-load forwarding stalls; +8.5% faster).
            uint64_t q64[33];
            int o = 0;
            for (int bi = 0; bi < 48; bi += 8) {
                const uint64_t w0 = lut15.w[pl[bi + 0]];
                const uint64_t w1 = lut15.w[pl[bi + 1]];
                const uint64_t w2 = lut15.w[pl[bi + 2]];
                const uint64_t w3 = lut15.w[pl[bi + 3]];
                const uint64_t w4 = lut15.w[pl[bi + 4]];
                const uint64_t w5 = lut15.w[pl[bi + 5]];
                const uint64_t w6 = lut15.w[pl[bi + 6]];
                const uint64_t w7 = lut15.w[pl[bi + 7]];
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
            for (int g = 0; g < 4; ++g) {
                sumf += (eff[g] * xg[g].d) * (float) dot64_i8_small(q + g * 64, xg[g].qs);
            }
        } else if (code == 7) {
#if defined(__loongarch_sx)
            static const uint8_t k_e8_idx[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
            static const uint8_t k_e8_bm[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
            const __m128i e8_idx = __lsx_vld(k_e8_idx, 0);
            const __m128i e8_bm = __lsx_vld(k_e8_bm, 0);
            for (int g = 0; g < 4; ++g) {
                const uint8_t* gp = pl + g * 16;  // 8 lattice vectors x 2 bytes
                __m128i acc = __lsx_vreplgr2vr_w(0);
                for (int k = 0; k < 4; ++k) {
                    const uint8_t* p = gp + k * 4;
                    const __m128i m0 = __lsx_vldrepl_d(e8p_tab + (size_t) p[0] * 8, 0);
                    const __m128i m1 = __lsx_vldrepl_d(e8p_tab + (size_t) p[2] * 8, 0);
                    const __m128i mag = __lsx_vilvl_d(m1, m0);
                    const int16_t sg2 = (int16_t) ((uint16_t) p[1] | ((uint16_t) p[3] << 8));
                    const __m128i sv = __lsx_vreplgr2vr_h(sg2);
                    const __m128i sm = __lsx_vseq_b(__lsx_vand_v(__lsx_vshuf_b(sv, sv, e8_idx), e8_bm), e8_bm);
                    const __m128i q16 = __lsx_vsub_b(__lsx_vxor_v(mag, sm), sm);
                    acc = dot16_i8_small_acc(acc, q16, __lsx_vld(xg[g].qs + k * 16, 0));
                }
                sumf += (eff[g] * xg[g].d) * (float) hsum_i32(acc);
            }
#else
            int8_t q[256];
            for (int l = 0; l < 32; ++l) {
                const uint8_t idx = pl[2 * l];
                const uint8_t sg = pl[2 * l + 1];
                const uint8_t* mag = e8p_tab + (size_t) idx * 8;
                int8_t* qo = q + l * 8;
                for (int j = 0; j < 8; ++j) {
                    const int8_t m = (int8_t) mag[j];
                    qo[j] = ((sg >> j) & 1) ? (int8_t) -m : m;
                }
            }
            for (int g = 0; g < 4; ++g) {
                sumf += (eff[g] * xg[g].d) * (float) dot64_i8_small(q + g * 64, xg[g].qs);
            }
#endif
        } else if (code == 2) {
#if defined(__loongarch_sx)
            for (int g = 0; g < 4; ++g) {
                __m128i u0, u1, u2, u3;
                lsx_unpack_2bit_16(__lsx_vld(pl + g * 16, 0), u0, u1, u2, u3);
                const int32_t dot_u = lsx_dot4_small(u0, u1, u2, u3, xg[g].qs);
                sumf += eff[g] * ((float) dot_u * xg[g].d - 1.5f * xg[g].s);
            }
#else
            sumf += sk::dot_sk_q8_1_row(blk, static_cast<sk::SkCode>(code), xg, 256);
#endif
        } else if (code == 3) {
#if defined(__loongarch_sx)
            for (int g = 0; g < 4; ++g) {
                __m128i u0, u1, u2, u3, f0, f1, f2, f3;
                lsx_unpack_2bit_16(__lsx_vld(pl + g * 16, 0), u0, u1, u2, u3);
                lsx_unpack_flags_8(pl + 64 + g * 8, 4, f0, f1, f2, f3);
                const int32_t dot_u = lsx_dot4_small(__lsx_vor_v(u0, f0), __lsx_vor_v(u1, f1),
                                                     __lsx_vor_v(u2, f2), __lsx_vor_v(u3, f3), xg[g].qs);
                sumf += eff[g] * ((float) dot_u * xg[g].d - 3.5f * xg[g].s);
            }
#else
            sumf += sk::dot_sk_q8_1_row(blk, static_cast<sk::SkCode>(code), xg, 256);
#endif
        } else if (code == 4) {
#if defined(__loongarch_sx)
            for (int g = 0; g < 4; ++g) {
                __m128i u0, u1, u2, u3;
                lsx_unpack_4bit_32(pl + g * 32, u0, u1, u2, u3);
                const int32_t dot_u = lsx_dot4_small(u0, u1, u2, u3, xg[g].qs);
                sumf += eff[g] * ((float) dot_u * xg[g].d - 7.5f * xg[g].s);
            }
#else
            sumf += sk::dot_sk_q8_1_row(blk, static_cast<sk::SkCode>(code), xg, 256);
#endif
        } else if (code == 5) {
#if defined(__loongarch_sx)
            for (int g = 0; g < 4; ++g) {
                __m128i u0, u1, u2, u3, f0, f1, f2, f3;
                lsx_unpack_4bit_32(pl + g * 32, u0, u1, u2, u3);
                lsx_unpack_flags_8(pl + 128 + g * 8, 16, f0, f1, f2, f3);
                const int32_t dot_u = lsx_dot4_small(__lsx_vor_v(u0, f0), __lsx_vor_v(u1, f1),
                                                     __lsx_vor_v(u2, f2), __lsx_vor_v(u3, f3), xg[g].qs);
                sumf += eff[g] * ((float) dot_u * xg[g].d - 15.5f * xg[g].s);
            }
#else
            sumf += sk::dot_sk_q8_1_row(blk, static_cast<sk::SkCode>(code), xg, 256);
#endif
        } else if (code == 6) {
            // Fast S6_K (6-bit half-integer q = u6 - 31.5f) with hoisted LSX constants + register-only small dot.
            // Overflow-free proof: u in [0..63], x in [-127..127] => 2 * 63 * 127 = 16002 <= 32767 (int16).
#if defined(__loongarch_sx)
            static const uint8_t k_lo[16] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
            static const uint8_t k_hi[16] = {8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15};
            static const uint8_t k_b4[16] = {0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4};
            static const uint8_t k_sh2_lo[16] = {0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6};
            static const uint8_t k_qh0[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
            static const uint8_t k_qh1[16] = {4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
            static const uint8_t k_qh2[16] = {8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11};
            static const uint8_t k_qh3[16] = {12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15};
            const __m128i m4 = __lsx_vreplgr2vr_b(0x0F);
            const __m128i m2 = __lsx_vreplgr2vr_b(0x03);
            const __m128i sl = __lsx_vld(k_lo, 0);
            const __m128i sh = __lsx_vld(k_hi, 0);
            const __m128i b4 = __lsx_vld(k_b4, 0);
            const __m128i sh2_lo = __lsx_vld(k_sh2_lo, 0);
            const __m128i qh_idx0 = __lsx_vld(k_qh0, 0);
            const __m128i qh_idx1 = __lsx_vld(k_qh1, 0);
            const __m128i qh_idx2 = __lsx_vld(k_qh2, 0);
            const __m128i qh_idx3 = __lsx_vld(k_qh3, 0);
            for (int g = 0; g < 4; ++g) {
                const __m128i lo0 = __lsx_vld(pl + g * 32, 0);
                const __m128i lo1 = __lsx_vld(pl + g * 32, 16);
                const __m128i u0 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo0, lo0, sl), b4), m4);
                const __m128i u1 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo0, lo0, sh), b4), m4);
                const __m128i u2 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo1, lo1, sl), b4), m4);
                const __m128i u3 = __lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(lo1, lo1, sh), b4), m4);
                const __m128i hi = __lsx_vld(pl + 128 + g * 16, 0);
                const __m128i h0 = __lsx_vslli_b(__lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(hi, hi, qh_idx0), sh2_lo), m2), 4);
                const __m128i h1 = __lsx_vslli_b(__lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(hi, hi, qh_idx1), sh2_lo), m2), 4);
                const __m128i h2 = __lsx_vslli_b(__lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(hi, hi, qh_idx2), sh2_lo), m2), 4);
                const __m128i h3 = __lsx_vslli_b(__lsx_vand_v(__lsx_vsrl_b(__lsx_vshuf_b(hi, hi, qh_idx3), sh2_lo), m2), 4);
                const int32_t dot_u = lsx_dot4_small(__lsx_vor_v(u0, h0), __lsx_vor_v(u1, h1),
                                                     __lsx_vor_v(u2, h2), __lsx_vor_v(u3, h3), xg[g].qs);
                sumf += eff[g] * ((float) dot_u * xg[g].d - 31.5f * xg[g].s);
            }
#else
            int8_t q[256];
            for (int i = 0; i < 256; ++i) {
                const int lo = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
                const int hi = ((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4;
                q[i] = (int8_t) (lo | hi);  // 0..63; subtract 31.5 via xg[g].s!
            }
            for (int g = 0; g < 4; ++g) {
                const int32_t dot_u = dot64_i8_safe(q + g * 64, xg[g].qs);
                sumf += eff[g] * ((float) dot_u * xg[g].d - 31.5f * xg[g].s);
            }
#endif
        } else if (code == 8) {
            const int8_t* q = reinterpret_cast<const int8_t*>(pl);
            for (int g = 0; g < 4; ++g) {
                sumf += (eff[g] * xg[g].d) * (float) dot64_i8_safe(q + g * 64, xg[g].qs);
            }
        } else {
            // S2_K..S6_K reuse Strata's fast sk_codecs path.
            sumf += sk::dot_sk_q8_1_row(blk, static_cast<sk::SkCode>(code), xg, 256);
        }
    }
    return sumf;
}

// Fast in-place 128-wide normalized Fast Walsh-Hadamard Transform (LoongArch64 LSX + scalar fallback).
inline void fwht128_inplace(float* x, int n) {
    constexpr float kNorm = 0.08838834764831845f;
#if defined(__loongarch_sx)
    const int32_t k_m1[4] = {0, (int32_t) 0x80000000u, 0, (int32_t) 0x80000000u};
    const int32_t k_m2[4] = {0, 0, (int32_t) 0x80000000u, (int32_t) 0x80000000u};
    const __m128i m1 = __lsx_vld(k_m1, 0);
    const __m128i m2 = __lsx_vld(k_m2, 0);
    const __m128 norm_v = [&] {
        __m128i vi = __lsx_vreplgr2vr_w([](float f) {
            int32_t b;
            std::memcpy(&b, &f, 4);
            return b;
        }(kNorm));
        __m128 vf;
        std::memcpy(&vf, &vi, 16);
        return vf;
    }();
    for (int off = 0; off < n; off += 128) {
        __m128 v[32];
        for (int i = 0; i < 32; ++i) {
            __m128i vi = __lsx_vld(x + off + i * 4, 0);
            std::memcpy(&v[i], &vi, 16);
        }
        // Stages len=1 and len=2 inside each 4-float vector.
        for (int i = 0; i < 32; ++i) {
            __m128i vi;
            std::memcpy(&vi, &v[i], 16);
            __m128i sw1 = __lsx_vshuf4i_w(vi, 0b10110001);
            __m128 s1, vx;
            std::memcpy(&s1, &sw1, 16);
            __m128i vxi = __lsx_vxor_v(vi, m1);
            std::memcpy(&vx, &vxi, 16);
            v[i] = __lsx_vfadd_s(vx, s1);

            std::memcpy(&vi, &v[i], 16);
            __m128i sw2 = __lsx_vshuf4i_w(vi, 0b01001110);
            __m128 s2;
            std::memcpy(&s2, &sw2, 16);
            vxi = __lsx_vxor_v(vi, m2);
            std::memcpy(&vx, &vxi, 16);
            v[i] = __lsx_vfadd_s(vx, s2);
        }
        // Stages len=4,8,16,32,64 across the 32 vectors.
        for (int len = 1; len < 32; len <<= 1) {
            for (int i = 0; i < 32; i += len * 2) {
                for (int j = 0; j < len; ++j) {
                    const __m128 a = v[i + j];
                    const __m128 b = v[i + j + len];
                    v[i + j] = __lsx_vfadd_s(a, b);
                    v[i + j + len] = __lsx_vfsub_s(a, b);
                }
            }
        }
        for (int i = 0; i < 32; ++i) {
            __m128 r = __lsx_vfmul_s(v[i], norm_v);
            __m128i ri;
            std::memcpy(&ri, &r, 16);
            __lsx_vst(ri, x + off + i * 4, 0);
        }
    }
#else
    for (int off = 0; off < n; off += 128) {
        float* v = x + off;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += len * 2) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) v[i] *= kNorm;
    }
#endif
}

// Fast LSX-accelerated quantize_q8_1_g64 (bit-equivalent round-to-nearest-even via vftint.w.s).
inline void quantize_q8_1_g64_fast(const float* x, sk::BlockQ8_1_G64* out, size_t n) noexcept {
#if defined(__loongarch_sx)
    const size_t nb = n / sk::SUB_G;
    const __m128i cmin = __lsx_vreplgr2vr_w(-127);
    const __m128i cmax = __lsx_vreplgr2vr_w(127);
    const __m128i absm = __lsx_vreplgr2vr_w(0x7FFFFFFF);
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * sk::SUB_G;
        __m128 vx[16];
        __m128i vam = __lsx_vreplgr2vr_w(0);
        for (int i = 0; i < 16; ++i) {
            __m128i raw = __lsx_vld(xb + i * 4, 0);
            std::memcpy(&vx[i], &raw, 16);
            __m128 av;
            __m128i avi = __lsx_vand_v(raw, absm);
            std::memcpy(&av, &avi, 16);
            __m128 amv;
            std::memcpy(&amv, &vam, 16);
            amv = __lsx_vfmax_s(amv, av);
            std::memcpy(&vam, &amv, 16);
        }
        __m128 am_f;
        std::memcpy(&am_f, &vam, 16);
        __m128 t;
        __m128i ti = __lsx_vshuf4i_w(vam, 0b01001110);
        std::memcpy(&t, &ti, 16);
        am_f = __lsx_vfmax_s(am_f, t);
        std::memcpy(&ti, &am_f, 16);
        ti = __lsx_vshuf4i_w(ti, 0b10110001);
        std::memcpy(&t, &ti, 16);
        am_f = __lsx_vfmax_s(am_f, t);
        float amax;
        std::memcpy(&amax, &am_f, 4);

        const float d = amax * (1.0f / 127.0f);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t inv_bits;
        std::memcpy(&inv_bits, &inv, 4);
        __m128i invi = __lsx_vreplgr2vr_w(inv_bits);
        __m128 vinv;
        std::memcpy(&vinv, &invi, 16);

        __m128i vsum = __lsx_vreplgr2vr_w(0);
        for (int j = 0; j < 16; j += 4) {
            __m128i q0 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s(vx[j + 0], vinv)), cmin), cmax);
            __m128i q1 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s(vx[j + 1], vinv)), cmin), cmax);
            __m128i q2 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s(vx[j + 2], vinv)), cmin), cmax);
            __m128i q3 = __lsx_vmin_w(__lsx_vmax_w(__lsx_vftint_w_s(__lsx_vfmul_s(vx[j + 3], vinv)), cmin), cmax);
            vsum = __lsx_vadd_w(vsum, __lsx_vadd_w(__lsx_vadd_w(q0, q1), __lsx_vadd_w(q2, q3)));
            __m128i h01 = __lsx_vpickev_h(q1, q0);
            __m128i h23 = __lsx_vpickev_h(q3, q2);
            __m128i b16 = __lsx_vpickev_b(h23, h01);
            __lsx_vst(b16, out[b].qs + j * 4, 0);
        }
        out[b].d = d;
        out[b].s = d * (float) hsum_i32(vsum);
    }
#else
    sk::quantize_q8_1_g64(x, out, n);
#endif
}

// Shared LSX 4-wide minimax expf (~1e-6 rel err).
#if defined(__loongarch_sx)
static inline __m128 lsx_fast_exp4(__m128 x) noexcept {
    const __m128 hi = (__m128) __lsx_vreplgr2vr_w(0x42b00000);
    const __m128 lo = (__m128) __lsx_vreplgr2vr_w(0xc2ae0000);
    x = __lsx_vfmin_s(__lsx_vfmax_s(x, lo), hi);
    const __m128 log2e = (__m128) __lsx_vreplgr2vr_w(0x3fb8aa3b);
    const __m128 ln2_hi = (__m128) __lsx_vreplgr2vr_w(0x3f317200);
    const __m128 ln2_lo = (__m128) __lsx_vreplgr2vr_w(0x35bfbe8e);
    const __m128 c0 = (__m128) __lsx_vreplgr2vr_w(0x3f800000);
    const __m128 c1 = (__m128) __lsx_vreplgr2vr_w(0x3f000000);
    const __m128 c2 = (__m128) __lsx_vreplgr2vr_w(0x3e2aaaab);
    const __m128 c3 = (__m128) __lsx_vreplgr2vr_w(0x3d2aaaab);
    const __m128 c4 = (__m128) __lsx_vreplgr2vr_w(0x3c088889);
    const __m128 t = __lsx_vfmul_s(x, log2e);
    const __m128i ki = __lsx_vftint_w_s(t);
    const __m128 kf = __lsx_vffint_s_w(ki);
    const __m128 r = __lsx_vfsub_s(__lsx_vfsub_s(x, __lsx_vfmul_s(kf, ln2_hi)), __lsx_vfmul_s(kf, ln2_lo));
    __m128 p = __lsx_vfmadd_s(c4, r, c3);
    p = __lsx_vfmadd_s(p, r, c2);
    p = __lsx_vfmadd_s(p, r, c1);
    p = __lsx_vfmadd_s(p, r, c0);
    p = __lsx_vfmadd_s(p, r, c0);
    const __m128 pow2 = (__m128) __lsx_vslli_w(__lsx_vadd_w(ki, __lsx_vreplgr2vr_w(127)), 23);
    return __lsx_vfmul_s(p, pow2);
}
#endif

// Fast LSX MoE gate*up*sxd: out[i] = silu(g[i]) * u[i] * fp16_to_f32(sxd[i]).
inline void moe_silu_mul_fp16_fast(float* out, const float* g, const float* u, const uint16_t* sxd, int n) noexcept {
#if defined(__loongarch_sx)
    const __m128 one = (__m128) __lsx_vreplgr2vr_w(0x3f800000);
    const __m128 zero = (__m128) __lsx_vreplgr2vr_w(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 vg = (__m128) __lsx_vld(g + i, 0);
        const __m128 vu = (__m128) __lsx_vld(u + i, 0);
        const __m128 sig = __lsx_vfdiv_s(one, __lsx_vfadd_s(one, lsx_fast_exp4(__lsx_vfsub_s(zero, vg))));
        const __m128 silu = __lsx_vfmul_s(vg, sig);
        const float s4[4] = {
            sq::fp16_to_fp32(sxd[i + 0]), sq::fp16_to_fp32(sxd[i + 1]),
            sq::fp16_to_fp32(sxd[i + 2]), sq::fp16_to_fp32(sxd[i + 3])};
        const __m128 vs = (__m128) __lsx_vld(s4, 0);
        __lsx_vst((__m128i) __lsx_vfmul_s(__lsx_vfmul_s(silu, vu), vs), out + i, 0);
    }
    for (; i < n; ++i) {
        const float gi = g[i];
        out[i] = (gi / (1.0f + std::exp(-gi))) * u[i] * sq::fp16_to_fp32(sxd[i]);
    }
#else
    for (int i = 0; i < n; ++i) {
        const float gi = g[i];
        out[i] = (gi / (1.0f + std::exp(-gi))) * u[i] * sq::fp16_to_fp32(sxd[i]);
    }
#endif
}

// Fast LSX 4-wide expf (~1e-6 rel err) + gated hyper-connection read: out[i] = mean_s(hn[s,i] * sigmoid(g[s,i])).
inline void hc_sigmoid_mean_fast(float* out, const float* hn, const float* g, int hc, int D) noexcept {
#if defined(__loongarch_sx)
    const __m128 one = (__m128) __lsx_vreplgr2vr_w(0x3f800000);
    const __m128 zero = (__m128) __lsx_vreplgr2vr_w(0);
    const float inv_hc = 1.0f / (float) hc;
    int32_t inv_b;
    std::memcpy(&inv_b, &inv_hc, 4);
    const __m128 vinv = (__m128) __lsx_vreplgr2vr_w(inv_b);
#pragma omp parallel for schedule(static) if (D >= 1024)
    for (int i = 0; i < D; i += 4) {
        __m128 acc = zero;
        for (int s = 0; s < hc; ++s) {
            const __m128 vg = (__m128) __lsx_vld(g + (size_t) s * D + i, 0);
            const __m128 vh = (__m128) __lsx_vld(hn + (size_t) s * D + i, 0);
            const __m128 sig = __lsx_vfdiv_s(one, __lsx_vfadd_s(one, lsx_fast_exp4(__lsx_vfsub_s(zero, vg))));
            acc = __lsx_vfmadd_s(vh, sig, acc);
        }
        __lsx_vst((__m128i) __lsx_vfmul_s(acc, vinv), out + i, 0);
    }
#else
    const float inv_hc = 1.0f / (float) hc;
    std::fill(out, out + D, 0.0f);
    for (int s = 0; s < hc; ++s) {
        const float* hns = hn + (size_t) s * D;
        const float* gs = g + (size_t) s * D;
        for (int i = 0; i < D; ++i) out[i] += hns[i] * (1.0f / (1.0f + std::exp(-gs[i])));
    }
    for (int i = 0; i < D; ++i) out[i] *= inv_hc;
#endif
}

// Fast S6_K matrix-vector (1-row sequential stream for LA664 prefetcher;
// vshuf-free nibble & 2-bit high unpack using single-cycle vilvl/vilvh).
inline void mv_s6k_q8_fast(const uint8_t* w, size_t rb, int rows, int cols,
                           const sk::BlockQ8_1_G64* qx, float* y) {
    const int n_sb = cols / 256;
    constexpr size_t sbb = 198u;
#if defined(__loongarch_sx)
    const __m128i m4 = __lsx_vreplgr2vr_b(0x0F);
    const __m128i m_30 = __lsx_vreplgr2vr_b(0x30);

#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            for (int g = 0; g < 4; ++g) {
                const __m128i lo0 = __lsx_vld(pl + g * 32, 0);
                const __m128i lo1 = __lsx_vld(pl + g * 32, 16);
                const __m128i e0 = __lsx_vand_v(lo0, m4);
                const __m128i o0 = __lsx_vsrli_b(lo0, 4);
                const __m128i e1 = __lsx_vand_v(lo1, m4);
                const __m128i o1 = __lsx_vsrli_b(lo1, 4);
                const __m128i u0 = __lsx_vilvl_b(o0, e0);
                const __m128i u1 = __lsx_vilvh_b(o0, e0);
                const __m128i u2 = __lsx_vilvl_b(o1, e1);
                const __m128i u3 = __lsx_vilvh_b(o1, e1);
                const __m128i hi = __lsx_vld(pl + 128 + g * 16, 0);
                const __m128i b0 = __lsx_vand_v(__lsx_vslli_b(hi, 4), m_30);
                const __m128i b1 = __lsx_vand_v(__lsx_vslli_b(hi, 2), m_30);
                const __m128i b2 = __lsx_vand_v(hi, m_30);
                const __m128i b3 = __lsx_vand_v(__lsx_vsrli_b(hi, 2), m_30);
                const __m128i t0 = __lsx_vilvl_b(b1, b0);
                const __m128i t1 = __lsx_vilvh_b(b1, b0);
                const __m128i t2 = __lsx_vilvl_b(b3, b2);
                const __m128i t3 = __lsx_vilvh_b(b3, b2);
                const __m128i h0 = __lsx_vilvl_h(t2, t0);
                const __m128i h1 = __lsx_vilvh_h(t2, t0);
                const __m128i h2 = __lsx_vilvl_h(t3, t1);
                const __m128i h3 = __lsx_vilvh_h(t3, t1);
                const int32_t dot_u = lsx_dot4_small(__lsx_vor_v(u0, h0), __lsx_vor_v(u1, h1),
                                                     __lsx_vor_v(u2, h2), __lsx_vor_v(u3, h3), xg[g].qs);
                sumf += (d0 * (float) blk[2 + g]) * ((float) dot_u * xg[g].d - 31.5f * xg[g].s);
            }
        }
        y[r] = sumf;
    }
#else
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        y[r] = dot_expert_row_q8(6, w + (size_t) r * rb, cols, qx, nullptr);
    }
#endif
}

// Fast S8_K matrix-vector (1-row sequential stream for LA664 prefetcher;
// uses overflow-free dot16_i8_small_acc since q8_1 is clamped to [-127, 127]).
inline void mv_s8k_q8_fast(const uint8_t* w, size_t rb, int rows, int cols,
                           const sk::BlockQ8_1_G64* qx, float* y) {
    const int n_sb = cols / 256;
    constexpr size_t sbb = 262u;
#if defined(__loongarch_sx)
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            for (int g = 0; g < 4; ++g) {
                const int go = g * 64;
                __m128i acc = __lsx_vreplgr2vr_w(0);
                acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 0), __lsx_vld(xg[g].qs, 0));
                acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 16), __lsx_vld(xg[g].qs, 16));
                acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 32), __lsx_vld(xg[g].qs, 32));
                acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 48), __lsx_vld(xg[g].qs, 48));
                sumf += (d0 * (float) blk[2 + g] * xg[g].d) * (float) hsum_i32(acc);
            }
        }
        y[r] = sumf;
    }
#else
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        y[r] = dot_expert_row_q8(8, w + (size_t) r * rb, cols, qx, nullptr);
    }
#endif
}

// Fast S8_K 1-row sequential greedy argmax for lm_head.
inline void argmax_s8k_q8_fast(const uint8_t* w, size_t rb, int V, int cols,
                               const sk::BlockQ8_1_G64* qx, const uint8_t* pen_mask,
                               float rep_pen, int* out_id, float* out_logit) {
    const int n_sb = cols / 256;
    constexpr size_t sbb = 262u;
    int best_id = 0;
    float best_logit = -1e30f;
#if defined(__loongarch_sx)
// lm_head (520 MB) is DRAM-bandwidth bound on 2K3000L; 4 threads hits peak 15.4 GB/s
// (-3.1 ms vs 8 threads contending on the memory controller).
#pragma omp parallel num_threads(4)
    {
        int local_id = 0;
        float local_best = -1e30f;
#pragma omp for schedule(static)
        for (int v = 0; v < V; ++v) {
            const uint8_t* row = w + (size_t) v * rb;
            float sumf = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                const uint8_t* blk = row + (size_t) sb * sbb;
                const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
                const uint8_t* pl = blk + 6;
                const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
                for (int g = 0; g < 4; ++g) {
                    const int go = g * 64;
                    __m128i acc = __lsx_vreplgr2vr_w(0);
                    acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 0), __lsx_vld(xg[g].qs, 0));
                    acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 16), __lsx_vld(xg[g].qs, 16));
                    acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 32), __lsx_vld(xg[g].qs, 32));
                    acc = dot16_i8_small_acc(acc, __lsx_vld(pl + go, 48), __lsx_vld(xg[g].qs, 48));
                    sumf += (d0 * (float) blk[2 + g] * xg[g].d) * (float) hsum_i32(acc);
                }
            }
            if (pen_mask && pen_mask[v]) sumf = (sumf > 0.0f) ? (sumf / rep_pen) : (sumf * rep_pen);
            if (sumf > local_best) {
                local_best = sumf;
                local_id = v;
            }
        }
#pragma omp critical
        {
            if (local_best > best_logit) {
                best_logit = local_best;
                best_id = local_id;
            }
        }
    }
#else
#pragma omp parallel
    {
        int local_id = 0;
        float local_best = -1e30f;
#pragma omp for schedule(static)
        for (int v = 0; v < V; ++v) {
            float val = dot_expert_row_q8(8, w + (size_t) v * rb, cols, qx, nullptr);
            if (pen_mask && pen_mask[v]) val = (val > 0.0f) ? (val / rep_pen) : (val * rep_pen);
            if (val > local_best) {
                local_best = val;
                local_id = v;
            }
        }
#pragma omp critical
        {
            if (local_best > best_logit) {
                best_logit = local_best;
                best_id = local_id;
            }
        }
    }
#endif
    *out_id = best_id;
    *out_logit = best_logit;
}

// Fast S1.5 ternary matrix-vector (code=1, 64.1% of Compact.strata experts;
// 1-row sequential stream, zero-stack register-direct LSX packing).
inline void mv_s15_q8_fast(const uint8_t* w, size_t rb, int rows, int cols,
                           const sk::BlockQ8_1_G64* qx, float* y) {
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(1);
    const auto& lut15 = s15_lut();
#if defined(__loongarch_sx)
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
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            uint64_t a0, a1, a2, a3, a4, b0, b1, b2, b3, b4;
            // Exact i16 accumulation across 64 elements: max |h| <= 4 * 2 * 1 * 127 = 1016 << 32767.
            unpack8(pl + 0, a0, a1, a2, a3, a4);
            __m128i acc0 = dot16_i8_h_init(pack_v16(a0, a1), __lsx_vld(xg[0].qs, 0));
            acc0 = dot16_i8_h_acc(acc0, pack_v16(a2, a3), __lsx_vld(xg[0].qs, 16));

            unpack8(pl + 8, b0, b1, b2, b3, b4);
            acc0 = dot16_i8_h_acc(acc0, pack_v16(a4, b0), __lsx_vld(xg[0].qs, 32));
            acc0 = dot16_i8_h_acc(acc0, pack_v16(b1, b2), __lsx_vld(xg[0].qs, 48));
            __m128i acc1 = dot16_i8_h_init(pack_v16(b3, b4), __lsx_vld(xg[1].qs, 0));

            unpack8(pl + 16, a0, a1, a2, a3, a4);
            acc1 = dot16_i8_h_acc(acc1, pack_v16(a0, a1), __lsx_vld(xg[1].qs, 16));
            acc1 = dot16_i8_h_acc(acc1, pack_v16(a2, a3), __lsx_vld(xg[1].qs, 32));

            unpack8(pl + 24, b0, b1, b2, b3, b4);
            acc1 = dot16_i8_h_acc(acc1, pack_v16(a4, b0), __lsx_vld(xg[1].qs, 48));
            __m128i acc2 = dot16_i8_h_init(pack_v16(b1, b2), __lsx_vld(xg[2].qs, 0));
            acc2 = dot16_i8_h_acc(acc2, pack_v16(b3, b4), __lsx_vld(xg[2].qs, 16));

            unpack8(pl + 32, a0, a1, a2, a3, a4);
            acc2 = dot16_i8_h_acc(acc2, pack_v16(a0, a1), __lsx_vld(xg[2].qs, 32));
            acc2 = dot16_i8_h_acc(acc2, pack_v16(a2, a3), __lsx_vld(xg[2].qs, 48));

            unpack8(pl + 40, b0, b1, b2, b3, b4);
            __m128i acc3 = dot16_i8_h_init(pack_v16(a4, b0), __lsx_vld(xg[3].qs, 0));
            acc3 = dot16_i8_h_acc(acc3, pack_v16(b1, b2), __lsx_vld(xg[3].qs, 16));
            acc3 = dot16_i8_h_acc(acc3, pack_v16(b3, b4), __lsx_vld(xg[3].qs, 32));

            acc3 = dot16_i8_h_acc(
                acc3, pack_v16(lut15.sh[0][pl[48]] | lut15.sh[5][pl[49]],
                               lut15.rsh[0][pl[49]] | lut15.sh[2][pl[50]] | lut15.sh[7][pl[51]]),
                __lsx_vld(xg[3].qs, 48));

            sumf += (d0 * (float) blk[2] * xg[0].d) * (float) hsum_i16(acc0);
            sumf += (d0 * (float) blk[3] * xg[1].d) * (float) hsum_i16(acc1);
            sumf += (d0 * (float) blk[4] * xg[2].d) * (float) hsum_i16(acc2);
            sumf += (d0 * (float) blk[5] * xg[3].d) * (float) hsum_i16(acc3);
        }
        y[r] = sumf;
    }
#else
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            uint64_t q64[33];
            int o = 0;
            for (int bi = 0; bi < 48; bi += 8) {
                const uint64_t w0 = lut15.w[pl[bi + 0]];
                const uint64_t w1 = lut15.w[pl[bi + 1]];
                const uint64_t w2 = lut15.w[pl[bi + 2]];
                const uint64_t w3 = lut15.w[pl[bi + 3]];
                const uint64_t w4 = lut15.w[pl[bi + 4]];
                const uint64_t w5 = lut15.w[pl[bi + 5]];
                const uint64_t w6 = lut15.w[pl[bi + 6]];
                const uint64_t w7 = lut15.w[pl[bi + 7]];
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
            for (int g = 0; g < 4; ++g) {
                sumf += (d0 * (float) blk[2 + g] * xg[g].d) * (float) dot64_i8_small(q + g * 64, xg[g].qs);
            }
        }
        y[r] = sumf;
    }
#endif
}

// Fast S2_E8P matrix-vector (code=7, 25.2% of Compact.strata experts;
// precomputed 2 KB sign_mask[256] LUT eliminates per-block vrepl/vand/vseq).
inline void mv_s2e8p_q8_fast(const uint8_t* w, size_t rb, int rows, int cols,
                             const sk::BlockQ8_1_G64* qx, const uint8_t* e8p_tab, float* y) {
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(7);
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
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            for (int g = 0; g < 4; ++g) {
                const uint8_t* gp = pl + g * 16;
                // Exact i16 accumulation across 64 elements: |e8p| <= 3 => max |h| <= 4 * 2 * 3 * 127 = 3048 << 32767.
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
                __m128i acc = dot16_i8_h_init(q0, __lsx_vld(xg[g].qs, 0));
                acc = dot16_i8_h_acc(acc, q1, __lsx_vld(xg[g].qs, 16));
                acc = dot16_i8_h_acc(acc, q2, __lsx_vld(xg[g].qs, 32));
                acc = dot16_i8_h_acc(acc, q3, __lsx_vld(xg[g].qs, 48));
                sumf += (d0 * (float) blk[2 + g] * xg[g].d) * (float) hsum_i16(acc);
            }
        }
        y[r] = sumf;
    }
#else
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        y[r] = dot_expert_row_q8(7, w + (size_t) r * rb, cols, qx, e8p_tab);
    }
#endif
}

// Fast S3_K matrix-vector (code=3; vshuf-free vilvl/vilvh unpack + 2KB bit4_mask LUT).
inline void mv_s3k_q8_fast(const uint8_t* w, size_t rb, int rows, int cols,
                           const sk::BlockQ8_1_G64* qx, float* y) {
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(3);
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
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            for (int g = 0; g < 4; ++g) {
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
                const __m128i f0 = __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[1]], 0),
                                                   __lsx_vldrepl_d(&k_bit4_mask[hp[0]], 0));
                const __m128i f1 = __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[3]], 0),
                                                   __lsx_vldrepl_d(&k_bit4_mask[hp[2]], 0));
                const __m128i f2 = __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[5]], 0),
                                                   __lsx_vldrepl_d(&k_bit4_mask[hp[4]], 0));
                const __m128i f3 = __lsx_vilvl_d(__lsx_vldrepl_d(&k_bit4_mask[hp[7]], 0),
                                                   __lsx_vldrepl_d(&k_bit4_mask[hp[6]], 0));
                // Exact i16 accumulation: u in [0..7] => max |h| <= 4 * 2 * 7 * 127 = 7112 << 32767.
                __m128i h = dot16_i8_h_init(__lsx_vor_v(u0, f0), __lsx_vld(xg[g].qs, 0));
                h = dot16_i8_h_acc(h, __lsx_vor_v(u1, f1), __lsx_vld(xg[g].qs, 16));
                h = dot16_i8_h_acc(h, __lsx_vor_v(u2, f2), __lsx_vld(xg[g].qs, 32));
                h = dot16_i8_h_acc(h, __lsx_vor_v(u3, f3), __lsx_vld(xg[g].qs, 48));
                const int32_t dot_u = hsum_i16(h);
                sumf += (d0 * (float) blk[2 + g]) * ((float) dot_u * xg[g].d - 3.5f * xg[g].s);
            }
        }
        y[r] = sumf;
    }
#else
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        y[r] = dot_expert_row_q8(3, w + (size_t) r * rb, cols, qx, nullptr);
    }
#endif
}

// Fast S4_K matrix-vector (code=4; vshuf-free nibble unpack using vilvl/vilvh).
inline void mv_s4k_q8_fast(const uint8_t* w, size_t rb, int rows, int cols,
                           const sk::BlockQ8_1_G64* qx, float* y) {
    const int n_sb = cols / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(4);
#if defined(__loongarch_sx)
    const __m128i m4 = __lsx_vreplgr2vr_b(0x0F);
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float sumf = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = row + (size_t) sb * sbb;
            const float d0 = sq::fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8))) * (1.0f / 255.0f);
            const uint8_t* pl = blk + 6;
            const sk::BlockQ8_1_G64* xg = qx + (size_t) sb * 4;
            for (int g = 0; g < 4; ++g) {
                const __m128i lo0 = __lsx_vld(pl + g * 32, 0);
                const __m128i lo1 = __lsx_vld(pl + g * 32, 16);
                const __m128i e0 = __lsx_vand_v(lo0, m4);
                const __m128i o0 = __lsx_vsrli_b(lo0, 4);
                const __m128i e1 = __lsx_vand_v(lo1, m4);
                const __m128i o1 = __lsx_vsrli_b(lo1, 4);
                const __m128i u0 = __lsx_vilvl_b(o0, e0);
                const __m128i u1 = __lsx_vilvh_b(o0, e0);
                const __m128i u2 = __lsx_vilvl_b(o1, e1);
                const __m128i u3 = __lsx_vilvh_b(o1, e1);
                // Exact i16 accumulation: u in [0..15] => max |h| <= 4 * 2 * 15 * 127 = 15240 << 32767.
                __m128i h = dot16_i8_h_init(u0, __lsx_vld(xg[g].qs, 0));
                h = dot16_i8_h_acc(h, u1, __lsx_vld(xg[g].qs, 16));
                h = dot16_i8_h_acc(h, u2, __lsx_vld(xg[g].qs, 32));
                h = dot16_i8_h_acc(h, u3, __lsx_vld(xg[g].qs, 48));
                const int32_t dot_u = hsum_i16(h);
                sumf += (d0 * (float) blk[2 + g]) * ((float) dot_u * xg[g].d - 7.5f * xg[g].s);
            }
        }
        y[r] = sumf;
    }
#else
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        y[r] = dot_expert_row_q8(4, w + (size_t) r * rb, cols, qx, nullptr);
    }
#endif
}

inline void mv_expert_q8_fast(int code, const uint8_t* w, size_t rb, int rows, int cols,
                              const sk::BlockQ8_1_G64* qx, const uint8_t* e8p_tab, float* y) {
    switch (code) {
        case 1: mv_s15_q8_fast(w, rb, rows, cols, qx, y); return;
        case 3: mv_s3k_q8_fast(w, rb, rows, cols, qx, y); return;
        case 4: mv_s4k_q8_fast(w, rb, rows, cols, qx, y); return;
        case 6: mv_s6k_q8_fast(w, rb, rows, cols, qx, y); return;
        case 7: mv_s2e8p_q8_fast(w, rb, rows, cols, qx, e8p_tab, y); return;
        case 8: mv_s8k_q8_fast(w, rb, rows, cols, qx, y); return;
        default:
#pragma omp parallel for schedule(static) if (rows >= 64)
            for (int r = 0; r < rows; ++r) {
                y[r] = dot_expert_row_q8(code, w + (size_t) r * rb, cols, qx, e8p_tab);
            }
            return;
    }
}

}  // namespace strata::lggpu::q4fast
