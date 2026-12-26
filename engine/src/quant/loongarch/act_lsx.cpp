// src/quant/loongarch/act_lsx.cpp - LoongArch64 128-bit LSX activation quantizers (Arith::Generic, Isa::Lsx).
// Covers Q8_0, Q8_1, and Q8_K while preserving exact reference rounding semantics.
#include <lsxintrin.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../internal.hpp"
#include "../registry.hpp"
#include "strata/quant/act.hpp"

namespace strata::quant {
namespace lsx {

static inline __m128i as_i(__m128 v) {
    __m128i vi;
    std::memcpy(&vi, &v, sizeof(vi));
    return vi;
}

static inline __m128 as_f(__m128i v) {
    __m128 vf;
    std::memcpy(&vf, &v, sizeof(vf));
    return vf;
}

static inline float hmax_f32(__m128 v) {
    v = __lsx_vfmax_s(v, as_f(__lsx_vshuf4i_w(as_i(v), 0b01001110)));
    v = __lsx_vfmax_s(v, as_f(__lsx_vshuf4i_w(as_i(v), 0b10110001)));
    float out;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

static inline float block_amax_lsx(const float* xb, int n) {
    const __m128i abs_mask = __lsx_vreplgr2vr_w(0x7FFFFFFF);
    __m128 fm0 = as_f(__lsx_vreplgr2vr_w(0));
    __m128 fm1 = fm0;
    for (int j = 0; j < n; j += 8) {
        const __m128 a0 = as_f(__lsx_vand_v(__lsx_vld(xb + j, 0), abs_mask));
        const __m128 a1 = as_f(__lsx_vand_v(__lsx_vld(xb + j + 4, 0), abs_mask));
        fm0 = __lsx_vfmax_s(fm0, a0);
        fm1 = __lsx_vfmax_s(fm1, a1);
    }
    return hmax_f32(__lsx_vfmax_s(fm0, fm1));
}

static inline int32_t hsum_16_i8(const int8_t* p) {
    const __m128i v = __lsx_vld(p, 0);
    const __m128i s16 = __lsx_vhaddw_h_b(v, v);
    const __m128i s32 = __lsx_vhaddw_w_h(s16, s16);
    __m128i t = __lsx_vadd_w(s32, __lsx_vshuf4i_w(s32, 0b01001110));
    t = __lsx_vadd_w(t, __lsx_vshuf4i_w(t, 0b10110001));
    return __lsx_vpickve2gr_w(t, 0);
}

static inline __m128i roundf_to_i32_lsx(__m128 v) {
    // Bit-exact round-half-away-from-zero matching std::roundf for finite |v| <= 127.
    const __m128i abs_mask = __lsx_vreplgr2vr_w(0x7FFFFFFF);
    const __m128i sign_mask = __lsx_vreplgr2vr_w((int) 0x80000000u);
    const __m128 half = as_f(__lsx_vreplgr2vr_w(0x3F000000));
    const __m128i one_i = __lsx_vreplgr2vr_w(0x3F800000);
    const __m128 t = __lsx_vfrintrz_s(v);
    const __m128 frac = as_f(__lsx_vand_v(as_i(__lsx_vfsub_s(v, t)), abs_mask));
    const __m128i ge_half = __lsx_vfcmp_sle_s(half, frac);
    const __m128i sign = __lsx_vand_v(as_i(v), sign_mask);
    const __m128 inc = as_f(__lsx_vand_v(ge_half, __lsx_vor_v(one_i, sign)));
    return __lsx_vftintrz_w_s(__lsx_vfadd_s(t, inc));
}

static inline void q8_0_lsx(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK8_0 == 0);
    const int64_t nb = k / QK8_0;
    block_q8_0* STRATA_RESTRICT y = (block_q8_0*) vy;

    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK8_0;
        const float amax = block_amax_lsx(xb, QK8_0);
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);

        int32_t id_bits;
        std::memcpy(&id_bits, &id, sizeof(id_bits));
        const __m128 vid = as_f(__lsx_vreplgr2vr_w(id_bits));
        for (int j = 0; j < QK8_0; j += 16) {
            const __m128i i0 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j, 0)), vid));
            const __m128i i1 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 4, 0)), vid));
            const __m128i i2 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 8, 0)), vid));
            const __m128i i3 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 12, 0)), vid));
            const __m128i b = __lsx_vpickev_b(__lsx_vpickev_h(i3, i2), __lsx_vpickev_h(i1, i0));
            __lsx_vst(b, y[i].qs + j, 0);
        }
    }
}

static inline void q8_1_lsx(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int64_t nb = k / QK8_1;
    block_q8_1* STRATA_RESTRICT y = (block_q8_1*) vy;

    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK8_1;
        const float amax = block_amax_lsx(xb, QK8_1);
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);

        int32_t id_bits;
        std::memcpy(&id_bits, &id, sizeof(id_bits));
        const __m128 vid = as_f(__lsx_vreplgr2vr_w(id_bits));
        __m128i svec = __lsx_vreplgr2vr_w(0);
        for (int j = 0; j < QK8_1; j += 16) {
            const __m128i i0 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j, 0)), vid));
            const __m128i i1 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 4, 0)), vid));
            const __m128i i2 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 8, 0)), vid));
            const __m128i i3 = roundf_to_i32_lsx(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 12, 0)), vid));
            svec = __lsx_vadd_w(svec, __lsx_vadd_w(__lsx_vadd_w(i0, i1), __lsx_vadd_w(i2, i3)));
            const __m128i b = __lsx_vpickev_b(__lsx_vpickev_h(i3, i2), __lsx_vpickev_h(i1, i0));
            __lsx_vst(b, y[i].qs + j, 0);
        }
        __m128i t = __lsx_vadd_w(svec, __lsx_vshuf4i_w(svec, 0b01001110));
        t = __lsx_vadd_w(t, __lsx_vshuf4i_w(t, 0b10110001));
        const int32_t sum = __lsx_vpickve2gr_w(t, 0);
        y[i].s = fp32_to_fp16((float) sum * d);
    }
}

static inline void q8_K_lsx(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;
    block_q8_K* STRATA_RESTRICT y = (block_q8_K*) vy;

    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK_K;
        const __m128i abs_mask = __lsx_vreplgr2vr_w(0x7FFFFFFF);
        __m128 v_amax0 = as_f(__lsx_vreplgr2vr_w(0));
        __m128 v_maxv0 = v_amax0;
        __m128 v_amax1 = v_amax0;
        __m128 v_maxv1 = v_amax0;
        for (int j = 0; j < QK_K; j += 8) {
            const __m128 x0 = as_f(__lsx_vld(xb + j, 0));
            const __m128 a0 = as_f(__lsx_vand_v(as_i(x0), abs_mask));
            const __m128i gt0 = __lsx_vfcmp_slt_s(v_amax0, a0);
            v_amax0 = as_f(__lsx_vbitsel_v(as_i(v_amax0), as_i(a0), gt0));
            v_maxv0 = as_f(__lsx_vbitsel_v(as_i(v_maxv0), as_i(x0), gt0));

            const __m128 x1 = as_f(__lsx_vld(xb + j + 4, 0));
            const __m128 a1 = as_f(__lsx_vand_v(as_i(x1), abs_mask));
            const __m128i gt1 = __lsx_vfcmp_slt_s(v_amax1, a1);
            v_amax1 = as_f(__lsx_vbitsel_v(as_i(v_amax1), as_i(a1), gt1));
            v_maxv1 = as_f(__lsx_vbitsel_v(as_i(v_maxv1), as_i(x1), gt1));
        }
        const __m128i gtm = __lsx_vfcmp_slt_s(v_amax0, v_amax1);
        const __m128 v_amax = as_f(__lsx_vbitsel_v(as_i(v_amax0), as_i(v_amax1), gtm));
        const __m128 v_maxv = as_f(__lsx_vbitsel_v(as_i(v_maxv0), as_i(v_maxv1), gtm));
        float amax_lane[4], maxv_lane[4];
        std::memcpy(amax_lane, &v_amax, sizeof(amax_lane));
        std::memcpy(maxv_lane, &v_maxv, sizeof(maxv_lane));
        float amax = amax_lane[0];
        float max_v = maxv_lane[0];
        for (int lane = 1; lane < 4; ++lane) {
            if (amax_lane[lane] > amax) {
                amax = amax_lane[lane];
                max_v = maxv_lane[lane];
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_v;
        const __m128 vis = as_f(__lsx_vreplgr2vr_w([](float f) {
            int32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            return bits;
        }(iscale)));
        const __m128 magic = as_f(__lsx_vreplgr2vr_w(0x4B400000));  // 12582912.f
        const __m128i m_mant = __lsx_vreplgr2vr_w(0x007FFFFF);
        const __m128i m_bias = __lsx_vreplgr2vr_w(0x00400000);
        const __m128i m_127 = __lsx_vreplgr2vr_w(127);

        for (int j = 0; j < QK_K; j += 16) {
            const __m128i i0 = __lsx_vmin_w(
                __lsx_vsub_w(__lsx_vand_v(as_i(__lsx_vfadd_s(__lsx_vfmul_s(as_f(__lsx_vld(xb + j, 0)), vis), magic)),
                                          m_mant),
                             m_bias),
                m_127);
            const __m128i i1 = __lsx_vmin_w(
                __lsx_vsub_w(__lsx_vand_v(as_i(__lsx_vfadd_s(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 4, 0)), vis), magic)),
                                          m_mant),
                             m_bias),
                m_127);
            const __m128i i2 = __lsx_vmin_w(
                __lsx_vsub_w(__lsx_vand_v(as_i(__lsx_vfadd_s(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 8, 0)), vis), magic)),
                                          m_mant),
                             m_bias),
                m_127);
            const __m128i i3 = __lsx_vmin_w(
                __lsx_vsub_w(__lsx_vand_v(as_i(__lsx_vfadd_s(__lsx_vfmul_s(as_f(__lsx_vld(xb + j + 12, 0)), vis), magic)),
                                          m_mant),
                             m_bias),
                m_127);
            const __m128i h01 = __lsx_vpickev_h(i1, i0);
            const __m128i h23 = __lsx_vpickev_h(i3, i2);
            const __m128i b = __lsx_vpickev_b(h23, h01);
            __lsx_vst(b, y[i].qs + j, 0);
            y[i].bsums[j / 16] = (int16_t) hsum_16_i8(y[i].qs + j);
        }
        y[i].d = 1.0f / iscale;
    }
}

}  // namespace lsx

ActTable lsx_act_table() noexcept {
    static const ActKernel k[] = {
        {lsx::q8_0_lsx, Type::Q8_0, Arith::Generic, Isa::Lsx, "lsx_q8_0"},
        {lsx::q8_1_lsx, Type::Q8_1, Arith::Generic, Isa::Lsx, "lsx_q8_1"},
        {lsx::q8_K_lsx, Type::Q8_K, Arith::Generic, Isa::Lsx, "lsx_q8_K"},
    };
    return {k, (int) (sizeof k / sizeof k[0])};
}

}  // namespace strata::quant
