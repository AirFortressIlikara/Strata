// src/quant/loongarch/act_lasx.cpp - LoongArch64 256-bit LASX activation quantizers (Arith::Generic, Isa::Lasx).
// Covers Q8_0, Q8_1, and Q8_K while preserving exact reference rounding semantics.
#include <lasxintrin.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../internal.hpp"
#include "../registry.hpp"
#include "strata/quant/act.hpp"

namespace strata::quant {
namespace lasx {

static inline __m256i as_i(__m256 v) {
    __m256i vi;
    std::memcpy(&vi, &v, sizeof(vi));
    return vi;
}

static inline __m256 as_f(__m256i v) {
    __m256 vf;
    std::memcpy(&vf, &v, sizeof(vf));
    return vf;
}

static inline float hmax_f32(__m256 v) {
    v = __lasx_xvfmax_s(v, as_f(__lasx_xvshuf4i_w(as_i(v), 0b01001110)));
    v = __lasx_xvfmax_s(v, as_f(__lasx_xvshuf4i_w(as_i(v), 0b10110001)));
    const int32_t b0 = __lasx_xvpickve2gr_w(as_i(v), 0);
    const int32_t b1 = __lasx_xvpickve2gr_w(as_i(v), 4);
    float f0, f1;
    std::memcpy(&f0, &b0, sizeof(f0));
    std::memcpy(&f1, &b1, sizeof(f1));
    return std::max(f0, f1);
}

static inline float block_amax_lasx(const float* xb, int n) {
    const __m256i abs_mask = __lasx_xvreplgr2vr_w(0x7FFFFFFF);
    __m256 fm0 = as_f(__lasx_xvreplgr2vr_w(0));
    __m256 fm1 = fm0;
    for (int j = 0; j < n; j += 16) {
        const __m256 a0 = as_f(__lasx_xvand_v(__lasx_xvld(xb + j, 0), abs_mask));
        const __m256 a1 = as_f(__lasx_xvand_v(__lasx_xvld(xb + j + 8, 0), abs_mask));
        fm0 = __lasx_xvfmax_s(fm0, a0);
        fm1 = __lasx_xvfmax_s(fm1, a1);
    }
    return hmax_f32(__lasx_xvfmax_s(fm0, fm1));
}

static inline void hsum_2x16_i8(const int8_t* p, int16_t* out0, int16_t* out1) {
    const __m256i v = __lasx_xvld(p, 0);
    const __m256i s16 = __lasx_xvhaddw_h_b(v, v);
    const __m256i s32 = __lasx_xvhaddw_w_h(s16, s16);
    __m256i t = __lasx_xvadd_w(s32, __lasx_xvshuf4i_w(s32, 0b01001110));
    t = __lasx_xvadd_w(t, __lasx_xvshuf4i_w(t, 0b10110001));
    *out0 = (int16_t) __lasx_xvpickve2gr_w(t, 0);
    *out1 = (int16_t) __lasx_xvpickve2gr_w(t, 4);
}

static inline __m256i roundf_to_i32_lasx(__m256 v) {
    // Bit-exact round-half-away-from-zero matching std::roundf for finite |v| <= 127.
    const __m256i abs_mask = __lasx_xvreplgr2vr_w(0x7FFFFFFF);
    const __m256i sign_mask = __lasx_xvreplgr2vr_w((int) 0x80000000u);
    const __m256 half = as_f(__lasx_xvreplgr2vr_w(0x3F000000));
    const __m256i one_i = __lasx_xvreplgr2vr_w(0x3F800000);
    const __m256 t = __lasx_xvfrintrz_s(v);
    const __m256 frac = as_f(__lasx_xvand_v(as_i(__lasx_xvfsub_s(v, t)), abs_mask));
    const __m256i ge_half = __lasx_xvfcmp_sle_s(half, frac);
    const __m256i sign = __lasx_xvand_v(as_i(v), sign_mask);
    const __m256 inc = as_f(__lasx_xvand_v(ge_half, __lasx_xvor_v(one_i, sign)));
    return __lasx_xvftintrz_w_s(__lasx_xvfadd_s(t, inc));
}

static inline void q8_0_lasx(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK8_0 == 0);
    const int64_t nb = k / QK8_0;
    block_q8_0* STRATA_RESTRICT y = (block_q8_0*) vy;

    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK8_0;
        const float amax = block_amax_lasx(xb, QK8_0);
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);

        int32_t id_bits;
        std::memcpy(&id_bits, &id, sizeof(id_bits));
        const __m256 vid = as_f(__lasx_xvreplgr2vr_w(id_bits));
        const __m256i i0 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb, 0)), vid));
        const __m256i i1 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + 8, 0)), vid));
        const __m256i i2 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + 16, 0)), vid));
        const __m256i i3 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + 24, 0)), vid));
        const __m256i h01 = __lasx_xvpermi_d(__lasx_xvpickev_h(i1, i0), 0xD8);
        const __m256i h23 = __lasx_xvpermi_d(__lasx_xvpickev_h(i3, i2), 0xD8);
        const __m256i b = __lasx_xvpermi_d(__lasx_xvpickev_b(h23, h01), 0xD8);
        __lasx_xvst(b, y[i].qs, 0);
    }
}

static inline void q8_1_lasx(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int64_t nb = k / QK8_1;
    block_q8_1* STRATA_RESTRICT y = (block_q8_1*) vy;

    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK8_1;
        const float amax = block_amax_lasx(xb, QK8_1);
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);

        int32_t id_bits;
        std::memcpy(&id_bits, &id, sizeof(id_bits));
        const __m256 vid = as_f(__lasx_xvreplgr2vr_w(id_bits));
        const __m256i i0 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb, 0)), vid));
        const __m256i i1 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + 8, 0)), vid));
        const __m256i i2 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + 16, 0)), vid));
        const __m256i i3 = roundf_to_i32_lasx(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + 24, 0)), vid));
        const __m256i svec = __lasx_xvadd_w(__lasx_xvadd_w(i0, i1), __lasx_xvadd_w(i2, i3));
        const __m256i h01 = __lasx_xvpermi_d(__lasx_xvpickev_h(i1, i0), 0xD8);
        const __m256i h23 = __lasx_xvpermi_d(__lasx_xvpickev_h(i3, i2), 0xD8);
        const __m256i b = __lasx_xvpermi_d(__lasx_xvpickev_b(h23, h01), 0xD8);
        __lasx_xvst(b, y[i].qs, 0);
        __m256i t = __lasx_xvadd_w(svec, __lasx_xvshuf4i_w(svec, 0b01001110));
        t = __lasx_xvadd_w(t, __lasx_xvshuf4i_w(t, 0b10110001));
        const int32_t sum = __lasx_xvpickve2gr_w(t, 0) + __lasx_xvpickve2gr_w(t, 4);
        y[i].s = fp32_to_fp16((float) sum * d);
    }
}

static inline void q8_K_lasx(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;
    block_q8_K* STRATA_RESTRICT y = (block_q8_K*) vy;

    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK_K;
        const __m256i abs_mask = __lasx_xvreplgr2vr_w(0x7FFFFFFF);
        __m256 v_amax0 = as_f(__lasx_xvreplgr2vr_w(0));
        __m256 v_maxv0 = v_amax0;
        __m256 v_amax1 = v_amax0;
        __m256 v_maxv1 = v_amax0;
        for (int j = 0; j < QK_K; j += 16) {
            const __m256 x0 = as_f(__lasx_xvld(xb + j, 0));
            const __m256 a0 = as_f(__lasx_xvand_v(as_i(x0), abs_mask));
            const __m256i gt0 = __lasx_xvfcmp_slt_s(v_amax0, a0);
            v_amax0 = as_f(__lasx_xvbitsel_v(as_i(v_amax0), as_i(a0), gt0));
            v_maxv0 = as_f(__lasx_xvbitsel_v(as_i(v_maxv0), as_i(x0), gt0));

            const __m256 x1 = as_f(__lasx_xvld(xb + j + 8, 0));
            const __m256 a1 = as_f(__lasx_xvand_v(as_i(x1), abs_mask));
            const __m256i gt1 = __lasx_xvfcmp_slt_s(v_amax1, a1);
            v_amax1 = as_f(__lasx_xvbitsel_v(as_i(v_amax1), as_i(a1), gt1));
            v_maxv1 = as_f(__lasx_xvbitsel_v(as_i(v_maxv1), as_i(x1), gt1));
        }
        const __m256i gtm = __lasx_xvfcmp_slt_s(v_amax0, v_amax1);
        const __m256 v_amax = as_f(__lasx_xvbitsel_v(as_i(v_amax0), as_i(v_amax1), gtm));
        const __m256 v_maxv = as_f(__lasx_xvbitsel_v(as_i(v_maxv0), as_i(v_maxv1), gtm));
        float amax_lane[8], maxv_lane[8];
        std::memcpy(amax_lane, &v_amax, sizeof(amax_lane));
        std::memcpy(maxv_lane, &v_maxv, sizeof(maxv_lane));
        float amax = amax_lane[0];
        float max_v = maxv_lane[0];
        for (int lane = 1; lane < 8; ++lane) {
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
        int32_t iscale_bits;
        std::memcpy(&iscale_bits, &iscale, sizeof(iscale_bits));
        const __m256 vis = as_f(__lasx_xvreplgr2vr_w(iscale_bits));
        const __m256 magic = as_f(__lasx_xvreplgr2vr_w(0x4B400000));  // 12582912.f
        const __m256i m_mant = __lasx_xvreplgr2vr_w(0x007FFFFF);
        const __m256i m_bias = __lasx_xvreplgr2vr_w(0x00400000);
        const __m256i m_127 = __lasx_xvreplgr2vr_w(127);

        for (int j = 0; j < QK_K; j += 32) {
            const __m256i i0 = __lasx_xvmin_w(
                __lasx_xvsub_w(__lasx_xvand_v(as_i(__lasx_xvfadd_s(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + j, 0)), vis), magic)),
                                              m_mant),
                               m_bias),
                m_127);
            const __m256i i1 = __lasx_xvmin_w(
                __lasx_xvsub_w(__lasx_xvand_v(as_i(__lasx_xvfadd_s(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + j + 8, 0)), vis), magic)),
                                              m_mant),
                               m_bias),
                m_127);
            const __m256i i2 = __lasx_xvmin_w(
                __lasx_xvsub_w(__lasx_xvand_v(as_i(__lasx_xvfadd_s(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + j + 16, 0)), vis), magic)),
                                              m_mant),
                               m_bias),
                m_127);
            const __m256i i3 = __lasx_xvmin_w(
                __lasx_xvsub_w(__lasx_xvand_v(as_i(__lasx_xvfadd_s(__lasx_xvfmul_s(as_f(__lasx_xvld(xb + j + 24, 0)), vis), magic)),
                                              m_mant),
                               m_bias),
                m_127);
            // xvpickev operates inside each 128-bit lane; xvpermi.d (0xD8 = 3,1,2,0) restores linear order:
            //   h01 = [i0_lo, i1_lo | i0_hi, i1_hi] -> permute -> [i0_lo, i0_hi | i1_lo, i1_hi]
            const __m256i h01 = __lasx_xvpermi_d(__lasx_xvpickev_h(i1, i0), 0xD8);
            const __m256i h23 = __lasx_xvpermi_d(__lasx_xvpickev_h(i3, i2), 0xD8);
            const __m256i b = __lasx_xvpermi_d(__lasx_xvpickev_b(h23, h01), 0xD8);
            __lasx_xvst(b, y[i].qs + j, 0);
            hsum_2x16_i8(y[i].qs + j, &y[i].bsums[j / 16], &y[i].bsums[j / 16 + 1]);
        }
        y[i].d = 1.0f / iscale;
    }
}

}  // namespace lasx

ActTable lasx_act_table() noexcept {
    static const ActKernel k[] = {
        {lasx::q8_0_lasx, Type::Q8_0, Arith::Generic, Isa::Lasx, "lasx_q8_0"},
        {lasx::q8_1_lasx, Type::Q8_1, Arith::Generic, Isa::Lasx, "lasx_q8_1"},
        {lasx::q8_K_lasx, Type::Q8_K, Arith::Generic, Isa::Lasx, "lasx_q8_K"},
    };
    return {k, (int) (sizeof k / sizeof k[0])};
}

}  // namespace strata::quant
