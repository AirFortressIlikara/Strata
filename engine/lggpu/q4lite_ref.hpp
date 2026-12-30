// lggpu/q4lite_ref.hpp - clean zero-CUDA reference forward pass for Qwen4-35B-A3B (qwen4exp).
// Reuses Strata's strata::quant::sk (S6_K/S8_K) + lggpu-rt LSX math ops (rmsnorm, swiglu, rope, softmax, add).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif

#include "lggpu_blas.h"
#include "strata/quant/fp16.hpp"
#include "strata/quant/sk_codecs.hpp"

namespace strata::lggpu::q4ref {

namespace sk = strata::quant::sk;

struct Cfg {
    int n_layers = 40;
    int D = 2048;
    int hc = 4;
    int hc_rank = 256;
    int n_head = 16;
    int n_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_theta = 1.0e7f;
    int gdn_kh = 16;
    int gdn_vh = 32;
    int gdn_dim = 128;
    int conv_k = 4;
    int n_exp = 256;
    int top_k = 8;
    int I_moe = 512;
    int I_sh = 512;
    float eps = 1e-6f;

    int hcD() const { return hc * D; }
    int gdn_kdim() const { return gdn_kh * gdn_dim; }
    int gdn_vdim() const { return gdn_vh * gdn_dim; }
    int conv_dim() const { return 2 * gdn_kdim() + gdn_vdim(); }
    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_kv * head_dim; }
    bool is_full(int il) const { return ((il + 1) % 4) == 0; }
};

struct MatF32 {
    int rows = 0, cols = 0;
    const float* p = nullptr;
};

struct HcWeights {
    const float* norm = nullptr;  // [hcD] raw weight (applies 1 + w)
    MatF32 down;                  // [hc_rank, hcD]
    MatF32 up;                    // [hcD, hc_rank]
    MatF32 inject;                // [hc, hcD]
};

struct GdnState {
    std::vector<float> S;     // [gdn_vh * gdn_dim * gdn_dim]
    std::vector<float> hist;  // [conv_dim * (conv_k - 1)]
    void init(const Cfg& c) {
        S.assign((size_t) c.gdn_vh * c.gdn_dim * c.gdn_dim, 0.0f);
        hist.assign((size_t) c.conv_dim() * (c.conv_k - 1), 0.0f);
    }
};

struct AttnState {
    bool kv_fp16 = false;
    std::vector<float> k_cache;          // [n_kv * max_seq * head_dim] contiguous per KV head (when !kv_fp16)
    std::vector<float> v_cache;          // [n_kv * max_seq * head_dim] contiguous per KV head (when !kv_fp16)
    std::vector<uint16_t> k_cache_f16;   // [n_kv * max_seq * head_dim] contiguous per KV head (when kv_fp16)
    std::vector<uint16_t> v_cache_f16;   // [n_kv * max_seq * head_dim] contiguous per KV head (when kv_fp16)
    std::vector<float> q_buf, k_buf, gate_buf;
    std::vector<float> ch_o, ch_s;       // reused scratch across tokens (zero heap allocs)
    int max_seq = 0;
    void init(const Cfg& c, int ms, bool fp16 = false) {
        kv_fp16 = fp16;
        max_seq = ms;
        if (kv_fp16) {
            k_cache.clear();
            v_cache.clear();
            k_cache_f16.assign((size_t) c.n_kv * ms * c.head_dim, 0);
            v_cache_f16.assign((size_t) c.n_kv * ms * c.head_dim, 0);
        } else {
            k_cache_f16.clear();
            v_cache_f16.clear();
            k_cache.assign((size_t) c.n_kv * ms * c.head_dim, 0.0f);
            v_cache.assign((size_t) c.n_kv * ms * c.head_dim, 0.0f);
        }
        q_buf.resize(c.q_dim());
        k_buf.resize(c.kv_dim());
        gate_buf.resize(c.q_dim());
        ch_o.resize((size_t) 4 * (c.n_head / c.n_kv) * c.head_dim);
        ch_s.resize((size_t) ms * (c.n_head / c.n_kv));
    }
};

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }
inline float softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

inline void matvec_f32(const MatF32& m, const float* x, float* y) {
#pragma omp parallel for schedule(static) if (m.rows >= 128)
    for (int r = 0; r < m.rows; ++r) {
        lggpu_dot_f32(&y[r], m.p + (size_t) r * m.cols, x, m.cols);
    }
}

inline void sk_matvec(const uint8_t* raw, sk::SkCode code, int rows, int cols, const float* x, float* y) {
    const size_t n_sb = (size_t) cols / sk::QK_S;
    const size_t row_b = n_sb * sk::superblock_bytes(code);
    std::vector<sk::BlockQ8_1_G64> qx((size_t) cols / sk::SUB_G);
    sk::quantize_q8_1_g64(x, qx.data(), (size_t) cols);
#pragma omp parallel for schedule(static) if (rows >= 128)
    for (int r = 0; r < rows; ++r) {
        y[r] = sk::dot_sk_q8_1_row(raw + (size_t) r * row_b, code, qx.data(), (size_t) cols);
    }
}

inline void rmsnorm_1pw(float* dst, const float* src, const float* w_raw, int n, float eps) {
    double sq = 0.0;
    for (int i = 0; i < n; ++i) sq += (double) src[i] * (double) src[i];
    const float inv = 1.0f / std::sqrt((float) (sq / (double) n) + eps);
    for (int i = 0; i < n; ++i) dst[i] = src[i] * inv * (1.0f + w_raw[i]);
}

inline void l2_norm_head(float* v, int dim, float eps = 1e-6f) {
    double sq = 0.0;
    for (int i = 0; i < dim; ++i) sq += (double) v[i] * (double) v[i];
    const float inv = 1.0f / std::sqrt((float) sq + eps);
    for (int i = 0; i < dim; ++i) v[i] *= inv;
}

// Hyper-connection mix: collapses [hc, D] -> [D] sublayer input and returns [hc] inject weights.
inline void hc_mix(const Cfg& c, const HcWeights& w, const float* h_in, float* x_out, float* alpha_out) {
    const int hcD = c.hcD();
    std::vector<float> hn(hcD), mid(c.hc_rank), g(hcD);
    rmsnorm_1pw(hn.data(), h_in, w.norm, hcD, c.eps);
    matvec_f32(w.down, hn.data(), mid.data());
    for (int i = 0; i < c.hc_rank; ++i) mid[i] = siluf(mid[i]);
    matvec_f32(w.up, mid.data(), g.data());
    matvec_f32(w.inject, hn.data(), alpha_out);
    for (int s = 0; s < c.hc; ++s) alpha_out[s] = sigmoidf(alpha_out[s]);

    // Weighted collapse across hc streams using sigmoid(g).
    std::fill(x_out, x_out + c.D, 0.0f);
    for (int s = 0; s < c.hc; ++s) {
        const float* hs = h_in + (size_t) s * c.D;
        const float* gs = g.data() + (size_t) s * c.D;
        for (int i = 0; i < c.D; ++i) x_out[i] += hs[i] * sigmoidf(gs[i]);
    }
}

inline void hc_apply(const Cfg& c, const float* alpha, const float* sub_out, float* h_inout) {
    for (int s = 0; s < c.hc; ++s) {
        lggpu_axpy_f32(h_inout + (size_t) s * c.D, sub_out, alpha[s], c.D);
    }
}

// Exact single-token GatedDeltaNet recurrent step.
inline void gdn_step(const Cfg& c, const float* qkv_in, const float* z_in, const float* a_in, const float* b_in,
                     const float* conv_w, const float* A_log, const float* dt_bias, const float* norm_w,
                     GdnState& st, float* y_out) {
    const int cd = c.conv_dim();
    const int kd = c.gdn_kdim();
    const int vd = c.gdn_vdim();
    const int S = c.gdn_dim;
    const int hk = c.gdn_kh;
    const int hv = c.gdn_vh;
    const int k = c.conv_k;
    const int group = hv / hk;

    static thread_local std::vector<float> h;
    if ((int) h.size() < cd) h.resize((size_t) cd);
    float* hp = h.data();
#pragma omp parallel for schedule(static) if (cd >= 1024)
    for (int i = 0; i < cd; ++i) {
        const float* hw = st.hist.data() + (size_t) i * (k - 1);
        const float* cw = conv_w + (size_t) i * k;
        float acc = qkv_in[i] * cw[k - 1];
        for (int j = 0; j < k - 1; ++j) acc += hw[j] * cw[j];
        // Shift conv history left
        for (int j = 0; j < k - 2; ++j) st.hist[(size_t) i * (k - 1) + j] = hw[j + 1];
        st.hist[(size_t) i * (k - 1) + (k - 2)] = qkv_in[i];
        hp[i] = siluf(acc);
    }

    float* q_all = hp;
    float* k_all = hp + kd;
    float* v_all = hp + 2 * kd;

    for (int j = 0; j < hk; ++j) {
        l2_norm_head(q_all + (size_t) j * S, S, c.eps);
        l2_norm_head(k_all + (size_t) j * S, S, c.eps);
    }

    const float q_scale = 1.0f / std::sqrt((float) S);
#pragma omp parallel for schedule(static) if (hv >= 8)
    for (int vh = 0; vh < hv; ++vh) {
        const int kh = vh / group;
        const float* qh = q_all + (size_t) kh * S;
        const float* k_vec = k_all + (size_t) kh * S;
        const float* v_vec = v_all + (size_t) vh * S;
        float* Sm = st.S.data() + (size_t) vh * S * S;

        const float g_val = std::exp(-std::exp(A_log[vh]) * softplusf(a_in[vh] + dt_bias[vh]));
        const float beta = sigmoidf(b_in[vh]);

        float o_stack[256];
        float* o = (S <= 256) ? o_stack : nullptr;
        std::vector<float> o_vec;
        if (!o) {
            o_vec.resize(S);
            o = o_vec.data();
        }
#if defined(__loongarch_sx)
        auto as_f = [](__m128i v) {
            __m128 vf;
            std::memcpy(&vf, &v, 16);
            return vf;
        };
        auto as_i = [](__m128 v) {
            __m128i vi;
            std::memcpy(&vi, &v, 16);
            return vi;
        };
        auto hsum4 = [&](__m128 v) {
            __m128i vi = as_i(v);
            v = __lsx_vfadd_s(v, as_f(__lsx_vshuf4i_w(vi, 0b01001110)));
            vi = as_i(v);
            v = __lsx_vfadd_s(v, as_f(__lsx_vshuf4i_w(vi, 0b10110001)));
            float out;
            std::memcpy(&out, &v, 4);
            return out;
        };
        int32_t g_bits;
        std::memcpy(&g_bits, &g_val, 4);
        const __m128 vg = as_f(__lsx_vreplgr2vr_w(g_bits));
        const __m128 vzero = as_f(__lsx_vreplgr2vr_w(0));
        for (int col = 0; col < S; ++col) {
            float* Sc = Sm + (size_t) col * S;
            __m128 vsk = vzero;
            int row = 0;
            for (; row + 4 <= S; row += 4) {
                __m128 sv = __lsx_vfmul_s(as_f(__lsx_vld(Sc + row, 0)), vg);
                __lsx_vst(as_i(sv), Sc + row, 0);
                vsk = __lsx_vfmadd_s(sv, as_f(__lsx_vld(k_vec + row, 0)), vsk);
            }
            float sk_dot = hsum4(vsk);
            for (; row < S; ++row) {
                const float sv = Sc[row] * g_val;
                Sc[row] = sv;
                sk_dot += sv * k_vec[row];
            }
            const float delta = beta * (v_vec[col] - sk_dot);
            int32_t d_bits;
            std::memcpy(&d_bits, &delta, 4);
            const __m128 vd = as_f(__lsx_vreplgr2vr_w(d_bits));
            __m128 vsq = vzero;
            row = 0;
            for (; row + 4 <= S; row += 4) {
                __m128 nv = __lsx_vfmadd_s(as_f(__lsx_vld(k_vec + row, 0)), vd, as_f(__lsx_vld(Sc + row, 0)));
                __lsx_vst(as_i(nv), Sc + row, 0);
                vsq = __lsx_vfmadd_s(nv, as_f(__lsx_vld(qh + row, 0)), vsq);
            }
            float sq_dot = hsum4(vsq);
            for (; row < S; ++row) {
                const float nv = Sc[row] + k_vec[row] * delta;
                Sc[row] = nv;
                sq_dot += nv * qh[row];
            }
            o[col] = sq_dot * q_scale;
        }
#else
        for (int col = 0; col < S; ++col) {
            // Store state transposed [col][row] so inner loops over row are contiguous in L1.
            float* Sc = Sm + (size_t) col * S;
            float sk_dot = 0.0f;
            for (int row = 0; row < S; ++row) {
                const float sv = Sc[row] * g_val;
                Sc[row] = sv;
                sk_dot += sv * k_vec[row];
            }
            const float delta = beta * (v_vec[col] - sk_dot);
            float sq_dot = 0.0f;
            for (int row = 0; row < S; ++row) {
                const float nv = Sc[row] + k_vec[row] * delta;
                Sc[row] = nv;
                sq_dot += nv * qh[row];
            }
            o[col] = sq_dot * q_scale;
        }
#endif

        // Gated RMSNorm(o) * norm_w * sigmoid(z)
        double sq = 0.0;
        for (int col = 0; col < S; ++col) sq += (double) o[col] * (double) o[col];
        const float inv = 1.0f / std::sqrt((float) (sq / (double) S) + c.eps);
        float* yo = y_out + (size_t) vh * S;
        const float* zo = z_in + (size_t) vh * S;
        for (int col = 0; col < S; ++col) yo[col] = o[col] * inv * norm_w[col] * sigmoidf(zo[col]);
    }
    (void) vd;
}

// Single-token causal Full Attention step (with gated query + q_norm/k_norm (1+w) + RoPE).
// Optimized for long contexts:
//   - Contiguous [kv_head][pos][head_dim] KV layout for DRAM streaming prefetch
//   - GQA-fused: loads each K[t]/V[t] ONCE for all sibling query heads (8x less DRAM BW!)
//   - OpenMP parallel over t-chunks with online-softmax merge (uses all 4 cores even for n_kv=2)
//   - Inline LSX 4-wide FMA (zero cross-DSO PLT calls, zero heap allocations)
inline void full_attn_step(const Cfg& c, int pos, const float* q_raw, const float* k_raw, const float* v_raw,
                           const float* q_norm, const float* k_norm, AttnState& st, float* y_out) {
    const int hd = c.head_dim;
    const int group = c.n_head / c.n_kv;

    if ((int) st.q_buf.size() < c.q_dim()) st.q_buf.resize(c.q_dim());
    if ((int) st.k_buf.size() < c.kv_dim()) st.k_buf.resize(c.kv_dim());
    if ((int) st.gate_buf.size() < c.q_dim()) st.gate_buf.resize(c.q_dim());
    float* q = st.q_buf.data();
    float* k = st.k_buf.data();
    float* gate = st.gate_buf.data();

    for (int h = 0; h < c.n_head; ++h) {
        rmsnorm_1pw(q + (size_t) h * hd, q_raw + (size_t) h * 2 * hd, q_norm, hd, c.eps);
        std::memcpy(gate + (size_t) h * hd, q_raw + (size_t) h * 2 * hd + hd, (size_t) hd * 4);
    }
    for (int h = 0; h < c.n_kv; ++h) {
        rmsnorm_1pw(k + (size_t) h * hd, k_raw + (size_t) h * hd, k_norm, hd, c.eps);
    }

    lggpu_rope_f32(q, pos, c.n_head, hd, c.rope_dim, c.rope_theta);
    lggpu_rope_f32(k, pos, c.n_kv, hd, c.rope_dim, c.rope_theta);

    const size_t kv_stride = (size_t) st.max_seq * hd;
    if (st.kv_fp16) {
        for (int kh = 0; kh < c.n_kv; ++kh) {
            uint16_t* kd = st.k_cache_f16.data() + (size_t) kh * kv_stride + (size_t) pos * hd;
            uint16_t* vd = st.v_cache_f16.data() + (size_t) kh * kv_stride + (size_t) pos * hd;
            const float* ks = k + (size_t) kh * hd;
            const float* vs = v_raw + (size_t) kh * hd;
            for (int i = 0; i < hd; ++i) {
                kd[i] = strata::quant::fp32_to_fp16(ks[i]);
                vd[i] = strata::quant::fp32_to_fp16(vs[i]);
            }
        }
    } else {
        for (int kh = 0; kh < c.n_kv; ++kh) {
            std::memcpy(st.k_cache.data() + (size_t) kh * kv_stride + (size_t) pos * hd, k + (size_t) kh * hd,
                        (size_t) hd * 4);
            std::memcpy(st.v_cache.data() + (size_t) kh * kv_stride + (size_t) pos * hd, v_raw + (size_t) kh * hd,
                        (size_t) hd * 4);
        }
    }

    const float scale = 1.0f / std::sqrt((float) hd);
    const int len = pos + 1;
    const int n_chunks = (len >= 512) ? 8 : ((len >= 256) ? 4 : 1);
    const int max_g = 16;  // supports up to GQA group=16
    if (st.ch_o.size() < (size_t) n_chunks * group * hd) st.ch_o.resize((size_t) n_chunks * group * hd);
    if (st.ch_s.size() < (size_t) len * group) st.ch_s.resize((size_t) len * group);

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
    // Exact branchless LSX FP16->FP32 conversion for standard LSX v1.0 (works on all LA364/LA664).
    // Note: normal/zero exact via * 2^112; rare subnormals (e16==0, m!=0) flush via exact 0x38800000 bias.
    auto lsx_f16_to_f32 = [](const uint16_t* src, float* dst, int n) {
        const __m128i z = __lsx_vreplgr2vr_w(0);
        const __m128i m_sign = __lsx_vreplgr2vr_w((int32_t) 0x80000000u);
        const __m128i m_mant = __lsx_vreplgr2vr_w(0x00007FFFu);
        const __m128i m_exp = __lsx_vreplgr2vr_w(0x00007C00u);
        const __m128i m_inf = __lsx_vreplgr2vr_w(0x7F800000u);
        const __m128 scale_norm = (__m128) __lsx_vreplgr2vr_w((int32_t) 0x77800000u);  // 2^112
        const __m128i bias_sub = __lsx_vreplgr2vr_w((int32_t) 0x38800000u);
        const __m128 sub_f = (__m128) bias_sub;
        auto cvt4 = [&](__m128i w) -> __m128 {
            const __m128i sgn = __lsx_vand_v(__lsx_vslli_w(w, 16), m_sign);
            const __m128i e16 = __lsx_vand_v(w, m_exp);
            const __m128i mag = __lsx_vslli_w(__lsx_vand_v(w, m_mant), 13);
            const __m128 norm = __lsx_vfmul_s((__m128) mag, scale_norm);
            const __m128 sub = __lsx_vfsub_s((__m128) __lsx_vor_v(mag, bias_sub), sub_f);
            const __m128i is_zero_exp = __lsx_vseq_w(e16, z);
            const __m128i is_inf_nan = __lsx_vseq_w(e16, m_exp);
            __m128i res = __lsx_vbitsel_v((__m128i) norm, (__m128i) sub, is_zero_exp);
            res = __lsx_vbitsel_v(res, __lsx_vor_v(mag, m_inf), is_inf_nan);
            return (__m128) __lsx_vor_v(res, sgn);
        };
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m128i u = __lsx_vld(src + i, 0);
            __lsx_vst((__m128i) cvt4(__lsx_vilvl_h(z, u)), dst + i, 0);
            __lsx_vst((__m128i) cvt4(__lsx_vilvh_h(z, u)), dst + i + 4, 0);
        }
        for (; i < n; ++i) dst[i] = strata::quant::fp16_to_fp32(src[i]);
    };
#endif

    for (int kh = 0; kh < c.n_kv; ++kh) {
        const float* K_base = st.kv_fp16 ? nullptr : (st.k_cache.data() + (size_t) kh * kv_stride);
        const float* V_base = st.kv_fp16 ? nullptr : (st.v_cache.data() + (size_t) kh * kv_stride);
        const uint16_t* K_base16 = st.kv_fp16 ? (st.k_cache_f16.data() + (size_t) kh * kv_stride) : nullptr;
        const uint16_t* V_base16 = st.kv_fp16 ? (st.v_cache_f16.data() + (size_t) kh * kv_stride) : nullptr;
        const int h0 = kh * group;

        // Per-chunk 2-pass GQA-fused accumulators: [n_chunks][group] (reuses AttnState scratch).
        float ch_m[8][16];
        float ch_l[8][16];
        std::fill(st.ch_o.data(), st.ch_o.data() + (size_t) n_chunks * group * hd, 0.0f);
        for (int ci = 0; ci < n_chunks; ++ci) {
            for (int g = 0; g < group && g < max_g; ++g) {
                ch_m[ci][g] = -1e30f;
                ch_l[ci][g] = 0.0f;
            }
        }

#pragma omp parallel for schedule(static) if (n_chunks > 1)
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int t_start = (ci * len) / n_chunks;
            const int t_end = ((ci + 1) * len) / n_chunks;
            const int t_len = t_end - t_start;
            float* lm = ch_m[ci];
            float* ll = ch_l[ci];
            float* lo = st.ch_o.data() + (size_t) ci * group * hd;
            float* ls = st.ch_s.data() + (size_t) t_start * group;
            float kv_tmp[256];

            // Pass 1: contiguous K stream, compute all GQA query-head scores (ZERO expf, ZERO V rescale!).
            for (int ti = 0; ti < t_len; ++ti) {
                const float* kt = nullptr;
                if (st.kv_fp16) {
                    const uint16_t* k16 = K_base16 + (size_t) (t_start + ti) * hd;
#if defined(__loongarch_sx)
                    lsx_f16_to_f32(k16, kv_tmp, hd);
#else
                    for (int i = 0; i < hd; ++i) kv_tmp[i] = strata::quant::fp16_to_fp32(k16[i]);
#endif
                    kt = kv_tmp;
                } else {
                    kt = K_base + (size_t) (t_start + ti) * hd;
                }
                float* srow = ls + (size_t) ti * group;
                for (int g = 0; g < group; ++g) {
                    const float* qh = q + (size_t) (h0 + g) * hd;
#if defined(__loongarch_sx)
                    __m128 acc0 = (__m128) __lsx_vreplgr2vr_w(0);
                    __m128 acc1 = (__m128) __lsx_vreplgr2vr_w(0);
                    int i = 0;
                    for (; i + 8 <= hd; i += 8) {
                        acc0 = __lsx_vfmadd_s((__m128) __lsx_vld(qh + i, 0), (__m128) __lsx_vld(kt + i, 0), acc0);
                        acc1 = __lsx_vfmadd_s((__m128) __lsx_vld(qh + i + 4, 0), (__m128) __lsx_vld(kt + i + 4, 0), acc1);
                    }
                    float d = hsum4(__lsx_vfadd_s(acc0, acc1));
                    for (; i < hd; ++i) d += qh[i] * kt[i];
#else
                    float d = 0.0f;
                    for (int i = 0; i < hd; ++i) d += qh[i] * kt[i];
#endif
                    const float sv = d * scale;
                    srow[g] = sv;
                    if (sv > lm[g]) lm[g] = sv;
                }
            }

            // Softmax numerator per (t, g) using fast expf (in-place in ls).
#if defined(__loongarch_sx)
            auto fast_exp4 = [](__m128 x) -> __m128 {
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
            };
#endif
            for (int ti = 0; ti < t_len; ++ti) {
                float* srow = ls + (size_t) ti * group;
#if defined(__loongarch_sx)
                int g = 0;
                for (; g + 4 <= group; g += 4) {
                    const __m128 vs = (__m128) __lsx_vld(srow + g, 0);
                    const __m128 vm = (__m128) __lsx_vld(lm + g, 0);
                    const __m128 vp = fast_exp4(__lsx_vfsub_s(vs, vm));
                    __lsx_vst((__m128i) vp, srow + g, 0);
                    float tmp[4];
                    __lsx_vst((__m128i) vp, tmp, 0);
                    for (int j = 0; j < 4; ++j) ll[g + j] += tmp[j];
                }
                for (; g < group; ++g) {
                    const float p = std::exp(srow[g] - lm[g]);
                    srow[g] = p;
                    ll[g] += p;
                }
#else
                for (int g = 0; g < group; ++g) {
                    const float p = std::exp(srow[g] - lm[g]);
                    srow[g] = p;
                    ll[g] += p;
                }
#endif
            }

            // Pass 2: contiguous V stream, pure FMA accumulation across all GQA heads (no rescaling!).
            for (int ti = 0; ti < t_len; ++ti) {
                const float* vt = nullptr;
                if (st.kv_fp16) {
                    const uint16_t* v16 = V_base16 + (size_t) (t_start + ti) * hd;
#if defined(__loongarch_sx)
                    lsx_f16_to_f32(v16, kv_tmp, hd);
#else
                    for (int i = 0; i < hd; ++i) kv_tmp[i] = strata::quant::fp16_to_fp32(v16[i]);
#endif
                    vt = kv_tmp;
                } else {
                    vt = V_base + (size_t) (t_start + ti) * hd;
                }
                const float* srow = ls + (size_t) ti * group;
                for (int g = 0; g < group; ++g) {
                    const float p = srow[g];
                    if (p < 1e-12f) continue;
                    float* og = lo + (size_t) g * hd;
#if defined(__loongarch_sx)
                    int32_t pb;
                    std::memcpy(&pb, &p, 4);
                    const __m128 vp = (__m128) __lsx_vreplgr2vr_w(pb);
                    int i = 0;
                    for (; i + 8 <= hd; i += 8) {
                        __lsx_vst((__m128i) __lsx_vfmadd_s((__m128) __lsx_vld(vt + i, 0), vp,
                                                           (__m128) __lsx_vld(og + i, 0)),
                                  og + i, 0);
                        __lsx_vst((__m128i) __lsx_vfmadd_s((__m128) __lsx_vld(vt + i + 4, 0), vp,
                                                           (__m128) __lsx_vld(og + i + 4, 0)),
                                  og + i + 4, 0);
                    }
                    for (; i < hd; ++i) og[i] += p * vt[i];
#else
                    for (int i = 0; i < hd; ++i) og[i] += p * vt[i];
#endif
                }
            }
        }

        // Merge chunks & apply output sigmoid gate.
        for (int g = 0; g < group; ++g) {
            float m_all = -1e30f;
            for (int ci = 0; ci < n_chunks; ++ci) m_all = std::max(m_all, ch_m[ci][g]);
            float l_all = 0.0f;
            float* yh = y_out + (size_t) (h0 + g) * hd;
            std::fill(yh, yh + hd, 0.0f);
            for (int ci = 0; ci < n_chunks; ++ci) {
                if (ch_l[ci][g] <= 0.0f) continue;
                const float w = std::exp(ch_m[ci][g] - m_all);
                l_all += ch_l[ci][g] * w;
                const float* og = st.ch_o.data() + ((size_t) ci * group + g) * hd;
                for (int i = 0; i < hd; ++i) yh[i] += og[i] * w;
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const float* gh = gate + (size_t) (h0 + g) * hd;
            for (int i = 0; i < hd; ++i) yh[i] *= inv_l * sigmoidf(gh[i]);
        }
    }
}

// Top-k router softmax (normalized top-k weights).
inline void router_topk(const Cfg& c, const float* logits, std::vector<int>& ids, std::vector<float>& weights) {
    std::vector<int> order(c.n_exp);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + c.top_k, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    ids.assign(order.begin(), order.begin() + c.top_k);
    weights.resize(c.top_k);
    float mx = logits[ids[0]];
    float sum = 0.0f;
    for (int i = 0; i < c.top_k; ++i) {
        weights[i] = std::exp(logits[ids[i]] - mx);
        sum += weights[i];
    }
    for (int i = 0; i < c.top_k; ++i) weights[i] /= sum;
}

}  // namespace strata::lggpu::q4ref
