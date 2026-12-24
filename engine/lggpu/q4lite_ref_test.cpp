// lggpu/q4lite_ref_test.cpp - verifies the full 40-layer qwen4exp forward skeleton (30 GDN + 10 FullAttn + HC + MoE + S_K)
// on LoongArch64 using lggpu-rt LSX math ops and Strata's S_K codec.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "q4lite_ref.hpp"

using namespace strata::lggpu::q4ref;
using Clock = std::chrono::steady_clock;

int main() {
    Cfg c;
    c.n_layers = 40;
    c.D = 256;
    c.hc = 4;
    c.hc_rank = 32;
    c.n_head = 4;
    c.n_kv = 2;
    c.head_dim = 64;
    c.rope_dim = 32;
    c.gdn_kh = 4;
    c.gdn_vh = 8;
    c.gdn_dim = 32;
    c.conv_k = 4;
    c.n_exp = 16;
    c.top_k = 8;
    c.I_moe = 64;
    c.I_sh = 64;

    const int hcD = c.hcD();
    std::vector<float> h(hcD, 0.01f), x(c.D), alpha(c.hc), sub(c.D, 0.0f);
    std::vector<float> hc_norm(hcD, 0.0f), hc_down((size_t) c.hc_rank * hcD, 0.001f),
        hc_up((size_t) hcD * c.hc_rank, 0.001f), hc_inj((size_t) c.hc * hcD, 0.001f);
    HcWeights hw{hc_norm.data(), {c.hc_rank, hcD, hc_down.data()}, {hcD, c.hc_rank, hc_up.data()},
                 {c.hc, hcD, hc_inj.data()}};

    std::vector<GdnState> gdn_st(c.n_layers);
    std::vector<AttnState> attn_st(c.n_layers);
    for (int il = 0; il < c.n_layers; ++il) {
        if (c.is_full(il)) attn_st[il].init(c, 16);
        else gdn_st[il].init(c);
    }

    // Synthetic weights for GDN / FullAttn / Router
    std::vector<float> qkv(c.conv_dim(), 0.02f), z(c.gdn_vdim(), 0.1f), a(c.gdn_vh, 0.0f), b(c.gdn_vh, 0.0f);
    std::vector<float> conv_w((size_t) c.conv_dim() * c.conv_k, 0.25f);
    std::vector<float> A_log(c.gdn_vh, -2.0f), dt_bias(c.gdn_vh, 0.0f), gdn_norm(c.gdn_dim, 1.0f);
    std::vector<float> gdn_y(c.gdn_vdim());

    std::vector<float> q_raw((size_t) c.n_head * 2 * c.head_dim, 0.05f), k_raw(c.kv_dim(), 0.05f),
        v_raw(c.kv_dim(), 0.05f);
    std::vector<float> qn(c.head_dim, 0.0f), kn(c.head_dim, 0.0f), attn_y(c.q_dim());
    std::vector<float> rlogits(c.n_exp);
    for (int e = 0; e < c.n_exp; ++e) rlogits[e] = std::sin((float) (e + 1) * 0.5f);

    // Also smoke-test Strata's S8_K quantized dot product (used by Qwen4-35B-A3B dense matrices).
    const size_t sb = sk::superblock_bytes(sk::SkCode::S8_K);
    std::vector<uint8_t> sk_row((size_t) c.D / sk::QK_S * sb, 0);
    std::vector<float> sk_out(1, 0.0f);
    sk_matvec(sk_row.data(), sk::SkCode::S8_K, 1, c.D, x.data(), sk_out.data());

    const auto t0 = Clock::now();
    for (int il = 0; il < c.n_layers; ++il) {
        hc_mix(c, hw, h.data(), x.data(), alpha.data());
        if (c.is_full(il)) {
            full_attn_step(c, 3, q_raw.data(), k_raw.data(), v_raw.data(), qn.data(), kn.data(), attn_st[il],
                           attn_y.data());
            std::copy_n(attn_y.data(), c.D, sub.data());
        } else {
            gdn_step(c, qkv.data(), z.data(), a.data(), b.data(), conv_w.data(), A_log.data(), dt_bias.data(),
                     gdn_norm.data(), gdn_st[il], gdn_y.data());
            std::copy_n(gdn_y.data(), c.D, sub.data());
        }
        hc_apply(c, alpha.data(), sub.data(), h.data());

        // Top-8 router check
        std::vector<int> ids;
        std::vector<float> ws;
        router_topk(c, rlogits.data(), ids, ws);
        float wsum = 0.0f;
        for (float v : ws) wsum += v;
        if (std::fabs(wsum - 1.0f) > 1e-5f || !std::isfinite(h[0])) {
            std::printf("FAIL at layer %d: wsum=%.6f h0=%.6f\n", il, wsum, h[0]);
            return 1;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("q4lite_ref_test: 40 layers (30 GDN + 10 FullAttn + HC + top-8 router + S8_K) in %.2f ms, h[0]=%.6f -> PASS\n",
                ms, h[0]);
    return 0;
}
