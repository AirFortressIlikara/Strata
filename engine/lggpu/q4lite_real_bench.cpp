// lggpu/q4lite_real_bench.cpp - runs REAL Qwen4-35B-A3B-Compact.strata layer 0 weights end-to-end:
//   - real embed_tokens row read (S8_K)
//   - real Hyper-Connection (hc=4, S8_K)
//   - real GatedDeltaNet (S6_K qkv/z + BF16 a/b + F32 conv1d + S8_K out_proj)
//   - real MoE router (BF16 [256, 2048]) -> top-8 real S2_E8P experts streamed from NVMe (O_DIRECT/pread)
//   - real shared expert (S8_K) + gated combine
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "lggpu_blas.h"
#include "q4_expert_dot_fast.hpp"
#include "q4lite_ref.hpp"
#include "strata/q4lite/q4_file.hpp"
#include "strata/quant/fp16.hpp"

namespace sq = strata::quant;
namespace sk = strata::quant::sk;
namespace q4 = strata::q4lite;
namespace q4r = strata::lggpu::q4ref;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void bf16_matvec(const uint8_t* raw, int rows, int cols, const float* x, float* y) {
    const auto* w = reinterpret_cast<const uint16_t*>(raw);
#pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += bf16_to_f32(wr[c]) * x[c];
        y[r] = acc;
    }
}

static void fwht128_inplace(float* x, int n) {
    constexpr float kNorm = 0.08838834764831845f;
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
}

// Exact expert row dot product supporting all Strata q4lite superblock codes (1=S1.5, 2..6=S2_K..S6_K, 7=S2_E8P, 8=S8_K).
static float dot_expert_row(int code, const uint8_t* row, int K, const float* x, const uint8_t* e8p_tab) {
    const int n_sb = K / 256;
    const size_t sbb = (size_t) strata::q4lite::sk_bytes(code);
    static constexpr int pow3[5] = {1, 3, 9, 27, 81};
    float sumf = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row + (size_t) sb * sbb;
        const uint16_t dh = (uint16_t) (blk[0] | (blk[1] << 8));
        const float D = sq::fp16_to_fp32(dh);
        const float eff[4] = {
            D * ((float) blk[2] / 255.0f),
            D * ((float) blk[3] / 255.0f),
            D * ((float) blk[4] / 255.0f),
            D * ((float) blk[5] / 255.0f),
        };
        const uint8_t* pl = blk + 6;
        const float* xs = x + (size_t) sb * 256;
        int32_t q[256];
        switch (code) {
            case 1:  // S1.5 ternary
                for (int i = 0; i < 256; ++i) q[i] = ((pl[i / 5] / pow3[i % 5]) % 3) - 1;
                break;
            case 2:
                for (int i = 0; i < 256; ++i) q[i] = (pl[i >> 2] >> (2 * (i & 3))) & 3;
                break;
            case 3:
                for (int i = 0; i < 256; ++i)
                    q[i] = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
                break;
            case 4:
                for (int i = 0; i < 256; ++i) q[i] = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
                break;
            case 5:
                for (int i = 0; i < 256; ++i)
                    q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) |
                           (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
                break;
            case 6:
                for (int i = 0; i < 256; ++i)
                    q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) |
                           (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
                break;
            case 7:  // S2_E8P
                for (int l = 0; l < 32; ++l) {
                    const uint8_t idx = pl[2 * l], sg = pl[2 * l + 1];
                    const uint8_t* mag = e8p_tab + (size_t) idx * 8;
                    for (int j = 0; j < 8; ++j) {
                        const int m = (int) mag[j];
                        q[8 * l + j] = ((sg >> j) & 1) ? -m : m;
                    }
                }
                break;
            case 8:  // S8_K
                for (int i = 0; i < 256; ++i) q[i] = (int8_t) pl[i];
                break;
            default:
                std::memset(q, 0, sizeof(q));
                break;
        }
        const float half = (code == 2) ? 1.5f
                         : (code == 3) ? 3.5f
                         : (code == 4) ? 7.5f
                         : (code == 5) ? 15.5f
                         : (code == 6) ? 31.5f
                                       : 0.0f;
        for (int g = 0; g < 4; ++g) {
            float gsum = 0.0f;
            const int base = g * 64;
            for (int j = 0; j < 64; ++j) gsum += ((float) q[base + j] - half) * xs[base + j];
            sumf += eff[g] * gsum;
        }
    }
    return sumf;
}

static bool load_raw(const q4::Q4File& f, const std::string& name, std::vector<uint8_t>& out, std::string& err) {
    const q4::TensorInfo* t = f.man().find(name);
    if (!t) {
        err = "missing tensor: " + name;
        return false;
    }
    return f.read_tensor(*t, 1, out, err);
}

static bool load_f32(const q4::Q4File& f, const std::string& name, std::vector<float>& out, std::string& err) {
    const q4::TensorInfo* t = f.man().find(name);
    if (!t) {
        err = "missing tensor: " + name;
        return false;
    }
    return f.read_float(*t, 1, out, err);
}

static bool pread_exact(int fd, uint64_t off, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, (off_t) (off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static void sk_matvec_raw(const q4::Q4File& f, const std::string& name, const std::vector<uint8_t>& raw,
                          const float* x, float* y) {
    const q4::TensorInfo* t = f.man().find(name);
    const sk::SkCode code = (t->fmt == strata::ling32::Fmt::S6_K) ? sk::SkCode::S6_K : sk::SkCode::S8_K;
    q4r::sk_matvec(raw.data(), code, (int) t->rows(), (int) t->cols(), x, y);
}

static void hc_mix_sk(const q4::Q4File& f, const std::string& pfx, const q4r::Cfg& c,
                      const std::vector<float>& norm_w, const std::vector<uint8_t>& down_raw,
                      const std::vector<uint8_t>& up_raw, const std::vector<uint8_t>& inj_raw,
                      const float* h_in, float* x_out, float* alpha_out) {
    const int hcD = c.hcD();
    std::vector<float> hn(hcD), mid(c.hc_rank), g(hcD);
    q4r::rmsnorm_1pw(hn.data(), h_in, norm_w.data(), hcD, c.eps);
    sk_matvec_raw(f, pfx + ".input_mix_weight_down.weight", down_raw, hn.data(), mid.data());
    for (int i = 0; i < c.hc_rank; ++i) mid[i] = q4r::siluf(mid[i]);
    sk_matvec_raw(f, pfx + ".input_mix_weight_up.weight", up_raw, mid.data(), g.data());
    sk_matvec_raw(f, pfx + ".block_inject_weight.weight", inj_raw, hn.data(), alpha_out);
    for (int s = 0; s < c.hc; ++s) alpha_out[s] = q4r::sigmoidf(alpha_out[s]);

    std::fill(x_out, x_out + c.D, 0.0f);
    for (int s = 0; s < c.hc; ++s) {
        const float* hs = h_in + (size_t) s * c.D;
        const float* gs = g.data() + (size_t) s * c.D;
        for (int i = 0; i < c.D; ++i) x_out[i] += hs[i] * q4r::sigmoidf(gs[i]);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <Qwen4-35B-A3B-Compact.strata> [token_id=248044] [direct=1]\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    const int token_id = (argc >= 3) ? std::atoi(argv[2]) : 248044;
    bool use_direct = (argc >= 4) ? (std::atoi(argv[3]) != 0) : true;

    q4::Q4File f;
    std::string err;
    if (!f.open(path, err)) {
        std::fprintf(stderr, "FAIL open: %s\n", err.c_str());
        return 1;
    }
    const auto& fc = f.cfg();
    q4r::Cfg c;
    c.n_layers = fc.n_layers;
    c.D = fc.D;
    c.hc = fc.hc;
    c.hc_rank = fc.hc_rank;
    c.gdn_kh = fc.gdn_kheads;
    c.gdn_vh = fc.gdn_vheads;
    c.gdn_dim = fc.gdn_kdim;
    c.conv_k = fc.conv_k;
    c.n_exp = fc.n_exp;
    c.top_k = fc.top_k;
    c.I_moe = fc.I_moe;
    c.I_sh = fc.I_shared;

    // 1. Read real e8p codebook & single token embedding row (S8_K)
    std::vector<uint8_t> e8p_tab;
    if (!load_raw(f, "sq.e8p_tables", e8p_tab, err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    const q4::TensorInfo* emb_t = f.man().find("model.language_model.embed_tokens.weight");
    const size_t emb_row_b = (size_t) (c.D / 256) * sk::superblock_bytes(sk::SkCode::S8_K);
    std::vector<uint8_t> emb_row(emb_row_b);
    if (!f.reader().read_at(f.section_offset(1) + emb_t->off + (uint64_t) token_id * emb_row_b,
                            emb_row.data(), emb_row_b, err)) {
        std::fprintf(stderr, "FAIL embed read: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> tok_emb(c.D);
    sk::dequant_sk_row(emb_row.data(), sk::SkCode::S8_K, tok_emb.data(), c.D);
    std::printf("loaded REAL token_id=%d embed[0..3]=[%.5f, %.5f, %.5f, %.5f]\n",
                token_id, tok_emb[0], tok_emb[1], tok_emb[2], tok_emb[3]);

    // Broadcast token embedding across hc=4 streams
    std::vector<float> h(c.hcD());
    for (int s = 0; s < c.hc; ++s) std::memcpy(h.data() + (size_t) s * c.D, tok_emb.data(), (size_t) c.D * 4);

    // 2. Load layer 0 weights from Section 1
    const std::string L0 = "model.language_model.layers.0";
    std::vector<float> ahc_n, mhc_n, g_conv, g_alog, g_dt, g_norm;
    std::vector<uint8_t> ahc_d, ahc_u, ahc_i, mhc_d, mhc_u, mhc_i;
    std::vector<uint8_t> g_qkv, g_z, g_out, g_a, g_b;
    std::vector<uint8_t> m_gate, sh_g, sh_u, sh_d, sh_gw;
    bool ok = true;
    ok = ok && load_f32(f, L0 + ".attn_hyper_connection.hc_norm.weight", ahc_n, err);
    ok = ok && load_raw(f, L0 + ".attn_hyper_connection.input_mix_weight_down.weight", ahc_d, err);
    ok = ok && load_raw(f, L0 + ".attn_hyper_connection.input_mix_weight_up.weight", ahc_u, err);
    ok = ok && load_raw(f, L0 + ".attn_hyper_connection.block_inject_weight.weight", ahc_i, err);
    ok = ok && load_raw(f, L0 + ".linear_attn.in_proj_qkv.weight", g_qkv, err);
    ok = ok && load_raw(f, L0 + ".linear_attn.in_proj_z.weight", g_z, err);
    ok = ok && load_raw(f, L0 + ".linear_attn.out_proj.weight", g_out, err);
    ok = ok && load_raw(f, L0 + ".linear_attn.in_proj_a.weight", g_a, err);
    ok = ok && load_raw(f, L0 + ".linear_attn.in_proj_b.weight", g_b, err);
    ok = ok && load_f32(f, L0 + ".linear_attn.conv1d.weight", g_conv, err);
    ok = ok && load_f32(f, L0 + ".linear_attn.A_log", g_alog, err);
    ok = ok && load_f32(f, L0 + ".linear_attn.dt_bias", g_dt, err);
    ok = ok && load_f32(f, L0 + ".linear_attn.norm.weight", g_norm, err);
    ok = ok && load_f32(f, L0 + ".mlp_hyper_connection.hc_norm.weight", mhc_n, err);
    ok = ok && load_raw(f, L0 + ".mlp_hyper_connection.input_mix_weight_down.weight", mhc_d, err);
    ok = ok && load_raw(f, L0 + ".mlp_hyper_connection.input_mix_weight_up.weight", mhc_u, err);
    ok = ok && load_raw(f, L0 + ".mlp_hyper_connection.block_inject_weight.weight", mhc_i, err);
    ok = ok && load_raw(f, L0 + ".mlp.gate.weight", m_gate, err);
    ok = ok && load_raw(f, L0 + ".mlp.shared_expert.gate_proj.weight", sh_g, err);
    ok = ok && load_raw(f, L0 + ".mlp.shared_expert.up_proj.weight", sh_u, err);
    ok = ok && load_raw(f, L0 + ".mlp.shared_expert.down_proj.weight", sh_d, err);
    ok = ok && load_raw(f, L0 + ".mlp.shared_expert_gate.weight", sh_gw, err);
    if (!ok) {
        std::fprintf(stderr, "FAIL load layer 0: %s\n", err.c_str());
        return 1;
    }

    // 3. Run real GDN sublayer
    const auto t_total0 = Clock::now();
    std::vector<float> x(c.D), alpha(c.hc);
    auto t0 = Clock::now();
    hc_mix_sk(f, L0 + ".attn_hyper_connection", c, ahc_n, ahc_d, ahc_u, ahc_i, h.data(), x.data(), alpha.data());
    std::vector<float> qkv(c.conv_dim()), zv(c.gdn_vdim()), av(c.gdn_vh), bv(c.gdn_vh), gdn_y(c.gdn_vdim()), attn_out(c.D);
    sk_matvec_raw(f, L0 + ".linear_attn.in_proj_qkv.weight", g_qkv, x.data(), qkv.data());
    sk_matvec_raw(f, L0 + ".linear_attn.in_proj_z.weight", g_z, x.data(), zv.data());
    bf16_matvec(g_a.data(), c.gdn_vh, c.D, x.data(), av.data());
    bf16_matvec(g_b.data(), c.gdn_vh, c.D, x.data(), bv.data());
    q4r::GdnState gst;
    gst.init(c);
    q4r::gdn_step(c, qkv.data(), zv.data(), av.data(), bv.data(), g_conv.data(), g_alog.data(), g_dt.data(), g_norm.data(), gst, gdn_y.data());
    sk_matvec_raw(f, L0 + ".linear_attn.out_proj.weight", g_out, gdn_y.data(), attn_out.data());
    q4r::hc_apply(c, alpha.data(), attn_out.data(), h.data());
    const double t_gdn_ms = ms_since(t0);

    // 4. Run real MoE router -> top-8 real S2_E8P experts streamed from NVMe + shared expert
    t0 = Clock::now();
    hc_mix_sk(f, L0 + ".mlp_hyper_connection", c, mhc_n, mhc_d, mhc_u, mhc_i, h.data(), x.data(), alpha.data());
    std::vector<float> rlogits(c.n_exp);
    bf16_matvec(m_gate.data(), c.n_exp, c.D, x.data(), rlogits.data());
    std::vector<int> exp_ids;
    std::vector<float> exp_ws;
    q4r::router_topk(c, rlogits.data(), exp_ids, exp_ws);
    std::printf("layer 0 real GDN: %.2f ms | attn_out[0..2]=[%.5f, %.5f, %.5f]\n",
                t_gdn_ms, attn_out[0], attn_out[1], attn_out[2]);
    std::printf("layer 0 top-8 experts:");
    for (int i = 0; i < c.top_k; ++i) std::printf(" %d(%.3f)", exp_ids[i], exp_ws[i]);
    std::printf("\n");

    // Rotate x for S2_E8P experts (fwht128)
    std::vector<float> x_rot = x;
    fwht128_inplace(x_rot.data(), c.D);

    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (use_direct) flags |= O_DIRECT;
#endif
    int efd = ::open(path, flags);
    if (efd < 0 && use_direct) {
        use_direct = false;
        efd = ::open(path, O_RDONLY);
    }
    if (efd < 0) {
        std::fprintf(stderr, "FAIL open expert fd\n");
        return 1;
    }

    const size_t max_slab = (size_t) (16384 * 64);  // 1 MiB fits every Compact slab (704..848 KiB)
    void* slab_raw = nullptr;
    if (::posix_memalign(&slab_raw, 16384, max_slab) != 0 || !slab_raw) {
        ::close(efd);
        return 1;
    }
    uint8_t* slab = static_cast<uint8_t*>(slab_raw);

    double t_io_ms = 0.0, t_exp_ms = 0.0;
    size_t total_exp_bytes = 0;
    std::vector<float> moe_acc(c.D, 0.0f);
    std::vector<float> gu(2 * c.I_moe), act(c.I_moe), ye(c.D);

    for (int k = 0; k < c.top_k; ++k) {
        const int eid = exp_ids[k];
        const auto& ee = f.expert(0, eid);
        const auto tio0 = Clock::now();
        if (!pread_exact(efd, f.expert_file_offset(0, eid), slab, (size_t) ee.body_bytes)) {
            std::fprintf(stderr, "FAIL pread expert %d\n", eid);
            std::free(slab_raw);
            ::close(efd);
            return 1;
        }
        t_io_ms += ms_since(tio0);
        total_exp_bytes += (size_t) ee.body_bytes;

        const auto tex0 = Clock::now();
        const uint8_t* w_gu = slab + (size_t) c.I_moe * 2;  // after fp16 S_xd[I]
        const uint8_t* w_dn = slab + ee.dn_offset;
        const auto* sxd = reinterpret_cast<const uint16_t*>(slab);
        const size_t k_gu_sb = (size_t) strata::q4lite::sk_bytes((int) ee.gu_code_id);
        const size_t k_dn_sb = (size_t) strata::q4lite::sk_bytes((int) ee.dn_code_id);
        const size_t e_gu_rb = (size_t) (c.D / 256) * k_gu_sb;
        const size_t e_dn_rb = (size_t) (c.I_moe / 256) * k_dn_sb;
        std::vector<sk::BlockQ8_1_G64> qx_rot((size_t) c.D / sk::SUB_G);
        sk::quantize_q8_1_g64(x_rot.data(), qx_rot.data(), (size_t) c.D);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < 2 * c.I_moe; ++r) {
            gu[r] = strata::lggpu::q4fast::dot_expert_row_q8((int) ee.gu_code_id, w_gu + (size_t) r * e_gu_rb, c.D,
                                                             qx_rot.data(), e8p_tab.data());
        }
        for (int i = 0; i < c.I_moe; ++i) {
            act[i] = q4r::siluf(gu[i]) * gu[c.I_moe + i] * sq::fp16_to_fp32(sxd[i]);
        }
        fwht128_inplace(act.data(), c.I_moe);
        std::vector<sk::BlockQ8_1_G64> q_act((size_t) c.I_moe / sk::SUB_G);
        sk::quantize_q8_1_g64(act.data(), q_act.data(), (size_t) c.I_moe);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < c.D; ++r) {
            ye[r] = strata::lggpu::q4fast::dot_expert_row_q8((int) ee.dn_code_id, w_dn + (size_t) r * e_dn_rb,
                                                             c.I_moe, q_act.data(), e8p_tab.data());
        }
        if (k == 0) {
            std::printf("  dbg e0: id=%d bytes=%llu gu_code=%d dn_code=%d dn_off=%u gu0=%.4f sxd0=%.4f ye0=%.4f\n",
                        eid, (unsigned long long) ee.body_bytes, (int) ee.gu_code_id, (int) ee.dn_code_id,
                        (unsigned) ee.dn_offset, gu[0], sq::fp16_to_fp32(sxd[0]), ye[0]);
        }
        lggpu_axpy_f32(moe_acc.data(), ye.data(), exp_ws[k], c.D);
        t_exp_ms += ms_since(tex0);
    }
    std::free(slab_raw);
    ::close(efd);

    // Shared expert
    std::vector<float> shg(c.I_sh), shu(c.I_sh), sh_act(c.I_sh), sh_out(c.D);
    sk_matvec_raw(f, L0 + ".mlp.shared_expert.gate_proj.weight", sh_g, x.data(), shg.data());
    sk_matvec_raw(f, L0 + ".mlp.shared_expert.up_proj.weight", sh_u, x.data(), shu.data());
    lggpu_swiglu_f32(sh_act.data(), shg.data(), shu.data(), c.I_sh);
    sk_matvec_raw(f, L0 + ".mlp.shared_expert.down_proj.weight", sh_d, sh_act.data(), sh_out.data());
    float sh_gate_logit = 0.0f;
    bf16_matvec(sh_gw.data(), 1, c.D, x.data(), &sh_gate_logit);
    lggpu_axpy_f32(moe_acc.data(), sh_out.data(), q4r::sigmoidf(sh_gate_logit), c.D);
    q4r::hc_apply(c, alpha.data(), moe_acc.data(), h.data());
    const double t_total_ms = ms_since(t_total0);

    bool all_finite = true;
    for (float v : h) if (!std::isfinite(v)) { all_finite = false; break; }
    std::printf("layer 0 real MoE top-8: io=%.2f ms (%.2f MiB, %.2f GB/s, direct=%d) | exp_compute=%.2f ms | total=%.2f ms\n",
                t_io_ms, (double) total_exp_bytes / (1024.0 * 1024.0),
                (double) total_exp_bytes / (t_io_ms * 1e6), use_direct ? 1 : 0, t_exp_ms, t_total_ms);
    std::printf("layer 0 output h[0..3]=[%.5f, %.5f, %.5f, %.5f] finite=%d -> %s\n",
                h[0], h[1], h[2], h[3], all_finite ? 1 : 0, all_finite ? "PASS" : "FAIL");
    return all_finite ? 0 : 1;
}
