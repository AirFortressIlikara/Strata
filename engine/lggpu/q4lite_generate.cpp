// lggpu/q4lite_generate.cpp - full 40-layer Qwen4-35B-A3B-Compact.strata runner with NVMe O_DIRECT experts
// + LSX-accelerated S1.5/S2_E8P/S6_K/S8_K + hyper_connection_mixer + lm_head greedy decode.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "lggpu_blas.h"
#include "q4_expert_dot_fast.hpp"
#include "q4_prefill_batch.hpp"
#include "q4lite_ref.hpp"
#include "strata/q4lite/q4_file.hpp"
#include "strata/q4lite/q4_ple.hpp"
#include "strata/quant/fp16.hpp"

namespace sq = strata::quant;
namespace sk = strata::quant::sk;
namespace q4 = strata::q4lite;
namespace q4r = strata::lggpu::q4ref;
namespace q4f = strata::lggpu::q4fast;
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
#if defined(__loongarch_sx)
        __m128 acc0 = (__m128) __lsx_vreplgr2vr_w(0);
        __m128 acc1 = (__m128) __lsx_vreplgr2vr_w(0);
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m128i u = __lsx_vld(wr + c, 0);
            const __m128i z = __lsx_vreplgr2vr_w(0);
            const __m128 w0 = (__m128) __lsx_vslli_w(__lsx_vilvl_h(z, u), 16);
            const __m128 w1 = (__m128) __lsx_vslli_w(__lsx_vilvh_h(z, u), 16);
            const __m128 x0 = (__m128) __lsx_vld(x + c, 0);
            const __m128 x1 = (__m128) __lsx_vld(x + c + 4, 0);
            acc0 = __lsx_vfmadd_s(w0, x0, acc0);
            acc1 = __lsx_vfmadd_s(w1, x1, acc1);
        }
        __m128 sum = __lsx_vfadd_s(acc0, acc1);
        float tmp[4];
        __lsx_vst((__m128i) sum, tmp, 0);
        float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        for (; c < cols; ++c) acc += bf16_to_f32(wr[c]) * x[c];
        y[r] = acc;
#else
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += bf16_to_f32(wr[c]) * x[c];
        y[r] = acc;
#endif
    }
}

static inline void fwht128_inplace(float* x, int n) { q4f::fwht128_inplace(x, n); }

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

static const uint8_t* sec1_ptr(const q4::Q4File& f, const uint8_t* mmap_base, const std::string& name) {
    const q4::TensorInfo* t = f.man().find(name);
    if (!t) return nullptr;
    return mmap_base + f.section_offset(1) + t->off;
}

struct TensorRef {
    const uint8_t* ptr = nullptr;
    int code = 8;
    int rows = 0;
    int cols = 0;
    size_t rb = 0;
};

static TensorRef resolve_sk(const q4::Q4File& f, const uint8_t* mmap_base, const std::string& name) {
    TensorRef tr;
    const q4::TensorInfo* t = f.man().find(name);
    if (!t) return tr;
    tr.ptr = mmap_base + f.section_offset(1) + t->off;
    tr.code = (t->fmt == strata::ling32::Fmt::S6_K) ? 6 : 8;
    tr.rows = (int) t->rows();
    tr.cols = (int) t->cols();
    tr.rb = (size_t) (tr.cols / 256) * (size_t) q4::sk_bytes(tr.code);
    return tr;
}

static inline void sk_mv_q8_ref(const TensorRef& t, const sk::BlockQ8_1_G64* qx, float* y) {
    if (t.code == 6) {
        q4f::mv_s6k_q8_fast(t.ptr, t.rb, t.rows, t.cols, qx, y);
    } else if (t.code == 8) {
        q4f::mv_s8k_q8_fast(t.ptr, t.rb, t.rows, t.cols, qx, y);
    } else {
#pragma omp parallel for schedule(static) if (t.rows >= 64)
        for (int r = 0; r < t.rows; ++r) {
            y[r] = q4f::dot_expert_row_q8(t.code, t.ptr + (size_t) r * t.rb, t.cols, qx, nullptr);
        }
    }
}

static inline void sk_mv_ref(const TensorRef& t, const float* x, float* y, sk::BlockQ8_1_G64* qx_tmp) {
    q4f::quantize_q8_1_g64_fast(x, qx_tmp, (size_t) t.cols);
    sk_mv_q8_ref(t, qx_tmp, y);
}

static bool g_use_gpu_s6k = false;
static bool g_use_gpu_s8k = false;

static inline bool sk_mv_gpu(const TensorRef& t, const float* x, float* y) {
    if (t.code == 6) {
        return g_use_gpu_s6k && t.ptr && (t.cols % 256 == 0) &&
               lggpu_gemv_s6k(t.rows, t.cols, t.ptr, x, y, nullptr, 0);
    }
    if (t.code == 8) {
        return g_use_gpu_s8k && t.ptr && (t.cols % 256 == 0) &&
               lggpu_gemv_s8k(t.rows, t.cols, t.ptr, x, y, nullptr, 0);
    }
    return false;
}

static inline bool sk_mv_gpu2(const TensorRef& t0, const TensorRef& t1, const float* x, float* y0, float* y1) {
    if (t0.code != t1.code || t0.cols != t1.cols || (t0.cols % 256 != 0)) return false;
    const int64_t ns[2] = {t0.rows, t1.rows};
    const void* ws[2] = {t0.ptr, t1.ptr};
    float* ys[2] = {y0, y1};
    if (t0.code == 6) return g_use_gpu_s6k && lggpu_gemv_s6k_multi(2, ns, t0.cols, ws, x, ys, nullptr);
    if (t0.code == 8) return g_use_gpu_s8k && lggpu_gemv_s8k_multi(2, ns, t0.cols, ws, x, ys, nullptr);
    return false;
}

static inline bool sk_mv_gpu3(const TensorRef& t0, const TensorRef& t1, const TensorRef& t2,
                              const float* x, float* y0, float* y1, float* y2) {
    if (t0.code != t1.code || t0.code != t2.code ||
        t0.cols != t1.cols || t0.cols != t2.cols || (t0.cols % 256 != 0)) {
        return false;
    }
    const int64_t ns[3] = {t0.rows, t1.rows, t2.rows};
    const void* ws[3] = {t0.ptr, t1.ptr, t2.ptr};
    float* ys[3] = {y0, y1, y2};
    if (t0.code == 6) return g_use_gpu_s6k && lggpu_gemv_s6k_multi(3, ns, t0.cols, ws, x, ys, nullptr);
    if (t0.code == 8) return g_use_gpu_s8k && lggpu_gemv_s8k_multi(3, ns, t0.cols, ws, x, ys, nullptr);
    return false;
}

struct HcRefs {
    const float* norm_w = nullptr;
    TensorRef down;
    TensorRef up;
    TensorRef inject;
};

static HcRefs resolve_hc(const q4::Q4File& f, const uint8_t* mmap_base, const std::string& pfx, bool has_inject) {
    HcRefs r;
    r.norm_w = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, pfx + ".hc_norm.weight"));
    r.down = resolve_sk(f, mmap_base, pfx + ".input_mix_weight_down.weight");
    r.up = resolve_sk(f, mmap_base, pfx + ".input_mix_weight_up.weight");
    if (has_inject) r.inject = resolve_sk(f, mmap_base, pfx + ".block_inject_weight.weight");
    return r;
}

struct LayerRefs {
    HcRefs attn_hc;
    HcRefs mlp_hc;
    // Full attention
    TensorRef q_proj, k_proj, v_proj, o_proj;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    // Linear attention (GDN)
    TensorRef in_proj_qkv, in_proj_z, out_proj;
    const uint8_t* in_proj_a = nullptr;
    const uint8_t* in_proj_b = nullptr;
    const float* conv1d_w = nullptr;
    const float* A_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    // MoE router + shared expert
    const uint8_t* router_w = nullptr;
    TensorRef sh_gate, sh_up, sh_down;
    const uint8_t* sh_gate_s = nullptr;
};

struct PleRefs {
    TensorRef key_proj, value_proj;
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const float* conv1d_w = nullptr;
};

struct HcScratch {
    std::vector<float> hn, rot, mid, g;
    std::vector<sk::BlockQ8_1_G64> q_rot;
    std::vector<sk::BlockQ8_1_G64> q_mid;
    void init(const q4r::Cfg& c) {
        const int hcD = c.hcD();
        hn.resize(hcD);
        rot.resize(hcD);
        mid.resize(c.hc_rank);
        g.resize(hcD);
        q_rot.resize((size_t) hcD / sk::SUB_G);
        q_mid.resize((size_t) c.hc_rank / sk::SUB_G);
    }
};

// Exact Qwen4MoeTextGatedResidual read matching q4_hc.cu:
//   per-branch RMSNorm (D, 1+w) -> rot=fwht128(hn) -> down(rot), inject(rot)
//   trot=fwht128(silu(t/hc)) -> g=up(trot) -> x = mean_c(sigmoid(g_c) * hn_c)
static void hc_mix_ref(const HcRefs& hr, const q4r::Cfg& c, HcScratch& sc, const float* h_in, float* x_out,
                       float* alpha_out, bool has_inject = true) {
    const int hcD = c.hcD();
#pragma omp parallel for schedule(static) if (c.hc >= 4 && c.D >= 1024)
    for (int s = 0; s < c.hc; ++s) {
        q4r::rmsnorm_1pw(sc.hn.data() + (size_t) s * c.D, h_in + (size_t) s * c.D, hr.norm_w + (size_t) s * c.D, c.D,
                         c.eps);
        std::memcpy(sc.rot.data() + (size_t) s * c.D, sc.hn.data() + (size_t) s * c.D, (size_t) c.D * 4);
        fwht128_inplace(sc.rot.data() + (size_t) s * c.D, c.D);
    }
    q4f::quantize_q8_1_g64_fast(sc.rot.data(), sc.q_rot.data(), (size_t) hcD);

    sk_mv_q8_ref(hr.down, sc.q_rot.data(), sc.mid.data());
    const float inv_hc = 1.0f / (float) c.hc;
    for (int i = 0; i < c.hc_rank; ++i) sc.mid[i] = q4r::siluf(sc.mid[i] * inv_hc);
    fwht128_inplace(sc.mid.data(), c.hc_rank);
    sk_mv_ref(hr.up, sc.mid.data(), sc.g.data(), sc.q_mid.data());

    if (has_inject && alpha_out) {
        sk_mv_q8_ref(hr.inject, sc.q_rot.data(), alpha_out);
        for (int s = 0; s < c.hc; ++s) alpha_out[s] = 2.0f * q4r::sigmoidf(alpha_out[s] * inv_hc);
    }
    q4f::hc_sigmoid_mean_fast(x_out, sc.hn.data(), sc.g.data(), c.hc, c.D);
}

// Decode one IQ4_NL row of 128 elements (4 blocks x 18 B = 72 B).
static void decode_iq4nl_128(const uint8_t* raw, float* out) {
    static constexpr int8_t kLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = raw + b * 18;
        const uint16_t dh = (uint16_t) (blk[0] | (blk[1] << 8));
        const float d = sq::fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        float* o = out + b * 32;
        for (int j = 0; j < 16; ++j) {
            o[j] = d * (float) kLut[qs[j] & 0x0F];
            o[j + 16] = d * (float) kLut[qs[j] >> 4];
        }
    }
}

static void hc_norm_branches(float* dst, const float* src, const float* w_raw, int hc, int D, float eps) {
    for (int s = 0; s < hc; ++s) {
        q4r::rmsnorm_1pw(dst + (size_t) s * D, src + (size_t) s * D, w_raw + (size_t) s * D, D, eps);
    }
}

static std::vector<int> parse_tok_list(const char* s) {
    // Supports either "tok1,tok2,..." or "repeat:N:tok1,tok2,..." for long-context testing.
    int target_n = 0;
    const char* p = s;
    if (std::strncmp(s, "repeat:", 7) == 0) {
        char* end = nullptr;
        target_n = (int) std::strtol(s + 7, &end, 10);
        if (end && *end == ':') p = end + 1;
    }
    std::vector<int> base;
    while (*p) {
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        base.push_back((int) v);
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    if (base.empty()) base.push_back(248044);
    if (target_n <= 0) return base;
    std::vector<int> out;
    out.reserve((size_t) target_n);
    for (int i = 0; i < target_n; ++i) out.push_back(base[(size_t) i % base.size()]);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <Compact.strata> [tok1,tok2,...|repeat:N:t1,t2,...] [n_gen=1] [max_layers=40] [direct=1] [ple.gguf]\n"
                     "env: Q4_LRU=512 Q4_IOD=2 Q4_KV_FP16=0 Q4_REP_PEN=1.0 Q4_STREAM=0 Q4_PROF=1 Q4_TRACE=1 Q4_TOPK=1\n",
                     argv[0]);
        return 2;
    }
    const char* path = argv[1];
    const std::vector<int> prompt_ids = (argc >= 3) ? parse_tok_list(argv[2]) : std::vector<int>{248044};
    const int n_gen = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : 1;
    const int max_layers = (argc >= 5) ? std::max(1, std::atoi(argv[4])) : 40;
    bool use_direct = (argc >= 6) ? (std::atoi(argv[5]) != 0) : true;
    const char* ple_path = (argc >= 7) ? argv[6] : nullptr;

    q4::Q4File f;
    std::string err;
    if (!f.open(path, err)) {
        std::fprintf(stderr, "FAIL open: %s\n", err.c_str());
        return 1;
    }
    const auto& fc = f.cfg();
    q4r::Cfg c;
    c.n_layers = std::min(fc.n_layers, max_layers);
    c.D = fc.D;
    c.hc = fc.hc;
    c.hc_rank = fc.hc_rank;
    c.n_head = fc.n_head;
    c.n_kv = fc.n_kv;
    c.head_dim = fc.head_dim;
    c.rope_dim = fc.rope_dim;
    c.rope_theta = (float) fc.rope_theta;
    c.gdn_kh = fc.gdn_kheads;
    c.gdn_vh = fc.gdn_vheads;
    c.gdn_dim = fc.gdn_kdim;
    c.conv_k = fc.conv_k;
    c.n_exp = fc.n_exp;
    c.top_k = fc.top_k;
    c.I_moe = fc.I_moe;
    c.I_sh = fc.I_shared;

    // mmap the whole file read-only for zero-copy trunk access (OS caches active pages cleanly).
    const int mfd = ::open(path, O_RDONLY);
    struct stat st{};
    if (mfd < 0 || ::fstat(mfd, &st) != 0) {
        std::fprintf(stderr, "FAIL stat/open mmap\n");
        return 1;
    }
    const size_t file_sz = (size_t) st.st_size;
    void* mm = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, mfd, 0);
    ::close(mfd);
    if (mm == MAP_FAILED) {
        std::fprintf(stderr, "FAIL mmap\n");
        return 1;
    }
    const uint8_t* mmap_base = static_cast<const uint8_t*>(mm);

    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (use_direct) flags |= O_DIRECT;
#endif
    int efd = ::open(path, flags);
    if (efd < 0 && use_direct) {
        use_direct = false;
        efd = ::open(path, O_RDONLY);
    }

    const uint8_t* e8p_tab = sec1_ptr(f, mmap_base, "sq.e8p_tables");
    const q4::TensorInfo* emb_t = f.man().find("model.language_model.embed_tokens.weight");
    const q4::TensorInfo* lmh_t = f.man().find("lm_head.weight");
    const size_t emb_rb = (size_t) (c.D / 256) * sk::superblock_bytes(sk::SkCode::S8_K);

    const int n_prompt = (int) prompt_ids.size();
    const int total_steps = n_prompt + n_gen - 1;
    const bool kv_fp16 = (std::getenv("Q4_KV_FP16") != nullptr && std::atoi(std::getenv("Q4_KV_FP16")) != 0);
    // State buffers for all layers
    std::vector<q4r::GdnState> gdn_st(c.n_layers);
    std::vector<q4r::AttnState> attn_st(c.n_layers);
    for (int il = 0; il < c.n_layers; ++il) {
        if (c.is_full(il)) attn_st[il].init(c, total_steps + 4, kv_fp16);
        else gdn_st[il].init(c);
    }

    size_t max_slab = 16384;
    for (int il = 0; il < c.n_layers; ++il) {
        for (int eid = 0; eid < c.n_exp; ++eid) {
            max_slab = std::max(max_slab, (size_t) f.expert(il, eid).body_bytes);
        }
    }
    max_slab = ((max_slab + 16383) / 16384) * 16384;
    // Persistent multi-threaded zero-copy NVMe O_DIRECT IO pool (default 2 threads)
    // writing directly into LRU cache slots so NVMe command queue stays saturated.
    struct IoReq {
        int tag = -1;
        uint64_t off = 0;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
    };
    struct IoPool {
        int fd = -1;
        std::mutex mu;
        std::condition_variable cv_req;
        std::condition_variable cv_done;
        std::list<IoReq> q;
        std::unordered_map<int, bool> done;
        bool stop = false;
        std::vector<std::thread> ths;

        void start(int efd_in, int n_threads) {
            fd = efd_in;
            for (int t = 0; t < n_threads; ++t) {
                ths.emplace_back([this] {
                    for (;;) {
                        IoReq req;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_req.wait(lk, [&] { return !q.empty() || stop; });
                            if (stop && q.empty()) return;
                            req = q.front();
                            q.pop_front();
                        }
                        const bool ok = pread_exact(fd, req.off, req.dst, req.bytes);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            done[req.tag] = ok;
                        }
                        cv_done.notify_all();
                    }
                });
            }
        }
        void submit(int tag, uint64_t o, uint8_t* d, size_t b) {
            {
                std::lock_guard<std::mutex> lk(mu);
                q.push_back(IoReq{tag, o, d, b});
            }
            cv_req.notify_one();
        }
        bool wait(int tag) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return done.find(tag) != done.end(); });
            const bool ok = done[tag];
            done.erase(tag);
            return ok;
        }
        void shutdown() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_req.notify_all();
            for (auto& th : ths) {
                if (th.joinable()) th.join();
            }
            ths.clear();
        }
        ~IoPool() { shutdown(); }
    };

    g_use_gpu_s6k = [] {
        const char* s = std::getenv("Q4_GPU_S6K");
        return !s || std::atoi(s) != 0;
    }();
    g_use_gpu_s8k = [] {
        const char* s = std::getenv("Q4_GPU_S8K");
        return !s || std::atoi(s) != 0;
    }();

    const int n_io_threads = [] {
        const char* s = std::getenv("Q4_IOD");
        if (!s) return 4;
        int v = std::atoi(s);
        return std::max(1, std::min(v, 8));
    }();
    IoPool io_worker;
    io_worker.start(efd, n_io_threads);

    // Configurable LRU cache (default 512 slots > 320 experts/token to avoid 100% thrashing).
    const size_t kLruCap = [] {
        const char* s = std::getenv("Q4_LRU");
        if (!s) return (size_t) 512;
        long v = std::atol(s);
        return (size_t) std::max(64L, std::min(v, 2048L));
    }();
    std::vector<uint8_t*> lru_pool;
    std::vector<size_t> lru_free;
    std::list<uint32_t> lru_list;
    struct LruEntry {
        size_t slot = 0;
        std::list<uint32_t>::iterator it;
    };
    std::unordered_map<uint32_t, LruEntry> lru_map;
    lru_pool.reserve(kLruCap);
    for (size_t i = 0; i < kLruCap; ++i) {
        void* p = nullptr;
        if (::posix_memalign(&p, 16384, max_slab) != 0 || !p) break;
        lru_pool.push_back(static_cast<uint8_t*>(p));
        lru_free.push_back(i);
    }
    std::printf("max_expert_slab: %.2f MiB (persistent IO pool qd=%d, %zu-slot zero-copy LRU)\n",
                (double) max_slab / (1024.0 * 1024.0), n_io_threads, lru_pool.size());

    std::vector<float> tok_emb(c.D), h(c.hcD()), x(c.D), alpha(c.hc);
    std::vector<float> qkv(c.conv_dim()), zv(c.gdn_vdim()), av(c.gdn_vh), bv(c.gdn_vh), gdn_y(c.gdn_vdim());
    std::vector<float> q_raw((size_t) c.n_head * 2 * c.head_dim), k_raw(c.kv_dim()), v_raw(c.kv_dim()),
        attn_y(c.q_dim()), sub_out(c.D);
    std::vector<float> rlogits(c.n_exp), x_rot(c.D), moe_acc(c.D), gu(2 * c.I_moe), act(c.I_moe), ye(c.D);
    std::vector<float> shg(c.I_sh), shu(c.I_sh), sh_act(c.I_sh), sh_out(c.D);
    std::vector<sk::BlockQ8_1_G64> qx_rot((size_t) c.D / sk::SUB_G), q_act((size_t) c.I_moe / sk::SUB_G);

    HcScratch hc_sc;
    hc_sc.init(c);

    // Pre-resolve ALL trunk tensor pointers & metadata once (zero std::string / map lookup in decode).
    std::vector<LayerRefs> layer_refs(c.n_layers);
    for (int il = 0; il < c.n_layers; ++il) {
        const std::string L = "model.language_model.layers." + std::to_string(il);
        LayerRefs& lr = layer_refs[il];
        lr.attn_hc = resolve_hc(f, mmap_base, L + ".attn_hyper_connection", true);
        lr.mlp_hc = resolve_hc(f, mmap_base, L + ".mlp_hyper_connection", true);
        if (c.is_full(il)) {
            lr.q_proj = resolve_sk(f, mmap_base, L + ".self_attn.q_proj.weight");
            lr.k_proj = resolve_sk(f, mmap_base, L + ".self_attn.k_proj.weight");
            lr.v_proj = resolve_sk(f, mmap_base, L + ".self_attn.v_proj.weight");
            lr.o_proj = resolve_sk(f, mmap_base, L + ".self_attn.o_proj.weight");
            lr.q_norm = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, L + ".self_attn.q_norm.weight"));
            lr.k_norm = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, L + ".self_attn.k_norm.weight"));
        } else {
            lr.in_proj_qkv = resolve_sk(f, mmap_base, L + ".linear_attn.in_proj_qkv.weight");
            lr.in_proj_z = resolve_sk(f, mmap_base, L + ".linear_attn.in_proj_z.weight");
            lr.out_proj = resolve_sk(f, mmap_base, L + ".linear_attn.out_proj.weight");
            lr.in_proj_a = sec1_ptr(f, mmap_base, L + ".linear_attn.in_proj_a.weight");
            lr.in_proj_b = sec1_ptr(f, mmap_base, L + ".linear_attn.in_proj_b.weight");
            lr.conv1d_w = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, L + ".linear_attn.conv1d.weight"));
            lr.A_log = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, L + ".linear_attn.A_log"));
            lr.dt_bias = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, L + ".linear_attn.dt_bias"));
            lr.norm_w = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, L + ".linear_attn.norm.weight"));
        }
        lr.router_w = sec1_ptr(f, mmap_base, L + ".mlp.gate.weight");
        lr.sh_gate = resolve_sk(f, mmap_base, L + ".mlp.shared_expert.gate_proj.weight");
        lr.sh_up = resolve_sk(f, mmap_base, L + ".mlp.shared_expert.up_proj.weight");
        lr.sh_down = resolve_sk(f, mmap_base, L + ".mlp.shared_expert.down_proj.weight");
        lr.sh_gate_s = sec1_ptr(f, mmap_base, L + ".mlp.shared_expert_gate.weight");
    }
    const HcRefs final_hc_ref = resolve_hc(f, mmap_base, "model.language_model.hyper_connection_mixer", false);
    PleRefs ple_ref;
    {
        const std::string P = "model.language_model.layers.1.ple";
        ple_ref.key_proj = resolve_sk(f, mmap_base, P + ".key_proj.weight");
        ple_ref.value_proj = resolve_sk(f, mmap_base, P + ".value_proj.weight");
        ple_ref.norm_key = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, P + ".norm_key.weight"));
        ple_ref.norm_query = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, P + ".norm_query.weight"));
        ple_ref.norm_conv = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, P + ".norm_conv.weight"));
        ple_ref.conv1d_w = reinterpret_cast<const float*>(sec1_ptr(f, mmap_base, P + ".conv1d.weight"));
    }

    if (g_use_gpu_s6k || g_use_gpu_s8k) {
        std::printf("Q4_GPU_S6K=%d Q4_GPU_S8K=%d\n", (int) g_use_gpu_s6k, (int) g_use_gpu_s8k);
    }

    const int max_q_cols = std::max({c.hcD(), c.q_dim(), c.gdn_vdim(), c.I_sh, fc.ple_dim, c.D});
    std::vector<sk::BlockQ8_1_G64> qx_tmp((size_t) max_q_cols / sk::SUB_G);
    std::vector<sk::BlockQ8_1_G64> qx_lm((size_t) c.D / sk::SUB_G);
    std::vector<int> exp_ids;
    std::vector<float> exp_ws;
    exp_ids.reserve(c.top_k);
    exp_ws.reserve(c.top_k);
    std::vector<const uint8_t*> exp_ptrs(c.top_k, nullptr);
    std::vector<uint8_t> exp_cached(c.top_k, 0);
    const bool prof = (std::getenv("Q4_PROF") != nullptr);

    // Optional PLE-Q4.gguf (per_layer_token_embd.weight, IQ4_NL [128, 160003086], offset 4096).
    int ple_fd = -1;
    q4::PleHash ple_hash;
    int32_t ple_ctx[2] = {fc.eos_id, fc.eos_id};
    const int ple_win = (fc.ple_conv_k - 1) * fc.ngram;  // (4-1)*3 = 9
    std::vector<float> ple_hist((size_t) c.hcD() * ple_win, 0.0f);
    std::vector<float> ple_emb(fc.ple_dim), ple_key(c.hcD()), ple_kn(c.hcD()), ple_qn(c.hcD()),
        ple_val(c.D), ple_gv(c.hcD()), ple_gvn(c.hcD());
    if (ple_path) {
        ple_fd = ::open(ple_path, O_RDONLY);
        if (ple_fd >= 0) {
            ple_hash.init(fc.ngram, fc.ngram_heads, fc.ngram_vocab_base, fc.V, fc.ngram_seed, 0, fc.eos_id);
            std::printf("PLE enabled: %s (layer_ids=[2], dim=%d, win=%d)\n", ple_path, fc.ple_dim, ple_win);
        } else {
            std::fprintf(stderr, "WARN: could not open PLE file %s\n", ple_path);
        }
    }

    const float rep_pen = [] {
        const char* s = std::getenv("Q4_REP_PEN");
        return s ? std::max(1.0f, (float) std::atof(s)) : 1.0f;
    }();
    const bool stream = (std::getenv("Q4_STREAM") != nullptr && std::atoi(std::getenv("Q4_STREAM")) != 0);
    const bool stop_eos = stream || (std::getenv("Q4_STOP_EOS") != nullptr && std::atoi(std::getenv("Q4_STOP_EOS")) != 0);
    const int rep_win = 64;
    std::vector<int> recent_toks = prompt_ids;
    int cur_tok = prompt_ids[0];
    int start_step = 0;
    std::vector<int> generated;
    if (!stream) {
        std::printf("q4lite_generate: layers=%d/%d n_prompt=%d n_gen=%d direct=%d ple=%d kv_fp16=%d rep_pen=%.2f\n",
                    c.n_layers, fc.n_layers, n_prompt, n_gen, use_direct ? 1 : 0, ple_fd >= 0 ? 1 : 0,
                    kv_fp16 ? 1 : 0, rep_pen);
    }

    const int prefill_b = [] {
        const char* s = std::getenv("Q4_PREFILL_B");
        if (!s) return 0;
        return std::max(0, std::min(std::atoi(s), 1024));
    }();
    if (prefill_b > 0 && n_prompt - 1 >= 32) {
        namespace q4p = strata::lggpu::q4prefill;
        q4p::ProjScratch psc;
        std::vector<float> H_b, X_b, X_rot_b, Alpha_b, Sub_b, Moe_b;
        std::vector<float> Hn_b, Rot_hc_b, Mid_b, G_b;
        std::vector<float> Q_b, K_b, V_b, AttnY_b, Qkv_b, Zv_b, Av_b, Bv_b, GdnY_b;
        std::vector<float> Rlog_b, ShG_b, ShU_b, ShAct_b, ShOut_b, ShS_b;
        std::vector<float> aq_b, ag_b;
        std::vector<sk::BlockQ8_1_G64> qx_hc_b, qx_d_b;
        const int hcD = c.hcD();

        auto alloc_lru_p = [&](int il, int eid, bool* hit) -> uint8_t* {
            const uint32_t key = (uint32_t) (il * c.n_exp + eid);
            auto it = lru_map.find(key);
            if (it != lru_map.end()) {
                lru_list.splice(lru_list.begin(), lru_list, it->second.it);
                *hit = true;
                return lru_pool[it->second.slot];
            }
            *hit = false;
            size_t slot = 0;
            if (!lru_free.empty()) {
                slot = lru_free.back();
                lru_free.pop_back();
            } else {
                const uint32_t victim = lru_list.back();
                lru_list.pop_back();
                auto vit = lru_map.find(victim);
                slot = vit->second.slot;
                lru_map.erase(vit);
            }
            lru_list.push_front(key);
            lru_map[key] = LruEntry{slot, lru_list.begin()};
            return lru_pool[slot];
        };

        constexpr int kExpTile = 8;
        const int exp_gpu_min_m = [] {
            const char* s = std::getenv("Q4_EXP_GPU_MIN_M");
            if (!s) return 0;  // 0 = disabled unless set
            return std::max(0, std::atoi(s));
        }();
        const bool attn_gpu = [] {
            const char* s = std::getenv("Q4_ATTN_GPU");
            return !s || std::atoi(s) != 0;
        }();
        std::vector<float> gu_e((size_t) kExpTile * 2 * c.I_moe);
        std::vector<float> act_e((size_t) kExpTile * c.I_moe);
        std::vector<float> ye_e((size_t) kExpTile * c.D);
        std::vector<sk::BlockQ8_1_G64> qact_e((size_t) kExpTile * (c.I_moe / sk::SUB_G));
        std::vector<float> ex_gpu, egu_gpu, eact_gpu, eye_gpu;

        while (n_prompt - 1 - start_step >= 32) {
            const int B = std::min(prefill_b, n_prompt - 1 - start_step);
            const auto t_c0 = Clock::now();
            double td = 0, tg = 0, ta_ms = 0, te = 0, tio = 0, tple = 0;
            double edq = 0, egm = 0, ddq = 0, dgm = 0;
            size_t e_uniq = 0, e_hits = 0, e_bytes = 0, e_gpu_n = 0;

            H_b.resize((size_t) B * hcD);
            X_b.resize((size_t) B * c.D);
            X_rot_b.resize((size_t) B * c.D);
            Alpha_b.resize((size_t) B * c.hc);
            Sub_b.resize((size_t) B * c.D);
            Moe_b.resize((size_t) B * c.D);
            Hn_b.resize((size_t) B * hcD);
            Rot_hc_b.resize((size_t) B * hcD);
            Mid_b.resize((size_t) B * c.hc_rank);
            G_b.resize((size_t) B * hcD);
            Q_b.resize((size_t) B * c.n_head * 2 * c.head_dim);
            K_b.resize((size_t) B * c.kv_dim());
            V_b.resize((size_t) B * c.kv_dim());
            AttnY_b.resize((size_t) B * c.q_dim());
            Qkv_b.resize((size_t) B * c.conv_dim());
            Zv_b.resize((size_t) B * c.gdn_vdim());
            Av_b.resize((size_t) B * c.gdn_vh);
            Bv_b.resize((size_t) B * c.gdn_vh);
            GdnY_b.resize((size_t) B * c.gdn_vdim());
            Rlog_b.resize((size_t) B * c.n_exp);
            ShG_b.resize((size_t) B * c.I_sh);
            ShU_b.resize((size_t) B * c.I_sh);
            ShAct_b.resize((size_t) B * c.I_sh);
            ShOut_b.resize((size_t) B * c.D);
            ShS_b.resize((size_t) B);
            qx_hc_b.resize((size_t) B * (hcD / sk::SUB_G));
            qx_d_b.resize((size_t) B * (c.D / sk::SUB_G));

            for (int t = 0; t < B; ++t) {
                const int tok = prompt_ids[start_step + t];
                sk::dequant_sk_row(mmap_base + f.section_offset(1) + emb_t->off + (size_t) tok * emb_rb,
                                   sk::SkCode::S8_K, tok_emb.data(), c.D);
                fwht128_inplace(tok_emb.data(), c.D);
                for (int s = 0; s < c.hc; ++s) {
                    std::memcpy(H_b.data() + ((size_t) t * c.hc + s) * c.D, tok_emb.data(), (size_t) c.D * 4);
                }
            }

            auto run_hc_batch = [&](const HcRefs& hr) {
                const float inv_hc = 1.0f / (float) c.hc;
                // Dequantize the 4 tiny inject rows ONCE (eliminates 80 * B * 8192 Q8_1 quantizations!).
                std::vector<float> inj_f((size_t) c.hc * hcD);
                for (int s = 0; s < c.hc; ++s) {
                    sk::dequant_sk_row(hr.inject.ptr + (size_t) s * hr.inject.rb,
                                       static_cast<sk::SkCode>(hr.inject.code),
                                       inj_f.data() + (size_t) s * hcD, (size_t) hcD);
                }
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    const float* ht = H_b.data() + (size_t) t * hcD;
                    float* hnt = Hn_b.data() + (size_t) t * hcD;
                    float* rt = Rot_hc_b.data() + (size_t) t * hcD;
                    for (int s = 0; s < c.hc; ++s) {
                        q4r::rmsnorm_1pw(hnt + (size_t) s * c.D, ht + (size_t) s * c.D,
                                         hr.norm_w + (size_t) s * c.D, c.D, c.eps);
                        std::memcpy(rt + (size_t) s * c.D, hnt + (size_t) s * c.D, (size_t) c.D * 4);
                        fwht128_inplace(rt + (size_t) s * c.D, c.D);
                    }
                    float* at = Alpha_b.data() + (size_t) t * c.hc;
                    for (int s = 0; s < c.hc; ++s) {
                        const float* ir = inj_f.data() + (size_t) s * hcD;
                        float acc = 0.0f;
#if defined(__loongarch_sx)
                        __m128 v0 = (__m128) __lsx_vreplgr2vr_w(0);
                        __m128 v1 = v0;
                        int j = 0;
                        for (; j + 8 <= hcD; j += 8) {
                            v0 = __lsx_vfmadd_s((__m128) __lsx_vld(ir + j, 0), (__m128) __lsx_vld(rt + j, 0), v0);
                            v1 = __lsx_vfmadd_s((__m128) __lsx_vld(ir + j + 4, 0), (__m128) __lsx_vld(rt + j + 4, 0), v1);
                        }
                        float tmp4[4];
                        __lsx_vst((__m128i) __lsx_vfadd_s(v0, v1), tmp4, 0);
                        acc = (tmp4[0] + tmp4[1]) + (tmp4[2] + tmp4[3]);
                        for (; j < hcD; ++j) acc += ir[j] * rt[j];
#else
                        for (int j = 0; j < hcD; ++j) acc += ir[j] * rt[j];
#endif
                        at[s] = 2.0f * q4r::sigmoidf(acc * inv_hc);
                    }
                }
                q4p::sk_mm_batch(hr.down.ptr, hr.down.code, hr.down.rows, hr.down.cols, hr.down.rb,
                                 B, Rot_hc_b.data(), Mid_b.data(), psc, &ddq, &dgm);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    float* mp = Mid_b.data() + (size_t) t * c.hc_rank;
                    for (int i = 0; i < c.hc_rank; ++i) mp[i] = q4r::siluf(mp[i] * inv_hc);
                    fwht128_inplace(mp, c.hc_rank);
                }
                q4p::sk_mm_batch(hr.up.ptr, hr.up.code, hr.up.rows, hr.up.cols, hr.up.rb,
                                 B, Mid_b.data(), G_b.data(), psc, &ddq, &dgm);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    float* xo = X_b.data() + (size_t) t * c.D;
                    const float* hnt = Hn_b.data() + (size_t) t * hcD;
                    const float* gt = G_b.data() + (size_t) t * hcD;
                    for (int i = 0; i < c.D; ++i) {
                        float acc = 0.0f;
                        for (int s = 0; s < c.hc; ++s) {
                            const size_t off = (size_t) s * c.D + i;
                            acc += hnt[off] * q4r::sigmoidf(gt[off]);
                        }
                        xo[i] = acc * inv_hc;
                    }
                }
            };

            for (int il = 0; il < c.n_layers; ++il) {
                const LayerRefs& lr = layer_refs[il];
                auto t0 = Clock::now();
                run_hc_batch(lr.attn_hc);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    std::memcpy(X_rot_b.data() + (size_t) t * c.D, X_b.data() + (size_t) t * c.D, (size_t) c.D * 4);
                    fwht128_inplace(X_rot_b.data() + (size_t) t * c.D, c.D);
                }
                if (c.is_full(il)) {
                    q4p::sk_mm_batch(lr.q_proj.ptr, lr.q_proj.code, lr.q_proj.rows, lr.q_proj.cols, lr.q_proj.rb,
                                     B, X_rot_b.data(), Q_b.data(), psc, &ddq, &dgm);
                    q4p::sk_mm_batch(lr.k_proj.ptr, lr.k_proj.code, lr.k_proj.rows, lr.k_proj.cols, lr.k_proj.rb,
                                     B, X_rot_b.data(), K_b.data(), psc, &ddq, &dgm);
                    q4p::sk_mm_batch(lr.v_proj.ptr, lr.v_proj.code, lr.v_proj.rows, lr.v_proj.cols, lr.v_proj.rb,
                                     B, X_rot_b.data(), V_b.data(), psc, &ddq, &dgm);
                    td += ms_since(t0);
                    auto ta0 = Clock::now();
                    q4p::full_attn_batch(c, start_step, B, Q_b.data(), K_b.data(), V_b.data(),
                                         lr.q_norm, lr.k_norm, attn_st[il], AttnY_b.data(), aq_b, ag_b, attn_gpu);
#pragma omp parallel for schedule(static)
                    for (int t = 0; t < B; ++t) {
                        fwht128_inplace(AttnY_b.data() + (size_t) t * c.q_dim(), c.q_dim());
                    }
                    ta_ms += ms_since(ta0);
                    t0 = Clock::now();
                    q4p::sk_mm_batch(lr.o_proj.ptr, lr.o_proj.code, lr.o_proj.rows, lr.o_proj.cols, lr.o_proj.rb,
                                     B, AttnY_b.data(), Sub_b.data(), psc, &ddq, &dgm);
                    td += ms_since(t0);
                } else {
                    q4p::sk_mm_batch(lr.in_proj_qkv.ptr, lr.in_proj_qkv.code, lr.in_proj_qkv.rows, lr.in_proj_qkv.cols,
                                     lr.in_proj_qkv.rb, B, X_rot_b.data(), Qkv_b.data(), psc, &ddq, &dgm);
                    q4p::sk_mm_batch(lr.in_proj_z.ptr, lr.in_proj_z.code, lr.in_proj_z.rows, lr.in_proj_z.cols,
                                     lr.in_proj_z.rb, B, X_rot_b.data(), Zv_b.data(), psc, &ddq, &dgm);
                    q4p::bf16_mm_batch(lr.in_proj_a, c.gdn_vh, c.D, B, X_b.data(), Av_b.data());
                    q4p::bf16_mm_batch(lr.in_proj_b, c.gdn_vh, c.D, B, X_b.data(), Bv_b.data());
                    td += ms_since(t0);
                    auto tg0 = Clock::now();
                    for (int t = 0; t < B; ++t) {
                        q4r::gdn_step(c, Qkv_b.data() + (size_t) t * c.conv_dim(),
                                      Zv_b.data() + (size_t) t * c.gdn_vdim(),
                                      Av_b.data() + (size_t) t * c.gdn_vh,
                                      Bv_b.data() + (size_t) t * c.gdn_vh,
                                      lr.conv1d_w, lr.A_log, lr.dt_bias, lr.norm_w, gdn_st[il],
                                      GdnY_b.data() + (size_t) t * c.gdn_vdim());
                        fwht128_inplace(GdnY_b.data() + (size_t) t * c.gdn_vdim(), c.gdn_vdim());
                    }
                    tg += ms_since(tg0);
                    t0 = Clock::now();
                    q4p::sk_mm_batch(lr.out_proj.ptr, lr.out_proj.code, lr.out_proj.rows, lr.out_proj.cols,
                                     lr.out_proj.rb, B, GdnY_b.data(), Sub_b.data(), psc, &ddq, &dgm);
                    td += ms_since(t0);
                }
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    q4r::hc_apply(c, Alpha_b.data() + (size_t) t * c.hc, Sub_b.data() + (size_t) t * c.D,
                                  H_b.data() + (size_t) t * hcD);
                }

                t0 = Clock::now();
                run_hc_batch(lr.mlp_hc);
                q4p::bf16_mm_batch(lr.router_w, c.n_exp, c.D, B, X_b.data(), Rlog_b.data(), &psc, &ddq, &dgm);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    std::memcpy(X_rot_b.data() + (size_t) t * c.D, X_b.data() + (size_t) t * c.D, (size_t) c.D * 4);
                    fwht128_inplace(X_rot_b.data() + (size_t) t * c.D, c.D);
                    q4f::quantize_q8_1_g64_fast(X_rot_b.data() + (size_t) t * c.D,
                                                qx_d_b.data() + (size_t) t * (c.D / sk::SUB_G), (size_t) c.D);
                }
                q4p::sk_mm_batch(lr.sh_gate.ptr, lr.sh_gate.code, lr.sh_gate.rows, lr.sh_gate.cols, lr.sh_gate.rb,
                                 B, X_rot_b.data(), ShG_b.data(), psc, &ddq, &dgm);
                q4p::sk_mm_batch(lr.sh_up.ptr, lr.sh_up.code, lr.sh_up.rows, lr.sh_up.cols, lr.sh_up.rb,
                                 B, X_rot_b.data(), ShU_b.data(), psc, &ddq, &dgm);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    lggpu_swiglu_f32(ShAct_b.data() + (size_t) t * c.I_sh,
                                     ShG_b.data() + (size_t) t * c.I_sh,
                                     ShU_b.data() + (size_t) t * c.I_sh, c.I_sh);
                    fwht128_inplace(ShAct_b.data() + (size_t) t * c.I_sh, c.I_sh);
                }
                q4p::sk_mm_batch(lr.sh_down.ptr, lr.sh_down.code, lr.sh_down.rows, lr.sh_down.cols, lr.sh_down.rb,
                                 B, ShAct_b.data(), ShOut_b.data(), psc, &ddq, &dgm);
                q4p::bf16_mm_batch(lr.sh_gate_s, 1, c.D, B, X_b.data(), ShS_b.data());
                std::fill(Moe_b.begin(), Moe_b.end(), 0.0f);
#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    lggpu_axpy_f32(Moe_b.data() + (size_t) t * c.D, ShOut_b.data() + (size_t) t * c.D,
                                   q4r::sigmoidf(ShS_b[t]), c.D);
                }
                td += ms_since(t0);

                // Group routed experts by eid: each unique expert is read ONCE per chunk,
                // prefetched asynchronously via IoPool, and executed in unpack-once tiles of up to 8 tokens!
                std::vector<std::vector<std::pair<int, float>>> by_e((size_t) c.n_exp);
                for (int t = 0; t < B; ++t) {
                    q4r::router_topk(c, Rlog_b.data() + (size_t) t * c.n_exp, exp_ids, exp_ws);
                    for (int k = 0; k < c.top_k; ++k) {
                        by_e[exp_ids[k]].push_back({t, exp_ws[k]});
                    }
                }
                std::vector<int> active_eids;
                active_eids.reserve(c.n_exp);
                for (int eid = 0; eid < c.n_exp; ++eid) {
                    if (!by_e[eid].empty()) active_eids.push_back(eid);
                }
                const int n_act = (int) active_eids.size();
                std::vector<uint8_t*> act_slabs((size_t) n_act, nullptr);
                std::vector<uint8_t> act_inflight((size_t) n_act, 0);
                constexpr int kPfWin = 16;
                int pf_next = 0;
                auto submit_pf = [&](int upto) {
                    while (pf_next < n_act && pf_next < upto) {
                        const int eid = active_eids[pf_next];
                        const auto& ee = f.expert(il, eid);
                        bool is_hit = false;
                        uint8_t* slab = alloc_lru_p(il, eid, &is_hit);
                        act_slabs[pf_next] = slab;
                        if (is_hit) {
                            ++e_hits;
                        } else {
                            io_worker.submit(10000 + pf_next, f.expert_file_offset(il, eid), slab, (size_t) ee.body_bytes);
                            act_inflight[pf_next] = 1;
                            e_bytes += (size_t) ee.body_bytes;
                        }
                        ++pf_next;
                    }
                };
                submit_pf(kPfWin);
                for (int ai = 0; ai < n_act; ++ai) {
                    const int eid = active_eids[ai];
                    ++e_uniq;
                    const auto& ee = f.expert(il, eid);
                    uint8_t* slab = act_slabs[ai];
                    if (act_inflight[ai]) {
                        const auto ti0 = Clock::now();
                        if (!io_worker.wait(10000 + ai)) {
                            std::fprintf(stderr, "FAIL prefill pread L%d e%d\n", il, eid);
                            return 1;
                        }
                        tio += ms_since(ti0);
                    }
                    submit_pf(ai + 1 + kPfWin);
                    const auto te0 = Clock::now();
                    const uint8_t* w_gu = slab + (size_t) c.I_moe * 2;
                    const uint8_t* w_dn = slab + ee.dn_offset;
                    const auto* sxd = reinterpret_cast<const uint16_t*>(slab);
                    const size_t e_gu_rb = (size_t) (c.D / 256) * (size_t) q4::sk_bytes((int) ee.gu_code_id);
                    const size_t e_dn_rb = (size_t) (c.I_moe / 256) * (size_t) q4::sk_bytes((int) ee.dn_code_id);
                    const auto& toks = by_e[eid];
                    const int m_e = (int) toks.size();
                    bool did_gpu = false;
                    if (exp_gpu_min_m > 0 && m_e >= exp_gpu_min_m) {
                        ex_gpu.resize((size_t) m_e * c.D);
                        egu_gpu.resize((size_t) m_e * 2 * c.I_moe);
                        eact_gpu.resize((size_t) m_e * c.I_moe);
                        eye_gpu.resize((size_t) m_e * c.D);
                        for (int k = 0; k < m_e; ++k) {
                            std::memcpy(ex_gpu.data() + (size_t) k * c.D,
                                        X_rot_b.data() + (size_t) toks[k].first * c.D, (size_t) c.D * 4);
                        }
                        if (q4p::exp_gpu_mm((int) ee.gu_code_id, w_gu, e_gu_rb, 2 * c.I_moe, c.D,
                                            e8p_tab, m_e, ex_gpu.data(), egu_gpu.data(), psc, &edq, &egm)) {
#pragma omp parallel for schedule(static) if (m_e >= 8)
                            for (int k = 0; k < m_e; ++k) {
                                float* gp = egu_gpu.data() + (size_t) k * (2 * c.I_moe);
                                float* ap = eact_gpu.data() + (size_t) k * c.I_moe;
                                q4f::moe_silu_mul_fp16_fast(ap, gp, gp + c.I_moe, sxd, c.I_moe);
                                fwht128_inplace(ap, c.I_moe);
                            }
                            if (q4p::exp_gpu_mm((int) ee.dn_code_id, w_dn, e_dn_rb, c.D, c.I_moe,
                                                e8p_tab, m_e, eact_gpu.data(), eye_gpu.data(), psc, &edq, &egm)) {
                                for (int k = 0; k < m_e; ++k) {
                                    lggpu_axpy_f32(Moe_b.data() + (size_t) toks[k].first * c.D,
                                                   eye_gpu.data() + (size_t) k * c.D,
                                                   toks[k].second, c.D);
                                }
                                did_gpu = true;
                                ++e_gpu_n;
                            }
                        }
                    }
                    if (!did_gpu) for (int off = 0; off < m_e; off += kExpTile) {
                        const int nt = std::min(kExpTile, m_e - off);
                        const sk::BlockQ8_1_G64* qx_ptrs[kExpTile];
                        const sk::BlockQ8_1_G64* qact_ptrs[kExpTile];
                        float* gu_ptrs[kExpTile];
                        float* ye_ptrs[kExpTile];
                        for (int k = 0; k < nt; ++k) {
                            qx_ptrs[k] = qx_d_b.data() + (size_t) toks[off + k].first * (c.D / sk::SUB_G);
                            gu_ptrs[k] = gu_e.data() + (size_t) k * (2 * c.I_moe);
                            qact_ptrs[k] = qact_e.data() + (size_t) k * (c.I_moe / sk::SUB_G);
                            ye_ptrs[k] = ye_e.data() + (size_t) k * c.D;
                        }
                        q4p::mm_expert_q8_batch((int) ee.gu_code_id, w_gu, e_gu_rb, 2 * c.I_moe, c.D,
                                                qx_ptrs, e8p_tab, gu_ptrs, nt);
                        for (int k = 0; k < nt; ++k) {
                            float* ap = act_e.data() + (size_t) k * c.I_moe;
                            q4f::moe_silu_mul_fp16_fast(ap, gu_ptrs[k], gu_ptrs[k] + c.I_moe, sxd, c.I_moe);
                            fwht128_inplace(ap, c.I_moe);
                            q4f::quantize_q8_1_g64_fast(ap, qact_e.data() + (size_t) k * (c.I_moe / sk::SUB_G),
                                                        (size_t) c.I_moe);
                        }
                        q4p::mm_expert_q8_batch((int) ee.dn_code_id, w_dn, e_dn_rb, c.D, c.I_moe,
                                                qact_ptrs, e8p_tab, ye_ptrs, nt);
                        for (int k = 0; k < nt; ++k) {
                            lggpu_axpy_f32(Moe_b.data() + (size_t) toks[off + k].first * c.D, ye_ptrs[k],
                                           toks[off + k].second, c.D);
                        }
                    }
                    te += ms_since(te0);
                }

#pragma omp parallel for schedule(static)
                for (int t = 0; t < B; ++t) {
                    q4r::hc_apply(c, Alpha_b.data() + (size_t) t * c.hc, Moe_b.data() + (size_t) t * c.D,
                                  H_b.data() + (size_t) t * hcD);
                }

                if (ple_fd >= 0 && il == 1) {
                    const auto tp0 = Clock::now();
                    for (int t = 0; t < B; ++t) {
                        const int tok = prompt_ids[start_step + t];
                        uint32_t row_ids[16];
                        const int32_t tok_arr[1] = {tok};
                        ple_hash.rows(tok_arr, 1, ple_ctx, row_ids);
                        ple_ctx[0] = ple_ctx[1];
                        ple_ctx[1] = tok;
                        uint8_t raw_row[72];
                        for (int hh = 0; hh < 16; ++hh) {
                            const uint64_t off = 4096ull + (uint64_t) row_ids[hh] * 72ull;
                            if (pread_exact(ple_fd, off, raw_row, 72)) {
                                decode_iq4nl_128(raw_row, ple_emb.data() + hh * 128);
                            } else {
                                std::memset(ple_emb.data() + hh * 128, 0, 128 * 4);
                            }
                        }
                        fwht128_inplace(ple_emb.data(), fc.ple_dim);
                        sk_mv_ref(ple_ref.key_proj, ple_emb.data(), ple_key.data(), qx_tmp.data());
                        hc_norm_branches(ple_kn.data(), ple_key.data(), ple_ref.norm_key, c.hc, c.D, c.eps);
                        sk_mv_ref(ple_ref.value_proj, ple_emb.data(), ple_val.data(), qx_tmp.data());
                        float* ht = H_b.data() + (size_t) t * hcD;
                        hc_norm_branches(ple_qn.data(), ht, ple_ref.norm_query, c.hc, c.D, c.eps);
                        const float inv_sqD = 1.0f / std::sqrt((float) c.D);
                        for (int s = 0; s < c.hc; ++s) {
                            float acc = 0.0f;
                            lggpu_dot_f32(&acc, ple_kn.data() + (size_t) s * c.D,
                                          ple_qn.data() + (size_t) s * c.D, c.D);
                            float gate = acc * inv_sqD;
                            const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
                            gate = std::sqrt(std::max(std::fabs(gate), 1e-6f)) * sgn;
                            const float sg = q4r::sigmoidf(gate);
                            float* gvs = ple_gv.data() + (size_t) s * c.D;
                            for (int d = 0; d < c.D; ++d) gvs[d] = sg * ple_val[d];
                        }
                        hc_norm_branches(ple_gvn.data(), ple_gv.data(), ple_ref.norm_conv, c.hc, c.D, c.eps);
                        const int K = fc.ple_conv_k;
                        const int dil = fc.ngram;
                        for (int ch = 0; ch < hcD; ++ch) {
                            float* hc_hist = ple_hist.data() + (size_t) ch * ple_win;
                            const float* w = ple_ref.conv1d_w + (size_t) ch * K;
                            float conv = ple_gvn[ch] * w[K - 1];
                            for (int j = 0; j < K - 1; ++j) {
                                const int lag = (K - 1 - j) * dil;
                                conv += hc_hist[ple_win - lag] * w[j];
                            }
                            for (int j = 0; j < ple_win - 1; ++j) hc_hist[j] = hc_hist[j + 1];
                            hc_hist[ple_win - 1] = ple_gvn[ch];
                            ht[ch] += ple_gv[ch] + q4r::siluf(conv);
                        }
                    }
                    tple += ms_since(tp0);
                }
            }
            const double tot_ms = ms_since(t_c0);
            std::printf("prefill_batch [%d..%d): %.2f s (%.2f ms/tok | dense=%.1f[dq=%.0f gm=%.0f] gdn=%.1f attn=%.1f exp=%.1f[dq=%.0f gm=%.0f gpu=%zu/%zu] io=%.1f/%.1fMiB ple=%.1f hit=%zu/%zu)\n",
                        start_step, start_step + B, tot_ms / 1e3, tot_ms / B,
                        td, ddq, dgm, tg, ta_ms, te, edq, egm, e_gpu_n, e_uniq, tio, e_bytes / 1048576.0, tple, e_hits, e_uniq);
            start_step += B;
        }
        cur_tok = prompt_ids[start_step];
    }

    for (int step = start_step; step < total_steps; ++step) {
        const bool is_prefill = (step + 1 < n_prompt);
        const auto t_step0 = Clock::now();
        double t_io_ms = 0.0, t_exp_ms = 0.0, t_attn_ms = 0.0, t_hc_ms = 0.0, t_gdn_core_ms = 0.0;
        double t_hc2_ms = 0.0, t_rtr_ms = 0.0, t_sh_ms = 0.0, t_full_proj_ms = 0.0, t_gdn_proj_ms = 0.0, t_ple_ms = 0.0;
        size_t io_bytes = 0, cache_hits = 0, cache_misses = 0;

        sk::dequant_sk_row(mmap_base + f.section_offset(1) + emb_t->off + (size_t) cur_tok * emb_rb,
                           sk::SkCode::S8_K, tok_emb.data(), c.D);
        fwht128_inplace(tok_emb.data(), c.D);  // embed_tokens rows are stored in the FWHT-128 domain
        for (int s = 0; s < c.hc; ++s) std::memcpy(h.data() + (size_t) s * c.D, tok_emb.data(), (size_t) c.D * 4);

        for (int il = 0; il < c.n_layers; ++il) {
            const LayerRefs& lr = layer_refs[il];
            auto ta = Clock::now();
            hc_mix_ref(lr.attn_hc, c, hc_sc, h.data(), x.data(), alpha.data(), true);
            t_hc_ms += ms_since(ta);
            std::memcpy(x_rot.data(), x.data(), (size_t) c.D * 4);
            fwht128_inplace(x_rot.data(), c.D);
            q4f::quantize_q8_1_g64_fast(x_rot.data(), qx_rot.data(), (size_t) c.D);
            if (c.is_full(il)) {
                auto tfp = Clock::now();
                if (!sk_mv_gpu3(lr.q_proj, lr.k_proj, lr.v_proj, x_rot.data(),
                                q_raw.data(), k_raw.data(), v_raw.data())) {
                    sk_mv_q8_ref(lr.q_proj, qx_rot.data(), q_raw.data());
                    sk_mv_q8_ref(lr.k_proj, qx_rot.data(), k_raw.data());
                    sk_mv_q8_ref(lr.v_proj, qx_rot.data(), v_raw.data());
                }
                q4r::full_attn_step(c, step, q_raw.data(), k_raw.data(), v_raw.data(), lr.q_norm, lr.k_norm, attn_st[il],
                                    attn_y.data());
                fwht128_inplace(attn_y.data(), c.q_dim());  // o_proj is stored in the FWHT-128 domain on K
                if (!sk_mv_gpu(lr.o_proj, attn_y.data(), sub_out.data())) {
                    sk_mv_ref(lr.o_proj, attn_y.data(), sub_out.data(), qx_tmp.data());
                }
                t_full_proj_ms += ms_since(tfp);
            } else {
                auto tgp = Clock::now();
                if (!sk_mv_gpu2(lr.in_proj_qkv, lr.in_proj_z, x_rot.data(), qkv.data(), zv.data())) {
                    sk_mv_q8_ref(lr.in_proj_qkv, qx_rot.data(), qkv.data());
                    sk_mv_q8_ref(lr.in_proj_z, qx_rot.data(), zv.data());
                }
                bf16_matvec(lr.in_proj_a, c.gdn_vh, c.D, x.data(), av.data());
                bf16_matvec(lr.in_proj_b, c.gdn_vh, c.D, x.data(), bv.data());
                auto tgc = Clock::now();
                q4r::gdn_step(c, qkv.data(), zv.data(), av.data(), bv.data(), lr.conv1d_w, lr.A_log, lr.dt_bias,
                              lr.norm_w, gdn_st[il], gdn_y.data());
                t_gdn_core_ms += ms_since(tgc);
                fwht128_inplace(gdn_y.data(), c.gdn_vdim());  // out_proj is stored in the FWHT-128 domain on K
                if (!sk_mv_gpu(lr.out_proj, gdn_y.data(), sub_out.data())) {
                    sk_mv_ref(lr.out_proj, gdn_y.data(), sub_out.data(), qx_tmp.data());
                }
                t_gdn_proj_ms += ms_since(tgp);
            }
            q4r::hc_apply(c, alpha.data(), sub_out.data(), h.data());
            t_attn_ms += ms_since(ta);

            auto th2 = Clock::now();
            hc_mix_ref(lr.mlp_hc, c, hc_sc, h.data(), x.data(), alpha.data(), true);
            t_hc2_ms += ms_since(th2);
            auto trt = Clock::now();
            bf16_matvec(lr.router_w, c.n_exp, c.D, x.data(), rlogits.data());
            q4r::router_topk(c, rlogits.data(), exp_ids, exp_ws);
            t_rtr_ms += ms_since(trt);

            std::memcpy(x_rot.data(), x.data(), (size_t) c.D * 4);
            fwht128_inplace(x_rot.data(), c.D);
            q4f::quantize_q8_1_g64_fast(x_rot.data(), qx_rot.data(), (size_t) c.D);
            std::fill(moe_acc.begin(), moe_acc.end(), 0.0f);

            // Zero-copy persistent IO pool: submit ALL misses for this layer immediately,
            // then overlap shared_expert compute with NVMe O_DIRECT reads!
            std::fill(exp_ptrs.begin(), exp_ptrs.end(), nullptr);
            std::fill(exp_cached.begin(), exp_cached.end(), 0);

            auto alloc_lru_slot = [&](int eid) -> uint8_t* {
                const uint32_t key = (uint32_t) (il * c.n_exp + eid);
                size_t slot = 0;
                if (!lru_free.empty()) {
                    slot = lru_free.back();
                    lru_free.pop_back();
                } else {
                    const uint32_t victim = lru_list.back();
                    lru_list.pop_back();
                    auto vit = lru_map.find(victim);
                    slot = vit->second.slot;
                    lru_map.erase(vit);
                }
                lru_list.push_front(key);
                lru_map[key] = LruEntry{slot, lru_list.begin()};
                return lru_pool[slot];
            };

            for (int k = 0; k < c.top_k; ++k) {
                const uint32_t key = (uint32_t) (il * c.n_exp + exp_ids[k]);
                auto it = lru_map.find(key);
                if (it != lru_map.end()) {
                    lru_list.splice(lru_list.begin(), lru_list, it->second.it);
                    exp_ptrs[k] = lru_pool[it->second.slot];
                    exp_cached[k] = 1;
                    ++cache_hits;
                } else {
                    ++cache_misses;
                }
            }
            for (int k = 0; k < c.top_k; ++k) {
                if (exp_cached[k]) continue;
                const int eid = exp_ids[k];
                const auto& ee = f.expert(il, eid);
                uint8_t* dst = alloc_lru_slot(eid);
                exp_ptrs[k] = dst;
                io_worker.submit(k, f.expert_file_offset(il, eid), dst, (size_t) ee.body_bytes);
            }

            // Compute shared_expert NOW while NVMe O_DIRECT fetches routed experts in parallel!
            // Keep tiny 1 MiB sh_* tensors on CPU (GPU launch round-trip > DRAM time).
            auto tsh = Clock::now();
            sk_mv_q8_ref(lr.sh_gate, qx_rot.data(), shg.data());
            sk_mv_q8_ref(lr.sh_up, qx_rot.data(), shu.data());
            lggpu_swiglu_f32(sh_act.data(), shg.data(), shu.data(), c.I_sh);
            fwht128_inplace(sh_act.data(), c.I_sh);
            sk_mv_ref(lr.sh_down, sh_act.data(), sh_out.data(), qx_tmp.data());
            float sg_logit = 0.0f;
            bf16_matvec(lr.sh_gate_s, 1, c.D, x.data(), &sg_logit);
            lggpu_axpy_f32(moe_acc.data(), sh_out.data(), q4r::sigmoidf(sg_logit), c.D);
            t_sh_ms += ms_since(tsh);

            for (int k = 0; k < c.top_k; ++k) {
                const int eid = exp_ids[k];
                const auto& ee = f.expert(il, eid);
                const uint8_t* slab = nullptr;
                if (exp_cached[k]) {
                    slab = exp_ptrs[k];
                } else {
                    const auto tio = Clock::now();
                    const bool ok = io_worker.wait(k);
                    t_io_ms += ms_since(tio);
                    if (!ok) {
                        std::fprintf(stderr, "FAIL pread L%d e%d\n", il, eid);
                        return 1;
                    }
                    io_bytes += (size_t) ee.body_bytes;
                    slab = exp_ptrs[k];
                }

                const auto tex = Clock::now();
                const uint8_t* w_gu = slab + (size_t) c.I_moe * 2;
                const uint8_t* w_dn = slab + ee.dn_offset;
                const auto* sxd = reinterpret_cast<const uint16_t*>(slab);
                const size_t e_gu_rb = (size_t) (c.D / 256) * (size_t) q4::sk_bytes((int) ee.gu_code_id);
                const size_t e_dn_rb = (size_t) (c.I_moe / 256) * (size_t) q4::sk_bytes((int) ee.dn_code_id);
                q4f::mv_expert_q8_fast((int) ee.gu_code_id, w_gu, e_gu_rb, 2 * c.I_moe, c.D,
                                       qx_rot.data(), e8p_tab, gu.data());
                q4f::moe_silu_mul_fp16_fast(act.data(), gu.data(), gu.data() + c.I_moe, sxd, c.I_moe);
                fwht128_inplace(act.data(), c.I_moe);
                q4f::quantize_q8_1_g64_fast(act.data(), q_act.data(), (size_t) c.I_moe);
                q4f::mv_expert_q8_fast((int) ee.dn_code_id, w_dn, e_dn_rb, c.D, c.I_moe,
                                       q_act.data(), e8p_tab, ye.data());
                lggpu_axpy_f32(moe_acc.data(), ye.data(), exp_ws[k], c.D);
                t_exp_ms += ms_since(tex);
            }

            q4r::hc_apply(c, alpha.data(), moe_acc.data(), h.data());
            if (step == 0 && (il < 4 || il == 19 || il == 39) && std::getenv("Q4_TRACE")) {
                double sq = 0.0;
                for (float v : h) sq += (double) v * (double) v;
                std::printf("  [TRACE L%02d] h_rms=%.5f h0=%.5f moe0=%.5f a=[%.3f,%.3f,%.3f,%.3f]\n",
                            il, std::sqrt(sq / (double) c.hcD()), h[0], moe_acc[0],
                            alpha[0], alpha[1], alpha[2], alpha[3]);
            }

            // PLE injection (ple_layer_ids=[2] -> after layer index 1).
            if (ple_fd >= 0 && il == 1) {
                auto tple = Clock::now();
                uint32_t row_ids[16];
                const int32_t tok_arr[1] = {cur_tok};
                ple_hash.rows(tok_arr, 1, ple_ctx, row_ids);
                ple_ctx[0] = ple_ctx[1];
                ple_ctx[1] = cur_tok;

                uint8_t raw_row[72];
                for (int hh = 0; hh < 16; ++hh) {
                    const uint64_t off = 4096ull + (uint64_t) row_ids[hh] * 72ull;
                    if (pread_exact(ple_fd, off, raw_row, 72)) {
                        decode_iq4nl_128(raw_row, ple_emb.data() + hh * 128);
                    } else {
                        std::memset(ple_emb.data() + hh * 128, 0, 128 * 4);
                    }
                }
                fwht128_inplace(ple_emb.data(), fc.ple_dim);
                sk_mv_ref(ple_ref.key_proj, ple_emb.data(), ple_key.data(), qx_tmp.data());
                hc_norm_branches(ple_kn.data(), ple_key.data(), ple_ref.norm_key, c.hc, c.D, c.eps);
                sk_mv_ref(ple_ref.value_proj, ple_emb.data(), ple_val.data(), qx_tmp.data());
                hc_norm_branches(ple_qn.data(), h.data(), ple_ref.norm_query, c.hc, c.D, c.eps);
                const float inv_sqD = 1.0f / std::sqrt((float) c.D);
                for (int s = 0; s < c.hc; ++s) {
                    float acc = 0.0f;
                    lggpu_dot_f32(&acc, ple_kn.data() + (size_t) s * c.D, ple_qn.data() + (size_t) s * c.D, c.D);
                    float gate = acc * inv_sqD;
                    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
                    gate = std::sqrt(std::max(std::fabs(gate), 1e-6f)) * sgn;
                    const float sg = q4r::sigmoidf(gate);
                    float* gvs = ple_gv.data() + (size_t) s * c.D;
                    for (int d = 0; d < c.D; ++d) gvs[d] = sg * ple_val[d];
                }
                hc_norm_branches(ple_gvn.data(), ple_gv.data(), ple_ref.norm_conv, c.hc, c.D, c.eps);
                const int K = fc.ple_conv_k;
                const int dil = fc.ngram;
                for (int ch = 0; ch < c.hcD(); ++ch) {
                    float* hc_hist = ple_hist.data() + (size_t) ch * ple_win;
                    const float* w = ple_ref.conv1d_w + (size_t) ch * K;
                    float conv = ple_gvn[ch] * w[K - 1];
                    for (int j = 0; j < K - 1; ++j) {
                        const int lag = (K - 1 - j) * dil;
                        conv += hc_hist[ple_win - lag] * w[j];
                    }
                    for (int j = 0; j < ple_win - 1; ++j) hc_hist[j] = hc_hist[j + 1];
                    hc_hist[ple_win - 1] = ple_gvn[ch];
                    h[ch] += ple_gv[ch] + q4r::siluf(conv);
                }
                t_ple_ms += ms_since(tple);
            }
        }

        if (is_prefill) {
            const double t_step_ms = ms_since(t_step0);
            const int pf_stride = (n_prompt > 32) ? std::max(1, n_prompt / 8) : 1;
            if (step == 0 || step == n_prompt - 2 || (step % pf_stride) == 0) {
                std::printf("prefill %d: tok=%d | total=%.1f ms (attn=%.1f io_wait=%.1f/%.1fMiB exp=%.1f hit=%zu/%zu)\n",
                            step, cur_tok, t_step_ms, t_attn_ms, t_io_ms, (double) io_bytes / (1024.0 * 1024.0),
                            t_exp_ms, cache_hits, cache_hits + cache_misses);
            }
            cur_tok = prompt_ids[step + 1];
            continue;
        }

        // Final hyper_connection_mixer + FWHT-128 + lm_head greedy argmax
        hc_mix_ref(final_hc_ref, c, hc_sc, h.data(), x.data(), nullptr, false);
        fwht128_inplace(x.data(), c.D);
        const auto tl = Clock::now();
        q4f::quantize_q8_1_g64_fast(x.data(), qx_lm.data(), (size_t) c.D);
        const uint8_t* lm_base = mmap_base + f.section_offset(1) + lmh_t->off;
        int best_id = 0;
        float best_logit = -1e30f;
        const int V = fc.V;
        // Build small recent-token penalty bitmap only when rep_pen > 1.0f.
        std::vector<uint8_t> pen_mask;
        if (rep_pen > 1.0f) {
            pen_mask.assign((size_t) V, 0);
            const int start = std::max(0, (int) recent_toks.size() - rep_win);
            for (int i = start; i < (int) recent_toks.size(); ++i) {
                const int tid = recent_toks[i];
                if (tid >= 0 && tid < V) pen_mask[(size_t) tid] = 1;
            }
        }
        q4f::argmax_s8k_q8_fast(lm_base, emb_rb, V, c.D, qx_lm.data(),
                                (rep_pen > 1.0f) ? pen_mask.data() : nullptr,
                                rep_pen, &best_id, &best_logit);
        recent_toks.push_back(best_id);
        const double t_lm_ms = ms_since(tl);
        const double t_step_ms = ms_since(t_step0);
        if (step == n_prompt - 1 && std::getenv("Q4_TOPK")) {
            struct TokScore {
                float v;
                int id;
            };
            std::vector<TokScore> top5;
            top5.reserve(5);
            std::vector<float> all_l(V);
#pragma omp parallel for schedule(static)
            for (int v = 0; v < V; ++v) {
                all_l[v] = q4f::dot_expert_row_q8(8, lm_base + (size_t) v * emb_rb, c.D, qx_lm.data(), nullptr);
            }
            for (int k = 0; k < 5; ++k) {
                int bid = 0;
                float bv = -1e30f;
                for (int v = 0; v < V; ++v) {
                    if (all_l[v] > bv) {
                        bv = all_l[v];
                        bid = v;
                    }
                }
                std::printf("  TOP%d: tok=%d logit=%.3f\n", k + 1, bid, bv);
                all_l[bid] = -1e30f;
            }
        }
        generated.push_back(best_id);
        if (stream) {
            std::printf("TOK %d %.1f\n", best_id, t_step_ms);
            std::fflush(stdout);
        } else {
            std::printf("gen %d: in=%d -> next_tok=%d (logit=%.3f) | total=%.1f ms (attn=%.1f [hc=%.1f gdn=%.1f] io_wait=%.1f/%.1fMiB exp=%.1f lm_head=%.1f hit=%zu/%zu)\n",
                        step - (n_prompt - 1), cur_tok, best_id, best_logit, t_step_ms, t_attn_ms, t_hc_ms, t_gdn_core_ms, t_io_ms,
                        (double) io_bytes / (1024.0 * 1024.0), t_exp_ms, t_lm_ms, cache_hits, cache_hits + cache_misses);
            if (prof) {
                std::printf("  [PROF] hc1=%.1f hc2=%.1f gdn_proj=%.1f full_proj=%.1f rtr=%.1f sh=%.1f ple=%.1f exp=%.1f io=%.1f lm=%.1f sum=%.1f\n",
                            t_hc_ms, t_hc2_ms, t_gdn_proj_ms, t_full_proj_ms, t_rtr_ms, t_sh_ms, t_ple_ms,
                            t_exp_ms, t_io_ms, t_lm_ms,
                            t_hc_ms + t_hc2_ms + t_gdn_proj_ms + t_full_proj_ms + t_rtr_ms + t_sh_ms + t_ple_ms + t_exp_ms + t_io_ms + t_lm_ms);
            }
        }
        if (stop_eos && (best_id == fc.eos_id || best_id == 248046 || best_id == 248044)) {
            break;
        }
        cur_tok = best_id;
    }
    std::printf("ALL_TOKS:");
    for (int t : prompt_ids) std::printf(" %d", t);
    for (int t : generated) std::printf(" %d", t);
    std::printf("\n");

    io_worker.shutdown();
    if (ple_fd >= 0) ::close(ple_fd);
    for (uint8_t* p : lru_pool) std::free(p);
    ::close(efd);
    ::munmap(mm, file_sz);
    std::printf("q4lite_generate: PASS\n");
    return 0;
}
