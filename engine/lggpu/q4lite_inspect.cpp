// lggpu/q4lite_inspect.cpp - validates Strata .strata v1.1/v1.2 Qwen4-35B-A3B container & manifest.
#include <cstdio>
#include <string>

#include "strata/q4lite/q4_file.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <Qwen4-35B-A3B-Compact.strata>\n", argv[0]);
        return 2;
    }
    strata::q4lite::Q4File f;
    std::string err;
    if (!f.open(argv[1], err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    const auto& m = f.man();
    const auto& c = f.cfg();
    std::printf("model=%s tier=%s format=%s geometry=%s\n",
                m.model_name.c_str(), m.tier.c_str(), m.format.c_str(), m.geometry.c_str());
    std::printf("cfg: layers=%d D=%d V=%d hc=%d hc_rank=%d head=%d/%d hd=%d gdn=%d/%d exp=%d top_k=%d I_moe=%d I_sh=%d\n",
                c.n_layers, c.D, c.V, c.hc, c.hc_rank, c.n_head, c.n_kv, c.head_dim,
                c.gdn_kheads, c.gdn_vheads, c.n_exp, c.top_k, c.I_moe, c.I_shared);
    std::printf("tables: trunk=%zu sec2=%zu n_moe=%d exp_per_layer=%d\n",
                m.trunk.size(), m.sec2.size(), m.n_moe, m.n_experts_per_layer);
    for (int i = 0; i < 6; ++i) {
        std::printf("  sec[%d]: off=%llu len=%llu\n",
                    i, (unsigned long long) f.section_offset(i), (unsigned long long) f.section_bytes(i));
    }
    if (!f.validate_directory(err)) {
        std::fprintf(stderr, "WARN: validate_directory: %s\n", err.c_str());
        return 1;
    }
    const auto& e0 = f.expert(0, 0);
    std::printf("expert(0,0): off=%llu bytes=%llu gu_code=%d dn_code=%d -> VALID\n",
                (unsigned long long) f.expert_file_offset(0, 0),
                (unsigned long long) e0.body_bytes, (int) e0.gu_code_id, (int) e0.dn_code_id);
    std::printf("q4lite_inspect: PASS\n");
    return 0;
}
