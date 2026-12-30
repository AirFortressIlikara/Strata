# Strata LoongArch64 / LG200 (`lggpu/`) Backend

Standalone LoongArch64 LSX + NVMe `O_DIRECT` + `lggpu-rt` runner for Strata `q4_lite` (`Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-PLE-Q4.gguf`).

## Components

- `../src/quant/loongarch/{dot_lsx,act_lsx}.cpp`: `Isa::Lsx` tier (12 dot kernels + 3 activation kernels).
- `q4_expert_dot_fast.hpp`:
  - `S1.5` ternary (`code=1`, 64.1% of experts): zero-stack register-direct LSX packing + 24 KB L1-hot zero-shift LUT (`lut15.sh[8][256]` + `lut15.rsh[4][256]`) + overflow-free `int16` group accumulation (`0.501 ms` single-core `1024×2048`, `3.68×` vs scalar).
  - `S2_K..S6_K` (`code=2..6`): vshuf-free register-only LSX unpack + overflow-free `int16` accumulation (`S3_K` uses 2 KB `k_bit4_mask[256]` LUT; `S4_K` max `|h|=15240`).
  - `S2_E8P` (`code=7`, 25.2% of experts): 2 KB `k_sign_mask[256]` LUT + unrolled `k=0..3` + `int16` accumulation.
  - `S8_K` (`code=8`): `dot64_i8_safe` LSX dot + 4-thread `lm_head` argmax (`15.2–15.4 GB/s`).
  - `fwht128_inplace`, `quantize_q8_1_g64_fast` (`bad_q=0/8192`), parallel `hc_sigmoid_mean_fast`, `moe_silu_mul_fp16_fast` (shared LSX minimax `expf`).
- `q4lite_ref.hpp`: `gdn_step` (contiguous `[col][row]` + LSX + OpenMP `conv1d` with reused thread-local scratch) and `full_attn_step` (contiguous `[kv_head][pos][hd]`, GQA-fused 2-pass OpenMP + LSX, optional FP16 KV cache with branchless LSX decode).
- `q4lite_generate.cpp`: full 40-layer runner with default-ON LG200 GPU `S6_K`/`S8_K` offload (`lggpu_gemv_s6k` `15.96 GB/s raw`, `lggpu_gemv_s8k` `15.47 GB/s raw`), pre-resolved `LayerRefs`, zero-copy multi-thread `O_DIRECT` `IoPool`, configurable LRU cache, `shared_expert` I/O overlap, `PLE-Q4.gguf` layer-2 injection, `repeat:N:...` long-context prompts, `Q4_REP_PEN`, and `Q4_STREAM=1`.
- `q4_chat.py`: zero-dependency (Python stdlib) streaming chat wrapper using Qwen `<|im_start|>` template and `tokenizer.json`.

## Build

```sh
# LoongArch64 cross build
cmake --build work/strata/engine/build/la64-lggpu --target q4lite_generate -j$(nproc)

# Host x86_64 regression build
cmake --build work/strata/engine/build/host-lggpu --target q4lite_generate -j$(nproc)
```

## Run on LG200

```sh
cd ~/strata-probe-20261224
python3 ./q4_chat.py \
  --bin ./q4lite_generate \
  --model ~/models/qwen4-35b-a3b-compact/Qwen4-35B-A3B-Compact.strata \
  --ple ~/models/qwen4-35b-a3b-compact/Qwen4-35B-A3B-PLE-Q4.gguf \
  --tokenizer ~/models/qwen4-35b-a3b-compact/tokenizer/tokenizer.json \
  --prompt "What is the capital of France?" \
  --max-tokens 64 --rep-pen 1.05
```

Raw benchmark / long-context mode:

```sh
Q4_LRU=1024 Q4_IOD=2 OMP_WAIT_POLICY=ACTIVE ./q4lite_generate \
  ~/models/qwen4-35b-a3b-compact/Qwen4-35B-A3B-Compact.strata \
  760,6511,314,9338,369 32 40 1 \
  ~/models/qwen4-35b-a3b-compact/Qwen4-35B-A3B-PLE-Q4.gguf
```

Long-context repeated prompt syntax: `repeat:256:760,6511,314,9338,369,11751,13,271`.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `Q4_LRU` | `512` | Expert LRU cache slots (`64..2048`; `1536` recommended on 5.8 GiB LG200) |
| `Q4_IOD` | `4` | Persistent zero-copy `O_DIRECT` IO worker threads (`1..8`; `4` default, `6` trims cold prefill `io_wait` another `5–8 ms`) |
| `Q4_GPU_S6K` | `1` | Offload `S6_K` projections (`in_proj_qkv+in_proj_z`) to LG200 `lggpu_gemv_s6k` (`=0` disables) |
| `Q4_GPU_S8K` | `1` | Offload `S8_K` projections (`out_proj`, `q/k/v/o_proj`) to LG200 `lggpu_gemv_s8k` (`=0` disables; tiny `1 MiB` `sh_*` stay on CPU) |
| `Q4_KV_FP16` | `0` | Store full-attention KV cache in FP16 (`20 KiB/tok` vs `40 KiB/tok`, `cos=1.0000000`) |
| `Q4_PREFILL_B` | `0` | Chunked batched prefill size (`32..1024`; `1024` recommended for long context — uses `lggpu_gemm_w8a8` for dense `S6_K`/`S8_K`, async `IoPool` sliding-window prefetch + grouped `by_e` MoE, and tiled causal `full_attn_batch`) |
| `Q4_ATTN_GPU` | `1` | Use LG200 GPU Flash-style W8A8 MMA causal attention inside `full_attn_batch` (`NB=512`, `=0` uses CPU online softmax) |
| `Q4_EXP_GPU_MIN_M` | `0` | Offload grouped MoE experts with `>= M` tokens in a prefill chunk to LG200 GPU `lggpu_gemm_w8a8` (`32` recommended at `B=512..1024`) |
| `Q4_REP_PEN` | `1.0` | Repetition penalty over last 64 tokens (`1.0` = exact greedy) |
| `Q4_STREAM` | `0` | Emit `TOK <id> <ms>` immediately with `fflush` and stop on EOS/`<\|im_end\|>`/`<\|endoftext\|>` |
| `Q4_PROF` | unset | Print fine-grained per-phase timing (`hc1`, `hc2`, `gdn_proj`, `full_proj`, `rtr`, `sh`, `ple`, `exp`, `io`, `lm`) |
| `Q4_TRACE` | unset | Print layer-wise `h_rms`, `h0`, `moe0`, `alpha` on step 0 |
| `Q4_TOPK` | unset | Print top-5 logits for `gen 0` |
| `OMP_WAIT_POLICY` | unset | Set `ACTIVE` to eliminate OpenMP barrier jitter (`-37 ms` on cold `gen 0`) |

## Verified LG200 Results (`Qwen4-35B-A3B-Compact.strata` 40L + `PLE-Q4.gguf`, `O_DIRECT=1`)

- Decode steady-state (`Q4_LRU=1536 Q4_IOD=4..6 OMP_WAIT_POLICY=ACTIVE`, default `Q4_GPU_S6K=1 Q4_GPU_S8K=1`):
  - **`235.4–235.7 ms/tok` (`4.24–4.25 tok/s`)** end-to-end (`io_wait ~7–8 ms`); compute-only **`218–220 ms/tok` (`4.54 tok/s`)**.
  - Per-stage breakdown: `gdn_proj` **`63.4 ms`** (`gdn_core 5.9–6.4 ms`), `exp` **`48.9–52.8 ms`**, `lm_head` **`34.1–34.6 ms`** (`15.2 GB/s`), `hc1+hc2` **`32.3–32.7 ms`**, `full_proj` **`19.9–20.1 ms`**, `sh` **`11.6–12.0 ms`**, `rtr` **`4.5 ms`**, `ple` **`2.0 ms`**.
  - Previous CPU-only baseline (`Q4_LRU=1024 Q4_IOD=2`): `298.6–323.2 ms/tok` (`3.09–3.35 tok/s`).
- Real 40L `ctx=256` end-to-end (`Q4_LRU=1536 Q4_IOD=4`): `prefill 254` **`192.3 ms`**, decode **`223.1–224.7 ms/tok` (`4.45–4.48 tok/s`, `full_proj=21.5 ms`, `io_wait=0.0 ms`, `hit=315–316/320`)** (vs old `310.0 ms/tok` / `3.23 tok/s`, **`+38.9%`**).
- Real 40L `ctx=512` end-to-end (`Q4_LRU=1536 Q4_IOD=4`, 8-chunk `full_attn_step`): `prefill 510` **`188.8 ms`**, decode **`221.7–224.8 ms/tok` (`4.45–4.51 tok/s`, `exp=47.8 ms`, `full_proj=21.8 ms`, `io_wait=0.0 ms`, `hit=318–319/320`)**.
- Batched chunked prefill (`Q4_PREFILL_B` + `Q4_EXP_GPU_MIN_M=32`, exact same `gen 0..3`: `760, 6511, 314, 9338`):
  - `ctx=256` (`B=256`, CPU MoE): **`14.29 s` (`56.05 ms/tok`**, vs ~55 s seq, **`3.85×`**; `io=59.3 ms / 2693.2 MiB`, `attn=245.4 ms` vs `937.4 ms` per-token).
  - `ctx=512` (`B=512`, `EXP_GPU=32`): **`18.93 s` (`37.05 ms/tok`**, vs ~100 s seq, **`5.3×`**; `exp=7314.1 ms` vs `15890.1 ms` CPU MoE, **`2.17×`**).
  - `ctx=1024` (`B=1024`, `EXP_GPU=32`): **`34.12 s` (`33.35 ms/tok`**, vs ~200 s seq, **`5.9×`**; `dense=13652.3 ms`, `exp=10046.6 ms` [`gpu=1586/3244`], `gdn=3822.5 ms`, `attn=3384.8 ms`, `ple=2024.2 ms`, `io=106.4 ms / 2794.3 MiB`).
  - `ctx=2048` (`B=1024`, `EXP_GPU=32`, CPU `attn`): **`69.47 s`** (`32.24 s + 37.23 s`, `31.48–36.39 ms/tok`, vs ~400 s seq, **`5.76×`**; `attn=3776.7 + 8269.4 ms`).
  - `ctx=2048` (`B=1024`, `EXP_GPU=32`, **`ATTN_GPU=1`**): **`61.42 s`** (`30.48 s + 30.94 s`, **`29.77–30.24 ms/tok`**, vs ~400 s seq, **`6.51×`**; **`attn=773.5 + 1595.8 ms`**, **`4.88–5.18×`** vs CPU `full_attn_batch`; `gen 1..3` decode `266.7–306.6 ms/tok`; exact same `760, 6511, 314, 9338`).
  - `ctx=4096` (`B=1024`, `EXP_GPU=32`, `ATTN_GPU=1`): **`121.99 s`** (`29.53 + 28.57 + 28.89 + 35.00 s`, vs ~800 s seq, **`6.56×`**; `attn=795.8 / 1627.4 / 2511.9 / 4371.8 ms`; `gen 1..3` decode `269.4–283.1 ms/tok`).
  - **Real 40L `ctx=16384` end-to-end** (`B=1024`, `EXP_GPU=32`, `ATTN_GPU=1`, `f32` KV, `Q4_LRU=1536`): **`611.19 s` (`10m11s`, `37.31 ms/tok` avg**, vs ~52 min seq, **`~5.1×`**; exact same `gen 0..3`: `760(25.557), 6511(28.875), 314(25.820), 9338(26.017)`). Linear `0..10K` scaling: `attn = 786.1 + 829 ms/chunk` (`786.1 → 8247.6 ms`), `dense = 10.7–10.8 s`, `exp = 8.9–9.1 s`, `gdn = 3.83 s`, `ple = 2.06 s`, `io = 54–102 ms`. Past `10K`, 5.8 GiB RAM pressure bumped `10K..16K` chunks (`43.4–57.9 s`) and `gen 1..3` decode (`478.9–544.0 ms/tok`, `hit=224–254/320`).
  - **Real 40L `ctx=16384` end-to-end (`Q4_KV_FP16=1`, `Q4_LRU=1024`)**: **`542.20 s` (`9m02s`, `33.10 ms/tok` avg**, **-68.99 s / -11.3%** vs `f32+LRU=1536`, **`~5.75×`** vs ~52 min seq; **`0` bytes swap delta**, `109 MiB` before/after). Completely eliminated the 10K cliff: `attn` strictly linear `810.6 → 13756.0 ms` (`+863 ms/chunk`), `dense=10.58–10.81 s`, `exp=8.72–9.04 s`, `gdn=3.79–3.87 s`, `ple=2.09–2.15 s`, `io=54–98 ms`. **`gen 1..3` decode: `333.1–366.2 ms/tok`** (**`1.44–1.49×`** vs `f32+LRU=1536`; `attn=171.1 ms` flat, `lm_head=36.5–36.9 ms`, `exp=49.0–51.5 ms`, `io_wait=27.8–64.5 ms`, compute-only `~298–305 ms/tok` matching `bench_16k` `294 ms/tok` within 1.5%; exact same `760(25.402), 6511(28.518), 314(26.286), 9338(25.856)`).
  - **GPU `router_w` offload (`bf16_mm_batch` → `lggpu_gemm_w8a8`) + fused `q_sc * scale` / LSX `o_acc`**: `ctx=2048` chunk 0 `[0..1024)` **`27.53 s` (`26.88 ms/tok`)**, `dense` dropped **`11103.5 → 9640.1 ms` (`-1.46 s / -13.2%`, ~23 s saved across 16K)**; `kBM=256` showed no gain over `kBM=128` (`832.3/1671.4` vs `810.6/1666.4 ms`) and was reverted to `kBM=128`.
  - **`hc_inject` float LSX dot (eliminates `80 × B × 8192` `Q8_1` quantizations) + `kNB=1024` `full_attn_batch`**: `ctx=2048` total **`56.71 s`** (`27.46 + 29.25 s`, **`26.82–28.59 ms/tok`**, vs ~400 s seq, **`~7.05×`**; `dense=9414.0 / 11642.2 ms`, **`-226/-168 ms`** vs `9640.1/11810.0 ms`; chunk 1 `attn=1615.5 ms` vs `1671.4 ms`; exact same `760, 6511, 314, 9338`).
- `full_attn_step` 10-layer scaling (`bench_16k`, 8-chunk OpenMP + pure-integer `lsx_f16_to_f32`):
  - `ctx=512`: `f32` **`2.53 ms`** (`20 MiB`), `fp16` **`3.09 ms`** (`10 MiB`, vs `3.55 ms`).
  - `ctx=1024`: `f32` **`4.30 ms`** (`40 MiB`), `fp16` **`5.34 ms`** (`20 MiB`, vs `6.06 ms`).
  - `ctx=2048`: `f32` **`8.91 ms`** (`80 MiB`), `fp16` **`9.92 ms`** (`40 MiB`, vs `11.19 ms`).
  - `ctx=4096`: `f32` **`17.52 ms`** (`160 MiB`, vs `26.57 ms` 4-chunk), `fp16` **`19.55 ms`** (`80 MiB`, vs `42.21 ms` 4-chunk).
  - `ctx=8192`: `f32` **`32.66 ms`** (`320 MiB`, `10.3 GB/s`), `fp16` **`43.44 ms`→`60.69 ms`** (`160 MiB`, noisy single run; check cold).
  - `ctx=16384`: `f32` **`62.34 ms`** (`640 MiB`, `10.8 GB/s`), `fp16` **`74.50 ms`** (`320 MiB`, vs `86.00 ms` w/ FP-op cvt and `166.28 ms` 4-chunk, **`2.23×`**).
- Exactness checks: `check_real_exp` `bad=0/64` on all 4 `Compact.strata` codes (`1/3/4/7`); `check_q8fast` `bad_q=0/8192 max_d=0.00000000`.
