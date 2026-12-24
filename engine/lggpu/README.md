# Strata LoongArch64 / LG200 (`lggpu/`) Backend

Standalone LoongArch64 LSX + NVMe `O_DIRECT` + `lggpu-rt` runner for Strata `q4_lite` (`Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-PLE-Q4.gguf`).

## Components

- `../src/quant/loongarch/{dot_lsx,act_lsx}.cpp`: `Isa::Lsx` tier (12 dot kernels + 3 activation kernels).
- `q4_expert_dot_fast.hpp`:
  - `S1.5` ternary (`code=1`, 64.1% of experts): `uint64_t` packed LUT + 33 non-overlapping aligned `uint64_t` stores.
  - `S2_K..S6_K` (`code=2..6`): register-only LSX unpack + dot (`S6_K` uses overflow-free `lsx_dot4_small` with hoisted constants).
  - `S2_E8P` (`code=7`, 25.2% of experts): branchless LSX magnitude/sign unpack + dot.
  - `S8_K` (`code=8`): `dot64_i8_safe` LSX dot.
  - `fwht128_inplace`, `quantize_q8_1_g64_fast` (`bad_q=0/8192`), `hc_sigmoid_mean_fast` (LSX minimax `expf`).
- `q4lite_ref.hpp`: `gdn_step` (contiguous `[col][row]` + LSX + OpenMP) and `full_attn_step` (contiguous `[kv_head][pos][hd]`, GQA-fused 2-pass OpenMP + LSX, optional FP16 KV cache with branchless LSX decode).
- `q4lite_generate.cpp`: full 40-layer runner with pre-resolved `LayerRefs`, zero-copy multi-thread `O_DIRECT` `IoPool`, configurable LRU cache, `shared_expert` I/O overlap, `PLE-Q4.gguf` layer-2 injection, `repeat:N:...` long-context prompts, `Q4_REP_PEN`, and `Q4_STREAM=1`.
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
| `Q4_LRU` | `512` | Expert LRU cache slots (`64..1024`; `1024` recommended on 5.8 GiB LG200) |
| `Q4_IOD` | `2` | Persistent zero-copy `O_DIRECT` IO worker threads (`1..8`; `2` optimal on 4-core LA664) |
| `Q4_KV_FP16` | `0` | Store full-attention KV cache in FP16 (`20 KiB/tok` vs `40 KiB/tok`, `cos=1.0000000`) |
| `Q4_REP_PEN` | `1.0` | Repetition penalty over last 64 tokens (`1.0` = exact greedy) |
| `Q4_STREAM` | `0` | Emit `TOK <id> <ms>` immediately with `fflush` and stop on EOS/`<\|im_end\|>`/`<\|endoftext\|>` |
| `Q4_PROF` | unset | Print fine-grained per-phase timing (`hc1`, `hc2`, `gdn_proj`, `full_proj`, `rtr`, `sh`, `ple`, `exp`, `io`, `lm`) |
| `Q4_TRACE` | unset | Print layer-wise `h_rms`, `h0`, `moe0`, `alpha` on step 0 |
| `Q4_TOPK` | unset | Print top-5 logits for `gen 0` |
| `OMP_WAIT_POLICY` | unset | Set `ACTIVE` to eliminate OpenMP barrier jitter (`-37 ms` on cold `gen 0`) |

## Verified LG200 Results (`Qwen4-35B-A3B-Compact.strata` 40L + `PLE-Q4.gguf`, `O_DIRECT=1`)

- Decode steady-state (`Q4_LRU=1024 Q4_IOD=2 OMP_WAIT_POLICY=ACTIVE`): **`298.6–323.2 ms/tok` (`3.09–3.35 tok/s`)**; warm LRU **`279.0 ms/tok` (`3.58 tok/s`, `hit=316/320`)**.
- Real 40L `ctx=256` end-to-end: `prefill 224` **`300.9 ms`**, `gen 6` **`310.0 ms` (`3.23 tok/s`)**.
- `full_attn_step` 10-layer scaling (`bench_longctx_fp16`):
  - `ctx=4096`: `f32` **`26.57 ms`** (`160 MiB`, vs `299.75 ms` baseline), `fp16` **`42.21 ms`** (`80 MiB`, `cos=1.0000000`).
  - `ctx=8192`: `f32` **`52.16 ms`** (`320 MiB`, vs `564.21 ms` baseline), `fp16` **`83.77 ms`** (`160 MiB`, `cos=1.0000000`).
  - `ctx=16384`: `fp16` **`166.28 ms`** (`320 MiB`).
- Exactness checks: `check_real_exp` `bad=0/64` on all 4 `Compact.strata` codes (`1/3/4/7`); `check_q8fast` `bad_q=0/8192 max_d=0.00000000`.
