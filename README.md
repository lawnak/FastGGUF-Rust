<p align="center">
  <img src="docs/images/logo.webp" alt="FastGGUF Rust logo" width="400">
</p>

# fastgguf — Rust version

A Rust port of [`fastgguf.c`](https://github.com/lawnak/FastGGUF): runs GGUF language models on your own computer, on
the CPU and on NVIDIA, AMD or Intel GPUs through OpenCL. Every feature of the C version is ported:
the engine, terminal chat, the server (web UI + OpenAI-compatible API), the GPU, and the
AVX2 / AVX-VNNI / AVX-512 VNNI kernels.

```
fastgguf chat     model.gguf [ctx] [--temp 1.0] [--top-k 64] [--top-p 0.95]
                  [--repeat-penalty 1.0] [--repeat-last-n 64] [--max-tokens 512] [--seed N]
fastgguf serve    model.gguf [model2.gguf ... up to 4] [port 8080] [ctx 4096]
fastgguf inspect  model.gguf
fastgguf dump     model.gguf
fastgguf gpu      list GPUs / check OpenCL support
fastgguf selftest
```

## What is ported

| Part | Status |
|---|---|
| GGUF reader (mmap), `inspect`, `dump` | done — output identical to the C version |
| All quant types: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_NL IQ4_XS | done |
| CPU kernels: AVX2, AVX-VNNI, AVX-512 VNNI — all in one binary, the best one picked at start-up | done |
| Q4_K / Q4_0 8-row repacked kernels | done |
| Gemma 2/3/3n/4, Qwen2/3, Qwen3 MoE, Llama/Mistral forward pass | done |
| Qwen2 MoE (`qwen2moe`: Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B) — shared expert with a sigmoid gate | done — new, not in the C version |
| Experimental Qwen4 (`qwen4exp`, llama.cpp's preview format): hyper-connections, Gated DeltaNet, sparse attention (QSA), n-gram per-layer embeddings (incl. an FP8 `F8_E4M3` table), MoE + shared expert | done — new, CPU only, see below |
| Tokenizer (SPM by score, BPE by merges, with the pre-tokenizers of Llama 3, Qwen, Mistral (Tekken), GPT-2 and Gemma 4), chat templates, sampler, terminal chat | done |
| TurboQuant KV cache (`FASTGGUF_KV=turbo…`) | done |
| Batched prompt reading: int8 GEMM for Q4_K/Q6_K/Q4_0/Q4_1/Q5_0/Q5_1 (+ Q8_0 with VNNI), tiles for the rest | done |
| `serve`: web UI, `/v1/chat/completions` (stream + non-stream), `/v1/models`, up to 4 models, parallel / chain / loop modes, prompt-cache reuse, `FASTGGUF_API_KEY` | done |
| GPU (OpenCL, loaded at run time): F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q4_K Q5_K Q6_K IQ4_NL, self-check before use, models larger than VRAM split between GPU and CPU, `gpu` command | done |
| `selftest`: every kernel on every kernel set the CPU has | done |

### How it was checked

On `gemma-3-1b-it.Q2_K.gguf`, against the C release, on an Intel i5-1135G7 with an NVIDIA MX450:

- with the portable kernels (`FASTGGUF_CPU=sse2` for C, `generic` for Rust) both print the same
  greedy reply token for token — token by token, batched, and with the GPU on;
- `inspect` / `dump` print exactly the same text, and the GPU offload report is the same
  (131 tensors, 554 MB);
- with AVX the results differ only in float rounding.

That comparison was made when the tokenizer still took the longest matching token. It now merges like
the original tokenizers do, so a prompt can become other tokens than before, and the reply can change.
The token ids were compared with llama.cpp on 30,000 texts per vocabulary (random mixes of scripts,
marks, digits, spaces, newlines and code, plus this source tree): Llama 3.2, Qwen3, Qwen3.5, Gemma 4,
Llama SPM, GPT-2 and StarCoder are identical, and so are the Tekken and SmolLM splits (tested on Qwen2's
vocabulary). Gemma 3 differs only where the text contains `</s>`: it is an HTML tag in that vocabulary,
but llama.cpp treats it as a control token. Without a model file, `selftest` checks small cases.

The text printed for each token was compared the same way, and turning the 30,000 texts into tokens and
back restores every one of them. HTML tags that are single tokens (Gemma) are printed; Gemma 4's markers
(`<|channel>`, `<|tool_call>`...) are not, although llama.cpp prints them.

Qwen2 MoE is not in the C version, so it was checked against llama.cpp instead, on a small
`qwen2moe` model with random weights (3 layers, 16 experts, 4 used + the shared expert): in F32 the
logits match to 1e-6 (relative) for the prompt and 12 generated tokens, batched and token by
token; in Q8_0 and Q4_K_M the greedy tokens are the same and the differences are the usual
quantization rounding.

`qwen4exp` was checked the same way, on a small model with random weights (5 layers: 3 Gated
DeltaNet and 2 attention layers with QSA block selection, 4 hyper-connection streams, 8 experts +
the shared expert, the n-gram embeddings on one layer), written with llama.cpp's `gguf-py` and
quantized with its `llama-quantize`:

- in F32 the logits match llama.cpp to 1e-6 (relative) and the greedy tokens are the same —
  batched, token by token, with the portable kernels, over several 64-token batches
  (150-token prompt), when a conversation continues from a cached prefix, and with an FP8 table;
- in Q8_0 and Q4_K_M fastgguf and llama.cpp stay 2–11% apart, while each of them is further than
  that from its own F32 result: that gap is quantization rounding, not a difference in the model.
  A greedy token can differ where the two best candidates are almost tied;
- the other models give bit-for-bit the same logits as before `qwen4exp` was added.

Limits of `qwen4exp`: CPU only; the model's state is recurrent, so a cached conversation is reused
only when the new prompt continues it exactly (otherwise the prompt is read again); the
multi-token-prediction layers are skipped; files converted with `--no-ple` (the n-gram table in a
separate GGUF) and RoPE scaling are not supported. It has not been run on a real Qwen4 file. The
official Qwen4 GGUFs may use another architecture name: those need their own support.
On a mid-sized test model (8 layers, 64 experts, Q4_K_M) on a 4-core cloud machine it reads
prompts at 225–260 tok/s and generates at 75–110 tok/s; llama.cpp does 677 / 147 there. Most of
the gap is in prompt reading: llama.cpp runs the experts of a whole prompt batch together, while
fastgguf runs them token by token (for every MoE model).

Speed of `gemma-3-1b-it` on the i5-1135G7, CPU only, 8 threads (prompt / generation, tok/s,
three runs each): C 47–56 / 21–24, Rust 52–67 / 21–25 — prompt reading is faster than C, generation the same.
On one thread Rust generates ~8% slower. With the GPU both versions run at ~15 / 9: the MX450 is
a small GPU and this model's IQ4_NL/Q3_K weights partly stay on the CPU, so every layer goes back
and forth. Use `FASTGGUF_GPU=off` when the CPU is faster.

Against llama.cpp, `gemma-3-1b-it` Q4_K_M on a 4-core cloud Xeon (AVX-512 VNNI and AMX), CPU only,
the same 93-token chat prompt, 200 tokens, ctx 2048 (prompt / generation, tok/s, three runs each,
alternated):

| | 4 threads | 1 thread |
|---|---|---|
| llama.cpp (`llama-completion`, `GGML_NATIVE=ON`) | 220–230 / 24.3–25.7 | 49–65 / 7.7–8.6 |
| fastgguf (portable build) | 150–157 / 21.2–23.5 | 44–48 / 9.3–9.8 |
| fastgguf (`-C target-cpu=native`) | 163–176 / 21.1–23.2 | 39–54 / 9.1–9.7 |

On 4 threads generation is ~12% slower than llama.cpp; on one thread it is ~16% faster. The cause
of the 4-thread gap is not known (it is not AMX, see below).
Prompt reading reaches ~70–75% of llama.cpp's speed on 4 threads and ~77–80% on one.
`llama-bench` gives 216 ± 21 / 26.4 ± 1.8 on 4 threads. llama.cpp was built from the copy
bundled in `llama-cpp-python` 0.3.38 (commit `f5e6915`) and run with `-t 1 -tb 1` for one thread,
fastgguf with `RAYON_NUM_THREADS=1`. This is a shared cloud machine: the same run can differ by 20%
or more between sessions, so compare the two programs within a table, not across tables.

The same comparison with `Qwen3-1.7B` Q4_K_M (unsloth's file: Q4_K with Q6_K `ffn_down`/`attn_v`
and output), same machine and settings, 89-token prompt, portable fastgguf build:

| | 4 threads | 1 thread |
|---|---|---|
| llama.cpp | 246–255 / 20.9–21.4 | 71–74 / 6.3–6.7 |
| fastgguf | 125–132 / 20.2–21.0 | 40–40.4 / 7.4–7.6 |

Generation is within ~3% of llama.cpp on 4 threads and ~15% faster on one. Prompt reading is
only ~51–56% of llama.cpp's speed.

And with `Llama-3.2-1B-Instruct` Q4_0 (Docker's `ai/llama3.2:1B-Q4_0`), portable fastgguf build:

| | 4 threads | 1 thread |
|---|---|---|
| llama.cpp (92-token prompt) | 340–377 / 26.0–31.1 | 97–110 / 10.3–10.7 |
| fastgguf (91 tokens) | 94–107 / 25.2–26.5 | 21–27 / 9.5–10.3 |

Generation is ~10% slower than llama.cpp on 4 threads and ~5% slower on one; prompt reading is only
about a quarter of its speed. (The prompt is the same text. The counts differ because these runs were
made when fastgguf still took the longest matching token; it now applies the BPE merges.)

Much of the gap on Qwen3 and Llama is **AMX**: this CPU has it, llama.cpp uses it and fastgguf has no
AMX kernels. The same llama.cpp built with `-mno-amx-tile -mno-amx-int8`, 4 threads, three
alternated runs (generation: 100 tokens):

| | llama.cpp, AMX | llama.cpp, no AMX | fastgguf |
|---|---|---|---|
| Llama 3.2 1B Q4_0, prompt | 332–354 | 181–200 | 81–103 |
| Llama 3.2 1B Q4_0, generation | 37.5–39.0 | 25.4–27.0 | 27.9–31.2 |
| Qwen3-1.7B Q4_K_M, prompt | 216–270 | 140–168 | 99–125 |
| gemma-3-1b-it Q4_K_M, prompt | 143–190 | 133–204 | 136–139 |
| gemma-3-1b-it Q4_K_M, generation | 21.2–24.0 | 20.5–21.9 | 19.3–19.6 |

Without AMX, fastgguf generates faster than llama.cpp on Llama but still reads prompts at about half
its speed (~72% on Qwen3). The 8-row repacking plays no part in that: prompt batches of 8 or more
tokens go through the int8 GEMM in `batch.rs`, and `FASTGGUF_REPACK=0` gives about the same speed.

What made the kernels fast (worth knowing before changing `simd.rs`):

- **fp16 scales are loaded with `vmovd` through inline asm** (`h2fp`). Written with intrinsics,
  LLVM folds the 16-bit load into a `vpinsrw` that merges into a register it picks, often an
  accumulator; every block then waits for the previous one. This alone halved the speed of the
  32-value kernels.
- **Two accumulators** in the 32-value kernels (Q4_0, Q8_0, Q5_0, IQ4_NL) and in Q2_K/Q3_K, so
  consecutive blocks do not wait for each other's FMA.
- **No serial float sums**: Rust keeps float order strict, so a scalar `sum +=` per sub-block
  becomes a chain of dependent additions. Q2_K/Q3_K collect them per block and add them as one vector.
- **`cvtss2si` for rounding** in the activation quantizer (`quant::rnd`): `round_ties_even()`
  is a library call per value on the baseline x86-64 target.

Differences from the C server: requests are parsed with a real JSON parser (`content` may also be
a list of text parts), and a streamed reply never splits a UTF-8 character across two chunks.

## Download

A ready-made Windows build is on the [Releases](https://github.com/lawnak/FastGGUF-Rust/releases) page:
`fastgguf-rs-<version>-windows-x64.zip` holds a single `fastgguf.exe` (no installation, no VC++
runtime needed). Pushing a `v*` tag builds it with GitHub Actions (`.github/workflows/release.yml`),
runs `selftest` and attaches the zip to the release.

## Build

```sh
cargo build --release          # → target/release/fastgguf(.exe)
./target/release/fastgguf selftest
```

Two crates: `rayon` (thread pool) and `memmap2` (memory-mapped file). The binary itself has no
runtime dependencies; the GPU driver's OpenCL library is loaded only if it is there.

For the fastest build on one machine (not portable to older CPUs):

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

**Windows without Visual Studio C++ tools:** use the GNU toolchain, which brings its own linker:

```sh
rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
rustup override set stable-x86_64-pc-windows-gnu   # run inside this folder
```

Build from PowerShell or cmd, not Git Bash: Git Bash's `link` command hides the MSVC linker.

## Settings

| Variable | Effect |
|---|---|
| `FASTGGUF_GPU=auto` / `on` / `off` | GPU: discrete only (default) / integrated too / never |
| `FASTGGUF_GPU_DEVICE=<n>` | use device n from the `gpu` list |
| `FASTGGUF_GPU_MEM=<GB>` | cap the GPU weight memory (default ~87% of VRAM) |
| `FASTGGUF_GPU_LAYERS=<n>` | offload exactly n layers (n > layer count: the output head too) |
| `FASTGGUF_KV=turbo` / `turbo8` / `turbo4` / `turbo2` | TurboQuant compressed KV cache |
| `FASTGGUF_CPU=generic` / `avx2` / `avxvnni` / `avx512` | force a CPU kernel set |
| `FASTGGUF_REPACK=0` | do not re-arrange Q4_K / Q4_0 weights |
| `FASTGGUF_BATCH=0` | read prompts token by token (same results, slower) |
| `FASTGGUF_API_KEY=<key>` | the server requires `Authorization: Bearer <key>` |
| `RAYON_NUM_THREADS=<n>` | number of threads |

## Layout

```
src/main.rs       command line
src/cli.rs        chat / inspect / dump
src/gguf.rs       GGUF reader
src/quant.rs      types, fp16, dequantization, portable dot kernels
src/simd.rs       AVX2 / AVX-VNNI / AVX-512 kernels (one template, built 3 times) + CPU detection
src/repack.rs     Q4_K / Q4_0 8-row layout
src/matvec.rs     multi-threaded matrix × vector
src/batch.rs      prompt batches: matrix × matrix (GEMM)
src/gpu.rs        OpenCL: runtime loading, kernels, upload, self-check
src/server.rs     HTTP server, OpenAI API, web UI
src/json.rs       JSON reader / string escaping
src/model.rs      model loading and forward pass (incl. MoE)
src/qwen4exp.rs   experimental Qwen4: hyper-connections, Gated DeltaNet, QSA, n-gram embeddings
src/ops.rs        RMSNorm, RoPE, softmax, TurboQuant
src/tokenizer.rs  tokenizer (SPM, BPE) + chat templates
src/pretok.rs     how BPE splits the text before merging, per model family
src/unicode.rs    Unicode letters and marks (generated tables)
src/sampler.rs    temperature / top-k / top-p / repeat penalty
src/selftest.rs   kernel, fp16 / fp8, tokenizer and sampler tests
```
