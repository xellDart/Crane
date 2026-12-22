# Crane — multi-vector document-retrieval embeddings (Rust)

A trimmed fork of [Crane](https://github.com/lucasjinreal/Crane) reduced to a single job:
**fast late-interaction document-retrieval embeddings in Rust**. It is the in-process inference
backend for [nebuia-embs](https://github.com/xellDart/nebuia-embs) — a `crane-core`
**library crate**, not a server.

The general-purpose inference engine (chat, TTS, OCR, multi-model serving, OpenAI HTTP
API, `crane-ctl` daemon) has been **removed**. What remains is the forward-only retrieval
path: a Qwen3-VL / Qwen3.5-VL vision+text backbone that turns document page images and
text queries into late-interaction (ColBERT/ColPali-style) multi-vector embeddings, plus
a MaxSim scorer. Next to the ColQwen family there is a much smaller pair, the **page student**
(a distilled page encoder with its own query reader), served through the same interface.

## Supported models

`ColEmbedder::from_local` picks the model from `config.json`'s `model_type`. All of them are
multi-vector retrievers and share the MaxSim scoring path.

| Model | `model_type` | Backbone | Head | Notes |
|-------|-------------|----------|------|-------|
| **ops** — ColQwen3-4B | `ops_colqwen3` | Qwen3-VL (all full-attention) | `custom_text_proj` → L2 | the original path; 98% GEMM-bound; fastest |
| **Vultron** — ColQwen3.5-8B | `qwen3_5` | Qwen3.5-VL **hybrid** (24 GatedDeltaNet + 8 full-attn) | `custom_text_proj` → 320-d → L2 | ColPali-style; #1 in-domain on our legal docs |
| **Argus** — ColQwen3.5-9B | `argus_colqwen35` | Qwen3.5-VL **hybrid** (shared with Vultron) | MoE retrieval head | same backbone + Mixture-of-Experts head |
| **Page student** | `page_student` | ViT (27 blocks, 1152-d) + 2×2 merge + 3 mixer blocks; ModernBERT query reader | linear → 128-d → L2 | CUDA builds only; ~45 ms/page; see [Page student](#page-student) |

The two Qwen3.5-VL models add a **Gated Delta Net** (linear-attention) hybrid backbone;
ops has none (pure full-attention), so the GDN-specific optimizations below apply only to
Vultron/Argus. Each model lives in its own isolated module — `colqwen3_emb/`,
`colqwen3_5/`, `argus_colqwen35/` — sharing the `qwen3_vl` / `qwen3_5_vl` backbones.

## Build

Cargo workspace of two crates: `crane-core` (library) + `example` (binaries). Default is
CPU / F32.

```bash
git clone https://github.com/xellDart/Crane.git && cd Crane   # single branch: main

# Auto-detect CUDA + GPU compute capability, enabling flash-attn on Ampere+ (SM_80+)
bash build.sh            # flags: --cpu, --no-flash, --no-clean

# Or manual
cargo build --release --features flash-attn   # CUDA + Flash Attention (SM_80+)  ← prod build
cargo build --release --features cuda          # CUDA, no flash-attn
cargo build --release                          # CPU / F32
```

| Feature | Effect |
|---------|--------|
| `cuda` | CUDA backend + compiles the fused CUDA kernels (PTX built at compile time) |
| `flash-attn` | implies `cuda`; adds Flash Attention v2 (requires SM_80+) |
| `cudnn` / `mkl` / `accelerate` | optional backend accelerators |

BF16 is used only on CUDA (`bf16 && cuda`); CPU builds run F32.

The repository does not track `Cargo.lock`, so `crane-core/Cargo.toml` pins the crates whose
newer releases change results or do not build (candle, candle-kernels, cudarc, zune-jpeg); the
reasons are next to each pin. A crate that depends on `crane-core` by path inherits them.

## Library usage

Use the unified `ColEmbedder` — it dispatches to the right model by `config.json`:

```rust
use crane_core::models::col_embedder::ColEmbedder;

// Loads ops / Vultron / Argus / page student depending on the checkpoint's model_type.
let mut model = ColEmbedder::from_local("./vultron-colqwen35-8b", /*cpu=*/false, /*bf16=*/true)?;

let pages = model.encode_images(&["p1.jpg", "p2.jpg"])?;   // (num_tokens, dims) per page
let q     = model.encode_queries(&["tabla de accionistas"])?;
let scores = ColEmbedder::score(&q, &pages, /*batch_size=*/128)?; // (n_queries, n_pages) f32
```

The ops model also has a direct API (`ColQwen3Emb` in `colqwen3_emb/model.rs`) with
`set_dims(dims)` for Matryoshka truncation, `stack_passages` / `score_stacked` for a
cached on-GPU passage tensor, and `encode_images_from_bytes` for disk-free encoding.
`candle` is re-exported as `crane_core::models::candle_core`.

**Example binaries** (`example/`): `embedding_simple`, `embedding_oracle_test`,
`argus_oracle_test`, `argus_eval`, `col_eval` (generic eval over any model → results
JSON), `gdn_parity` (recurrent-vs-chunked scan parity), `fp8_test`, `embed_dump` (pages or
queries of any model → binary dump). For the page student: `student_dump` (pages),
`reader_dump` (queries; `cpu`, `cuda` or `fast`), `search_bench` (CPU MaxSim),
`jpeg_check` (own JPEG decoder against the system libjpeg; needs `--features libjpeg`),
`gemm_bench` (its GEMM shapes through the tuned cuBLASLt path) and `attn_bench` (flash
attention at several head sizes).

## Optimizations

Encode is compute-bound on a single 4090, so the work targets **latency, host round-trips,
and stalls** — not batching. Every change is validated against the Python oracle (bit-exact
where possible) and, for the lossy ones (bf16 scan, FP8), against **retrieval ranking on
real documents**, not just cosine.

### Full-attention path (all models)
- **Flash Attention v2** (`flash-attn`, SM_80+) — non-causal vision, causal decoder prefill; masks handled internally. Built from `third_party/candle-flash-attn`, the published `candle-flash-attn` 0.11.0 plus one kernel for head size 80 (its `NOTICE.md` lists the changes).
- **Flash-native `(B,S,H,D)` decoder** — Q/K/V stay in `(batch, seq, heads, dim)`; partial RoPE via `rope_thd` in-layout, no transpose round-trips.
- **Fused CUDA kernels** (BF16→PTX at build): residual **add+RMSNorm**, **SiLU(gate)·up** SwiGLU, fused QKV + fused gate+up projections.
- **Vision pipeline** — parallel CPU `smart_resize`/CatmullRom on rayon; pipelined encode through a bounded `sync_channel(8)`; on-device patchify + normalize; per-image forwards keep output bit-stable.
- **No host round-trips** — M-RoPE positions + `inv_freq` and the vision scatter mask stay host-side; GPU-resident cached passages (`stack_passages` / `score_stacked`).

### Hybrid Gated-Delta-Net path (Vultron / Argus only)
The 24 linear-attention layers were the bottleneck; a naive recurrent scan ran ~3s/page.
- **Chunked delta-rule scan** — port of `torch_chunk_gated_delta_rule` (chunk 64): batched matmuls over chunks instead of a per-token loop. **~2.85× (≈3s → ≈1s/page)**, parity cos 0.9995 vs recurrent.
- **3 custom CUDA kernels** (`kernels/fused_ops.cu`): `causal_conv1d_silu` (depthwise causal conv+SiLU, **444→8ms**), `chunk_delta_invert` (shared-mem forward substitution, **201→2ms**), `fused_rmsnorm_gated` (**31→2ms**).
- **scan_prep glue fusion** — the decay-mask/attn0 elementwise chain (7 candle launches over `(G,C,C)`) collapsed into two grid-stride kernels (`gdn_decay_mask`, `gdn_neg_lower_mul`), bit-identical.
- **bf16 scan** (default on) — the cross-chunk GEMMs + state recurrence run in bf16 tensor-core instead of F32 (~**−36ms/page**); decay math + intra-chunk inverse stay F32. Retrieval-validated (top-1 identical 96%, all changes score ties). `CRANE_GDN_BF16=0` forces the exact F32 path.
- **Cached async-alloc pool** — the CUDA memory-pool release threshold is raised at load so freed per-layer temporaries stay cached instead of being returned to the OS (a synchronizing op); this removes stalls in alloc-churning paths (notably FP8).

### FP8 W8A8 (opt-in, all models with an MLP)
- **`CRANE_FP8=1`** runs the MLP `gate_up` / `down` projections in FP8 E4M3 via cuBLASLt (custom op through cudarc's raw API — candle has the dtype but no FP8 matmul). Weights quantized once at load (bf16 copies dropped); activations dynamically per-token quantized on-device.
- **~2× on the isolated MLP GEMMs**, ~9% real end-to-end encode speedup. Off by default: E4M3's 3-bit mantissa caps embedding parity at cos ~0.991 (not fixable with finer scaling), a small quality cost on a quality-first retriever. Tunables: `CRANE_FP8_WS` (workspace MB), `CRANE_FP8_FASTACC=0` (full-precision accumulation).

## Fused hybrid path (ColQwen3.5 family: Vultron, EVIE)

On by default on CUDA + bf16 + flash-attn: f32 residual stream, one auto-tuned cuBLASLt GEMM per
projection group, one glue kernel between GEMMs, and an exact GDN scan (4 tokens per step, one launch
per layer). EVIE checkpoints (`mrl_prefix`) run their full-attention layers bidirectionally. Argus
shares the vision kernels and a single-launch GDN scan.

RTX 4090 (500 W), 40 pages, ~1438 tokens/page:

| Model | bf16 | `CRANE_FP8=1` |
|---|---|---|
| EVIE-4.5B | 97 ms/page | 74 ms/page |
| Vultron-8B | 159 ms/page | 116 ms/page |

On this path `CRANE_FP8=1` covers every decoder GEMM (vision stays bf16: FP8 there drops the mean
embedding cosine to ~0.92). Retrieval recall was unchanged within noise on 234 real fields.
Embeddings differ slightly from the previous path, so check an existing index before mixing them.

## Page student

A small pair for the same job as the ColQwen models: a page encoder distilled from a large
ColQwen-family teacher, and a text encoder for the queries. Weights are not part of this
repository.

```
<model>/config.json         "model_type": "page_student" + the page model's settings
<model>/model.safetensors   page encoder (f32; cast to bf16 at load)
<model>/reader/             query reader, sentence-transformers layout
```

- **Page encoder** (`models/page_student.rs`, CUDA only) — ViT with a learned position table,
  2×2 token merge, three mixer blocks and a linear head: one L2-normalised 128-d vector per
  32×32-pixel cell, about 1,330 vectors for a letter page. bf16 GEMMs through the auto-tuned
  cuBLASLt path, flash attention, f32 residual stream, exact (erf) GELU. Its 72-wide heads
  have no flash kernel of their own (the nearest is 96), so at load they are widened to 80
  with zero weights in `qkv` and `proj`: q, k and v leave the GEMM already in that layout and
  run on the 80 kernel. Same output bit for bit, about 13 % less attention time.
- **Query reader** (`models/query_reader.rs`) — ModernBERT encoder with a ColBERT-style head
  whose per-token weights are folded into the vectors, so a page scores with plain MaxSim.
  Runs on any device; `query_reader_fast.rs` is an AVX2 CPU implementation for servers
  without a GPU. It packs the weights once in panels of 6 rows and keeps activations in
  groups of 16 tokens, so memory is read in order: 27 → 19 ms per question (8 threads) and
  the same vectors (cosine 1.000000000 against the reference on 417 questions).
- **`PageStudentEmb`** (`models/page_student_emb.rs`) puts both behind `ColEmbedder`: decoding
  and resizing run ahead on worker threads while the GPU encodes one page at a time, and
  results come back in input order.
- **CPU search** (`utils/maxsim.rs`) — MaxSim over stored bf16 page vectors without a GPU.

**Exact input pixels.** Small pixel differences are enough to flip near-ties in a ranking, so
the page path does not depend on which image library decodes or resizes:
`utils/jpeg.rs` is a JPEG decoder whose output is bit-identical to libjpeg-turbo (baseline and
progressive, the usual subsamplings; anything else falls back to the `image` crate), and
`utils/resample.rs` reproduces Pillow's bicubic resize bit for bit. Both have AVX2 paths
(`cargo test -p crane-core --test pixels` checks them against stored references).

**Tuned GEMMs, reproducible vectors.** On first use of a GEMM shape the cuBLASLt tuner times
every configuration the library accepts, not only the handful its heuristic proposes (on a
4090 the heuristic's best was 1.5× slower than the best available for the widest GEMM here).
Algorithms round differently and near-ties are decided by a stopwatch, so the choices are
written to a file and reused: by default `~/.cache/crane/lt_<GPU>_cublas<version>.cache`
(`CRANE_LT_CACHE` to move or disable it). With the file in place the same pages give the same
bytes on every run and there is no tuning pause at start; without it the first pages of each
new size take a few tens of milliseconds longer.

The file is shared with the ColQwen3.5 fused path, which keeps timing only the heuristic's
candidates: the wider search is on per model, once its retrieval was checked with it. It can
be forced with `CRANE_LT_TUNE=2` (Vultron-8B: 162 → 151 ms/page and recall within noise on
our test set, but 5 % of its vectors move below cosine 0.9 against the default choice, so do
not mix it with an index built without it).

RTX 4090 (500 W) + Ryzen 9 5900X:

| Step | Time |
|---|---|
| Page, decode + resize (1 core) | ~7 ms |
| Page, GPU encode | 44–46 ms (about 22 pages/s end to end) |
| Query, GPU reader | ~6 ms |
| Query, CPU reader (`fast`) | ~19 ms (8 threads), ~22 ms (4 threads) |
| MaxSim over 100 pages, CPU | ~2.3 ms |

Stored size is about 340 KB per page (bf16). On our in-domain retrieval exams the pair ranks
on par with its teacher; that is a measurement on our documents, not a public benchmark.
Vectors are not comparable with those of the ColQwen models: an index built with one model
has to be rebuilt to use another.

## Environment flags

Runtime knobs read by the library (all optional; defaults in **bold**):

| Flag | Effect |
|------|--------|
| `CRANE_PROFILE=1` | per-stage timing (`VULTRON_PROFILE` / `GDN_PROF` lines). Inserts `synchronize()` between stages — **distorts real throughput, use for relative section analysis only**. |
| `CRANE_GDN_BF16` | bf16 scan matmuls for the hybrid models (**on**; `=0` forces exact F32). |
| `CRANE_GDN_RECURRENT=1` | sequential recurrent scan instead of chunked (parity A/B). |
| `CRANE_GDN_FUSED_SCAN=1` | single-launch fused recurrence kernel (F32-only, reference; slower at this shape). |
| `CRANE_FP8=1` | FP8 W8A8: all decoder GEMMs on the fused path, MLP only elsewhere (**off**). |
| `CRANE_FUSED_DECODER=0` | use the previous decoder (ColQwen3.5 family). |
| `CRANE_VISION_KERNEL=0` | use the previous vision path. |
| `CRANE_VISION_GELU_HF=0` | restore the previous vision GELU variants. |
| `CRANE_GDN_KERNEL=0` | previous GDN scan when the fused decoder is off (and in Argus). |
| `CRANE_LT_TUNE=<0\|1\|2>` | GEMM tuner for every model: 2 = time every configuration cuBLASLt accepts, 1 = only its heuristic's candidates, 0 = keep its default algorithm. Default: 2 for the page student, 1 for the rest. |
| `CRANE_LT_WS_MB=<MB>` | tuned-GEMM workspace per encoding thread (**64**). |
| `CRANE_LT_CACHE=<file>` | where the tuner's choices are saved and reused (identical vectors on every run with that GPU and cuBLAS version, no tuning pause at start). Default `~/.cache/crane/lt_<GPU>_cublas<version>.cache`; `0` disables saving. |
| `CRANE_STUDENT_DECODE_THREADS=<n>` | page student: CPU threads that decode and resize ahead of the GPU (**up to 8**). |
| `CRANE_STUDENT_PAD_HEADS=0` | page student: keep the 72-wide heads on the 96 flash kernel instead of widening them to 80 (same output, slower). |
| `CRANE_STUDENT_EPILOGUE=<0\|1\|2>` | page student: **1** = qkv bias inside the GEMM (exact); 0 = previous glue kernels; 2 = also cuBLASLt's GELU, which is the tanh approximation (faster, not exact). |
| `CRANE_READER_THREADS=<n>` | CPU query reader threads (**8**). |
| `CRANE_READER_F16=1` | CPU query reader with f16 weights (smaller, not exact; **off**). |
| `CRANE_READER_HUGE=0` | CPU query reader without huge pages (**on**). |
| `CRANE_JPEG_SCALAR=1` / `CRANE_RESIZE_SCALAR=1` | force the scalar JPEG decoder / resize (same output as AVX2; for checking). |
| `CRANE_KPROF=1` | per-kernel timing (synchronous; with `CRANE_PROFILE=1`). |
| `CRANE_FP8_WS=<MB>` | cuBLASLt FP8 workspace (**32**). |
| `CRANE_FP8_FASTACC=0` | disable FP8 fast accumulation (**on**). |
| `CRANE_VISUAL_TOKENS=<n>` | max visual tokens for the hybrid models (**1792**, the author's recommendation). |
| `CRANE_ARGUS_NO_MOE=1` | run Argus without its MoE head (debug/ablation). |

## Profiling

`CRANE_PROFILE=1` prints per-image, per-stage timing (patchify / vision forward / prep /
decoder+proj / decode-wait, plus `GDN_PROF` per-section GDN timings for the hybrid models).
It inserts `device.synchronize()` between stages while on — great for *relative* section
attribution, but the forced syncs inflate absolute numbers, so measure real throughput
from an actual encode run (e.g. `col_eval`), not from the profiler.

## License

Fork of [lucasjinreal/Crane](https://github.com/lucasjinreal/Crane). See [LICENSE](LICENSE).
