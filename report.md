# UIE / `.llm` LLM Inference Engine — Project Summary

## Project Overview

A **bare-metal LLM inference engine** written in Rust. Loads models from a custom `.llm` binary format (memory-mapped, 64-byte aligned, JSON metadata), runs transformer inference with Gemma 4 PLE support, and provides a CLI for convert/run/benchmark/serve operations. Supports GGUF K-quants, BF16, F16, and custom quantizations.

## Repository Structure

```
.llm/                          # Workspace root
├── Cargo.toml                 # 8-crate workspace
├── llm-parser/                # .llm format reader/writer, GGUF/SafeTensors conversion
├── llm-hw/                    # Hardware probing, CPU feature detection, GEMM benchmarking
├── llm-kernels/               # Kernel dispatch (CPU SIMD, GPU stub)
├── llm-memory/                # Memory management (pool allocator, buddy allocator)
├── llm-engine/                # Core transformer inference runtime (2988 lines)
├── llm-scheduler/             # Continuous batching scheduler
├── llm-agent/                 # Agent sampling, structured output, multimodal prefix cache
├── llm-cli/                   # CLI binary (run, convert, benchmark, serve, chat, etc.)
```

Only **1 commit** in git history: `7705be0 init`.

---

## The `.llm` Binary Format

| Offset | Field | Description |
|---|---|---|
| 0-3 | Magic | `LLM\0` |
| 4-7 | Version | u32 LE |
| 8-15 | metadata_len | u64 LE |
| 16-23 | tensor_index_len | u64 LE |
| 24+ | Metadata | JSON (`LlmMetadata`: hyperparameters, architecture, quant_config) |
| aligned(metadata_end) | Tensor Index | JSON array of `TensorMetadata` |
| aligned(index_end) | Tensor Data | Raw binary data, 64-byte aligned offsets |

`TensorMetadata` per tensor:
- `name`, `shape: Vec<usize>`, `data_type`, `quant_scheme`, `offset`, `size_bytes`
- `scale_factors`, `external_link` (for sharded models), `compression` (zstd), `content_hash` (dedup)

**GGUF shapes use Fortran order** (last dimension varies fastest in memory). Shape `[M, N]` stored in file means the file has N rows of M elements each in row-major convention. The decoder reads dimensions as-is from GGUF binary, storing them in a JSON tensor index.

---

## Supported Data Types & Quantization

| GGUF Type | Internal DataType | QuantType | Notes |
|-----------|-------------------|-----------|-------|
| 0 | F32 | None | 32-bit float |
| 1 | F16 | None | 16-bit float |
| 30, 31 | BF16 | None | Unsloth BF16 convention |
| 2, 3, 8-11 | INT4 | GgufK | Q2_K(84B), Q3_K(110B), Q4_K(144B), Q5_K(176B) |
| 6, 7, 12-15 | INT8 | GgufK | Q6_K(210B), Q8_K(276B) |
| 16 | INT8 | None | Raw int8 |

Additional internal types: `MXFP4`, `MsdInt8`, `MsdMxfp4` (MSD quantization).

---

## Inference Runtime (`llm-engine/src/runtime.rs`)

### Core Structs

- **`TransformerConfig`** — Model hyperparameters inferred from weights: hidden_dim, num_heads, head_dim, ffn_dim, block_count, feature gates (PLE, post-norms, output scales)
- **`ModelWeights`** — All model tensors: token_embd, output_norm, per-layer PLE tensors, decoder layers
- **`LayerWeights`** — Per-layer: Q/K/V/output projection metadata, FFN gate/up/down metadata, optional PLE gate/proj/norm, optional post-norms & output scale
- **`DequantizedLayerWeights`** — Cached f32 buffers for all 7+1 weight tensors per layer
- **`TransformerRuntime`** — Main struct: config, reader, weights, layer cache, RoPE table, rotorquant flag

### Inference Pipeline (`try_forward`)

1. **Embedding Lookup** — `embedding_lookup()` for GgufK tensors (column-wise via blocks), `dequantize_row()` for flat formats. Scales by `sqrt(hidden_dim)` for Gemma.

2. **PLE Preprocessing**  — Loads `per_layer_token_embd` (8960-dim token embedding), projects hidden state through `per_layer_model_proj` (BF16, 1536→8960), combines with `1/√2`, splits into 35 per-layer 256-dim chunks, RMSNorm'd.

3. **Per-Layer Loop** (block_count iterations):
   - **Weight Caching** — On first access, full-dequantizes all 7 weight tensors into `Arc<DequantizedLayerWeights>` if RAM >= 8GB
   - **Attention** — Q/K/V projections (gemv or gemv_quant), RoPE, KV cache store, dot-product attention with softmax, output projection
   - **FFN** — Gate/Up projections, SwiGLU activation (SiLU × up), Down projection
   - **PLE Gated Block** — `sigmoid(x @ inp_gate) * layer_input`, project back to hidden_dim (1560), residual add
   - **Layer Output Scale** — Optional scalar multiplier

### GEMV Functions

- **`gemv(m, k, w, x, y)`** — f32 version, parallel over rows: `y[r] = dot(x, w[r*k .. r*k+k])`
- **`gemv_quant(m, k, w_meta, raw, x, y)`** — Direct quantized version:
  - Q4_K path: `dot_q4k_row()` — 144B/256-elem blocks, AVX2+FMA accelerated
  - Fallback: dequantize row + dot product per output
- **`dot_q4k_row()`** — Fused dequant+dot: reads 6-bit scales, 4-bit nibbles, computes `(d * q - min) * x` per element. AVX2 version processes 8 elements at once with `_mm256_fmsub_ps` / `_mm256_fmadd_ps`.

### KV Cache

Per-layer `LayerKvCache`:
- **f32 path**: Direct storage in `keys_f32`/`values_f32`
- **Rotorquant path**: INT8 quantization per-head with `scale = max/127`, stores in `keys_i8`/`values_i8` + `key_scales`/`value_scales`. On read: dequant on-the-fly.

### Hardware Auto-Tuning

`llm_hw::HardwareProfile::probe()` detects:
- x86_64: AVX2, AVX-512 VNNI, AMX
- ARM64: SVE2, SME2, DotProd
- System memory (for cache decision)
- Runs GEMM micro-benchmarks for optimal tile sizes

Policies:
- RAM >= 8GB: f32 weight cache ON, Rotorquant OFF
- RAM < 8GB: f32 weight cache OFF, Rotorquant ON

---

## Format Converter (`llm-parser/src/converter.rs`)

### SafeTensors → GGUF conversion
- Reads SafeTensors header (8-byte header len + JSON), extracts tensor entries with dtype, shape, data_offsets
- Writes to binary GGUF format (magic `GGUF`, metadata JSON block + tensor info block)
- Supports Unsloth BF16 type 30/31

### GGUF → .llm conversion
- Reads GGUF binary tensor info (name, ndim, dims[], gguf_type, offset)
- Converts to JSON tensor index for the `.llm` format
- Handles zstd compression

---

## CLI (`llm-cli/src/main.rs`)

| Subcommand | Function |
|---|---|
| `convert` | SafeTensors/GGUF → .llm (optional zstd compression) |
| `run-inference` | Full inference: load model, tokenize, prefill + decode loop, continuous batching demo |
| `chat` | Interactive terminal TUI |
| `benchmark` | Performance sweep (concurrency 1/2/4/8/16) |
| `serve` | HTTP serving with peer support |
| `probe-hardware` | Probe CPU features, run GEMM benchmark, save auto-tuning config |
| `shelf` | Model shelf management (init, add with dedup, list, assemble) |
| `partition` | CPU-GPU layer partition solver |
| `download` | Download from Hugging Face |

---

## Current Development Status

### Working
- Full transformer forward pass (Gemma, LLaMA architectures)
- GGUF K-quant dequantization (Q2_K through Q8_K, scalar + AVX2 for Q4_K)
- KV cache with Rotorquant INT8 compression
- RoPE, RMSNorm, SwiGLU
- SafeTensors → GGUF → .llm conversion pipeline
- Continuous batching scheduler
- Hardware probing and auto-tuning

### Recently Fixed Bugs
1. **BF16 type 30 mapping** — `per_layer_model_proj.weight` has GGUF type 30 (Unsloth BF16), but mapper fell through to default INT8 GgufK. Fixed in `converter.rs:479`.

2. **Token embedding column access** — `token_embd.weight` shape `(hidden_dim, vocab_size)` requires column-wise access (one element per hidden-dim row at token_id). Was using `dequantize_row()` which reads sequential blocks. Fixed with `embedding_lookup()` for GgufK tensors.

3. **PLE total dimension** — PLE code used `config.ple_dim` (=256 from `inp_gate.weight.shape[1]`) as total PLE dimension, but the actual tensor `per_layer_token_embd.weight` has shape `(8960, 262144)` = 35 layers × 256 per-layer. Fixed by reading total_ple_dim from tensor shape, separate from per-layer dim.

4. **BF16 column-wise projection** — `per_layer_model_proj.weight` is BF16 with shape `(1536, 8960)` in GGUF fortran order (8960 varies fastest). The old `gemv_quant` fallback treated BF16 data with stride `k=hidden_dim=1536`, but the actual stride is 8960 — reading wrong elements for every output beyond the first row. Fixed with explicit column-wise access: `flat[i * 8960 + o]` for each output `o`.

5. **Duplicate code block** — Old PLE preprocessing section left behind in source after edit, causing compile error. Removed.

### Known Issues / Stubs
- GPU kernels (CUDA, cubecl) are stubs — CPU inference only
- AMX kernels are stubs (no actual tile register usage)
- Speculative decoding path is disconnected
- The RadixTree-based KV cache prefix sharing is implemented but not yet wired into the main decode loop
- `fast-dllm` block cache references a separately distributed library
- Some `QuantType` variants (Awq, Gptq, Msd) have limited or prototype support
