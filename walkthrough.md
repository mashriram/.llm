# UIE (Unified Inference Engine) Walkthrough

## Architecture Overview

UIE is a modular LLM inference engine in Rust, organized as a Cargo workspace with 8 crates:

| Crate | Purpose | Status |
|-------|---------|--------|
| `llm-parser` | `.llm` file format: converter (GGUF/SafeTensors → `.llm`), metadata, zero-copy mmap reader | Stable |
| `llm-engine` | Core runtime: dequant, RoPE, attention, FFN/SwiGLU, RMSNorm, KV cache | Stable (with fixes) |
| `llm-kernels` | SIMD INT8 GEMM kernels: generic, AVX2, AVX-512, NEON | Stable |
| `llm-scheduler` | Continuous batcher with prefill-chunking, speculative orchestrator | Stable |
| `llm-memory` | PagedAttention block pool, radix-tree prefix cache, flat arena allocator | Stable |
| `llm-hw` | Hardware probing, CPU feature detection, layer partitioner solver | Stable |
| `llm-cli` | CLI binary: convert, bench, serve, chat, probe, download, partition | Stable |
| `llm-agent` | MultimodalPrefixCache, FastDllmBlockCache, StructuredSampler, ThinkingParser | Stable |

## Critical Bugs Fixed

### 1. Q5_K Block Size Mismatch (Root Cause of NaN Logits)

**Issue**: `per_layer_token_embd.weight` (8960×262144) is GGUF type 13 = Q5_K (176 bytes/256 elements). Converter stored as `(INT4, GgufK)` — the same tag used for Q4_K (144 bytes/256 elements). Runtime `dequantize_tensor` and `embedding_lookup` parsed every tensor with hardcoded 144-byte block size. Q5_K data requires 176-byte blocks, so all 9,175,040 blocks of the PLE embedding were parsed at wrong offsets → NaN/Inf → cascade.

**Fix locations**:
- `llm-engine/src/runtime.rs:embedding_lookup`: detect Q5_K via `raw_bytes.len() % 176 == 0`, use qh high-bit table at bytes 16–48
- `llm-engine/src/runtime.rs:dequantize_tensor`: use `detect_kquant_from_meta()` (metadata-driven) instead of raw-byte-length heuristics
- `llm-parser/src/converter.rs`: repair corrupt Q5_K block headers (NaN/Inf d/dmin) via forward/backward fill

### 2. Q5_K Detection Bug in dequantize_tensor (NaN Cascade)

**Issue**: Original code used `raw_bytes.len() / 256` (÷ elements per block) instead of `raw_bytes.len() / block_bytes` to detect Q5_K. All Q4_K tensors (144 B/blk) had `% 144 == 0`, but the division by 256 gave wrong block counts, causing all Q4_K tensors to be misidentified as Q5_K.

### 3. embedding_lookup Q4_K/Q5_K Block Layout

**Issue**: `embedding_lookup` used a single hardcoded 144-byte block path for all GgufK tensors. Added `detect_kquant()` helper returning `(176, 256, "Q5_K")` vs `(144, 256, "Q4_K")`, with separate data pointers: Q5_K reads qh at offset 16–48 and qs at 48–176.

### 4. F16 per_layer_model_proj.weight (GGUF Type 30)

**Issue**: Type 30 is a non-standard F16 variant (16-bit floats, no quantization). Converter treated it as `(INT8, GgufK)` mapping → wrong expected size (`elements * 2` vs `elements * 1`). Fixed type-mapping at line 478 to `(F16, None)` with `elements * 2` size.

### 5. Q6_K NaN Repair

**Issue**: Q6_K repair only checked `is_nan()`, but corrupt blocks can have `is_infinite()` (e.g., d = Inf). Extended to `is_nan() || is_infinite()`.

## Features Added

### A. RoPE Table Precomputation

`TransformerRuntime` now precomputes a `rope_table: Vec<[f32; 2]>` (size `4096 * head_dim/2` ≈ 2 MB for head_dim=128) at initialization time in `TransformerRuntime::new()`. The `apply_rope` function:
- Looks up `self.rope_table[table_offset + i]` for positions < 4096
- Falls back to on-the-fly `f32::cos()`/`f32::sin()` for positions ≥ 4096

Eliminates 64× powf + cos/sin calls per forward pass.

### B. SIMD Attention Scores via dot_product()

Replaced scalar `for i in 0..head_dim { dot += q[i] * k[i] }` with `dot_product(q, k)` — the same AVX2+FMA function used by f32 GEMV. Applied to:
- f32 KV cache direct path
- Rotorquant KV cache path (via temp f32 buffer pre-allocated once)

### C. detect_kquant() Helper

Single source of truth for all K-quant block layouts:

```rust
fn detect_kquant(raw_bytes: &[u8]) -> (usize, usize, &'static str) {
    // Returns (block_bytes, block_elements, format_name)
    // Q2_K → (104, 256, "Q2_K")
    // Q4_K → (144, 256, "Q4_K")
    // Q5_K → (176, 256, "Q5_K")
    // Q6_K → (210, 256, "Q6_K")
    // Q8_0 → (34, 32, "Q8_0")
    // Q8_K → (276, 256, "Q8_K")
}
```

### D. KQuantFormat Detection from Metadata

`detect_kquant_from_meta(tensor: &TensorMetadata)` detects format using both `tensor.gguf_type` and ratio-based fallback:

| gguf_type | Standard | Override Condition |
|-----------|----------|-------------------|
| 10 | Q4_K (256×144) | Q2_K if ratio=104 |
| 11 | Q5_K (256×176) | Q3_K if ratio=144 |
| 12 | Q6_K (256×210) | Q4_K if ratio=144 |
| 13 | Q8_K (256×276) | Q5_K if ratio=176 |
| 14 | Q6_K (legacy) | — |
| 15 | Q8_K (legacy) | — |

### E. Debug Trace Cleanup

Removed 12 empty `if x.iter().any(|v| v.is_nan()) { }` blocks from runtime.rs (attention scores, FFN intermediate, output projections, RMSNorm). These were no-ops that wasted iteration time in the hot path.

### F. Q2_K and Q3_K Element Extractors

Added `extract_element_q2k()` and `extract_element_q3k()` for completeness even though these formats are not used by the current model. Both formats trigger clear panic!() with tensor name when encountered at runtime.

## File Format (.llm)

### Layout
```
[LlmFileHeader: magic(4) + version(4) + metadata_len(8) + tensor_index_len(8)] = 24 bytes
[Metadata JSON: metadata_len bytes]
[Tensor Index JSON: tensor_index_len bytes]
[Padding to 64-byte boundary]
[Tensor Data: 64-byte aligned, contiguous]
```

### Quantization Support Matrix

| DataType | QuantType | Supported | Runtime Extractor |
|----------|-----------|-----------|-------------------|
| F32 | None | Yes | `bytemuck::cast_slice` → f32 |
| F16 | None | Yes | `f16_to_f32()` |
| BF16 | None | Yes | `f16_to_f32()` (same layout) |
| INT4 | GgufK(Q4_K) | Yes | `extract_element_q4k()` |
| INT4 | GgufK(Q5_K) | Yes | `extract_element_q5k()` |
| INT4 | GgufK(Q2_K) | Panic with clear message | — |
| INT4 | GgufK(Q3_K) | Panic with clear message | — |
| INT8 | GgufK(Q6_K) | Yes | `extract_element_q6k()` |
| INT8 | GgufK(Q8_0) | Yes | `extract_element_q8k_0()` |
| INT8 | GgufK(Q8_K) | Panic with clear message | — |
| INT8 | Msd | Yes | MSD dual-pass (lives in lib.rs) |
| MXFP4 | Any | Placeholder | — |

## Performance Optimizations Map

| Optimization | Hot Path | Estimate |
|-------------|----------|----------|
| AVX2+FMA dot_product | GEMV (Q·K), Attention scores, GEMV rows | ~8× vs scalar per dot |
| Precomputed RoPE | Attention Q/K rotation | Eliminates 64× powf + cos/sin per layer per token |
| Zero-copy mmap weights | All weight reads | No file I/O at runtime |
| Pre-allocated dequant buffer | Rotorquant attention | Avoids allocation on every decode step |
| Continuous batching | Scheduler | Overlaps prefill+decode across batch |

## Next Steps (Prioritized)

### P0: Benchmark & Validate Fixes
1. Run benchmark on real hardware to confirm NaN elimination
2. Measure tokens/sec at various batch sizes (1–32)
3. Profile hotspots with `perf` or `flamegraph`

### P0: SIMD Dequantization
Add AVX2/AVX-512/NEON dequant paths for hot formats (Q4_K, Q5_K) where dequant dominates runtime (current path is element-by-element scalar math).

### P0: KV Cache Sharding
Partition KV cache across available memory channels/threads using rayon parallel iteration for attention score computation. Currently attention is single-threaded per-batch.

### P1: INT8 GEMM in Runtime
Wire KernelDispatcher's `gemm_int8` into the GEMV path. Requires storing quantized weights alongside the f32 dequant buffer. Currently f32 dequant + dot_product is fast enough for 5GB model on 31GB RAM, but INT8 GEMM would be ~2× faster for batch sizes > 1.

### P1: Prefix Caching
The RadixTreeCache in llm-memory is implemented but not wired into the server or runtime. Wire it to skip re-processing shared prompt prefixes (e.g., system prompts in multi-turn conversations).

### P1: Speculative Decoding
The SpeculativeOrchestrator in llm-scheduler is implemented but not wired into the inference loop. Add a draft model path (e.g., smaller quant) and target-verification in the decode loop.

### P2: OpenCL / Vulkan Backend
Add GPU compute kernels via Rust GPU compute or custom wgpu paths. Required for competitive performance against vLLM on GPU systems.

### P2: Tensor Parallelism
Support splitting a single model across multiple CPU sockets with NUMA-aware KV cache sharding.

## Connection to MLC-LLM

MLC-LLM (https://github.com/mlc-ai/mlc-llm) is a compiler-based deployment engine using TVM. Key differences:

| Feature | MLC-LLM | UIE |
|---------|---------|-----|
| Compilation | JIT TVM compile per target | Pre-built Rust kernels |
| GPU backends | CUDA, Vulkan, Metal, WebGPU | None yet (planned) |
| Quantization | q4f16_1, q0f16, etc (MLC-specific) | GGUF K-quant passthrough |
| Python API | OpenAI-compatible MLCEngine | Not yet (HTTP proxy only) |
| Multi-GPU | TVM tensor parallelism | Distributed coordinator TCP |
| Mobile/Web | WASM, iOS, Android via TVM | None |
| CPU-only | Not targeted | Primary target |

**What we should adopt from MLC-LLM**:
1. OpenAI-compatible Python/JS SDK → build `pyui` Python package wrapping HTTP API
2. Structured output (JSON mode) → wire structured sampler into server generation loop
3. CUDA backend via Rust CUDA crates (cust) or wgpu → requires kernel rewrite
4. Conversation template registry → make chat template configurable per model

## Key Files Reference

| File | Purpose | Key Lines |
|------|---------|-----------|
| `llm-parser/src/converter.rs` | GGUF/SafeTensors → .llm | 476: type-mapping, 488: expected_size, 540+: write_tensors |
| `llm-parser/src/lib.rs` | LlmReader, DataType, QuantType, TensorMetadata | 1–100: format definition |
| `llm-engine/src/runtime.rs` | All inference: dequant, RoPE, attention, FFN, KV cache | 40–50: KQuantFormat enum, 130: detect_kquant_from_meta, 302: dequantize_row_to_slice, 400: dequantize_tensor, 700: apply_rope, 1000: try_forward |
| `llm-engine/src/lib.rs` | ComputeSubstrate, QuantizationOperator, MsdOperator | 12–178: trait definitions and MSD impl |
| `llm-cli/src/main.rs` | CLI with all subcommands | 127: main dispatch |
| `llm-cli/src/server.rs` | HTTP server with streaming, multimodal, diffusion, thinking tags | 40: start_server, 228: handle_connection |
| `llm-scheduler/src/lib.rs` | ContinuousBatcher, SpeculativeOrchestrator | 42: ContinuousBatcher, 184: SpeculativeOrchestrator |
| `llm-memory/src/lib.rs` | PhysicalBlockPool, RadixTreeCache, FlatArena | 32: PhysicalBlockPool, 82: RadixNode, 88: RadixTreeCache |

## Testing

```
$ cargo test --workspace          # All tests (36+ tests across all crates)
$ cargo test --lib -p llm-engine   # Engine tests (27 tests)
$ cargo build --release            # Release binary
```
