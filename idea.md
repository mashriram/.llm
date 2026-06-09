# Unified Inference Engine (UIE) & `.llm` Format: Technical Blueprint & Implementation Plan

---

## 1. The Unified `.llm` Binary Format Specification

To bypass translation overhead and realize zero-copy loading across heterogeneous environments, the `.llm` format relies on direct virtual memory mapping (`mmap`). This design layout enforces strict byte alignment to match the physical properties of modern instruction set architectures (SIMD registers, cache lines, and memory channels).

```
+-----------------------------------------------------------------------+
|  MAGIC HEADER (4B: "LLM\0")                                           |
+-----------------------------------------------------------------------+
|  VERSION (4B) | METADATA LENGTH (8B) | TENSOR INDEX LENGTH (8B)       |
+-----------------------------------------------------------------------+
|  METADATA BLOCK (CBOR / FlatBuffers representation of hyperparameters) |
+-----------------------------------------------------------------------+
|  PADDING (Variable length to align next boundary to 64 bytes)         |
+-----------------------------------------------------------------------+
|  TENSOR INDEX ARRAY                                                    |
|  - Name offset, dimensions, data type, quantization scheme, scale      |
+-----------------------------------------------------------------------+
|  PADDING (Variable length to align next boundary to 64 bytes)         |
+-----------------------------------------------------------------------+
|  TENSOR DATA BLOCK 1 (Aligned to 64-byte boundary)                     |
+-----------------------------------------------------------------------+
|  TENSOR DATA BLOCK 2 (Aligned to 64-byte boundary)                     |
+-----------------------------------------------------------------------+
```

### 1.1 Strict 64-Byte Alignment
The binary layout guarantees that every tensor data payload starts at an address offset that is a multiple of 64 bytes. This alignment is selected because:
* **CPU Cache Lines**: Matches standard $x86\_64$ and ARM64 L1/L2 cache line sizes, preventing split-line memory accesses that cause double-latency fetches.
* **Vector Execution Registers**: Matches the width of AVX-512 (512-bit = 64-byte) registers and simplifies memory alignment checks for ARM NEON and Apple Silicon AMX (Apple Matrix Coprocessor) instructions.
* **GPU Memory Transactions**: Aligns directly with coalesced GPU global memory transaction boundaries (typically 32-byte or 128-byte segments).

### 1.2 Binary Layout Definition
The formal binary schema is structured as follows:

```rust
#[repr(C, align(64))]
pub struct LlmFileHeader {
    pub magic: [u8; 4],          // "LLM\0"
    pub version: u32,            // File layout version
    pub metadata_len: u64,       // Size of schema-safe metadata
    pub tensor_index_len: u64,   // Size of the tensor index block
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct TensorMetadata {
    pub name: String,
    pub shape: Vec<usize>,
    pub data_type: DataType,     // e.g., F16, BF16, INT8, MXFP4, MSD_INT8
    pub quant_scheme: QuantType, // GGUF_K, AWQ, GPTQ, MSD, SVDQuant
    pub offset: u64,             // Absolute byte offset in the file (64-byte aligned)
    pub size_bytes: u64,
    pub scale_factors: Vec<f32>, // Blockwise scale factors if quantized
}
```

### 1.3 Lossless Native Conversion Pipeline
The converter is written as a Rust crate using `memmap2` and highly parallelized parsing backends (`safetensors` and custom GGUF parsing crates). Rather than executing a high-level Python pipeline, the converter implements a direct stream transformation:

```
[Raw GGUF / SafeTensors] ──> [Rust ThreadPool / Memory Map] ──> [Schema Alignment & Quant Translation] ──> [64-Byte Aligned Writer] ──> [.llm File]
```

1. **Lazy Header Parse**: The engine maps the source file (e.g., SafeTensors) to physical memory.
2. **Dimension & Layout Normalization**: Tensors are parsed. If a format uses blockwise quantization (like GGUF K-quants), the layout and scaling matrices are mapped to native `.llm` quantized block types without dequantization or precision loss.
3. **In-Place Restructuring**:
   * For non-quantized weights (e.g., FP16, BF16), if they are misaligned, they are copied into a pre-allocated 64-byte aligned buffer.
   * For quantized weights, the system preserves block parameters (e.g., scale, zero-points, and quantized integer weights) and writes them out directly to corresponding aligned blocks.

---

## 2. The Co-Designed Micro-Kernel & Auto-Tuning Runtime

To achieve zero-overhead execution across various compute substrates, the engine implements a compiled micro-kernel runtime built in pure Rust.

```
                  ┌──────────────────────────────────────────────┐
                  │                 Rust Runtime                 │
                  └──────────────────────┬───────────────────────┘
                                         │
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
             [Build-Time Compilation]        [Runtime Auto-Tuning]
             ┌───────────────────────┐       ┌───────────────────┐
             │ CubeCL Intermediate   │       │ Platform Probe &  │
             │ Representation (IR)   │       │ Performance Bench │
             └───────────┬───────────┘       └───────────┬───────┘
                         │                               │
       ┌─────────────────┼─────────────────┐             │
       ▼                 ▼                 ▼             │
   [Metal MSL]      [Vulkan SPIR-V]   [CUDA PTX]         │
       │                 │                 │             │
       └─────────────────┼─────────────────┘             │
                         │<──────────────────────────────┘
                         ▼
             ┌───────────────────────┐
             │  JIT-Compiled Kernel  │
             │    with fused logic   │
             └───────────────────────┘
```

### 2.1 Compiler-Level Portability via CubeCL
Rather than maintaining separate native implementations or relying on the abstraction penalties of generic runtimes (such as SYCL's address-space translation overhead) [12, 13], the engine leverages **CubeCL**. 
* **Build-Time Compilation**: Kernels are authored in Rust and compiled down to CubeCL's architecture-agnostic Intermediate Representation (IR).
* **Just-In-Time (JIT) Generation**: At engine startup, the IR compiles directly to target-native code:
  * **NVIDIA**: Native CUDA PTX.
  * **Apple Silicon**: Apple Metal Shading Language (MSL).
  * **AMD & Generic GPUs**: Vulkan SPIR-V or ROCm HIP.
  * **CPUs**: Vectorized C/Assembly leveraging targeted intrinsic pipelines.

### 2.2 Dynamic Hardware Auto-Tuning Engine
At boot time, the runtime runs a target evaluation sequence:
1. **Hardware Query**: Detects available SMs/compute units, total VRAM, shared memory/L1 cache size, and maximum register allocation per thread.
2. **Tile Size Tuning**: Executes a series of micro-GEMMs in the background to find optimal tiling parameters ($M$, $N$, $K$ block sizes) for the current GPU/NPU compute configuration.
3. **Auto-Tuning Cache**: Stores the selected hardware configuration (e.g., `M128_N64_K32_S2`) into a local directory (`.llm_tuning_cache`). Subsequent boot sequences bypass execution benchmarking.

### 2.3 Epilogue Register Fusion
A major source of memory-bandwidth exhaustion in deep networks is writing intermediate outputs (e.g., GEMM results) back to High Bandwidth Memory (HBM) only to immediately reload them for element-wise activations [3]. UIE prevents this by executing **epilogue fusion**:
* **Operation Aggregation**: Matrix multiplication, Scaling, Bias Addition, and Layer Normalization (RMSNorm) are compiled into a single unified GPU/CPU kernel.
* **In-Register Transformation**: The GEMM accumulation values are transformed directly inside the hardware's vector registers (or thread-local memory) before the final output vector is written back to main system memory [14].

---

## 3. Radix-Paged-Flat Cache (RPFC) Memory Architecture

To scale performance from high-concurrency datacenter clusters to Raspberry Pi microcomputers, the memory management subsystem dynamically adapts its layout structure based on detected platform physical limits.

```
                             ┌────────────────────────┐
                             │       RPFC Engine      │
                             └───────────┬────────────┘
                                         │
        ┌────────────────────────────────┼────────────────────────────────┐
        ▼                                ▼                                ▼
 [Paged Mode (VRAM)]            [Unified Mode (UM)]            [Flat Arena (Edge)]
┌──────────────────────┐       ┌──────────────────────┐       ┌──────────────────────┐
│  • PagedAttention     │       │  • Zero-Copy Path    │       │  • Pre-allocated     │
│  • Dynamic Allocation │       │  • Pointers Shared   │       │    Static Memory     │
│  • No Fragmentation  │       │  • No PCIe Overhead  │       │  • Zero Runtime Alloc│
└──────────────────────┘       └──────────────────────┘       └──────────────────────┘
```

### 3.1 Paged Mode (Datacenter GPUs / Dedicated VRAM)
For setups with discrete GPUs, UIE configures a **Paged KV-Cache**:
* **Dynamic Allocator**: Divides the Key-Value (KV) cache of active generations into physical pages of 16 tokens.
* **No External Fragmentation**: Allocates non-contiguous pages using virtual-to-physical translation tables, preventing execution out-of-memory (OOM) failures under high serving concurrency.
* **Radix Cache Tracking**: Utilizes an in-memory Radix Tree to index token prefixes, allowing multiple user queries starting with the same prompt (such as system instructions or few-shot examples) to point to the exact same physical pages in VRAM, eliminating redundant calculation.

### 3.2 Unified Mode (Apple Silicon & Embedded NPUs)
On unified memory architectures (Apple M-series, NVIDIA Jetson, AMD APUs) [2]:
* **Zero-Copy Memory Allocations**: Physical memory pointers are shared directly between the CPU, NPU, and GPU cores.
* **Bypassing PCIe Bus Overhead**: Rather than copying weights and KV states across a PCIe bus [7], the runtime schedules execution kernels on the GPU/Neural Engine targeting the same physical RAM addresses mapped by the CPU runtime, eliminating memory transfer latency.

### 3.3 Flat Arena Mode (Raspberry Pi & High-Constraint Hardware)
On memory-constrained systems (e.g., Raspberry Pi, edge gateways), dynamic memory allocation introduces translation overhead and risks memory corruption:
* **Static Memory Allocation**: Pre-allocates a single contiguous memory arena at startup matching the exact maximum available RAM allocation.
* **Zero Runtime Allocation**: All temporary arrays, activation maps, and KV parameters are mapped to fixed offsets inside this static buffer. No memory is freed or dynamically allocated during the generation cycle, avoiding heap overhead, memory fragmentation, and OS-swapping.

---

## 4. Multi-Scale Dequantization (MSD) Integration

The execution pipeline natively implements the Multi-Scale Dequantization (MSD) mathematical framework to resolve the hardware mismatch where vector cores waste performance dequantizing weights back to floating-point formats [3].

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       MSD Compute Data Path                             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
                      ┌─────────────────────────────┐
                      │    Read BF16 Activations    │
                      └──────────────┬──────────────┘
                                     │
                    ┌────────────────┴────────────────┐
                    ▼                                 ▼
         ┌─────────────────────┐           ┌─────────────────────┐
         │ First-Pass Element: │           │Second-Pass Element: │
         │   α · x_1 [INT8]    │           │   β · x_2 [INT8]    │
         └──────────┬──────────┘           └──────────┬──────────┘
                    │                                 │
                    ▼                                 ▼
         ┌─────────────────────┐           ┌─────────────────────┐
         │ Compute INT8 Matrix │           │ Compute INT8 Matrix │
         │     Multiply        │           │     Multiply        │
         └──────────┬──────────┘           └──────────┬──────────┘
                    │                                 │
                    └────────────────┬────────────────┘
                                     ▼
                      ┌─────────────────────────────┐
                      │ Scale & Accumulate Results  │
                      │   y = α(W·x_1) + β(W·x_2)   │
                      └─────────────────────────────┘
```

### 4.1 Theoretical Foundation & Split Mathematics
MSD shifts the computational complexity from weight dequantization to activation decomposition [4]. Instead of up-converting low-precision INT8/INT4 weights ($W$) back to BF16 inside vector cores before multiplication, the engine decomposes the high-precision incoming activation vector ($x$) into multiple low-precision parts:

$$x \approx \alpha \cdot x^{(1)} + \beta \cdot x^{(2)}$$

Where $x^{(1)}$ and $x^{(2)}$ are scaled integer representations mapped to the weight target format.

The matrix multiplication can then be distributed:

$$W \cdot x \approx W \cdot \left(\alpha \cdot x^{(1)} + \beta \cdot x^{(2)}\right) = \alpha \cdot \left(W \cdot x^{(1)}\right) + \beta \cdot \left(W \cdot x^{(2)}\right)$$

Because $W$ and $x^{(1)}, x^{(2)}$ are in native low-precision formats (e.g., INT8 or INT4), the operation runs natively on the fast matrix-multiply accelerator cores (Tensor Cores / Cube Engines) without vector-unit dequantization steps [4].

### 4.2 Multi-Scale Dequantization Formats
The system supports two core configurations:

| Method | Effective Bit Width | Analytical Error Bound | Core Execution Path |
| :--- | :--- | :--- | :--- |
| **MSD-INT8 (2-pass)** | ~16 Bits | $\frac{M}{64516}$ | Native $\text{INT8} \times \text{INT8}$ on Matrix Engines [5] |
| **MSD-MXFP4 (2-pass)** | 6.6 Bits | $\frac{\alpha}{64}$ | Native $\text{FP4} \times \text{FP4}$ on modern hardware [5] |

By executing two 4-bit (FP4) GEMMs at $4\times$ theoretical execution speed, the compiler achieves the exact same execution time as one 8-bit (FP8) GEMM at $2\times$ throughput, but secures a **1.4-bit gain in effective precision** [5].

### 4.3 Resident-Tile Data Path Kernel
To keep computation execution-bound rather than memory-bandwidth bound, the MSD engine utilizes a custom GEMM micro-kernel:
1. **Resident Cache Load**: The quantized matrix tile of weights ($W$) is loaded from memory exactly once into the chip's local SRAM/L1 Cache or Register Space.
2. **Local Accumulation**: The decomposed activation inputs ($x^{(1)}$ and $x^{(2)}$) are piped sequentially through the matrix execution engine using the same resident weight block.
3. **Register-Level Fusion**: The two compute passes are scaled and accumulated directly inside the destination registers, writing to memory only at the end of the operation.

---

## 5. High-Concurrency Scheduling & Serving Layer

To maximize physical resource utilization across execution nodes, the UIE engine isolates dynamic memory and execution steps behind an asynchronous scheduling system.

### 5.1 Iteration-Level Continuous Batching
Standard batching schemes wait for all inputs to complete generation before processing a new batch, leaving processing cores underutilized while waiting on long sequences. The UIE scheduler evaluates running batches on a token-by-token basis [8]:
* **Dynamic Injection**: New requests in the pending queue are evaluated and injected into the active execution batch at the current generation token boundary.
* **Instant Eviction**: Completed sequences are evicted immediately from the active thread array, reclaiming their cached pages to serve waiting queues.

```
Static Batching:
Batch 1: [Token 1] ──> [Token 2] ──> [Token 3] ──> [Token 4] ──> (Block for slowest sequence)
Batch 2: (Waiting...) ──────────────────────────────────────────> [Token 1] ──> [Token 2]

Continuous Batching:
Active:  [Token 1] ──> [Token 2] ──> [Token 3] ──> [Token 4] (Complete, evict sequence)
Queue:   [Pending Request 1] ───────────────^ (Inject sequence here at token boundary)
```

### 5.2 Chunked Prefills
A major challenge in multi-user serving environments is the "Prefill Bottleneck." Processing a large context prompt (e.g., a 32K token document) requires heavy matrix operations that stall current generation queues [8]:
* **Chunking Sequence**: Large input prompts are segmented into smaller blocks (e.g., 512 tokens each).
* **Interleaved Processing**: The scheduler interleaves processing of these prefill chunks with active single-token generation iterations of other users, preventing latency spikes.

### 5.3 Speculative Decoding Control Loop
On resource-constrained hardware, high-quality models (target models) generate tokens slowly. UIE implements speculative decoding using an integrated pipeline:
1. **Draft Generation**: A small, efficient draft model (or a fast CPU-bound heuristic) sequentially generates $K$ candidate tokens.
2. **Parallel Validation**: The heavy target model evaluates all $K$ candidate tokens in parallel in a single forward pass, accepting or rejecting them using a verified probability threshold [8].
3. **Draft Self-Correction**: If a token is rejected, the draft model is updated with the validated sequence, saving considerable compute cycles.

---

## 6. First-Class Multimodal & Agentic Workflows

UIE builds support for modern agentic applications directly into the runtime compiler level, bypassing the runtime penalties associated with typical software layers [2].

### 6.1 Native Model Context Protocol (MCP) & Schema Constraints
* **MCP Integration**: The engine exposes native system call handlers adhering to the Model Context Protocol directly to the core runtime, enabling low-latency communication with database interfaces and system execution environments.
* **XGrammar Integration**: Real-time JSON validation is executed directly in the sampler level of the model. By compiling an expected schema into a deterministic state-machine (Trie), the engine masks out invalid tokens *before* sampling occurs, ensuring outputs strictly match the requested data structure without requiring post-generation validation.

### 6.2 Multimodal Hash & Bypass Prefix Caching
Vision and Audio models process inputs via heavy encoder architectures (like Vision Transformers) before passing embeddings to the LLM core [2, 6]:

```
Input Image ──> [SHA-256 Hash Check] ─┬─> [HIT] ───> Bypasses Encoder (Teleports directly to LLM Text Gen)
                                      └─> [MISS] ──> Runs Vision Encoder ──> Cache KV & Embeddings
```

1. **Deterministic Hashing**: When an input image or audio file is provided, the engine decodes the raw array values and calculates a SHA-256 hash.
2. **KV Cache Teleport**: If the generated hash matches an entry in the cache (which occurs when an agent queries the same image or audio segment multiple times during a conversation), the vision/audio encoder is bypassed [7].
3. **Retrieval**: The engine retrieves the pre-computed embeddings and visual KV cache pages directly from memory, reducing generation latency from seconds to milliseconds [8].

### 6.3 Diffusion Integration & SVDQuant Support
The unified graph engine compiles and runs spatial/temporal operations used in diffusion models (U-Net, DiT) alongside LLM autoregressive sequences:
* **GGUF-Based Diffusion**: Native support for running diffused weight layers formatted in GGUF structures, using SIMD extensions directly on target devices.
* **SVDQuant Execution**: Implements W4A4 quantization targeted at diffusion models, optimizing memory bandwidth during high-frequency image and video synthesis loops.

---

## 7. Execution Plan (Phased Engineering Roadmap)

To build this unified engine, execution is divided into five progressive phases. The development stack prioritizes native performance and minimal runtime overhead.

### Primary Tech Stack
* **System Language**: Rust (Edition 2021) for zero-cost abstraction, deterministic memory management, and thread safety.
* **Compilation Target**: CubeCL for GPU kernel development; SIMD intrinsics (AVX-512, ARM NEON, AMX) for direct CPU execution.

---

### Phase 1: Core Parsing & Storage (`.llm` Specification)
**Goal**: Build a highly parallel, memory-mapped conversion and storage engine in Rust to support zero-copy `.llm` operations.

#### Step 1.1: Memory-Mapped Binary Reader
* Implement the core binary layout parsing using `memmap2` to ensure zero-copy reads of tensor arrays.
* Enforce strict alignment validation checks:

```rust
// Verify that the memory address of the mapped array aligns to 64 bytes
pub fn validate_alignment<T>(ptr: *const T) -> bool {
    (ptr as usize) % 64 == 0
}
```

#### Step 1.2: Metadata Binary Parser
* Implement a robust binary metadata parser (using CBOR or FlatBuffers encoding schemes) to read dynamic properties safely without parsing overhead.

#### Step 1.3: Schema-Normalizing Conversion Layer
* Develop the native compiler executable to import external model formats (SafeTensors, GGUF) and restructure them into a contiguous `.llm` binary file.

---

### Phase 2: Memory & RPFC Cache Management
**Goal**: Implement the Radix-Paged-Flat Cache memory subsystem to manage model context states dynamically.

#### Step 2.1: Physical Block Pool Allocator
* Build the dynamic allocation controller responsible for slicing memory into logical pages.

```rust
pub struct PhysicalBlock {
    pub block_id: u32,
    pub ref_count: std::sync::atomic::AtomicUsize,
}

pub struct PagedKvCache {
    pub free_blocks: Vec<PhysicalBlock>,
    pub allocated_blocks: std::collections::HashMap<u32, PhysicalBlock>,
}
```

#### Step 2.2: Radix Tree Cache Controller
* Implement a thread-safe Radix Tree in Rust to index prefix tokens and match incoming sequence prompts to existing cached physical blocks in memory.

#### Step 2.3: Zero-Copy Unified Allocator
* Implement memory mapping handlers optimized for unified memory on Apple M-series and NVIDIA Jetson architectures.

---

### Phase 3: Compute Substrate & JIT Compilation
**Goal**: Write and compile high-performance hardware kernels using CubeCL, bypassing framework overhead [9, 11].

#### Step 3.1: CubeCL Native JIT Integration
* Integrate the CubeCL compilation pipeline in Rust, targeting CUDA, Metal, Vulkan, and CPU SIMD instructions.

#### Step 3.2: Multi-Scale Dequantization (MSD) Kernels
* Implement hand-tuned GEMM kernels inside CubeCL that read raw INT8/FP4 parameters and execute the dual-pass matrix-multiply operations within local register memory [4].

#### Step 3.3: Epilogue Fusion Framework
* Build a compilation pass that fuses element-wise activation steps (e.g., RMSNorm, Gated-SiLU) directly into the main GEMM compiler output [14].

---

### Phase 4: Concurrency & Scheduling Engine
**Goal**: Develop the lock-free, iteration-level continuous scheduler to process concurrent requests.

#### Step 4.1: Asynchronous Task Scheduler
* Implement a high-performance scheduling engine in Rust utilizing lock-free queue primitives (`crossbeam-channel`).

#### Step 4.2: Interleaved Chunked Prefill Driver
* Implement scheduler control structures to split large input prefill prompts and mix them with active decoding queues.

#### Step 4.3: Speculative Decoding Coordinator
* Build the orchestrator thread loop that runs the draft model, executes parallel verification on the target model, and handles draft correction.

---

### Phase 5: Advanced Quantization & Multimodal Pipelines
**Goal**: Integrate hardware-optimized quantization formats and multimodal optimization patterns.

#### Step 5.1: In-Situ Quantization (ISQ) Compiler
* Develop the load-time compressor inside Rust to compress high-precision weights (e.g., FP16) to targets (INT8, FP4) on-the-fly when reading into system memory [10].

#### Step 5.2: Multimodal Hash Bypass Controller
* Implement the SHA-256 pixel and audio decoding hash check, and link the scheduler directly to prefix bypass routes [7].

#### Step 5.3: Diffusion Execution Engine
* Integrate spatial U-Net/DiT execution tracks, enabling efficient scheduling of diffusion models using GGUF layouts and W4A4 SVDQuant techniques.

---

## Technical Feasibility & Strategic Summary

Developing this architecture addresses key limitations of modern inference frameworks:

1. **Framework Overhead Reduction**: Building the runtime in native Rust avoids the Python interpreter GIL and allocation overheads [2, 9].
2. **Improved Hardware Utilization**: Shifting from high-precision type conversion (standard dequantization) to Multi-Scale Dequantization keeps hardware tensor blocks utilized [4, 5].
3. **Execution Portability**: Leveraging CubeCL eliminates the need to maintain duplicate codebases for CUDA, Metal, and Vulkan [2].
4. **Optimized Resource Management**: Combining paged attention mechanisms with content-based prefix caching reduces memory pressure across high-concurrency environments [7, 8].

While hardware-specific compiler bugs and memory transfer variances present real-world engineering hurdles, this co-designed architecture offers a practical path to running performant LLM, VLM, and diffusion workloads across diverse deployment platforms.

---
### References
1. Slide 1: Decoding the Inference Bottleneck: From Math to Metal.
2. Slide 2: The Landscape of Latency: 3 Core Inference Bottlenecks.
3. Slide 3: Layer 1: The Mixed-Precision Hardware Mismatch.
4. Slide 4: Layer 1 Breakthrough: Multi-Scale Dequantization (MSD).
5. Slide 5: The MSD Mathematical Proof: Precision vs. Pipeline.
6. Slide 6: Layer 2: The Multimodal Context Trap.
7. Slide 7: Layer 2 Breakthrough: Hash & Bypass (vllm-mlx).
8. Slide 8: The Empirical Proof: Concurrency & Caching.
9. Slide 9: Layer 3: The Framework Tax.
10. Slide 10: Layer 3 Breakthroughs: The Bare-Metal Standard Bearers.
11. Slide 11: The Inference Engine Archetype Matrix.
12. Slide 12: The Portability Paradox.
13. Slide 13: Anatomy of the Abstraction Tax: Compiler Instruction Bloat.
14. Slide 14: The Tri-Factor Inference Engine: Core Thesis.
