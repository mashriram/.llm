# Low-Level Specification: Multi-Platform Hardware-Aware Inference Engine

This engineering specification outlines the system architecture and implementation blueprint for compiling, tuning, and executing a unified, zero-overhead inference engine (utilizing the `.llm` format and Multi-Scale Dequantization) across divergent hardware execution targets.

---

## 1. System Topology & Dynamic Hardware Dispatcher

To bypass high-level runtime abstraction costs, the system uses a low-latency, hardware-probing dispatch structure implemented in system-level Rust. At execution startup, the engine queries the platform’s instruction set extensions, caches, and available compute accelerators, selecting the execution substrate.

```
                         ┌────────────────────────┐
                         │   Dynamic Dispatcher   │
                         └───────────┬────────────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
  [x86_64 Engine]            [ARM64 Engine]             [Apple Silicon]
 ┌───────────────┐          ┌───────────────┐          ┌───────────────┐
 │ AMX / AVX-512 │          │  SME2 / SVE2  │          │ AMX / Metal   │
 └───────────────┘          └───────────────┘          └───────────────┘
         │                           │                           │
         └───────────────────────────┼───────────────────────────┘
                                     ▼
                        ┌────────────────────────┐
                        │   Unified GPU Target   │
                        │   (CUDA / ROCm / Vul)  │
                        └────────────────────────┘
```

### 1.1 CPU/NPU Probing and Dynamic Dispatcher
```rust
// core/src/hw/cpu.rs

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBackplane {
    X86_64(X86FeatureSet),
    Arm64(Arm64FeatureSet),
    Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X86FeatureSet {
    pub has_amx: bool,
    pub has_avx512_vnni: bool,
    pub has_avx2: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arm64FeatureSet {
    pub has_sme2: bool,
    pub has_sve2: bool,
    pub has_dotprod: bool, // FEAT_DotProd (SDOT/UDOT)
}

pub struct HardwareProfile {
    pub backplane: CpuBackplane,
    pub has_cuda: bool,
    pub has_metal: bool,
    pub sys_memory_bytes: u64,
}

impl HardwareProfile {
    pub fn probe() -> Self {
        let backplane = Self::probe_cpu();
        let has_cuda = cfg!(feature = "cuda") && Self::probe_cuda();
        let has_metal = cfg!(feature = "metal") && Self::probe_metal();
        let sys_memory_bytes = sys_info::mem_info().map(|m| m.total * 1024).unwrap_or(0);

        Self {
            backplane,
            has_cuda,
            has_metal,
            sys_memory_bytes,
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn probe_cpu() -> CpuBackplane {
        let has_amx = std::is_x86_feature_detected!("amx-tile");
        let has_avx512_vnni = std::is_x86_feature_detected!("avx512vnni");
        let has_avx2 = std::is_x86_feature_detected!("avx2");

        CpuBackplane::X86_64(X86FeatureSet {
            has_amx,
            has_avx512_vnni,
            has_avx2,
        })
    }

    #[cfg(target_arch = "aarch64")]
    fn probe_cpu() -> CpuBackplane {
        // Platform-specific probing using OS APIs (sysctl on Apple, /proc/cpuinfo or getauxval on Linux)
        let has_sme2 = std::arch::is_aarch64_feature_detected!("sme2");
        let has_sve2 = std::arch::is_aarch64_feature_detected!("sve2");
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

        CpuBackplane::Arm64(Arm64FeatureSet {
            has_sme2,
            has_sve2,
            has_dotprod,
        })
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn probe_cpu() -> CpuBackplane {
        CpuBackplane::Generic
    }

    fn probe_cuda() -> bool {
        // Dynamically load libcuda.so / nvcuda.dll and test context initialization
        #[cfg(feature = "cuda")]
        {
            cudarc::driver::CudaDevice::new(0).is_ok()
        }
        #[cfg(not(feature = "cuda"))]
        { false }
    }

    fn probe_metal() -> bool {
        #[cfg(feature = "metal")]
        {
            metal::Device::system_default().is_some()
        }
        #[cfg(not(feature = "metal"))]
        { false }
    }
}
```

---

## 2. Platform-Specific Hardware Execution Engines

This section provides the low-level register setups, target instruction sets, and execution loops for each class of physical hardware.

```
       Hardware Execution Path Options (Heterogeneous Support)
┌─────────────────────────────────────────────────────────────────────┐
│ 1. NVIDIA CUDA: MMA Inline PTX, cp.async.bulk (Hopper/Blackwell TMA)│
├─────────────────────────────────────────────────────────────────────┤
│ 2. Apple Silicon: SME Streaming SVE state / AMX Coprocessor / MSL  │
├─────────────────────────────────────────────────────────────────────┤
│ 3. x86_64 CPUs: AMX Tiles (tdpbssd), AVX-512 VNNI, AVX2 MADD        │
├─────────────────────────────────────────────────────────────────────┤
│ 4. ARM64 Mobile: SME2, SVE2 Vector Widening, NEON SDOT/UDOT        │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 2.1 NVIDIA CUDA GPUs (Datacenters & Consumer)

#### Micro-Architecture Target
* **Tensor Cores**: Ampere, Hopper, and Blackwell generations.
* **Low-Precision Execution Path**: Direct $4\text{-bit}$ and $8\text{-bit}$ hardware matrix multiply-accumulate operations (`mma.sync.aligned`).
* **Hopper/Blackwell TMA (Tensor Memory Accelerator)**: Uses the asynchronous tile copy instruction set (`cp.async.bulk`) to load matrices directly from Global Memory (VRAM) into Shared Memory (SRAM) without routing through intermediate Thread Registers, keeping CUDA cores executing math.

#### Low-Level PTX Kernel Skeleton
Below is a PTX assembly-inlined CUDA C++ kernel snippet for executing an asymmetric `INT8` MMA matrix multiply step ($16 \times 8 \times 16$ block size) mapping to warp-level register tiles.

```cpp
// kernels/cuda/mma_int8.cu

#include <cuda_fp16.h>
#include <cooperative_groups.h>

extern "C" __global__ void mma_gemm_int8_warp(
    const int8_t* __restrict__ A_shared, // Loaded into shared memory via TMA
    const int8_t* __restrict__ B_shared,
    int32_t* __restrict__ C_accum) 
{
    // Register allocation for MMA fragment storage
    // Matrix A fragments: 4 registers for 16x16 INT8 input per warp
    uint32_t a[4];
    // Matrix B fragments: 2 registers for 16x8 INT8 input per warp
    uint32_t b[2];
    // Accumulator Matrix C: 4 registers for 16x8 INT32 output
    uint32_t c[4] = {0, 0, 0, 0};

    // Load fragments from shared memory to register tiles (using ldmatrix)
    uint32_t lane_id = threadIdx.x % 32;
    uint32_t shmem_addr_A = __cvta_generic_to_shared(&A_shared[(lane_id % 16) * 16]);
    uint32_t shmem_addr_B = __cvta_generic_to_shared(&B_shared[(lane_id % 8) * 16]);

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(shmem_addr_A)
    );

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(shmem_addr_B)
    );

    // Execute Native Tensor Core MMA (Warp Synchronous Instruction)
    // Instruction: mma.sync.aligned.m16n8k16.row.col
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );

    // Write back computed accumulation tile to global C tensor
    uint32_t row = (lane_id / 4);
    uint32_t col = (lane_id % 4) * 2;
    int32_t* thread_c_ptr = C_accum + (row * 8) + col;
    thread_c_ptr[0] = c[0];
    thread_c_ptr[1] = c[1];
}
```

---

### 2.2 Apple Silicon (M-Series & A-Series)

#### Micro-Architecture Target
* **AMX (Apple Matrix Coprocessor)**: High-performance matrix multiply arrays embedded in the A11–A17/M1–M3 generations [12, 12, 12].
* **ARM SME (Scalable Matrix Extension)**: Modern matrix math architecture natively supported on newer Apple Silicon chips (A18/M4 and newer generations) [12, 12].
* **Metal Shading Language (MSL)**: GPU-based acceleration utilizing MSL threadgroup memory and SIMD matrix groups.

#### low-Level SME2 Matrix Multiplication Loop
This vector assembly sequence targets the ARM64 Scalable Matrix Extension (SME) using the Streaming SVE state (enabling 2048-bit wide matrix tiles inside Apple Silicon / A18/M4 engines) [12].

```assembly
// kernels/apple/sme_matmul.s
.global _sme_gemm_int8_tile
.align 4
_sme_gemm_int8_tile:
    // Entry parameters:
    // x0: Pointer to Matrix A (INT8)
    // x1: Pointer to Matrix B (INT8)
    // x2: Pointer to Accumulator Matrix C (INT32)
    // x3: Matrix dimension parameters

    // 1. Enable Streaming SVE and SME Mode
    smstart sm

    // 2. Clear SME Matrix Tile ZA0 (Accumulator storage)
    zero {za}

    // 3. Load input rows and columns into SVE Z registers
    // Loads 128-bit/256-bit wide chunks depending on vector length (VL)
    ptrue p0.b
    ld1b {z0.b}, p0/z, [x0]
    ld1b {z1.b}, p0/z, [x1]

    // 4. Execute Native SME Outer-Product Matrix Multiply Accumulate (INT8)
    // Computes: ZA0 = ZA0 + [z0.b x z1.b]
    smops za0.s, p0/m, p0/m, z0.b, z1.b

    // 5. Store accumulated tile results back to memory address C
    st1w {za0h[0]}, p0, [x2]

    // 6. Restore system back to Non-Streaming state
    smstop sm
    ret
```

---

### 2.3 $x86\_64$ Servers & Desktops (Intel & AMD)

#### Micro-Architecture Target
* **Intel AMX (Advanced Matrix Extensions)**: Supported on Sapphire Rapids, Emerald Rapids, and newer Xeon processors; features a grid of 2D register tiles (Tile Registers `tmm0`–`tmm7`) and a tiled multiplication engine [12].
* **AMD Zen 5 / Intel Alder/Raptor Lake**: Uses **AVX-512 VNNI** (Vector Neural Network Instructions) and **AVX2** for packed integer dot-products [12, 12].

#### Low-Level AMX Assembly & Intrinsics Logic
This module defines a native Rust mapping that configures AMX tile registers, loads matrices, and triggers the `tdpbssd` instruction (Tile Dot Product of Byte Data to Saturated Signed Doubleword).

```rust
// kernels/x86_64/amx_engine.rs

#[repr(C, packed)]
pub struct AmxConfig {
    pub palette_id: u8,
    pub start_row: u8,
    pub reserved: [u8; 14],
    pub colsb: [u16; 16], // Columns in bytes for tiles 0-15
    pub rows: [u8; 16],   // Rows for tiles 0-15
}

#[inline(always)]
pub unsafe fn run_amx_gemm_step(
    cfg: &AmxConfig,
    a_matrix: *const i8,
    b_matrix: *const i8,
    c_accum: *mut i32,
    row_stride: usize,
) {
    // 1. Load the active tile configuration palette
    std::arch::asm!(
        "ldtilecfg [{cfg_ptr}]",
        cfg_ptr = in(reg) cfg
    );

    // 2. Load operands A and B into internal tile registers (tmm1, tmm2)
    std::arch::asm!(
        "tileloadd tmm1, [{a_ptr} + {stride}]",
        a_ptr = in(reg) a_matrix,
        stride = in(reg) row_stride
    );

    std::arch::asm!(
        "tileloadd tmm2, [{b_ptr} + {stride}]",
        b_ptr = in(reg) b_matrix,
        stride = in(reg) row_stride
    );

    // 3. Load output accumulator tile into destination register tmm0
    std::arch::asm!(
        "tileloadd tmm0, [{c_ptr} + {stride}]",
        c_ptr = in(reg) c_accum,
        stride = in(reg) row_stride
    );

    // 4. Execute Intel AMX Matrix Multiply and Accumulate
    // Computes: tmm0 = tmm0 + (tmm1 * tmm2)
    std::arch::asm!(
        "tdpbssd tmm0, tmm1, tmm2"
    );

    // 5. Store the output result tile back to memory
    std::arch::asm!(
        "tilestored [{c_ptr} + {stride}], tmm0",
        c_ptr = in(reg) c_accum,
        stride = in(reg) row_stride
    );

    // 6. Release tile lock and return system state
    std::arch::asm!("tilerelease");
}
```

#### Fallback Path: AVX-512 VNNI Vectorization
For processors lacking AMX but supporting AVX-512, the engine dispatches a packed integer vector loop leveraging the VNNI instruction (`vpdpbusd`), which executes three vector operations (byte sign cast, integer multiply, and accumulate) in a single instruction cycle.

```rust
// kernels/x86_64/avx512_vnni.rs
use std::arch::x86_64::*;

#[inline(always)]
pub unsafe fn gemm_step_avx512_vnni(
    a: *const u8,   // Unsigned INT8 activations
    b: *const i8,   // Signed INT8 weights
    c: *mut i32,    // Signed INT32 accumulators
    k_len: usize,
) {
    let mut acc_vec = _mm512_setzero_si512();

    for k in (0..k_len).step_by(64) {
        // Load 512 bits of activation data (64 unsigned 8-bit values)
        let a_vec = _mm512_loadu_si512(a.add(k) as *const _);
        // Load 512 bits of weight data (64 signed 8-bit values)
        let b_vec = _mm512_loadu_si512(b.add(k) as *const _);

        // Perform packed dot-product and update accumulator register:
        // acc_vec += a_vec[0..63] * b_vec[0..63] (summed in groups of 4 to i32)
        acc_vec = _mm512_dpbusd_epi32(acc_vec, a_vec, b_vec);
    }

    // Accumulate the internal registers directly into output address C
    let existing_c = _mm512_loadu_si512(c as *const _);
    let final_c = _mm512_add_epi32(existing_c, acc_vec);
    _mm512_storeu_si512(c as *mut _, final_c);
}
```

---

### 2.4 ARM64 Mobile & Edge Devices (Android & iOS)

#### Micro-Architecture Target
* **ARMv9 SME2/SVE2**: Found in premium modern mobile SOCs (such as Snapdragon 8 Gen 4 and Dimensity 9400) [12, 12].
* **ARMv8.2-A NEON Dot Product (`SDOT`/`UDOT`)**: General fallback for standard mobile CPUs; provides integer matrix acceleration via 128-bit vector instructions [12].

#### Low-Level ARMv8-A NEON dotprod Instruction Loop
Below is a vectorized dot-product implementation in Rust utilizing ARM assembly to process unsigned-by-signed integer blocks using `sdot` instructions.

```rust
// kernels/arm64/neon_engine.rs

#[inline(always)]
pub unsafe fn gemm_step_neon_dotprod(
    a: *const i8,   // Activations (16 elements per block)
    b: *const i8,   // Weights (16 elements per block)
    c: *mut i32,    // Destination accumulator
) {
    // 1. Load 128 bits of data into registers v0 and v1
    // Each holds 16 elements of 8-bit integers
    let mut a_reg: std::arch::aarch64::int8x16_t;
    let mut b_reg: std::arch::aarch64::int8x16_t;
    let mut acc_reg = std::arch::aarch64::vdupq_n_s32(0); // Initialize accumulator to 0

    std::arch::asm!(
        "ld1 {{v0.16b}}, [{a_ptr}]",
        "ld1 {{v1.16b}}, [{b_ptr}]",
        a_ptr = in(reg) a,
        b_ptr = in(reg) b,
        out("v0") a_reg,
        out("v1") b_reg,
    );

    // 2. Execute ARMv8.2 Signed Dot Product instruction
    // Multiplies signed 8-bit elements, sums groups of 4 into 32-bit registers,
    // and accumulates the output into acc_reg (v2).
    std::arch::asm!(
        "sdot {acc_v}.4s, {a_v}.16b, {b_v}.16b",
        acc_v = inout(vreg) acc_reg,
        a_v = in(vreg) a_reg,
        b_v = in(vreg) b_reg,
    );

    // 3. Write output registers back to memory address
    let mut c_temp = [0i32; 4];
    std::arch::arch64::vst1q_s32(c_temp.as_mut_ptr(), acc_reg);
    for i in 0..4 {
        *c.add(i) += c_temp[i];
    }
}
```

---

## 3. Multi-Scale Dequantization (MSD) Kernel Execution Skeletons

Multi-Scale Dequantization is integrated into the core execution pipeline of the matrix processors described above [4]. Rather than fetching weights and processing type-conversions before computing (which stalls the fast tensor array units), MSD keeps low-precision quantized weights resident in the target's on-chip memory tiles while processing split activation passes [3, 4].

```
                MSD Compute Data Flow (Compute-Bound Loop)
                
                     ┌───────────────────────────┐
                     │   BF16 Input Activation   │
                     └─────────────┬─────────────┘
                                   │
                   ┌───────────────┴───────────────┐
                   ▼                               ▼
       [Primary Decomposition]         [Residual Decomposition]
       ┌───────────────────────┐       ┌───────────────────────┐
       │   α · x_1  (INT8)     │       │   β · x_2  (INT8)     │
       └───────────┬───────────┘       └───────────┬───────────┘
                   │                               │
                   ▼                               ▼
            [Pass 1 Compute]                [Pass 2 Compute]
       ┌───────────────────────┐       ┌───────────────────────┐
       │ Compute Tile Matrix   │       │ Compute Tile Matrix   │
       │  Multiply: W · x_1    │       │  Multiply: W · x_2    │
       └───────────┬───────────┘       └───────────┬───────────┘
                   │                               │
                   └───────────────┬───────────────┘
                                   ▼
                     ┌───────────────────────────┐
                     │    In-Register Scaling    │
                     │  y = α(W·x_1) + β(W·x_2)  │
                     └───────────────────────────┘
```

The mathematical loop operates as follows:

1. **Activation Decomposition**: 
   The incoming high-precision activation vector $x$ (BF16 format) is dynamically decomposed into a primary low-precision vector $x^{(1)}$ and a residual low-precision vector $x^{(2)}$ using a scaling factor $\alpha$ and residual factor $\beta$:

   $$x^{(1)} = \text{round}\left(\frac{x}{\alpha}\right), \quad x^{(2)} = \text{round}\left(\frac{x - \alpha x^{(1)}}{\beta}\right)$$

2. **Loop Structure**:

```rust
// core/src/engine/msd_pipeline.rs

pub struct MsdExecutionKernel {
    // Stores scale registers and activation coefficients
    pub alpha: f32,
    pub beta: f32,
}

impl MsdExecutionKernel {
    /// Executes a 2-Pass Multi-Scale Dequantization step.
    /// The quantized weight tile remains resident in local on-chip register memory
    /// while both activation passes are evaluated and scaled locally.
    pub unsafe fn execute_2pass_gemm_step(
        &self,
        resident_weight_tile: *const i8, // Loaded into Matrix Engine register memory once
        bf16_activations: &[f32],        // High-precision input
        out_accum: &mut [i32],           // Target destination accumulation array
    ) {
        let n = bf16_activations.len();
        let mut x_1 = vec![0i8; n];
        let mut x_2 = vec![0i8; n];

        // 1. Vectorized Activation Decomposition (Run in Vector Core)
        // x ≈ α * x_1 + β * x_2
        for i in 0..n {
            let val = bf16_activations[i];
            let raw_1 = (val / self.alpha).round();
            let clamped_1 = raw_1.clamp(-128.0, 127.0) as i8;
            x_1[i] = clamped_1;

            let residual = val - (clamped_1 as f32 * self.alpha);
            let raw_2 = (residual / self.beta).round();
            let clamped_2 = raw_2.clamp(-128.0, 127.0) as i8;
            x_2[i] = clamped_2;
        }

        // Initialize register accumulation array
        let mut tile_out_1 = vec![0i32; out_accum.len()];
        let mut tile_out_2 = vec![0i32; out_accum.len()];

        // 2. Native Multi-Tile Execution Passes
        // Pass 1: Compute W * x_1 using the target Matrix Core instruction set
        self.dispatch_low_level_gemm(
            resident_weight_tile, 
            x_1.as_ptr(), 
            tile_out_1.as_mut_ptr()
        );

        // Pass 2: Reuse the resident weight tile to compute W * x_2
        self.dispatch_low_level_gemm(
            resident_weight_tile, 
            x_2.as_ptr(), 
            tile_out_2.as_mut_ptr()
        );

        // 3. Register Scaling Fusion Loop (Executed on Vector Core before HBM writeback)
        // Computes: out_accum = α * tile_out_1 + β * tile_out_2
        for i in 0..out_accum.len() {
            let scaled_val = (self.alpha * tile_out_1[i] as f32) + (self.beta * tile_out_2[i] as f32);
            out_accum[i] = scaled_val.round() as i32;
        }
    }

    #[inline(always)]
    unsafe fn dispatch_low_level_gemm(&self, w: *const i8, x: *const i8, c: *mut i32) {
        // Dispatches to the active probed platform architecture:
        // - CUDA: calls dynamic PTX mma loops
        // - ARM64: calls SVE2/SME smops loops
        // - x86_64: calls AMX tdpbssd loops
        // - Fallbacks: dispatches to AVX2/NEON instructions
    }
}
```

---

## 4. Developer Agent Execution Roadmap

This step-by-step roadmap is structured for a software developer agent (e.g., Claude Code, Cursor, Copilot) to implement, verify, and compile the entire engine codebase.

```
       Development Lifecycle (Phased Roadmap Tasks)
┌───────────────────────────────────────────────────────┐
│ Phase 1: Core File Layout & `.llm` Parsing Pipelines  │
├───────────────────────────────────────────────────────┤
│ Phase 2: Platform Register-Level Kernel Libraries     │
├───────────────────────────────────────────────────────┤
│ Phase 3: Hardware Dispatcher & Dynamic Selector      │
├───────────────────────────────────────────────────────┤
│ Phase 4: MSD Activation Decomposition & Testing Loops │
├───────────────────────────────────────────────────────┤
│ Phase 5: Real-World Testing & Verification Checks     │
└───────────────────────────────────────────────────────┘
```

---

### Phase 1: Core File Layout & `.llm` Parsing Pipelines
* **Task 1.1**: Create a new Rust project `llm-core` with dependencies `memmap2`, `serde`, `bytemuck`, and `clap` inside Cargo.toml.
* **Task 1.2**: Implement the binary file header structures and metadata definitions in `src/hw/format.rs`. Add explicit validation assertions that return runtime alignment errors if tensor payloads do not match the required 64-byte physical cache line alignment.
* **Task 1.3**: Write a command-line utility in `src/bin/convert_gguf.rs` that reads an existing GGUF metadata file and copies the raw parameters into a newly structured, memory-mapped `.llm` output file, padding unused boundary bytes to preserve alignment.

#### Verification Criteria (Pass/Fail)
* Run a compilation of the binary converter utility:
  ```bash
  cargo run --bin convert_gguf -- --input sample.gguf --output sample.llm
  ```
* Validate that `sample.llm` loads correctly and that the starting byte index of every tensor data block is divisible by 64:
  ```rust
  assert_eq!(tensor.offset % 64, 0);
  ```

---

### Phase 2: Platform Register-Level Kernel Libraries
* **Task 2.1**: Implement the inline assembly targets for $x86\_64$ Intel AMX (`src/hw/kernels/x86_64/amx.rs`) and AVX-512 VNNI fallback instructions.
* **Task 2.2**: Implement the ARM64 NEON dot-product loops and SME tile functions inside `src/hw/kernels/arm64/sme.rs` using `target_arch = "aarch64"` module guards.
* **Task 2.3**: Implement the CUDA assembly binding layer using `cudarc` or inline PTX modules to execute register-level `mma.sync.aligned` operations.

#### Verification Criteria (Pass/Fail)
* Execute unit tests for each target architecture. The compilation must succeed on the host machine without errors:
  ```bash
  cargo test --lib hw::kernels
  ```
* For each platform, verify that the low-level matmul output is mathematically equivalent to standard floating-point operations.

---

### Phase 3: Hardware Dispatcher & Dynamic Selector
* **Task 3.1**: Implement the `HardwareProfile` structural probing in `src/hw/cpu.rs` to detect CPU capabilities on boot.
* **Task 3.2**: Build a runtime cache checking module that stores successful performance-tiled micro-GEMM profiles in the filesystem path `./llm_tuning_cache` to bypass dynamic benchmarking during future startup cycles.
* **Task 3.3**: Write the dispatcher module (`src/hw/dispatcher.rs`) to bind executing tensor operations to the optimal native runtime engine on the detected hardware backplane.

#### Verification Criteria (Pass/Fail)
* Verify hardware detection by running the test binary:
  ```bash
  cargo run --bin probe_hardware
  ```
* Assert that the output profile lists detected features (e.g., `AMX` on modern Xeon chips, `SME2` or `NEON` on ARM64 chips, or `VNNI` on newer Intel/AMD client processors) without platform crashes.

---

### Phase 4: MSD Activation Decomposition & Testing Loops
* **Task 4.1**: Build the vectorized activation decomposition algorithm in `src/engine/msd_pipeline.rs`.
* **Task 4.2**: Implement the two-pass matrix loop in Rust, ensuring that the target's resident quantized weight arrays are loaded once into the internal registers/SRAM and reused across both activation passes.
* **Task 4.3**: Implement register-level scaling fusion to compute and store the output array using the formula:
  $$\alpha \cdot (W \cdot x^{(1)}) + \beta \cdot (W \cdot x^{(2)})$$

#### Verification Criteria (Pass/Fail)
* Run the built-in mathematical test suite:
  ```bash
  cargo test --test test_msd_accuracy
  ```
* Assert that the dynamic reconstruction error (L2 norm) of the MSD-INT8 execution is less than $1 \times 10^{-4}$ compared to raw BF16 execution on standard matrix operations [5].

---

### Phase 5: Real-World Testing & Verification Checks
* **Task 5.1**: Integrate continuous batching structures to append incoming requests to active queues at token boundaries.
* **Task 5.2**: Set up content-based prefix caching to skip vision/audio encoders on duplicate input sequences by using SHA-256 hash checks on raw pixel arrays [7].
* **Task 5.3**: Build and run a full end-to-end integration test validating a small model (e.g., Qwen3-VL or Gemma 3) running entirely via the compiled `.llm` target format on the host system.

#### Verification Criteria (Pass/Fail)
* Execute the validation loop:
  ```bash
  cargo run --bin run_inference_test -- --model sample.llm --prompt "Test prompt"
  ```
* Verify that the output generated by the model matches the expected reference outputs and that execution logs show successful activation of the optimized platform-specific kernels (AMX, SVE2, or CUDA).
