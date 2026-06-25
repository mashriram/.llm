pub mod cpu;
pub mod fused;
pub mod gpu;

use llm_hw::{CpuBackplane, HardwareProfile};

#[derive(Debug, Copy, Clone)]
pub enum KernelTarget {
    CudaWarpMma,
    AppleSme,
    IntelAmx,
    Avx512Vnni,
    Avx2Fma,
    ArmNeon,
    Generic,
}

pub struct KernelDispatcher {
    pub target: KernelTarget,
}

impl KernelDispatcher {
    pub fn select(profile: &HardwareProfile) -> Self {
        let target = if profile.has_cuda {
            KernelTarget::CudaWarpMma
        } else if profile.has_metal {
            KernelTarget::AppleSme
        } else {
            match profile.backplane {
                CpuBackplane::X86_64(features) => {
                    if features.has_amx {
                        KernelTarget::IntelAmx
                    } else if features.has_avx512_vnni {
                        KernelTarget::Avx512Vnni
                    } else if features.has_avx2 {
                        KernelTarget::Avx2Fma
                    } else {
                        KernelTarget::Generic
                    }
                }
                CpuBackplane::Arm64(features) => {
                    if features.has_sme2 {
                        KernelTarget::AppleSme // SME2 maps to AppleSme/SME execution loop
                    } else {
                        KernelTarget::ArmNeon
                    }
                }
                CpuBackplane::Generic => KernelTarget::Generic,
            }
        };

        Self { target }
    }

    /// Dispatches matrix multiplication: C = A * B.
    /// A is activations (m x k), B is weight tile (k x n), C is accumulator output (m x n)
    pub unsafe fn gemm_int8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: *const i8,
        b: *const i8,
        c: *mut i32,
    ) {
        match self.target {
            KernelTarget::Avx2Fma => {
                cpu::avx2::gemm_int8_avx2(m, n, k, a, b, c);
            }
            KernelTarget::ArmNeon => {
                cpu::neon::gemm_int8_neon(m, n, k, a, b, c);
            }
            KernelTarget::IntelAmx => {
                cpu::amx::gemm_int8_amx(m, n, k, a, b, c);
            }
            KernelTarget::Avx512Vnni => {
                cpu::avx512::gemm_int8_vnni(m, n, k, a, b, c);
            }
            KernelTarget::CudaWarpMma => {
                gpu::cuda::gemm_int8_cuda(m, n, k, a, b, c);
            }
            KernelTarget::AppleSme => {
                gpu::metal::gemm_int8_sme(m, n, k, a, b, c);
            }
            KernelTarget::Generic => {
                // Generic fallback scalar loop
                for row in 0..m {
                    for col in 0..n {
                        let mut sum = 0i32;
                        for dot in 0..k {
                            sum += (*a.add(row * k + dot) as i32) * (*b.add(dot * n + col) as i32);
                        }
                        *c.add(row * n + col) += sum;
                    }
                }
            }
        }
    }
}
