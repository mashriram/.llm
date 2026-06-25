pub mod backend;
pub mod discovery;
pub mod distributed;
pub mod extension;
pub mod gguf_model;
pub mod graph_runtime;
pub mod model_arch;
pub mod model_config;
pub mod weight_map;

pub use discovery::start_discovery;
pub use distributed::DistributedCoordinator;

use llm_kernels::KernelDispatcher;

// 1. ComputeSubstrate: Abstraction of hardware targets (AVX2, CUDA, Metal, SME2, etc.)
pub trait ComputeSubstrate: Send + Sync {
    fn name(&self) -> &str;

    unsafe fn gemm_int8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: *const i8,
        b: *const i8,
        c: *mut i32,
    );
}

// Implement ComputeSubstrate for KernelDispatcher so it works out-of-the-box
impl ComputeSubstrate for KernelDispatcher {
    fn name(&self) -> &str {
        match self.target {
            llm_kernels::KernelTarget::CudaWarpMma => "CUDA WarpMMA Substrate",
            llm_kernels::KernelTarget::AppleSme => "Apple SME Substrate",
            llm_kernels::KernelTarget::IntelAmx => "Intel AMX Substrate",
            llm_kernels::KernelTarget::Avx512Vnni => "AVX-512 VNNI Substrate",
            llm_kernels::KernelTarget::Avx2Fma => "AVX2 FMA Substrate",
            llm_kernels::KernelTarget::ArmNeon => "ARM Neon Substrate",
            llm_kernels::KernelTarget::Generic => "Generic Scalar Substrate",
        }
    }

    unsafe fn gemm_int8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: *const i8,
        b: *const i8,
        c: *mut i32,
    ) {
        self.gemm_int8(m, n, k, a, b, c);
    }
}

// 2. QuantizationOperator: Abstraction of dequantization/GEMM math
pub trait QuantizationOperator: Send + Sync {
    fn scheme(&self) -> llm_parser::QuantType;

    unsafe fn forward(
        &self,
        substrate: &dyn ComputeSubstrate,
        m: usize,
        k: usize,
        w: *const i8,
        x: &[f32],
        y: &mut [f32],
    );
}

// Implement QuantizationOperator for Multi-Scale Dequantization (MSD)
pub struct MsdOperator;

impl QuantizationOperator for MsdOperator {
    fn scheme(&self) -> llm_parser::QuantType {
        llm_parser::QuantType::Msd
    }

    unsafe fn forward(
        &self,
        substrate: &dyn ComputeSubstrate,
        m: usize,
        k: usize,
        w: *const i8,
        x: &[f32],
        y: &mut [f32],
    ) {
        let mut x_1 = vec![0i8; k];
        let mut x_2 = vec![0i8; k];

        // 1. Dynamic Vector Activation Decomposition
        let mut max_val = 0.0f32;
        for &val in x {
            let abs_val = val.abs();
            if abs_val > max_val {
                max_val = abs_val;
            }
        }

        let alpha = if max_val > 0.0 { max_val / 127.0 } else { 1.0 };

        // Pass 1: Compute x_1 and residual
        let mut max_res = 0.0f32;
        let mut residual = vec![0.0f32; k];

        for i in 0..k {
            let x_val = x[i];
            let q1 = (x_val / alpha).round().clamp(-128.0, 127.0);
            x_1[i] = q1 as i8;

            let res = x_val - (q1 * alpha);
            residual[i] = res;
            let abs_res = res.abs();
            if abs_res > max_res {
                max_res = abs_res;
            }
        }

        // Pass 2: Compute x_2 based on residual scale beta
        let beta = if max_res > 0.0 { max_res / 127.0 } else { 1.0 };
        for i in 0..k {
            let q2 = (residual[i] / beta).round().clamp(-128.0, 127.0);
            x_2[i] = q2 as i8;
        }

        // 2. Dual-Pass Low-Precision GEMM
        let mut out_1 = vec![0i32; m];
        let mut out_2 = vec![0i32; m];

        substrate.gemm_int8(m, 1, k, w, x_1.as_ptr(), out_1.as_mut_ptr());

        substrate.gemm_int8(m, 1, k, w, x_2.as_ptr(), out_2.as_mut_ptr());

        // 3. Register Scaling Fusion
        for i in 0..m {
            y[i] = (alpha * out_1[i] as f32) + (beta * out_2[i] as f32);
        }
    }
}

// 3. ExecutionEngine: Coordination of Substrate and Operator
pub trait ExecutionEngine: Send + Sync {
    fn substrate(&self) -> &dyn ComputeSubstrate;
    fn operator(&self) -> &dyn QuantizationOperator;

    unsafe fn forward(&self, m: usize, k: usize, w: *const i8, x: &[f32], y: &mut [f32]) {
        self.operator().forward(self.substrate(), m, k, w, x, y);
    }
}

// Concrete implementation of ExecutionEngine (ModularEngine)
pub struct ModularEngine {
    pub substrate: Box<dyn ComputeSubstrate>,
    pub operator: Box<dyn QuantizationOperator>,
}

impl ExecutionEngine for ModularEngine {
    fn substrate(&self) -> &dyn ComputeSubstrate {
        self.substrate.as_ref()
    }

    fn operator(&self) -> &dyn QuantizationOperator {
        self.operator.as_ref()
    }
}

// Retain MsdEngine struct for backward compatibility
pub struct MsdEngine {
    pub dispatcher: KernelDispatcher,
}

impl MsdEngine {
    pub fn new(dispatcher: KernelDispatcher) -> Self {
        Self { dispatcher }
    }

    pub unsafe fn forward_msd(&self, m: usize, k: usize, w: *const i8, x: &[f32], y: &mut [f32]) {
        let op = MsdOperator;
        op.forward(&self.dispatcher, m, k, w, x, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSubstrate;
    impl ComputeSubstrate for MockSubstrate {
        fn name(&self) -> &str {
            "mock"
        }
        unsafe fn gemm_int8(
            &self,
            m: usize,
            n: usize,
            k: usize,
            a: *const i8,
            b: *const i8,
            c: *mut i32,
        ) {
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

    #[test]
    fn test_msd_forward() {
        let op = MsdOperator;
        let sub = MockSubstrate;
        let w = vec![1i8; 10];
        let x = vec![1.0f32; 10];
        let mut y = vec![0.0f32; 1];

        unsafe {
            op.forward(&sub, 1, 10, w.as_ptr(), &x, &mut y);
        }
        assert!(y[0] > 0.0);
    }

    #[test]
    fn test_msd_forward_zero_input() {
        let op = MsdOperator;
        let sub = MockSubstrate;
        let w = vec![1i8; 10];
        let x = vec![0.0f32; 10];
        let mut y = vec![0.0f32; 1];

        unsafe {
            op.forward(&sub, 1, 10, w.as_ptr(), &x, &mut y);
        }
        // Zero input should produce zero (or near-zero) output
        assert!((y[0]).abs() < 1e-5);
    }

    #[test]
    fn test_msd_forward_negative_weights() {
        let op = MsdOperator;
        let sub = MockSubstrate;
        let w = vec![-1i8; 10];
        let x = vec![1.0f32; 10];
        let mut y = vec![0.0f32; 1];

        unsafe {
            op.forward(&sub, 1, 10, w.as_ptr(), &x, &mut y);
        }
        // Negative weights with positive input should produce negative output
        assert!(y[0] < 0.0);
    }

    #[test]
    fn test_msd_forward_mixed_values() {
        let op = MsdOperator;
        let sub = MockSubstrate;

        // Create a varied weight pattern
        let w: Vec<i8> = (0..16).map(|i| ((i as i8) - 8) * 2).collect();
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5).collect();
        let mut y = vec![0.0f32; 1];

        unsafe {
            op.forward(&sub, 1, 16, w.as_ptr(), &x, &mut y);
        }
        assert!(y[0].is_finite());
        assert!(y[0] != 0.0);
    }

    #[test]
    fn test_msd_forward_multi_row() {
        let op = MsdOperator;
        let sub = MockSubstrate;
        let m = 3;
        let k = 8;
        let w = vec![1i8; m * k];
        let x = vec![2.0f32; k];
        let mut y = vec![0.0f32; m];

        unsafe {
            op.forward(&sub, m, k, w.as_ptr(), &x, &mut y);
        }
        // All rows should have same positive value
        assert!(y[0] > 0.0);
        assert!((y[0] - y[1]).abs() < 1e-3);
        assert!((y[1] - y[2]).abs() < 1e-3);
    }

    #[test]
    fn test_msd_engine_new() {
        let dispatcher = llm_kernels::KernelDispatcher {
            target: llm_kernels::KernelTarget::Generic,
        };
        let engine = MsdEngine::new(dispatcher);
        assert_eq!(engine.dispatcher.target as u8, llm_kernels::KernelTarget::Generic as u8);
    }

    #[test]
    fn test_msd_engine_forward_msd() {
        let dispatcher = llm_kernels::KernelDispatcher {
            target: llm_kernels::KernelTarget::Generic,
        };
        let engine = MsdEngine::new(dispatcher);
        let w = vec![1i8; 8];
        let x = vec![1.0f32; 8];
        let mut y = vec![0.0f32; 1];

        unsafe {
            engine.forward_msd(1, 8, w.as_ptr(), &x, &mut y);
        }
        assert!(y[0] > 0.0);
    }

    #[test]
    fn test_compute_substrate_name() {
        for target in &[
            llm_kernels::KernelTarget::Generic,
            llm_kernels::KernelTarget::Avx2Fma,
            llm_kernels::KernelTarget::ArmNeon,
            llm_kernels::KernelTarget::CudaWarpMma,
            llm_kernels::KernelTarget::AppleSme,
            llm_kernels::KernelTarget::IntelAmx,
            llm_kernels::KernelTarget::Avx512Vnni,
        ] {
            let dispatcher = llm_kernels::KernelDispatcher { target: *target };
            let name = dispatcher.name();
            assert!(!name.is_empty());
        }
    }

    #[test]
    fn test_modular_engine() {
        let dispatcher = llm_kernels::KernelDispatcher {
            target: llm_kernels::KernelTarget::Generic,
        };
        let engine = ModularEngine {
            substrate: Box::new(dispatcher),
            operator: Box::new(MsdOperator),
        };
        assert!(!engine.substrate().name().is_empty());
        assert_eq!(engine.operator().scheme(), llm_parser::QuantType::Msd);

        let w = vec![1i8; 8];
        let x = vec![1.0f32; 8];
        let mut y = vec![0.0f32; 1];
        unsafe {
            engine.forward(1, 8, w.as_ptr(), &x, &mut y);
        }
        assert!(y[0] > 0.0);
    }
}
