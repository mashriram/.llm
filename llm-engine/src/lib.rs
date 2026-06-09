use llm_kernels::KernelDispatcher;

pub struct MsdEngine {
    pub dispatcher: KernelDispatcher,
}

impl MsdEngine {
    pub fn new(dispatcher: KernelDispatcher) -> Self {
        Self { dispatcher }
    }

    /// Evaluates y = W * x using Multi-Scale Dequantization (MSD).
    /// x is the incoming high-precision activation vector (BF16/F32) of size k.
    /// W is the resident quantized weight matrix of shape (m x k) - stored as i8.
    /// y is the output accumulated float vector of size m.
    pub unsafe fn forward_msd(
        &self,
        m: usize,
        k: usize,
        w: *const i8,
        x: &[f32],
        y: &mut [f32],
    ) {
        let mut x_1 = vec![0i8; k];
        let mut x_2 = vec![0i8; k];

        // 1. Dynamic Vector Activation Decomposition
        // Compute max absolute value for primary scale alpha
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
        // Let's allocate intermediate signed INT32 accumulation tiles in memory (re-used register blocks)
        let mut out_1 = vec![0i32; m];
        let mut out_2 = vec![0i32; m];

        // Pass 1: W * x_1 (weights are m x k, input x_1 is k x 1, output is m x 1)
        self.dispatcher.gemm_int8(
            m,
            1, // n = 1 vector multiply
            k,
            w,
            x_1.as_ptr(),
            out_1.as_mut_ptr(),
        );

        // Pass 2: W * x_2 (the weight tile remains resident in cache / register space!)
        self.dispatcher.gemm_int8(
            m,
            1,
            k,
            w,
            x_2.as_ptr(),
            out_2.as_mut_ptr(),
        );

        // 3. Register Scaling Fusion: y = alpha * out_1 + beta * out_2
        for i in 0..m {
            y[i] = (alpha * out_1[i] as f32) + (beta * out_2[i] as f32);
        }
    }
}
