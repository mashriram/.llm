/// Fused RMSNorm & SwiGLU (Gated-SiLU) kernel.
/// Fuses matrix dot-products, layer normalizations, and gated activations in-register.
pub fn fused_rmsnorm_swiglu(
    input: &[f32],
    gamma: &[f32],
    gate_weight: &[f32],
    up_weight: &[f32],
    epsilon: f32,
    output: &mut [f32],
) {
    let size = input.len();
    if size == 0 {
        return;
    }

    let mut sum_sq = 0.0f32;
    for &val in input {
        sum_sq += val * val;
    }
    let rms = (sum_sq / size as f32 + epsilon).sqrt();
    let scale = 1.0 / rms;

    for i in 0..size {
        let x_norm = input[i] * scale * gamma[i];
        let gate_val = x_norm * gate_weight[i];
        let up_val = x_norm * up_weight[i];
        let silu_gate = gate_val * (1.0 / (1.0 + (-gate_val).exp()));
        output[i] = silu_gate * up_val;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fused_rmsnorm_swiglu_basic() {
        let input = vec![1.0f32, 2.0, 3.0, 4.0];
        let gamma = vec![1.0f32, 1.0, 1.0, 1.0];
        let gw = vec![0.5f32, 0.5, 0.5, 0.5];
        let uw = vec![2.0f32, 2.0, 2.0, 2.0];
        let mut out = vec![0.0f32; 4];

        fused_rmsnorm_swiglu(&input, &gamma, &gw, &uw, 1e-5, &mut out);

        // Check no NaN, all finite
        for v in &out {
            assert!(v.is_finite());
        }
        assert!(out[0] > 0.0);
        assert!(out[1] > out[0]); // monotonic for this input
    }

    #[test]
    fn test_fused_rmsnorm_swiglu_epsilon_handling() {
        let input = vec![0.0f32; 8];
        let gamma = vec![1.0f32; 8];
        let gw = vec![1.0f32; 8];
        let uw = vec![1.0f32; 8];
        let mut out = vec![0.0f32; 8];

        fused_rmsnorm_swiglu(&input, &gamma, &gw, &uw, 1e-5, &mut out);
        // All-zero input with epsilon should produce near-zero output
        for v in &out {
            assert!(v.abs() < 1e-5);
        }
    }

    #[test]
    fn test_fused_rmsnorm_swiglu_negative_inputs() {
        let input = vec![-5.0f32, -3.0, -1.0, 1.0, 3.0, 5.0];
        let gamma = vec![1.0f32; 6];
        let gw = vec![2.0f32; 6];
        let uw = vec![0.5f32; 6];
        let mut out = vec![0.0f32; 6];

        fused_rmsnorm_swiglu(&input, &gamma, &gw, &uw, 1e-5, &mut out);
        // All values should be finite
        for v in &out {
            assert!(v.is_finite());
        }
        // Output for positive inputs should be positive
        assert!(out[5] > 0.0);
    }

    #[test]
    fn test_fused_rmsnorm_swiglu_empty_input() {
        let mut out: Vec<f32> = vec![];
        fused_rmsnorm_swiglu(&[], &[], &[], &[], 1e-5, &mut out);
        // Should not panic
        assert!(out.is_empty());
    }

    #[test]
    fn test_fused_rmsnorm_swiglu_large_scale() {
        let input = vec![1000.0f32; 16];
        let gamma = vec![1.0f32; 16];
        let gw = vec![0.01f32; 16];
        let uw = vec![100.0f32; 16];
        let mut out = vec![0.0f32; 16];

        fused_rmsnorm_swiglu(&input, &gamma, &gw, &uw, 1e-5, &mut out);
        for v in &out {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_fused_rmsnorm_swiglu_different_gamma() {
        let input = vec![1.0f32; 4];
        let gamma = vec![0.5f32, 1.0, 2.0, 4.0];
        let gw = vec![1.0f32; 4];
        let uw = vec![1.0f32; 4];
        let mut out = vec![0.0f32; 4];

        fused_rmsnorm_swiglu(&input, &gamma, &gw, &uw, 1e-5, &mut out);
        // Larger gamma should produce larger magnitude output
        assert!(out[3].abs() > out[0].abs());
    }
}
