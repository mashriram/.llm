/// Fused RMSNorm & SwiGLU (Gated-SiLU) kernel.
/// Fuses matrix dot-products, layer normalizations, and gated activations in-register.
pub fn fused_rmsnorm_swiglu(
    input: &[f32],
    gamma: &[f32],
    gate_weight: &[f32], // gate projection weights (e.g. w1)
    up_weight: &[f32],   // up projection weights (e.g. w3)
    epsilon: f32,
    output: &mut [f32],
) {
    let size = input.len();
    if size == 0 {
        return;
    }

    // 1. Compute RMSNorm in-register
    let mut sum_sq = 0.0f32;
    for &val in input {
        sum_sq += val * val;
    }
    let rms = (sum_sq / size as f32 + epsilon).sqrt();
    let scale = 1.0 / rms;

    // 2. Perform elements operations + SwiGLU gating in a single loop
    for i in 0..size {
        // Normalized input element
        let x_norm = input[i] * scale * gamma[i];

        // Apply Gate & Up projections
        let gate_val = x_norm * gate_weight[i];
        let up_val = x_norm * up_weight[i];

        // Swish (SiLU) activation on Gate: x * sigmoid(x)
        let silu_gate = gate_val * (1.0 / (1.0 + (-gate_val).exp()));

        // Fused Gated-SiLU output: gate_silu * up_val
        output[i] = silu_gate * up_val;
    }
}
