use cubecl::prelude::*;

#[cube(launch)]
pub fn rmsnorm_swiglu_kernel<F: Float>(
    input: &Array<F>,
    gamma: &Array<F>,
    gate_weight: &Array<F>,
    up_weight: &Array<F>,
    epsilon: F,
    output: &mut Array<F>,
    size: UInt,
) {
    // Shared memory for parallel reduction (sum of squares)
    let mut shared_sum = SharedMemory::<F>::new(Comptime::new(256));

    // Initialize shared memory
    shared_sum[UNIT_POS] = F::new(0.0);
    sync_units();

    // 1. Compute local sum of squares across the entire input
    let steps = (size + CUBE_DIM_X - UInt::new(1)) / CUBE_DIM_X;
    let mut local_sum_sq = F::new(0.0);
    for step in range(0, steps, Comptime::new(false)) {
        let idx = step * CUBE_DIM_X + UNIT_POS;
        if idx < size {
            let val = input[idx];
            local_sum_sq = local_sum_sq + val * val;
        }
    }
    shared_sum[UNIT_POS] = local_sum_sq;
    sync_units();

    // 2. Parallel reduction in shared memory (for block size 256)
    if UNIT_POS < UInt::new(128) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(128)];
    }
    sync_units();
    if UNIT_POS < UInt::new(64) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(64)];
    }
    sync_units();
    if UNIT_POS < UInt::new(32) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(32)];
    }
    sync_units();
    if UNIT_POS < UInt::new(16) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(16)];
    }
    sync_units();
    if UNIT_POS < UInt::new(8) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(8)];
    }
    sync_units();
    if UNIT_POS < UInt::new(4) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(4)];
    }
    sync_units();
    if UNIT_POS < UInt::new(2) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(2)];
    }
    sync_units();
    if UNIT_POS < UInt::new(1) {
        shared_sum[UNIT_POS] = shared_sum[UNIT_POS] + shared_sum[UNIT_POS + UInt::new(1)];
    }
    sync_units();

    // 3. Compute scale factor
    let total_sum_sq = shared_sum[0];
    let size_f = F::cast_from(size);
    let rms = F::sqrt(total_sum_sq / size_f + epsilon);
    let scale = F::new(1.0) / rms;

    // 4. Compute normalized inputs and apply SwiGLU gating in a single pass
    for step in range(0, steps, Comptime::new(false)) {
        let idx = step * CUBE_DIM_X + UNIT_POS;
        if idx < size {
            let x_norm = input[idx] * scale * gamma[idx];
            let gate_val = x_norm * gate_weight[idx];
            let up_val = x_norm * up_weight[idx];
            let neg_gate_val = (F::new(0.0) - F::new(1.0)) * gate_val;
            let sigmoid = F::new(1.0) / (F::new(1.0) + F::exp(neg_gate_val));
            let silu_gate = gate_val * sigmoid;
            output[idx] = silu_gate * up_val;
        }
    }
}

// Host-side launch function
pub fn launch_fused_rmsnorm_swiglu_gpu<R: Runtime>(
    device: &R::Device,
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

    let client = R::client(device);

    let input_bytes = bytemuck::cast_slice(input);
    let gamma_bytes = bytemuck::cast_slice(gamma);
    let gate_weight_bytes = bytemuck::cast_slice(gate_weight);
    let up_weight_bytes = bytemuck::cast_slice(up_weight);

    let input_buffer = client.create(input_bytes);
    let gamma_buffer = client.create(gamma_bytes);
    let gate_weight_buffer = client.create(gate_weight_bytes);
    let up_weight_buffer = client.create(up_weight_bytes);
    let output_buffer = client.create(bytemuck::cast_slice(&vec![9.9f32; size]));

    let input_arg = ArrayArg::new(&input_buffer, size);
    let gamma_arg = ArrayArg::new(&gamma_buffer, size);
    let gate_weight_arg = ArrayArg::new(&gate_weight_buffer, size);
    let up_weight_arg = ArrayArg::new(&up_weight_buffer, size);
    let output_arg = ArrayArg::new(&output_buffer, size);

    // Use fixed block size of 256 to ensure power-of-2 parallel reduction works correctly
    let block_size = 256;

    rmsnorm_swiglu_kernel::launch::<F32, R>(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new(block_size, 1, 1),
        input_arg,
        gamma_arg,
        gate_weight_arg,
        up_weight_arg,
        ScalarArg::new(epsilon),
        output_arg,
        ScalarArg::new(size as u32),
    );

    client.sync(cubecl::client::SyncType::Wait);

    let result_bytes = client.read(output_buffer.binding());
    println!(
        "result_bytes len: {}, bytes: {:?}",
        result_bytes.len(),
        result_bytes
    );
    let result_slice: &[f32] = bytemuck::cast_slice(&result_bytes);
    println!("result_slice (cast): {:?}", result_slice);
    output.copy_from_slice(&result_slice[0..size]);
}
