pub mod cubecl_impl;
pub mod cuda;
pub mod metal;

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    fn has_integrated_wgpu_adapter() -> bool {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .any(|adapter| adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu)
    }

    #[test]
    fn test_cubecl_backends() {
        println!("Listing available WGPU adapters:");
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        for adapter in instance.enumerate_adapters(wgpu::Backends::all()) {
            println!("  - {:?}", adapter.get_info());
        }
    }

    #[test]
    fn test_cubecl_compile() {
        let x = vec![1.0f32, 2.0f32, 3.0f32];
        let gamma = vec![1.0f32, 1.0f32, 1.0f32];
        let gw = vec![0.5f32, 0.5f32, 0.5f32];
        let uw = vec![2.0f32, 2.0f32, 2.0f32];

        let mut y_cpu = vec![0.0f32; 3];
        crate::fused::fused_rmsnorm_swiglu(&x, &gamma, &gw, &uw, 1e-5, &mut y_cpu);
        println!("CPU Fused Output: {:?}", y_cpu);

        if !has_integrated_wgpu_adapter() {
            eprintln!(
                "Skipping WGPU JIT launch: no integrated GPU adapter available in this environment"
            );
            return;
        }

        let mut y = vec![0.0f32; 3];
        println!("Launching JIT fused RMSNorm+SwiGLU on WGPU device...");
        let device = cubecl::wgpu::WgpuDevice::IntegratedGpu(0);
        cubecl_impl::launch_fused_rmsnorm_swiglu_gpu::<WgpuRuntime>(
            &device, &x, &gamma, &gw, &uw, 1e-5, &mut y,
        );
        println!("GPU Fused Output: {:?}", y);
    }

    #[cube(launch)]
    pub fn dummy_kernel<F: Float>(output: &mut Array<F>, size: UInt) {
        let idx = UNIT_POS;
        if idx < size {
            output[idx] = F::new(42.0);
        }
    }

    #[test]
    fn test_dummy_kernel_execution() {
        use cubecl::prelude::{ArrayArg, CubeCount, CubeDim, ScalarArg, F32};
        if !has_integrated_wgpu_adapter() {
            eprintln!("Skipping WGPU dummy kernel launch: no integrated GPU adapter available in this environment");
            return;
        }

        println!("Launching JIT dummy kernel on WGPU device...");
        let device = cubecl::wgpu::WgpuDevice::IntegratedGpu(0);
        let client = <cubecl::wgpu::WgpuRuntime as cubecl::Runtime>::client(&device);
        let size = 3;
        let output_buffer = client.create(bytemuck::cast_slice(&vec![9.9f32; size]));
        let output_arg = ArrayArg::new(&output_buffer, size);

        dummy_kernel::launch::<F32, cubecl::wgpu::WgpuRuntime>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(256, 1, 1),
            output_arg,
            ScalarArg::new(size as u32),
        );

        client.sync(cubecl::client::SyncType::Wait);

        let result_bytes = client.read(output_buffer.binding());
        let result_slice: &[f32] = bytemuck::cast_slice(&result_bytes);
        println!("Dummy Output: {:?}", result_slice);
    }
}
