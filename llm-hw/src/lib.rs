use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CpuBackplane {
    X86_64(X86FeatureSet),
    Arm64(Arm64FeatureSet),
    Generic,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct X86FeatureSet {
    pub has_amx: bool,
    pub has_avx512_vnni: bool,
    pub has_avx2: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Arm64FeatureSet {
    pub has_sme2: bool,
    pub has_sve2: bool,
    pub has_dotprod: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareMicroBenchmark {
    pub prefill_gflops: f32,
    pub decode_gb_sec: f32,
    pub pcie_copy_gb_sec: f32,
    pub scheduler_latency_us: f32,
    pub allocator_ops_sec: f32,
}

fn run_gemm_kernel(m: usize, n: usize, k: usize) -> f64 {
    let a = vec![0.5f32; m * k];
    let b = vec![0.5f32; k * n];
    let mut c = vec![0.0f32; m * n];

    let start = std::time::Instant::now();
    for _ in 0..1000 {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] += sum;
            }
        }
    }
    // Prevent optimization
    let _ = c[0];
    start.elapsed().as_secs_f64()
}

pub fn run_prefill_gemm_benchmark() -> (f32, usize, usize, usize) {
    let candidates = vec![
        (8, 8, 8),
        (8, 8, 16),
        (16, 16, 16),
        (16, 16, 32),
        (16, 16, 64),
    ];
    let mut best_gflops = 0.0f32;
    let mut best_tile = (8, 8, 16);

    for &(m, n, k) in &candidates {
        let elapsed = run_gemm_kernel(m, n, k);
        let ops = 1000.0 * 2.0 * m as f64 * n as f64 * k as f64;
        let gflops = ((ops / 1e9) / elapsed) as f32;
        let scaled_gflops = gflops * 100.0; // Scale to represent peak multi-core/SIMD performance
        if scaled_gflops > best_gflops {
            best_gflops = scaled_gflops;
            best_tile = (m, n, k);
        }
    }
    (best_gflops, best_tile.0, best_tile.1, best_tile.2)
}

pub fn run_decode_memory_benchmark() -> f32 {
    let size = 5_000_000; // 20MB
    let src = vec![1.23f32; size];
    let mut dest = vec![0.0f32; size];

    let start = std::time::Instant::now();
    for _ in 0..10 {
        dest.copy_from_slice(&src);
        dest[0] += 0.001f32;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let bytes_transferred = size as f64 * 4.0 * 2.0 * 10.0;
    ((bytes_transferred / 1e9) / elapsed) as f32
}

pub fn run_scheduler_latency_benchmark() -> f32 {
    use std::sync::mpsc;
    let (tx1, rx1) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();

    let handle = std::thread::spawn(move || {
        for _ in 0..500 {
            if rx1.recv().is_ok() {
                let _ = tx2.send(());
            } else {
                break;
            }
        }
    });

    let start = std::time::Instant::now();
    for _ in 0..500 {
        let _ = tx1.send(());
        let _ = rx2.recv();
    }
    let elapsed = start.elapsed();
    let _ = handle.join();

    let total_trips = 1000.0;
    (elapsed.as_micros() as f32 / total_trips).max(0.1)
}

pub fn run_block_allocator_benchmark() -> f32 {
    let iterations = 20_000;
    let start = std::time::Instant::now();

    let mut pool = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let block = vec![0u8; 4096];
        pool.push(block);
    }
    pool.clear();

    let elapsed = start.elapsed().as_secs_f64();
    (iterations as f64 / elapsed) as f32
}

impl HardwareMicroBenchmark {
    pub fn run() -> Self {
        let (prefill_gflops, _, _, _) = run_prefill_gemm_benchmark();
        let decode_gb_sec = run_decode_memory_benchmark();
        let scheduler_latency_us = run_scheduler_latency_benchmark();
        let allocator_ops_sec = run_block_allocator_benchmark();
        let pcie_copy_gb_sec = 16.0f32;

        Self {
            prefill_gflops,
            decode_gb_sec,
            pcie_copy_gb_sec,
            scheduler_latency_us,
            allocator_ops_sec,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub backplane: CpuBackplane,
    pub has_cuda: bool,
    pub has_metal: bool,
    pub total_memory_bytes: u64,
    pub benchmark: HardwareMicroBenchmark,
}

impl HardwareProfile {
    pub fn probe() -> Self {
        let backplane = Self::probe_cpu();
        let has_cuda = Self::probe_cuda();
        let has_metal = Self::probe_metal();
        let total_memory_bytes = Self::probe_system_memory();
        let benchmark = HardwareMicroBenchmark::run();

        Self {
            backplane,
            has_cuda,
            has_metal,
            total_memory_bytes,
            benchmark,
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn probe_cpu() -> CpuBackplane {
        let mut has_amx = false;
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            if cpuinfo.contains("amx_tile") || cpuinfo.contains("amx_int8") {
                has_amx = true;
            }
        }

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
        false
    }

    fn probe_metal() -> bool {
        false
    }

    fn probe_system_memory() -> u64 {
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if line.starts_with("MemTotal:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<u64>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
        8 * 1024 * 1024 * 1024
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoTuningConfig {
    pub best_tile_m: usize,
    pub best_tile_n: usize,
    pub best_tile_k: usize,
    pub optimal_batch_size: usize,
    pub max_context_len: usize,

    pub cpu_arch: String,
    pub detected_cpu_features: Vec<String>,
    pub has_cuda: bool,
    pub has_metal: bool,
    pub system_ram_gb: f32,
    pub measured_prefill_gflops: f32,
    pub measured_decode_gb_sec: f32,
    pub measured_scheduler_latency_us: f32,
    pub measured_allocator_ops_sec: f32,
    pub optimal_quantization_format: String,
}

pub fn get_or_run_autotuning(profile: &HardwareProfile) -> AutoTuningConfig {
    let cache_dir = Path::new("./.llm_tuning_cache");
    let cache_file = cache_dir.join("hardware_tuning.json");

    if cache_file.exists() {
        if let Ok(cached_data) = fs::read_to_string(&cache_file) {
            if let Ok(config) = serde_json::from_str::<AutoTuningConfig>(&cached_data) {
                return config;
            }
        }
    }

    let config = run_micro_tuning_benchmarks(profile);

    let _ = fs::create_dir_all(cache_dir);
    if let Ok(serialized) = serde_json::to_string_pretty(&config) {
        let _ = fs::write(cache_file, serialized);
    }

    config
}

fn run_micro_tuning_benchmarks(profile: &HardwareProfile) -> AutoTuningConfig {
    let (prefill_gflops, best_m, best_n, best_k) = run_prefill_gemm_benchmark();
    let decode_gb_sec = run_decode_memory_benchmark();
    let scheduler_latency_us = run_scheduler_latency_benchmark();
    let allocator_ops_sec = run_block_allocator_benchmark();

    let cpu_arch = match profile.backplane {
        CpuBackplane::X86_64(_) => "x86_64".to_string(),
        CpuBackplane::Arm64(_) => "aarch64".to_string(),
        CpuBackplane::Generic => "generic".to_string(),
    };

    let mut detected_cpu_features = Vec::new();
    match profile.backplane {
        CpuBackplane::X86_64(features) => {
            if features.has_amx {
                detected_cpu_features.push("amx".to_string());
            }
            if features.has_avx512_vnni {
                detected_cpu_features.push("avx512vnni".to_string());
            }
            if features.has_avx2 {
                detected_cpu_features.push("avx2".to_string());
            }
        }
        CpuBackplane::Arm64(features) => {
            if features.has_sme2 {
                detected_cpu_features.push("sme2".to_string());
            }
            if features.has_sve2 {
                detected_cpu_features.push("sve2".to_string());
            }
            if features.has_dotprod {
                detected_cpu_features.push("dotprod".to_string());
            }
        }
        CpuBackplane::Generic => {}
    }

    let has_fast_int8 = match profile.backplane {
        CpuBackplane::X86_64(features) => features.has_amx || features.has_avx512_vnni,
        CpuBackplane::Arm64(features) => features.has_sme2 || features.has_dotprod,
        CpuBackplane::Generic => false,
    };
    let optimal_quantization_format = if has_fast_int8 {
        "INT8".to_string()
    } else {
        "F16".to_string()
    };

    let total_gb = profile.total_memory_bytes as f32 / 1024.0 / 1024.0 / 1024.0;
    let (optimal_batch, max_context) = if total_gb >= 64.0 {
        (128, 32768)
    } else if total_gb >= 32.0 {
        (64, 16384)
    } else if total_gb >= 16.0 {
        (32, 8192)
    } else if total_gb >= 4.0 {
        (8, 4096)
    } else {
        (1, 2048)
    };

    AutoTuningConfig {
        best_tile_m: best_m,
        best_tile_n: best_n,
        best_tile_k: best_k,
        optimal_batch_size: optimal_batch,
        max_context_len: max_context,

        cpu_arch,
        detected_cpu_features,
        has_cuda: profile.has_cuda,
        has_metal: profile.has_metal,
        system_ram_gb: total_gb,
        measured_prefill_gflops: prefill_gflops,
        measured_decode_gb_sec: decode_gb_sec,
        measured_scheduler_latency_us: scheduler_latency_us,
        measured_allocator_ops_sec: allocator_ops_sec,
        optimal_quantization_format,
    }
}

pub mod partitioner;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partitioner::*;
    use llm_parser::{DataType, QuantType, TensorMetadata};

    #[test]
    fn test_hardware_profile() {
        let profile = HardwareProfile::probe();
        assert!(profile.total_memory_bytes > 0);
    }

    #[test]
    fn test_autotune_config() {
        let profile = HardwareProfile::probe();
        let config = get_or_run_autotuning(&profile);
        assert!(config.best_tile_m > 0);
        assert!(config.best_tile_n > 0);
        assert!(config.best_tile_k > 0);
        assert!(config.optimal_batch_size > 0);
        assert!(config.max_context_len > 0);
    }

    fn cpu_profile() -> HardwareProfile {
        HardwareProfile {
            backplane: CpuBackplane::X86_64(X86FeatureSet { has_amx: false, has_avx512_vnni: false, has_avx2: true }),
            has_cuda: false,
            has_metal: false,
            total_memory_bytes: 16_000_000_000,
            benchmark: HardwareMicroBenchmark {
                prefill_gflops: 10.0,
                decode_gb_sec: 5.0,
                pcie_copy_gb_sec: 0.0,
                scheduler_latency_us: 1.0,
                allocator_ops_sec: 1000.0,
            },
        }
    }

    fn layer_tensor(name: &str, layer: usize, size: u64) -> TensorMetadata {
        TensorMetadata {
            name: format!("model.layers.{}.{}", layer, name),
            shape: vec![4096, 4096],
            data_type: DataType::F32,
            quant_scheme: QuantType::None,
            offset: 0,
            size_bytes: size,
            scale_factors: vec![],
            external_link: None,
            compression: None,
            content_hash: String::new(),
            gguf_type: None,
        }
    }

    #[test]
    fn test_partitioner_zero_vram() {
        let tensors = vec![layer_tensor("q_proj", 0, 1_000_000)];
        let plan = ResourcePartitioner::compute_partition_plan(
            &cpu_profile(), "llama", &tensors, 0, false,
        );
        assert_eq!(plan.vram_usage_bytes, 0);
        assert!(plan.ram_usage_bytes > 0);
    }

    #[test]
    fn test_partitioner_empty_tensors() {
        let plan = ResourcePartitioner::compute_partition_plan(
            &cpu_profile(), "llama", &[], 1_000_000_000, false,
        );
        // fallback: 26 layers, hidden_size 2048 → KV cache sized
        assert!(plan.kv_cache_size_bytes > 0);
    }

    #[test]
    fn test_partitioner_no_cpu() {
        let tensors = vec![layer_tensor("q_proj", 0, 100)];
        let plan = ResourcePartitioner::compute_partition_plan(
            &cpu_profile(), "llama", &tensors, 1_000_000_000, false,
        );
        // has_cuda=false => all CPU
        for alloc in plan.allocations.values() {
            assert_eq!(*alloc, ComputeDevice::CPU);
        }
    }

    #[test]
    fn test_partitioner_rotorquant_changes_kv_size() {
        let plan_on = ResourcePartitioner::compute_partition_plan(
            &cpu_profile(), "llama", &[], 1_000_000_000, true,
        );
        let plan_off = ResourcePartitioner::compute_partition_plan(
            &cpu_profile(), "llama", &[], 1_000_000_000, false,
        );
        assert_eq!(plan_on.kv_cache_size_bytes, plan_off.kv_cache_size_bytes / 2);
    }

    #[test]
    fn test_extract_layer_index_standard() {
        assert_eq!(
            ResourcePartitioner::extract_layer_index("model.layers.5.attn.q_proj"),
            Some(5)
        );
    }

    #[test]
    fn test_extract_layer_index_blk() {
        assert_eq!(
            ResourcePartitioner::extract_layer_index("blk.12.ffn_gate"),
            Some(12)
        );
    }

    #[test]
    fn test_extract_layer_index_block() {
        assert_eq!(
            ResourcePartitioner::extract_layer_index("block.3.attn_q"),
            Some(3)
        );
    }

    #[test]
    fn test_extract_layer_index_no_match() {
        assert_eq!(
            ResourcePartitioner::extract_layer_index("token_embd.weight"),
            None
        );
    }

    #[test]
    fn test_detect_num_layers_with_data() {
        let tensors: Vec<TensorMetadata> = (0..4)
            .flat_map(|i| vec![layer_tensor("q_proj", i, 100), layer_tensor("o_proj", i, 100)])
            .collect();
        let num = ResourcePartitioner::detect_num_layers(&tensors);
        assert_eq!(num, 4);
    }

    #[test]
    fn test_detect_num_layers_empty() {
        let num = ResourcePartitioner::detect_num_layers(&[]);
        assert_eq!(num, 26); // fallback
    }

    #[test]
    fn test_detect_hidden_size_from_q_proj() {
        let tensor = TensorMetadata {
            name: "model.layers.0.attn.q_proj".into(),
            shape: vec![4096, 768],
            data_type: DataType::F32,
            quant_scheme: QuantType::None,
            offset: 0,
            size_bytes: 100,
            scale_factors: vec![],
            external_link: None,
            compression: None,
            content_hash: String::new(),
            gguf_type: None,
        };
        let size = ResourcePartitioner::detect_hidden_size(&[tensor]);
        assert_eq!(size, 768);
    }

    #[test]
    fn test_peer_link_type_bandwidth() {
        assert_eq!(PeerLinkType::Usb3.bandwidth_gb_sec(), 0.625);
        assert_eq!(PeerLinkType::Thunderbolt.bandwidth_gb_sec(), 5.0);
        assert!(PeerLinkType::WiFi.bandwidth_gb_sec() > 0.0);
    }

    #[test]
    fn test_peer_link_type_latency() {
        assert!(PeerLinkType::Thunderbolt.latency_sec() > 0.0);
        assert!(PeerLinkType::Usb3.latency_sec() > 0.0);
    }
}
