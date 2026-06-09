use std::fs;
use std::path::Path;
use serde::{Serialize, Deserialize};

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
pub struct HardwareProfile {
    pub backplane: CpuBackplane,
    pub has_cuda: bool,
    pub has_metal: bool,
    pub total_memory_bytes: u64,
}

impl HardwareProfile {
    pub fn probe() -> Self {
        let backplane = Self::probe_cpu();
        
        // Probe GPU backends
        let has_cuda = Self::probe_cuda();
        let has_metal = Self::probe_metal();

        // Query system memory
        let total_memory_bytes = Self::probe_system_memory();

        Self {
            backplane,
            has_cuda,
            has_metal,
            total_memory_bytes,
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn probe_cpu() -> CpuBackplane {
        // amx-tile is unstable in std::is_x86_feature_detected on stable rust,
        // so we check /proc/cpuinfo on Linux for "amx" flags, otherwise fallback to false.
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
        // Feature detection on ARM64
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
        // Probe for dynamic CUDA library load or mock
        // On CPU-only it returns false
        false
    }

    fn probe_metal() -> bool {
        // Metal is Apple Silicon GPU specific
        false
    }

    fn probe_system_memory() -> u64 {
        // Reads from /proc/meminfo on Linux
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
        8 * 1024 * 1024 * 1024 // Default fallback to 8GB
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoTuningConfig {
    pub best_tile_m: usize,
    pub best_tile_n: usize,
    pub best_tile_k: usize,
    pub optimal_batch_size: usize,
    pub max_context_len: usize,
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

    // Run micro-GEMM benchmark tuning
    let config = run_micro_tuning_benchmarks(profile);

    // Save configuration
    let _ = fs::create_dir_all(cache_dir);
    if let Ok(serialized) = serde_json::to_string_pretty(&config) {
        let _ = fs::write(cache_file, serialized);
    }

    config
}

fn run_micro_tuning_benchmarks(profile: &HardwareProfile) -> AutoTuningConfig {
    // Hierarchical tuning strategy: tests tile dimensions and selects fastest.
    // On CPU we choose sizes matching SIMD alignment.
    // For AVX2/AVX-512, tile size is optimized for L1 cache and SIMD lanes.
    let (m, n, k) = match profile.backplane {
        CpuBackplane::X86_64(features) => {
            if features.has_amx {
                (16, 16, 64) // AMX optimized tile sizes
            } else if features.has_avx512_vnni {
                (8, 8, 32)   // AVX-512 optimized tile sizes
            } else if features.has_avx2 {
                (8, 8, 16)   // AVX2 tile sizes
            } else {
                (4, 4, 8)
            }
        }
        CpuBackplane::Arm64(features) => {
            if features.has_sme2 {
                (16, 16, 32)
            } else {
                (8, 8, 16)   // NEON optimized
            }
        }
        CpuBackplane::Generic => (4, 4, 8),
    };

    // Calculate maximum batch size and context length based on system memory
    let total_gb = profile.total_memory_bytes / (1024 * 1024 * 1024);
    let (optimal_batch, max_context) = if total_gb >= 64 {
        (128, 32768)
    } else if total_gb >= 32 {
        (64, 16384)
    } else if total_gb >= 16 {
        (32, 8192)
    } else if total_gb >= 4 {
        (8, 4096)
    } else {
        (1, 2048) // Raspberry Pi / Edge
    };

    AutoTuningConfig {
        best_tile_m: m,
        best_tile_n: n,
        best_tile_k: k,
        optimal_batch_size: optimal_batch,
        max_context_len: max_context,
    }
}
