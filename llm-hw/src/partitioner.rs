use crate::HardwareProfile;
use llm_parser::TensorMetadata;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeDevice {
    CPU,
    GPU,
}

#[derive(Debug, Clone)]
pub struct PartitioningPlan {
    pub allocations: HashMap<String, ComputeDevice>,
    pub vram_usage_bytes: u64,
    pub ram_usage_bytes: u64,
    pub estimated_tokens_per_sec: f32,
    pub pcie_transfer_bytes_per_step: u64,
    pub kv_cache_size_bytes: u64,
    pub rotorquant_enabled: bool,
}

pub struct ResourcePartitioner;

impl ResourcePartitioner {
    pub fn compute_partition_plan(
        profile: &HardwareProfile,
        arch: &str,
        tensors: &[TensorMetadata],
        vram_capacity_bytes: u64,
        use_rotorquant: bool,
    ) -> PartitioningPlan {
        let mut allocations = HashMap::new();
        let mut ram_usage_bytes = 0u64;

        // 1. Detect model hyperparameters from tensor shapes
        let num_layers = Self::detect_num_layers(tensors);
        let hidden_size = Self::detect_hidden_size(tensors);
        let num_heads = 8;
        let head_dim = hidden_size / num_heads;

        // 2. Calculate KV Cache Size with Rotorquant option
        // Sizing: 2 * num_layers * num_heads * head_dim * seq_len * batch_size * bytes_per_element
        let batch_size = 8;
        let seq_len = 2048;
        let bytes_per_element = if use_rotorquant {
            1 // INT8 quantization factor (or 0.5 for INT4)
        } else {
            2 // FP16 default
        };
        let kv_cache_size_bytes = 2
            * num_layers as u64
            * num_heads as u64
            * head_dim as u64
            * seq_len
            * batch_size
            * bytes_per_element;

        // 3. Subtract KV Cache from VRAM budget (KV Cache is pinned in VRAM to prevent CPU offloading)
        let weights_vram_budget = if vram_capacity_bytes > kv_cache_size_bytes {
            vram_capacity_bytes - kv_cache_size_bytes
        } else {
            0
        };

        // 4. Run Knapsack-style Allocation based on architecture
        let arch_lower = arch.to_lowercase();
        let is_moe = arch_lower.contains("moe")
            || arch_lower.contains("mixtral")
            || tensors.iter().any(|t| t.name.contains("block_sparse_moe"));
        let is_mamba = arch_lower.contains("mamba")
            || arch_lower.contains("ssm")
            || tensors.iter().any(|t| t.name.contains("ssm"));
        let is_diffusion = arch_lower.contains("diffusion")
            || arch_lower.contains("dit")
            || arch_lower.contains("unet");

        let mut current_weights_vram = 0u64;
        let mut pcie_transfer_bytes_per_step = 0u64;

        if is_moe {
            // MOE: Base layers (embedding, output, attention) go to GPU first.
            // Expert layers are partitioned.
            for tensor in tensors {
                let name = &tensor.name;
                let size = tensor.size_bytes;
                let is_expert = name.contains("expert") || name.contains("mlp");

                if !is_expert
                    && current_weights_vram + size <= weights_vram_budget
                    && profile.has_cuda
                {
                    allocations.insert(name.clone(), ComputeDevice::GPU);
                    current_weights_vram += size;
                } else if is_expert
                    && current_weights_vram + size <= weights_vram_budget
                    && profile.has_cuda
                {
                    // Fit experts as long as we have VRAM budget
                    allocations.insert(name.clone(), ComputeDevice::GPU);
                    current_weights_vram += size;
                } else {
                    allocations.insert(name.clone(), ComputeDevice::CPU);
                    ram_usage_bytes += size;
                    if is_expert {
                        // Routing activation across PCIe
                        pcie_transfer_bytes_per_step += batch_size as u64 * hidden_size as u64 * 4;
                    }
                }
            }
        } else if is_mamba {
            // Mamba: Prioritize recurrent states (e.g. ssm_state) in VRAM
            for tensor in tensors {
                let name = &tensor.name;
                let size = tensor.size_bytes;
                let is_recurrent =
                    name.contains("ssm") || name.contains("conv1d") || name.contains("state");

                if is_recurrent
                    && current_weights_vram + size <= weights_vram_budget
                    && profile.has_cuda
                {
                    allocations.insert(name.clone(), ComputeDevice::GPU);
                    current_weights_vram += size;
                } else if current_weights_vram + size <= weights_vram_budget && profile.has_cuda {
                    allocations.insert(name.clone(), ComputeDevice::GPU);
                    current_weights_vram += size;
                } else {
                    allocations.insert(name.clone(), ComputeDevice::CPU);
                    ram_usage_bytes += size;
                }
            }
        } else if is_diffusion {
            // Diffusion: Block-by-block sequential allocation
            for tensor in tensors {
                let name = &tensor.name;
                let size = tensor.size_bytes;
                if current_weights_vram + size <= weights_vram_budget && profile.has_cuda {
                    allocations.insert(name.clone(), ComputeDevice::GPU);
                    current_weights_vram += size;
                } else {
                    allocations.insert(name.clone(), ComputeDevice::CPU);
                    ram_usage_bytes += size;
                }
            }
        } else {
            // Autoregressive Attention (Transformer)
            // Partition layer-by-layer sequentially to avoid intra-layer PCIe roundtrips
            let mut layers_in_vram = 0;
            let mut layer_sizes = HashMap::new();

            for tensor in tensors {
                if let Some(layer_idx) = Self::extract_layer_index(&tensor.name) {
                    *layer_sizes.entry(layer_idx).or_insert(0u64) += tensor.size_bytes;
                }
            }

            let mut sorted_layers: Vec<_> = layer_sizes.into_iter().collect();
            sorted_layers.sort_by_key(|(idx, _)| *idx);

            let mut vram_full = false;
            let mut gpu_layers = std::collections::HashSet::new();

            for (layer_idx, size) in sorted_layers {
                if !vram_full
                    && current_weights_vram + size <= weights_vram_budget
                    && profile.has_cuda
                {
                    gpu_layers.insert(layer_idx);
                    current_weights_vram += size;
                    layers_in_vram += 1;
                } else {
                    vram_full = true;
                }
            }

            // Allocate individual tensors
            for tensor in tensors {
                let name = &tensor.name;
                let size = tensor.size_bytes;
                if let Some(layer_idx) = Self::extract_layer_index(name) {
                    if gpu_layers.contains(&layer_idx) {
                        allocations.insert(name.clone(), ComputeDevice::GPU);
                    } else {
                        allocations.insert(name.clone(), ComputeDevice::CPU);
                        ram_usage_bytes += size;
                    }
                } else {
                    // Embeddings and output projections
                    if current_weights_vram + size <= weights_vram_budget && profile.has_cuda {
                        allocations.insert(name.clone(), ComputeDevice::GPU);
                        current_weights_vram += size;
                    } else {
                        allocations.insert(name.clone(), ComputeDevice::CPU);
                        ram_usage_bytes += size;
                    }
                }
            }

            // Transfer hidden state activation between GPU and CPU once per step
            if layers_in_vram > 0 && layers_in_vram < num_layers {
                pcie_transfer_bytes_per_step = batch_size as u64 * hidden_size as u64 * 4;
            }
        }

        let mut vram_usage_bytes = current_weights_vram;
        if vram_usage_bytes > 0 {
            vram_usage_bytes += kv_cache_size_bytes;
        }

        // 5. Estimate performance (Tokens per second)
        let total_tensors = tensors.len() as f32;
        let gpu_tensors = allocations
            .values()
            .filter(|&&dev| dev == ComputeDevice::GPU)
            .count() as f32;
        let gpu_ratio = if total_tensors > 0.0 {
            gpu_tensors / total_tensors
        } else {
            0.0
        };

        // PCIe transfer delay calculation using profiled PCIe bandwidth
        let pcie_bandwidth_bytes_per_sec = profile.benchmark.pcie_copy_gb_sec * 1e9;
        let pcie_delay = pcie_transfer_bytes_per_step as f32 / pcie_bandwidth_bytes_per_sec;

        // Latency per token step based on profiled memory bandwidth and GFLOPS:
        let model_ram_gb = ram_usage_bytes as f32 / 1e9;
        let base_cpu_step_time = (model_ram_gb / profile.benchmark.decode_gb_sec).max(0.002);

        let model_vram_gb = (current_weights_vram as f32) / 1e9;
        let gpu_bandwidth = if profile.has_cuda {
            150.0f32
        } else if profile.has_metal {
            100.0f32
        } else {
            50.0f32
        };
        let base_gpu_step_time = (model_vram_gb / gpu_bandwidth).max(0.001);

        let step_time = (gpu_ratio * base_gpu_step_time)
            + ((1.0 - gpu_ratio) * base_cpu_step_time)
            + pcie_delay;
        let estimated_tokens_per_sec = if step_time > 0.0 {
            1.0f32 / step_time
        } else {
            0.0f32
        };

        PartitioningPlan {
            allocations,
            vram_usage_bytes,
            ram_usage_bytes,
            estimated_tokens_per_sec,
            pcie_transfer_bytes_per_step,
            kv_cache_size_bytes,
            rotorquant_enabled: use_rotorquant,
        }
    }

    pub(crate) fn detect_num_layers(tensors: &[TensorMetadata]) -> usize {
        let mut max_layer = 0;
        for tensor in tensors {
            if let Some(idx) = Self::extract_layer_index(&tensor.name) {
                if idx > max_layer {
                    max_layer = idx;
                }
            }
        }
        if max_layer > 0 {
            max_layer + 1
        } else {
            26
        }
    }

    pub(crate) fn detect_hidden_size(tensors: &[TensorMetadata]) -> usize {
        for tensor in tensors {
            if (tensor.name.contains("q_proj") || tensor.name.contains("per_layer_model_proj"))
                && tensor.shape.len() >= 2
            {
                return tensor.shape[1];
            }
        }
        2048 // Fallback
    }

    pub(crate) fn extract_layer_index(name: &str) -> Option<usize> {
        let parts: Vec<&str> = name.split('.').collect();
        for i in 0..parts.len() {
            if parts[i] == "layers" || parts[i] == "blk" || parts[i] == "block" {
                if i + 1 < parts.len() {
                    if let Ok(idx) = parts[i + 1].parse::<usize>() {
                        return Some(idx);
                    }
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum PeerLinkType {
    Usb3,        // 5 Gbps -> 0.625 GB/s
    UsbC,        // 10 Gbps -> 1.25 GB/s
    Thunderbolt, // 40 Gbps -> 5.0 GB/s
    GbE,         // 1 Gbps -> 0.125 GB/s
    TenGbE,      // 10 Gbps -> 1.25 GB/s
    WiFi,        // 0.5 Gbps -> 0.0625 GB/s
}

impl PeerLinkType {
    pub fn bandwidth_gb_sec(&self) -> f32 {
        match self {
            Self::Usb3 => 0.625,
            Self::UsbC => 1.25,
            Self::Thunderbolt => 5.0,
            Self::GbE => 0.125,
            Self::TenGbE => 1.25,
            Self::WiFi => 0.0625,
        }
    }

    pub fn latency_sec(&self) -> f32 {
        match self {
            Self::Usb3 => 0.002,
            Self::UsbC => 0.001,
            Self::Thunderbolt => 0.0005,
            Self::GbE => 0.001,
            Self::TenGbE => 0.0005,
            Self::WiFi => 0.010,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerNodeProfile {
    pub name: String,
    pub profile: HardwareProfile,
    pub link_type: PeerLinkType,
    pub ping_rtt_sec: f32,
    pub free_vram_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedAllocation {
    pub node_name: String,
    pub layers: std::ops::Range<usize>,
    pub run_device: ComputeDevice,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedPartitioningPlan {
    pub allocations: Vec<DistributedAllocation>,
    pub use_tensor_parallelism: bool,
    pub estimated_tokens_per_sec: f32,
}

pub struct DistributedResourcePartitioner;

impl DistributedResourcePartitioner {
    pub fn compute_plan(
        local_profile: &HardwareProfile,
        peers: &[PeerNodeProfile],
        num_layers: usize,
        _tensors: &[TensorMetadata],
    ) -> DistributedPartitioningPlan {
        let mut nodes = vec![PeerNodeProfile {
            name: "LocalNode".to_string(),
            profile: local_profile.clone(),
            link_type: PeerLinkType::Thunderbolt,
            ping_rtt_sec: 0.0,
            free_vram_bytes: if local_profile.has_cuda {
                4 * 1024 * 1024 * 1024
            } else {
                0
            },
        }];
        nodes.extend_from_slice(peers);

        let total_gpu_nodes = nodes
            .iter()
            .filter(|n| n.profile.has_cuda || n.profile.has_metal)
            .count();
        let can_tp = total_gpu_nodes == nodes.len()
            && nodes
                .iter()
                .all(|n| n.name == "LocalNode" || n.link_type.bandwidth_gb_sec() >= 5.0);

        let mut allocations = Vec::new();

        if can_tp && nodes.len() > 1 {
            for n in &nodes {
                allocations.push(DistributedAllocation {
                    node_name: n.name.clone(),
                    layers: 0..num_layers,
                    run_device: ComputeDevice::GPU,
                });
            }

            let sum_gflops: f32 = nodes
                .iter()
                .map(|n| n.profile.benchmark.prefill_gflops)
                .sum();
            let link_overhead: f32 = nodes
                .iter()
                .map(|n| n.link_type.latency_sec() + n.ping_rtt_sec)
                .max_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap_or(0.0);

            let tp_transfer_size_mb = 2.0f32;
            let min_link_bandwidth = nodes
                .iter()
                .map(|n| n.link_type.bandwidth_gb_sec())
                .min_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap_or(1.0);
            let transfer_delay = tp_transfer_size_mb / (min_link_bandwidth * 1024.0);

            let compute_step_time = (num_layers as f32 * 0.1) / sum_gflops;
            let step_time = compute_step_time + link_overhead + transfer_delay;
            let estimated_tokens_per_sec = (1.0 / step_time).max(0.1);

            DistributedPartitioningPlan {
                allocations,
                use_tensor_parallelism: true,
                estimated_tokens_per_sec,
            }
        } else {
            let total_decode_bw: f32 = nodes
                .iter()
                .map(|n| n.profile.benchmark.decode_gb_sec)
                .sum();
            let mut current_layer = 0;
            for (i, node) in nodes.iter().enumerate() {
                let share = node.profile.benchmark.decode_gb_sec / total_decode_bw;
                let mut node_layers = ((num_layers as f32 * share).round() as usize).max(1);

                if i == nodes.len() - 1 {
                    node_layers = num_layers - current_layer;
                }

                let end_layer = (current_layer + node_layers).min(num_layers);
                if current_layer < end_layer {
                    allocations.push(DistributedAllocation {
                        node_name: node.name.clone(),
                        layers: current_layer..end_layer,
                        run_device: if node.profile.has_cuda || node.profile.has_metal {
                            ComputeDevice::GPU
                        } else {
                            ComputeDevice::CPU
                        },
                    });
                    current_layer = end_layer;
                }
            }

            let mut stage_times = Vec::new();
            for alloc in &allocations {
                let node = nodes.iter().find(|n| n.name == alloc.node_name).unwrap();
                let num_alloc_layers = alloc.layers.len() as f32;
                let step_time = (num_alloc_layers * 0.1) / node.profile.benchmark.decode_gb_sec;
                stage_times.push(step_time);
            }

            let bottleneck_compute_time = stage_times
                .into_iter()
                .max_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap_or(0.01);
            let max_rtt = nodes
                .iter()
                .map(|n| n.ping_rtt_sec)
                .max_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap_or(0.0);

            let step_time = bottleneck_compute_time + (max_rtt * 0.1);
            let estimated_tokens_per_sec = (1.0 / step_time).max(0.1);

            DistributedPartitioningPlan {
                allocations,
                use_tensor_parallelism: false,
                estimated_tokens_per_sec,
            }
        }
    }
}
