# UIE Extension Developer Guide

UIE (Unified Inference Engine) is designed to be highly modular. You can extend UIE with custom hardware backends, serving protocols, attention mechanisms, and execution pipelines in just a few simple steps.

---

## 1. Extension Traits Overview

All extensions are defined inside the `llm_engine::extension` module using standard Rust traits:

1. **`ComputeSubstrate`**: Add new hardware backends (e.g. Vulkan, WebGPU, TPU).
2. **`QuantizationOperator`**: Add new weight quantization types or math formats (e.g. INT4, FP4, FP8).
3. **`AttentionMechanism`**: Add custom attention algorithms (e.g. FlashAttention, MQA, SSM state updates).
4. **`InferenceProtocol`**: Add custom serving or communication channels (e.g. MCP, WebSocket streams, custom RPC).
5. **`ModelPipeline`**: Add new execution strategies (e.g. speculative decoding, diffusion denoising loops).

---

## 2. Step-by-Step Extension Guides

### A. How to Add a Custom Attention Mechanism

To create a new attention mechanism (e.g. Multi-Query Attention), implement `AttentionMechanism` and `AttentionCache`:

```rust
use llm_engine::extension::{AttentionMechanism, AttentionCache};

// 1. Define your custom cache state (stores KV tensors, SSM states, etc.)
pub struct MyMqaCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl AttentionCache for MyMqaCache {
    fn cache_type(&self) -> &str {
        "multi_query_attention_cache"
    }
    fn as_any(&self) -> &dyn std::any::Any { self }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
}

// 2. Implement the attention calculation
pub struct MultiQueryAttention;

impl AttentionMechanism for MultiQueryAttention {
    fn name(&self) -> &str {
        "multi_query_attention"
    }

    unsafe fn compute_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        cache: &mut dyn AttentionCache,
        layer_idx: usize,
    ) -> Vec<f32> {
        let mqa_cache = cache.as_any_mut().downcast_mut::<MyMqaCache>()
            .expect("Expected MyMqaCache");
        
        // Write your attention kernels here (e.g., call AVX2/CUDA SIMD helper functions)
        let mut output = vec![0.0f32; q.len()];
        // ... perform attention math ...
        output
    }
}
```

---

### B. How to Add a Custom Serving Protocol (e.g. Model Context Protocol - MCP)

Implement the `InferenceProtocol` trait to establish custom listening servers:

```rust
use llm_engine::extension::InferenceProtocol;
use llm_engine::ExecutionEngine;
use std::sync::Arc;

pub struct McpProtocol;

impl InferenceProtocol for McpProtocol {
    fn protocol_id(&self) -> &str {
        "mcp-protocol"
    }

    fn serve(
        &self,
        addr: &str,
        engine: Arc<dyn ExecutionEngine>,
    ) -> std::io::Result<()> {
        println!("Starting MCP Server on {}...", addr);
        // Spin up your listener (e.g., JSON-RPC over stdio or HTTP)
        // ...
        Ok(())
    }
}
```

---

### C. Registering Your Extensions

Once written, register your extension in the `UieExtensionRegistry` to make it accessible to the CLI and server runtime:

```rust
use llm_engine::extension::UieExtensionRegistry;
use std::sync::Arc;

fn main() {
    let mut registry = UieExtensionRegistry::new();
    
    // Register your custom modules
    registry.register_attention("mqa", Arc::new(MultiQueryAttention));
    registry.register_protocol("mcp", Arc::new(McpProtocol));
    
    // Retrieve modules dynamically at runtime
    let att = registry.get_attention("mqa").expect("MQA not registered");
    let protocol = registry.get_protocol("mcp").expect("MCP not registered");
}
```

---

## 3. Creating a Custom Plugin

For separate crate development, add `llm-engine` as a dependency in your plugin's `Cargo.toml`:

```toml
[dependencies]
llm-engine = { path = "../llm-engine" }
```

Export a constructor (e.g., `pub fn init_extension(registry: &mut UieExtensionRegistry)`) so that UIE can dynamically register your features during startup.
