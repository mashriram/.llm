use crate::{ComputeSubstrate, ExecutionEngine, QuantizationOperator};
use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

// --- Extension Traits ---

/// Represents the state of the KV Cache or SSM states
pub trait AttentionCache: Send + Sync + Any {
    fn cache_type(&self) -> &str;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Abstracts attention mechanisms (PagedAttention, FlashAttention, MQA, SSM, etc.)
pub trait AttentionMechanism: Send + Sync {
    fn name(&self) -> &str;

    unsafe fn compute_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        cache: &mut dyn AttentionCache,
        layer_idx: usize,
    ) -> Vec<f32>;
}

/// Abstracts serving/communication protocols (MCP, OpenAI APIs, SSE, WebSockets, custom RPC, etc.)
pub trait InferenceProtocol: Send + Sync {
    fn protocol_id(&self) -> &str;

    fn serve(&self, addr: &str, engine: Arc<dyn ExecutionEngine>) -> std::io::Result<()>;
}

/// Abstracts model pipelines (Autoregressive decoding, Speculative decoding, Diffusion denoising, Mamba updates, etc.)
pub trait ModelPipeline: Send + Sync {
    fn pipeline_name(&self) -> &str;

    fn execute_step(
        &self,
        engine: &dyn ExecutionEngine,
        attention: &dyn AttentionMechanism,
        cache: &mut dyn AttentionCache,
        input_ids: &[u32],
    ) -> Vec<f32>;
}

// --- Dynamic Extension Registry ---

pub struct UieExtensionRegistry {
    substrates: HashMap<String, Arc<dyn ComputeSubstrate>>,
    operators: HashMap<String, Arc<dyn QuantizationOperator>>,
    attention_mechanisms: HashMap<String, Arc<dyn AttentionMechanism>>,
    protocols: HashMap<String, Arc<dyn InferenceProtocol>>,
    pipelines: HashMap<String, Arc<dyn ModelPipeline>>,
}

impl Default for UieExtensionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl UieExtensionRegistry {
    pub fn new() -> Self {
        Self {
            substrates: HashMap::new(),
            operators: HashMap::new(),
            attention_mechanisms: HashMap::new(),
            protocols: HashMap::new(),
            pipelines: HashMap::new(),
        }
    }

    pub fn register_substrate(&mut self, name: &str, sub: Arc<dyn ComputeSubstrate>) {
        self.substrates.insert(name.to_string(), sub);
    }

    pub fn get_substrate(&self, name: &str) -> Option<Arc<dyn ComputeSubstrate>> {
        self.substrates.get(name).cloned()
    }

    pub fn register_operator(&mut self, name: &str, op: Arc<dyn QuantizationOperator>) {
        self.operators.insert(name.to_string(), op);
    }

    pub fn get_operator(&self, name: &str) -> Option<Arc<dyn QuantizationOperator>> {
        self.operators.get(name).cloned()
    }

    pub fn register_attention(&mut self, name: &str, att: Arc<dyn AttentionMechanism>) {
        self.attention_mechanisms.insert(name.to_string(), att);
    }

    pub fn get_attention(&self, name: &str) -> Option<Arc<dyn AttentionMechanism>> {
        self.attention_mechanisms.get(name).cloned()
    }

    pub fn register_protocol(&mut self, name: &str, proto: Arc<dyn InferenceProtocol>) {
        self.protocols.insert(name.to_string(), proto);
    }

    pub fn get_protocol(&self, name: &str) -> Option<Arc<dyn InferenceProtocol>> {
        self.protocols.get(name).cloned()
    }

    pub fn register_pipeline(&mut self, name: &str, pipe: Arc<dyn ModelPipeline>) {
        self.pipelines.insert(name.to_string(), pipe);
    }

    pub fn get_pipeline(&self, name: &str) -> Option<Arc<dyn ModelPipeline>> {
        self.pipelines.get(name).cloned()
    }
}
