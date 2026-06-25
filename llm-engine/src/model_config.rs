use candle_core::quantized::gguf_file;
use std::collections::HashMap;
use std::io;
use std::io::Read;
use std::path::Path;

// ─── Unified model configuration ──────────────────────────────────────────

/// Holds every parameter needed to build a model forward graph,
/// extracted from either GGUF metadata or HuggingFace config.json.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Canonical architecture name (e.g. "llama", "gemma4", "qwen35")
    pub arch: String,
    // ── dimensions ──
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub rope_dimension_count: usize,  // head_dim
    pub context_length: usize,
    // ── norms ──
    pub rms_norm_eps: f64,
    pub attn_logit_softcap: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    // ── MoE ──
    pub expert_count: Option<usize>,
    pub expert_used_count: Option<usize>,
    // ── RoPE ──
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: Option<f32>,
    pub rope_scaling_type: Option<String>,
    pub rope_scaling_factor: Option<f32>,
    pub partial_rotary_factor: f32,
    // ── attention / layer type ──
    pub sliding_window: Option<usize>,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    // ── Gemma-4 specific ──
    pub ple_dim: usize,
    // ── flags ──
    pub tie_word_embeddings: bool,
    pub scale_embeddings: bool,
    pub parallel_attn_ffn: bool,
    pub norm_is_rms: bool,
    pub rmsnorm_offset: bool,         // Gemma-2/3: 1+w instead of w
    pub ffn_activation: FfnAct,
    pub position_encoding: PosEnc,
    pub rope_style: RopeStyle,
    pub attention_mqa: bool,          // MQA (1 KV head)
    pub has_qk_norm: bool,
    pub has_v_norm: bool,
    pub has_ple: bool,
    /// Layer-type pattern: "all_attention", "every_4th_attention", "all_mamba", etc.
    pub layer_pattern: LayerPattern,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnAct { Silu, Gelu, ReluSquared }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosEnc { RoPE, AliBi, None_ }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle { NeoX, GptJ, Interleaved }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerPattern {
    /// Every layer is a standard attention block
    AllAttention,
    /// Every N-th layer is attention, others are SSM
    EveryNthAttention { n: usize },
    /// All layers are SSM/Mamba
    AllMamba,
    /// Mix determined per-layer at load time (look for ssm_* tensors)
    HybridAuto,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            arch: String::new(),
            block_count: 0,
            embedding_length: 0,
            feed_forward_length: 0,
            head_count: 0,
            head_count_kv: 0,
            rope_dimension_count: 0,
            context_length: 4096,
            rms_norm_eps: 1e-6,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            expert_count: None,
            expert_used_count: None,
            rope_freq_base: 10000.0,
            rope_freq_base_swa: None,
            rope_scaling_type: None,
            rope_scaling_factor: None,
            partial_rotary_factor: 1.0,
            sliding_window: None,
            attention_bias: false,
            mlp_bias: false,
            ple_dim: 0,
            tie_word_embeddings: false,
            scale_embeddings: false,
            parallel_attn_ffn: false,
            norm_is_rms: true,
            rmsnorm_offset: false,
            ffn_activation: FfnAct::Silu,
            position_encoding: PosEnc::RoPE,
            rope_style: RopeStyle::NeoX,
            attention_mqa: false,
            has_qk_norm: false,
            has_v_norm: false,
            has_ple: false,
            layer_pattern: LayerPattern::AllAttention,
        }
    }
}

impl ModelConfig {
    // ── Extract from GGUF metadata ─────────────────────────────────────
    pub fn from_gguf<R: Read + io::Seek>(reader: &mut R) -> io::Result<Self> {
        let ct = gguf_file::Content::read(reader)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let arch = ct.metadata.get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();
        let p = |key: &str| -> Option<String> {
            Some(format!("{arch}.{key}"))
        };
        let p_ = |key: &str| -> Option<String> {
            // Try both {arch}.{key} and {key} (some GGUF files omit prefix)
            let k1 = format!("{arch}.{key}");
            let k2 = key.to_string();
            if ct.metadata.contains_key(&k1) { Some(k1) }
            else if ct.metadata.contains_key(&k2) { Some(k2) }
            else { None }
        };
        let mu = |key: &str| -> Option<usize> {
            let k = p_(key)?;
            ct.metadata.get(&k)?.to_u32().ok().map(|v| v as usize)
        };
        let mf = |key: &str| -> Option<f32> {
            let k = p_(key)?;
            ct.metadata.get(&k)?.to_f32().ok()
        };
        let mb = |key: &str| -> Option<bool> {
            let k = p_(key)?;
            ct.metadata.get(&k)?.to_bool().ok()
        };
        let ms = |key: &str| -> Option<String> {
            let k = p_(key)?;
            ct.metadata.get(&k)?.to_string().ok().cloned()
        };

        // Reload the file for tensor inspection (Content owns metadata, can't seek back)
        // Instead, we inspect tensor names from tensor_infos
        let has_ssm = ct.tensor_infos.keys().any(|k| k.contains("ssm_"));
        let has_attn_qkv = ct.tensor_infos.keys().any(|k| k.contains("attn_qkv"));
        let has_attn_q = ct.tensor_infos.keys().any(|k| k.contains("attn_q"));

        let layer_pattern = if has_ssm || has_attn_qkv {
            // Check per-layer to see if some use attention and some SSM
            let mut attn_layers = 0u64;
            let mut ssm_layers = 0u64;
            for i in 0..256 {
                // Stop when we run out of probable layer indices
                let blk_ssm = ct.tensor_infos.keys().any(|k| k.starts_with(&format!("blk.{i}")) && k.contains("ssm_"));
                let blk_attn = ct.tensor_infos.keys().any(|k| k.starts_with(&format!("blk.{i}")) && (k.contains("attn_q") || k.contains("attn_qkv")));
                if !blk_ssm && !blk_attn { break; }
                if blk_ssm { ssm_layers += 1; }
                if blk_attn { attn_layers += 1; }
            }
            if attn_layers > 0 && ssm_layers > 0 {
                LayerPattern::HybridAuto
            } else if ssm_layers > 0 {
                LayerPattern::AllMamba
            } else {
                LayerPattern::AllAttention
            }
        } else {
            LayerPattern::AllAttention
        };

        let head_count = mu("attention.head_count").unwrap_or(32);
        let head_count_kv = mu("attention.head_count_kv").unwrap_or(head_count);
        let block_count = mu("block_count").unwrap_or(32);
        let embedding_length = mu("embedding_length").unwrap_or(4096);
        let feed_forward_length = mu("feed_forward_length")
            .or_else(|| mu("feed_forward_length").or(mu("ffn_length")))
            .unwrap_or(embedding_length * 4);
        let rope_dim = mu("rope.dimension_count")
            .or_else(|| {
                // If head_dim is explicitly in metadata
                mu("attention.head_dim").map(|v| v)
            })
            .unwrap_or(embedding_length / head_count);
        let context_len = mu("context_length")
            .or_else(|| mu("max_position_embeddings"))
            .unwrap_or(4096);
        let rms_norm_e = mf("attention.layer_norm_rms_epsilon")
            .or_else(|| mf("attention.layer_norm_epsilon"))
            .unwrap_or(1e-6) as f64;
        let rope_f_base = mf("rope.freq_base").unwrap_or(10000.0);
        let rope_f_swa = mf("rope.freq_base_swa");
        let attn_softcap = mf("attention.softcap");
        let logit_softcap = mf("final_logit_softcap");
        let ple_d = mu("ple.dim").unwrap_or(0);
        let expert_cnt = mu("expert_count");
        let expert_used = mu("expert_used_count");
        let sl_window = mu("attention.sliding_window")
            .or_else(|| ms("attention.sliding_window_type").and(Some(4096)));
        let attn_bias = mb("attention.bias").unwrap_or(false);
        let mlp_b = mb("feed_forward.bias").unwrap_or(false);
        let rope_scaling_t = ms("rope.scaling.type");
        let rope_scaling_f = mf("rope.scaling.factor");
        let partial_rotary = mf("rope.partial_rotary_factor").unwrap_or(1.0);

        // Determine architecture-specific defaults
        let tie_emb = ct.metadata.contains_key("output.weight")
            || mb("tie_word_embeddings").unwrap_or(false);
        let scale_emb = arch.starts_with("gemma");
        let parallel_ffn = arch.starts_with("falcon");
        let is_rms = !arch.starts_with("command");
        let rms_offset = arch.starts_with("gemma2") || arch.starts_with("gemma3");
        let ff_act = if arch.starts_with("gemma") { FfnAct::Gelu }
            else if arch.starts_with("falcon") { FfnAct::ReluSquared }
            else { FfnAct::Silu };
        let pos_enc = if arch.starts_with("falcon") || arch.starts_with("starcoder") || arch.starts_with("gpt") {
            PosEnc::None_
        } else { PosEnc::RoPE };
        let mqa = head_count_kv == 1 && head_count > 1;
        let qk_norm = ct.tensor_infos.keys().any(|k| k.contains("attn_q_norm"));
        let v_norm = ct.tensor_infos.keys().any(|k| k.contains("attn_v_norm"));
        let has_ple = ct.tensor_infos.keys().any(|k| k.contains("per_layer_token_embd"));

        Ok(Self {
            arch,
            block_count, embedding_length, feed_forward_length,
            head_count, head_count_kv,
            rope_dimension_count: rope_dim,
            context_length: context_len,
            rms_norm_eps: rms_norm_e,
            attn_logit_softcap: attn_softcap,
            final_logit_softcap: logit_softcap,
            expert_count: expert_cnt,
            expert_used_count: expert_used,
            rope_freq_base: rope_f_base,
            rope_freq_base_swa: rope_f_swa,
            rope_scaling_type: rope_scaling_t,
            rope_scaling_factor: rope_scaling_f,
            partial_rotary_factor: partial_rotary,
            sliding_window: sl_window,
            attention_bias: attn_bias,
            mlp_bias: mlp_b,
            ple_dim: ple_d,
            tie_word_embeddings: tie_emb,
            scale_embeddings: scale_emb,
            parallel_attn_ffn: parallel_ffn,
            norm_is_rms: is_rms,
            rmsnorm_offset: rms_offset,
            ffn_activation: ff_act,
            position_encoding: pos_enc,
            rope_style: RopeStyle::NeoX,
            attention_mqa: mqa,
            has_qk_norm: qk_norm,
            has_v_norm: v_norm,
            has_ple,
            layer_pattern,
        })
    }

    // ── Extract from HF config.json ──────────────────────────────────────
    pub fn from_hf_json(path: &Path) -> io::Result<Self> {
        let data: HashMap<String, serde_json::Value> = {
            let s = std::fs::read_to_string(path)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            serde_json::from_str(&s)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        };
        let g = |key: &str| data.get(key);
        let gu = |key: &str| g(key).and_then(|v| v.as_u64()).map(|v| v as usize);
        let gf = |key: &str| g(key).and_then(|v| v.as_f64()).map(|v| v as f32);
        let gs = |key: &str| g(key).and_then(|v| v.as_str()).map(|s| s.to_string());
        let gb = |key: &str| g(key).and_then(|v| v.as_bool());

        let model_type = gs("model_type").unwrap_or_default();
        let arch = model_type.clone();
        let block_count = gu("num_hidden_layers").unwrap_or(32);
        let embedding_length = gu("hidden_size").unwrap_or(4096);
        let feed_forward_length = gu("intermediate_size")
            .or_else(|| gu("ffn_hidden_size"))
            .unwrap_or(embedding_length * 4);
        let head_count = gu("num_attention_heads").unwrap_or(32);
        let head_count_kv = gu("num_key_value_heads").unwrap_or(head_count);
        let head_dim = gu("head_dim")
            .or_else(|| gu("kv_channels"))
            .unwrap_or(embedding_length / head_count);
        let context_len = gu("max_position_embeddings")
            .or_else(|| gu("max_sequence_length"))
            .or_else(|| gu("n_positions"))
            .or_else(|| gu("seq_length"))
            .unwrap_or(4096);
        let rms_norm_e = gf("rms_norm_eps")
            .or_else(|| gf("layer_norm_epsilon"))
            .unwrap_or(1e-6) as f64;
        let rope_f_base = gf("rope_theta").unwrap_or(10000.0);
        let attn_softcap = gf("attn_logit_softcap")
            .or_else(|| gf("attention_softcap"));
        let logit_softcap = gf("final_logit_softcap");
        let expert_cnt = gu("num_local_experts");
        let expert_used = gu("num_experts_per_tok");
        let sl_window = gu("sliding_window");
        let attn_bias = gb("attention_bias").unwrap_or(false);
        let mlp_b = gb("mlp_bias").unwrap_or(false);
        let tie_emb = gb("tie_word_embeddings").unwrap_or(false);
        let scale_emb = arch.starts_with("gemma");
        let parallel_par = gb("parallel_attn_ffn").unwrap_or(false);
        let is_rms = true;
        let rms_offset = arch.starts_with("gemma2") || arch.starts_with("gemma3");
        let ff_act_s = gs("hidden_act").unwrap_or_default();
        let ff_act = match ff_act_s.as_str() {
            "silu" | "swish" => FfnAct::Silu,
            "gelu" | "gelu_pytorch_tanh" => FfnAct::Gelu,
            "relu2" | "relu_squared" => FfnAct::ReluSquared,
            _ if arch.starts_with("gemma") => FfnAct::Gelu,
            _ => FfnAct::Silu,
        };
        let pos_enc = if arch.starts_with("falcon") || arch.starts_with("starcoder") || arch.starts_with("gpt") {
            PosEnc::None_
        } else { PosEnc::RoPE };
        let mqa = head_count_kv == 1 && head_count > 1;
        let rope_scaling_t = gs("rope_scaling")
            .or_else(|| {
                g("rope_scaling").and_then(|v| v.get("type"))
                    .and_then(|v| v.as_str().map(|s| s.to_string()))
            });
        let rope_scaling_f = gf("rope_scaling_factor")
            .or_else(|| {
                g("rope_scaling").and_then(|v| v.get("factor"))
                    .and_then(|v| v.as_f64().map(|v| v as f32))
            });
        let partial_rotary = gf("partial_rotary_factor").unwrap_or(1.0);
        let has_ssm = data.keys().any(|k| k.contains("ssm") || k.contains("mamba"));
        let layer_pattern = if model_type.contains("mamba") || model_type.contains("jamba") || has_ssm {
            LayerPattern::HybridAuto
        } else {
            LayerPattern::AllAttention
        };

        Ok(Self {
            arch, block_count, embedding_length, feed_forward_length,
            head_count, head_count_kv,
            rope_dimension_count: head_dim,
            context_length: context_len,
            rms_norm_eps: rms_norm_e,
            attn_logit_softcap: attn_softcap,
            final_logit_softcap: logit_softcap,
            expert_count: expert_cnt,
            expert_used_count: expert_used,
            rope_freq_base: rope_f_base,
            rope_freq_base_swa: None,
            rope_scaling_type: rope_scaling_t,
            rope_scaling_factor: rope_scaling_f,
            partial_rotary_factor: partial_rotary,
            sliding_window: sl_window,
            attention_bias: attn_bias,
            mlp_bias: mlp_b,
            ple_dim: 0,
            tie_word_embeddings: tie_emb,
            scale_embeddings: scale_emb,
            parallel_attn_ffn: parallel_par,
            norm_is_rms: is_rms,
            rmsnorm_offset: rms_offset,
            ffn_activation: ff_act,
            position_encoding: pos_enc,
            rope_style: RopeStyle::NeoX,
            attention_mqa: mqa,
            has_qk_norm: false,
            has_v_norm: false,
            has_ple: false,
            layer_pattern,
        })
    }

    pub fn has_experts(&self) -> bool {
        self.expert_count.unwrap_or(0) > 0
    }
    pub fn n_head_groups(&self) -> usize {
        if self.attention_mqa { 1 }
        else if self.head_count_kv > 0 { self.head_count / self.head_count_kv }
        else { 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_fallbacks() {
        let c = ModelConfig::default();
        assert_eq!(c.arch, "");
        assert_eq!(c.block_count, 0);
        assert_eq!(c.ffn_activation, FfnAct::Silu);
        assert_eq!(c.position_encoding, PosEnc::RoPE);
    }

    #[test]
    fn test_gguf_like_defaults() {
        // Simulate the kind of config a GGUF produces (unit test on logic)
        let c = ModelConfig {
            arch: "llama".into(),
            block_count: 32,
            embedding_length: 4096,
            ..Default::default()
        };
        assert_eq!(c.arch, "llama");
        assert_eq!(c.n_head_groups(), 1);
    }

    #[test]
    fn test_gemma_defaults() {
        let c = ModelConfig {
            arch: "gemma4".into(),
            scale_embeddings: true,
            ffn_activation: FfnAct::Gelu,
            has_qk_norm: true,
            has_v_norm: true,
            has_ple: true,
            ..Default::default()
        };
        assert!(c.scale_embeddings);
        assert_eq!(c.ffn_activation, FfnAct::Gelu);
    }

    #[test]
    fn test_mqa_detection() {
        let c = ModelConfig { head_count: 32, head_count_kv: 1, ..Default::default() };
        assert!(c.attention_mqa);
        assert_eq!(c.n_head_groups(), 1);
    }

    #[test]
    fn test_gqa_groups() {
        let c = ModelConfig { head_count: 32, head_count_kv: 8, ..Default::default() };
        assert!(!c.attention_mqa);
        assert_eq!(c.n_head_groups(), 4);
    }
}
