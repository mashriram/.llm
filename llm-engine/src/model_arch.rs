/// Model-agnostic architecture registry.
///
/// All per-model behaviour (RMSNorm style, FFN activation, attention quirks,
/// rope style, etc.) is captured here.  The rest of the engine is 100% generic
/// and simply consults `ModelArch` methods — no `if is_gemma_like` sprawl.
///
/// Adding a new model family = adding a variant here + implementing the trait
/// methods. Nothing else in the engine needs to change.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    /// LLaMA / LLaMA-2 / LLaMA-3 family
    Llama,
    /// Mistral / Mixtral
    Mistral,
    /// Gemma-2
    Gemma2,
    /// Gemma-3 (uses 1+w RMSNorm)
    Gemma3,
    /// Gemma-4 / Gemma-4n  (standard w RMSNorm, QK-norm, v-norm, PLE, SWA)
    Gemma4,
    /// Phi-3 family
    Phi3,
    /// Qwen-2 / Qwen-2.5
    Qwen2,
    /// DeepSeek-V2/V3
    DeepSeek,
    /// Command-R
    CommandR,
    /// Falcon
    Falcon,
    /// Starcoder / GPTBigcode
    Starcoder,
    /// Generic fallback (best-effort)
    Unknown,
}

/// RMSNorm output scaling variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormStyle {
    /// `output = normalize(x) * weight`  (standard)
    Standard,
    /// `output = normalize(x) * (1 + weight)`  (Gemma-3 / Gemma-2)
    GemmaOffset,
}

/// FFN activation used in the gated MLP block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnActivation {
    /// SwiGLU / SiLU gating: `silu(gate) * up`
    Silu,
    /// GeGLU: `gelu(gate) * up`
    Gelu,
    /// ReLU²: `relu(gate)² * up`
    ReluSquared,
}

/// RoPE positional encoding variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Standard half-rotated (GPT-NeoX layout)
    NeoX,
    /// GPT-J interleaved layout (less common)
    GptJ,
    /// No RoPE (absolute positional embeddings)
    None,
}

/// Attention head configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionType {
    /// Standard multi-head (same Q/K/V heads)
    Mha,
    /// Multi-query (1 KV head, many Q heads)
    Mqa,
    /// Grouped-query (N KV heads, M Q heads)
    Gqa,
    /// Multi-head latent attention (DeepSeek)
    Mla,
}

/// Normalisation layer type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormType {
    /// RMSNorm (most architectures)
    RmsNorm,
    /// LayerNorm (Command-R, some older models)
    LayerNorm,
}

impl ModelArch {
    /// Detect architecture from the GGUF `general.architecture` string.
    /// This is the only place that maps strings → enum variants.
    pub fn from_gguf_arch(arch: &str) -> Self {
        match arch.to_lowercase().as_str() {
            s if s.starts_with("gemma4") || s == "gemma4" => Self::Gemma4,
            s if s.starts_with("gemma3") => Self::Gemma3,
            s if s.starts_with("gemma2") => Self::Gemma2,
            s if s.starts_with("gemma") => Self::Gemma3,
            s if s.starts_with("llama") => Self::Llama,
            s if s.starts_with("mistral") || s.starts_with("mixtral") => Self::Mistral,
            s if s.starts_with("phi3") || s.starts_with("phi-3") || s == "phi3" => Self::Phi3,
            s if s.starts_with("qwen") => Self::Qwen2,
            s if s.starts_with("deepseek") => Self::DeepSeek,
            s if s.starts_with("command-r") || s.starts_with("command_r") => Self::CommandR,
            s if s.starts_with("falcon") => Self::Falcon,
            s if s.starts_with("starcoder") || s.starts_with("gpt_bigcode") => Self::Starcoder,
            _ => Self::Unknown,
        }
    }

    pub fn rmsnorm_style(self) -> RmsNormStyle {
        match self {
            Self::Gemma2 | Self::Gemma3 => RmsNormStyle::GemmaOffset,
            _ => RmsNormStyle::Standard,
        }
    }

    pub fn ffn_activation(self) -> FfnActivation {
        match self {
            Self::Gemma2 | Self::Gemma3 | Self::Gemma4 => FfnActivation::Gelu,
            Self::Falcon => FfnActivation::ReluSquared,
            _ => FfnActivation::Silu,
        }
    }

    pub fn uses_rope(self) -> bool {
        !matches!(self, Self::Falcon | Self::Starcoder)
    }

    pub fn rope_style(self) -> RopeStyle {
        match self {
            Self::Falcon => RopeStyle::None,
            _ => RopeStyle::NeoX,
        }
    }

    pub fn scale_embeddings(self) -> bool {
        matches!(self, Self::Gemma2 | Self::Gemma3 | Self::Gemma4)
    }

    pub fn has_qk_norm(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    pub fn has_v_norm(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    pub fn has_ple(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    pub fn default_attn_softcap(self) -> Option<f32> {
        match self {
            Self::Gemma2 | Self::Gemma3 | Self::Gemma4 => Some(50.0),
            Self::CommandR => Some(50.0),
            _ => None,
        }
    }

    /// Logit softcapping applied *after* the final projection.
    /// Command-R uses ~30.0; most architectures leave this `None`.
    pub fn default_logit_softcap(self) -> Option<f32> {
        match self {
            Self::CommandR => Some(30.0),
            _ => None,
        }
    }

    pub fn has_sliding_window(self) -> bool {
        matches!(self, Self::Gemma4 | Self::Mistral)
    }

    /// Whether attn and FFN run in parallel (Falcon).
    pub fn parallel_attn_ffn(self) -> bool {
        matches!(self, Self::Falcon)
    }

    /// Normalisation layer type.
    pub fn norm_type(self) -> NormType {
        match self {
            Self::CommandR => NormType::LayerNorm,
            _ => NormType::RmsNorm,
        }
    }

    /// Whether this arch ties input + output embeddings.
    pub fn tie_word_embeddings(self) -> bool {
        matches!(self, Self::Qwen2 | Self::DeepSeek | Self::CommandR)
    }

    /// Attention head configuration.
    pub fn attention_type(self) -> AttentionType {
        match self {
            Self::Starcoder => AttentionType::Mqa,
            Self::DeepSeek => AttentionType::Mla,
            Self::Mistral | Self::Qwen2 | Self::Phi3 => AttentionType::Gqa,
            _ => AttentionType::Mha,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Llama => "LLaMA",
            Self::Mistral => "Mistral/Mixtral",
            Self::Gemma2 => "Gemma-2",
            Self::Gemma3 => "Gemma-3",
            Self::Gemma4 => "Gemma-4",
            Self::Phi3 => "Phi-3",
            Self::Qwen2 => "Qwen-2",
            Self::DeepSeek => "DeepSeek",
            Self::CommandR => "Command-R",
            Self::Falcon => "Falcon",
            Self::Starcoder => "StarCoder",
            Self::Unknown => "Unknown",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemma4_detection() {
        assert_eq!(ModelArch::from_gguf_arch("gemma4"), ModelArch::Gemma4);
        assert_eq!(ModelArch::from_gguf_arch("Gemma4"), ModelArch::Gemma4);
        assert_eq!(ModelArch::from_gguf_arch("gemma4n"), ModelArch::Gemma4);
    }

    #[test]
    fn test_gemma3_gets_offset_rmsnorm() {
        assert_eq!(ModelArch::Gemma3.rmsnorm_style(), RmsNormStyle::GemmaOffset);
        assert_eq!(ModelArch::Gemma2.rmsnorm_style(), RmsNormStyle::GemmaOffset);
    }

    #[test]
    fn test_gemma4_uses_standard_rmsnorm() {
        // Gemma-4 uses standard RMSNorm (just `w`, not `1+w`), unlike Gemma-2/3
        assert_eq!(ModelArch::Gemma4.rmsnorm_style(), RmsNormStyle::Standard);
    }

    #[test]
    fn test_llama_standard() {
        let a = ModelArch::from_gguf_arch("llama");
        assert_eq!(a.rmsnorm_style(), RmsNormStyle::Standard);
        assert_eq!(a.ffn_activation(), FfnActivation::Silu);
        assert!(!a.has_qk_norm());
        assert!(!a.has_v_norm());
        assert!(!a.scale_embeddings());
    }

    #[test]
    fn test_gemma4_full_profile() {
        let a = ModelArch::Gemma4;
        assert_eq!(a.rmsnorm_style(), RmsNormStyle::Standard); // Gemma-4 uses standard RMSNorm
        assert_eq!(a.ffn_activation(), FfnActivation::Gelu);
        assert!(a.has_qk_norm());
        assert!(a.has_v_norm());
        assert!(a.has_ple());
        assert!(a.scale_embeddings());
        assert_eq!(a.default_attn_softcap(), Some(50.0));
    }

    #[test]
    fn test_unknown_arch_safe_defaults() {
        let a = ModelArch::from_gguf_arch("some_new_model_123");
        assert_eq!(a, ModelArch::Unknown);
        assert_eq!(a.rmsnorm_style(), RmsNormStyle::Standard);
        assert_eq!(a.ffn_activation(), FfnActivation::Silu);
        assert_eq!(a.attention_type(), AttentionType::Mha);
        assert_eq!(a.norm_type(), NormType::RmsNorm);
        assert!(!a.parallel_attn_ffn());
    }

    #[test]
    fn test_mistral_has_sliding_window() {
        let a = ModelArch::Mistral;
        assert!(a.has_sliding_window());
        assert_eq!(a.attention_type(), AttentionType::Gqa);
        assert!(a.uses_rope());
        assert!(!a.has_qk_norm());
    }

    #[test]
    fn test_falcon_parallel_attn_ffn() {
        let a = ModelArch::Falcon;
        assert!(a.parallel_attn_ffn());
        assert!(!a.uses_rope());
        assert_eq!(a.ffn_activation(), FfnActivation::ReluSquared);
        assert!(!a.scale_embeddings());
    }

    #[test]
    fn test_starcoder_mqa() {
        let a = ModelArch::Starcoder;
        assert_eq!(a.attention_type(), AttentionType::Mqa);
        assert!(!a.uses_rope());
        assert_eq!(a.norm_type(), NormType::RmsNorm);
    }

    #[test]
    fn test_commandr_norm_and_softcap() {
        let a = ModelArch::CommandR;
        assert_eq!(a.norm_type(), NormType::LayerNorm);
        assert_eq!(a.default_attn_softcap(), Some(50.0));
        assert_eq!(a.default_logit_softcap(), Some(30.0));
        assert!(a.tie_word_embeddings());
    }

    #[test]
    fn test_deepseek_mla() {
        let a = ModelArch::DeepSeek;
        assert_eq!(a.attention_type(), AttentionType::Mla);
        assert!(a.tie_word_embeddings());
        assert!(!a.has_qk_norm());
    }

    #[test]
    fn test_qwen2_ties() {
        let a = ModelArch::Qwen2;
        assert!(a.tie_word_embeddings());
        assert_eq!(a.attention_type(), AttentionType::Gqa);
    }

    #[test]
    fn test_phi3_activation() {
        let a = ModelArch::Phi3;
        assert_eq!(a.ffn_activation(), FfnActivation::Silu);
        assert_eq!(a.attention_type(), AttentionType::Gqa);
    }

    #[test]
    fn test_detection_edge_cases() {
        assert_eq!(ModelArch::from_gguf_arch("mixtral"), ModelArch::Mistral);
        assert_eq!(ModelArch::from_gguf_arch("Mixtral"), ModelArch::Mistral);
        assert_eq!(ModelArch::from_gguf_arch("phi-3-mini"), ModelArch::Phi3);
        assert_eq!(ModelArch::from_gguf_arch("qwen2.5"), ModelArch::Qwen2);
        assert_eq!(ModelArch::from_gguf_arch("command-r-plus"), ModelArch::CommandR);
        assert_eq!(ModelArch::from_gguf_arch("gpt_bigcode"), ModelArch::Starcoder);
        assert_eq!(ModelArch::from_gguf_arch("falcon-7b"), ModelArch::Falcon);
        assert_eq!(ModelArch::from_gguf_arch("deepseek-v3"), ModelArch::DeepSeek);
    }
}
