use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub mod reasoning;
pub use reasoning::ThinkingParser;

// 1. Model Context Protocol (MCP) Native System Handlers
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
}

pub struct McpHandler {
    pub registered_tools: HashMap<String, ToolDefinition>,
}

impl McpHandler {
    pub fn new() -> Self {
        Self {
            registered_tools: HashMap::new(),
        }
    }

    pub fn register_tool(&mut self, tool: ToolDefinition) {
        self.registered_tools.insert(tool.name.clone(), tool);
    }

    pub fn execute_tool(&self, name: &str, arguments: &str) -> Option<String> {
        if !self.registered_tools.contains_key(name) {
            return None;
        }

        // Mock execution of native tool (e.g. system files, DB connections)
        Some(format!(
            "{{\"status\": \"success\", \"tool\": \"{}\", \"result\": \"Executed with args: {}\"}}",
            name, arguments
        ))
    }
}

// 2. XGrammar-Style Structured Sampler
// Enforces strict JSON grammar constraints directly at token sampling time
pub struct StructuredSampler {
    pub allowed_prefixes: Vec<String>,
}

impl StructuredSampler {
    pub fn new(schema: &str) -> Self {
        // Build simple constraint trie based on schema
        // In real XGrammar, this compiles the schema JSON into a DFA state machine
        let mut allowed = Vec::new();
        if schema.contains("json") || schema.contains("object") {
            allowed.push("{".to_string());
            allowed.push("\"".to_string());
        }
        Self {
            allowed_prefixes: allowed,
        }
    }

    /// Filters next token logits, masking out tokens that violate the JSON structure.
    pub fn filter_logits(&self, next_tokens: &mut Vec<(u32, String, &mut f32)>) {
        if self.allowed_prefixes.is_empty() {
            return;
        }

        for (_, token_str, score) in next_tokens {
            let mut valid = false;
            for prefix in &self.allowed_prefixes {
                if token_str.starts_with(prefix) || prefix.starts_with(token_str.as_str()) {
                    valid = true;
                    break;
                }
            }
            if !valid {
                // Mask out this token
                **score = -f32::INFINITY;
            }
        }
    }
}

// 3. Multimodal Hash & Bypass Prefix Cache
pub struct MultimodalPrefixCache {
    cache: HashMap<String, Vec<f32>>, // maps SHA-256 hash to pre-calculated KV embeddings
}

impl MultimodalPrefixCache {
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    /// Computes SHA-256 hash of raw pixel or waveform data and checks for an encoder bypass hit
    pub fn get_or_encode<F>(&mut self, raw_data: &[u8], encoder_fn: F) -> (String, &[f32], bool)
    where
        F: FnOnce() -> Vec<f32>,
    {
        // 1. SHA-256 Hashing
        let mut hasher = Sha256::new();
        hasher.update(raw_data);
        let result = hasher.finalize();
        let hash_hex = format!("{:x}", result);

        // 2. Cache check
        if self.cache.contains_key(&hash_hex) {
            // Cache Hit: Teleports directly to LLM without running the heavy Vision/Audio encoder
            let embeddings = self.cache.get(&hash_hex).unwrap();
            (hash_hex, embeddings, true)
        } else {
            // Cache Miss: Run encoder
            let embeddings = encoder_fn();
            self.cache.insert(hash_hex.clone(), embeddings);
            let cached_ref = self.cache.get(&hash_hex).unwrap();
            (hash_hex, cached_ref, false)
        }
    }
}

// 4. Fast-dLLM Block-diffusion Caching Loop
// Block-wise approximate KV caching and confidence-aware decoding for diffusion LLMs
pub struct FastDllmBlockCache {
    pub block_kv_cache: HashMap<usize, Vec<f32>>,
}

impl FastDllmBlockCache {
    pub fn new() -> Self {
        Self {
            block_kv_cache: HashMap::new(),
        }
    }

    pub fn insert_block_kv(&mut self, block_idx: usize, kv_states: Vec<f32>) {
        self.block_kv_cache.insert(block_idx, kv_states);
    }

    /// Fetches block-wise KV state if cached, supporting bidirectional attention lookup
    pub fn lookup_block_kv(&self, block_idx: usize) -> Option<&Vec<f32>> {
        self.block_kv_cache.get(&block_idx)
    }

    /// Runs confidence-aware token decoding (decodes multiple tokens in parallel
    /// if their output confidence exceeds the given threshold)
    pub fn decode_confidence_parallel(
        &self,
        token_logits: &[f32],
        confidence_threshold: f32,
    ) -> Vec<(usize, f32)> {
        let mut parallel_commits = Vec::new();
        for (idx, &logit) in token_logits.iter().enumerate() {
            // Sigmoid confidence estimation
            let conf = 1.0 / (1.0 + (-logit).exp());
            if conf >= confidence_threshold {
                parallel_commits.push((idx, conf));
            }
        }
        parallel_commits
    }
}

// 5. Hugging Face Tokenizer Wrapper
pub struct LlmTokenizer {
    pub tokenizer: tokenizers::Tokenizer,
    pub config: serde_json::Value,
}

impl LlmTokenizer {
    pub fn load<P: AsRef<std::path::Path>>(
        tokenizer_json_path: P,
        config_json_path: P,
    ) -> std::io::Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_json_path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;

        let config_file = std::fs::File::open(config_json_path)?;
        let config: serde_json::Value = serde_json::from_reader(config_file)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;

        Ok(Self { tokenizer, config })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> std::io::Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> std::io::Result<String> {
        let decoded = self
            .tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(decoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xgrammar_sampler() {
        let sampler = StructuredSampler::new("json");
        let mut val1 = 1.0f32;
        let mut val2 = 2.0f32;
        let mut tokens = vec![
            (1, "{".to_string(), &mut val1),
            (2, "abc".to_string(), &mut val2),
        ];
        sampler.filter_logits(&mut tokens);
        assert_eq!(*tokens[0].2, 1.0);
        assert_eq!(*tokens[1].2, -f32::INFINITY);
    }

    #[test]
    fn test_mcp_handler() {
        let mut handler = McpHandler::new();
        let tool = ToolDefinition {
            name: "test_tool".to_string(),
            description: "A test tool".to_string(),
            input_schema: serde_json::json!({}),
        };
        handler.register_tool(tool);
        let res = handler.execute_tool("test_tool", "arg").unwrap();
        assert!(res.contains("test_tool"));
    }

    #[test]
    fn test_diffusion_decoder() {
        let cache = FastDllmBlockCache::new();
        let logits = vec![0.9f32, 0.1f32];
        let parallel_commits = cache.decode_confidence_parallel(&logits, 0.5f32);
        assert!(!parallel_commits.is_empty());
    }

    #[test]
    fn test_multimodal_thinking_pipeline() {
        let mut prefix_cache = MultimodalPrefixCache::new();
        let dummy_image_bytes = vec![12u8; 100];

        let (hash1, embeddings1, is_hit1) =
            prefix_cache.get_or_encode(&dummy_image_bytes, || vec![1.5f32; 10]);
        assert!(!is_hit1);
        let embeddings1_vec = embeddings1.to_vec();

        let (hash2, embeddings2, is_hit2) =
            prefix_cache.get_or_encode(&dummy_image_bytes, || vec![1.5f32; 10]);
        assert!(is_hit2);
        assert_eq!(hash1, hash2);
        assert_eq!(embeddings1_vec, embeddings2.to_vec());

        let mut parser = ThinkingParser::new();
        let chunk1 = "Understood. <thinking>Let's check the pixels ";
        let (delta1, is_thinking1) = parser.process_chunk(chunk1);
        assert!(!is_thinking1);
        assert!(delta1.contains("Understood."));

        let chunk2 = "and identify the digit. </thinking>The image is a 7.";
        let (delta2, is_thinking2) = parser.process_chunk(chunk2);
        assert!(is_thinking2);
        assert!(delta2.contains("and identify the digit."));

        assert_eq!(
            parser.thinking_buffer,
            "Let's check the pixels and identify the digit. "
        );
        assert_eq!(parser.final_buffer, "Understood. The image is a 7.");
    }

    #[test]
    fn test_sampler_empty_prefixes() {
        let sampler = StructuredSampler::new("no_matches_here");
        assert!(sampler.allowed_prefixes.is_empty());
        let mut val = 3.0f32;
        let mut tokens = vec![(0, "any".to_string(), &mut val)];
        sampler.filter_logits(&mut tokens);
        assert_eq!(*tokens[0].2, 3.0); // unchanged
    }

    #[test]
    fn test_sampler_empty_token_list() {
        let sampler = StructuredSampler::new("json");
        let mut tokens: Vec<(u32, String, &mut f32)> = vec![];
        sampler.filter_logits(&mut tokens);
        // should not panic
    }

    #[test]
    fn test_mcp_execute_unregistered() {
        let handler = McpHandler::new();
        let res = handler.execute_tool("does_not_exist", "args");
        assert!(res.is_none());
    }

    #[test]
    fn test_mcp_overwrite_tool() {
        let mut handler = McpHandler::new();
        let tool1 = ToolDefinition {
            name: "greet".into(),
            description: "first".into(),
            input_schema: serde_json::json!({}),
        };
        let tool2 = ToolDefinition {
            name: "greet".into(),
            description: "second".into(),
            input_schema: serde_json::json!({}),
        };
        handler.register_tool(tool1);
        handler.register_tool(tool2);
        let res = handler.execute_tool("greet", "").unwrap();
        assert!(res.contains("greet"));
    }

    #[test]
    fn test_multimodal_cache_empty_data() {
        let mut cache = MultimodalPrefixCache::new();
        let (hash, embeddings, hit) = cache.get_or_encode(&[], || vec![0.5f32; 3]);
        assert!(!hit);
        assert_eq!(embeddings.len(), 3);
        let (hash2, _, hit2) = cache.get_or_encode(&[], || vec![0.5f32; 3]);
        assert!(hit2);
        assert_eq!(hash, hash2);
    }

    #[test]
    fn test_dllm_cache_empty_logits() {
        let cache = FastDllmBlockCache::new();
        let result = cache.decode_confidence_parallel(&[], 0.5);
        assert!(result.is_empty());
    }

    #[test]
    fn test_dllm_cache_threshold_zero() {
        let cache = FastDllmBlockCache::new();
        let logits = vec![0.0f32, -1.0, 1.0];
        let result = cache.decode_confidence_parallel(&logits, 0.0);
        // sigmoid(0)=0.5, sigmoid(-1)=0.27, sigmoid(1)=0.73 — all >= 0.0
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_dllm_cache_threshold_above_one() {
        let cache = FastDllmBlockCache::new();
        let logits = vec![10.0f32, 0.0];
        let result = cache.decode_confidence_parallel(&logits, 1.5);
        // sigmoid saturates at 1.0, so threshold > 1.0 => empty
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_dllm_cache_lookup_nonexistent() {
        let cache = FastDllmBlockCache::new();
        let result = cache.lookup_block_kv(42);
        assert!(result.is_none());
    }

    #[test]
    fn test_dllm_cache_insert_overwrite() {
        let mut cache = FastDllmBlockCache::new();
        cache.insert_block_kv(0, vec![1.0, 2.0]);
        cache.insert_block_kv(0, vec![3.0, 4.0]);
        let kv = cache.lookup_block_kv(0).unwrap();
        assert_eq!(kv, &vec![3.0, 4.0]);
    }

    #[test]
    fn test_thinking_no_thinking() {
        let mut parser = ThinkingParser::new_with_tags(vec![], vec![], false);
        let (delta, is_thinking) = parser.process_chunk("hello world");
        assert!(!is_thinking);
        assert_eq!(delta, "hello world");
    }

    #[test]
    fn test_thinking_tag_split_across_chunks() {
        let mut parser = ThinkingParser::new_with_tags(
            vec!["<think>".into()],
            vec!["</think>".into()],
            true,
        );
        let (d1, t1) = parser.process_chunk("start <th");
        assert!(!t1);
        assert_eq!(d1, "start ");
        let (d2, t2) = parser.process_chunk("ink>hidden");
        assert!(!t2);
        // "<think>" found at start; remaining "hidden" emitted as thinking content
        assert_eq!(d2, "hidden");
        let (d3, t3) = parser.process_chunk("</think>end");
        assert!(t3);
        assert_eq!(d3, "end");
        assert_eq!(parser.final_buffer, "start end");
    }

    #[test]
    fn test_thinking_empty_chunk() {
        let mut parser = ThinkingParser::new();
        let (delta, is_t) = parser.process_chunk("");
        assert!(!is_t);
        assert_eq!(delta, "");
    }

    #[test]
    fn test_thinking_no_tags() {
        let mut parser = ThinkingParser::new();
        let (delta, is_t) = parser.process_chunk("plain text");
        assert!(!is_t);
        assert_eq!(delta, "plain text");
        assert_eq!(parser.final_buffer, "plain text");
    }
}
