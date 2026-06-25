use std::fs;
use std::path::{Path, PathBuf};

pub struct ThinkingParser {
    pub is_thinking: bool,
    pub thinking_buffer: String,
    pub final_buffer: String,
    pub start_tags: Vec<String>,
    pub end_tags: Vec<String>,
    pub has_thinking: bool,
    pending: String,
}

impl ThinkingParser {
    pub fn new() -> Self {
        Self {
            is_thinking: false,
            thinking_buffer: String::new(),
            final_buffer: String::new(),
            start_tags: vec![
                "<thinking>".to_string(),
                "<thought>".to_string(),
                "<|think|>".to_string(),
                "<|channel>thought".to_string(),
            ],
            end_tags: vec![
                "</thinking>".to_string(),
                "</thought>".to_string(),
                "</|think|>".to_string(),
                "<channel|>".to_string(),
                "<turn|>".to_string(),
            ],
            has_thinking: true,
            pending: String::new(),
        }
    }

    pub fn new_with_tags(
        start_tags: Vec<String>,
        end_tags: Vec<String>,
        has_thinking: bool,
    ) -> Self {
        Self {
            is_thinking: false,
            thinking_buffer: String::new(),
            final_buffer: String::new(),
            start_tags,
            end_tags,
            has_thinking,
            pending: String::new(),
        }
    }

    /// Detect thinking tags by inspecting the model's directory or the model shelf.
    pub fn detect_from_model_path(model_path: &str) -> Self {
        let path = Path::new(model_path);
        let parent_dir = path.parent().unwrap_or_else(|| Path::new("."));

        let mut resolved = None;
        let mut candidates = vec![parent_dir.to_path_buf()];

        // Add subdirectories in parent folder (e.g. gemma-4-E2B-it)
        if let Ok(entries) = fs::read_dir(parent_dir) {
            for entry in entries.flatten() {
                if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    candidates.push(entry.path());
                }
            }
        }

        // Add model shelf directories
        candidates.push(PathBuf::from("./shelf/tokenizers/gemma-4"));
        candidates.push(PathBuf::from("../shelf/tokenizers/gemma-4"));

        for cand in &candidates {
            // ── Check jinja FIRST: it is the authoritative source for conditional logic.
            // If the jinja template gates thinking behind `enable_thinking is defined`,
            // the model does NOT produce thinking tokens in standard inference.
            let jinja_path = cand.join("chat_template.jinja");
            if jinja_path.exists() {
                if let Some(tags) = Self::detect_from_chat_template(&jinja_path) {
                    resolved = Some(tags);
                    break;
                } else {
                    // jinja exists but returned None → thinking is gated / disabled
                    resolved = None;
                    let mut found_jinja = true;
                    // still need to set found_any_config below, so record and break
                    let _ = found_jinja;
                    // Explicitly mark as no-thinking and stop searching
                    return Self::new_with_tags(Vec::new(), Vec::new(), false);
                }
            }
            // Fall back to tokenizer_config only when no jinja is present
            let config_path = cand.join("tokenizer_config.json");
            if config_path.exists() {
                if let Some(tags) = Self::detect_from_tokenizer_config(&config_path) {
                    resolved = Some(tags);
                    break;
                }
            }
        }

        if let Some((start_tags, end_tags)) = resolved {
            Self::new_with_tags(start_tags, end_tags, true)
        } else {
            // If we find tokenizer files but they have absolutely no thinking markers,
            // then the model does not support thinking.
            let mut found_any_config = false;
            for cand in &candidates {
                if cand.join("tokenizer_config.json").exists()
                    || cand.join("chat_template.jinja").exists()
                {
                    found_any_config = true;
                    break;
                }
            }

            if found_any_config {
                Self::new_with_tags(Vec::new(), Vec::new(), false)
            } else {
                Self::new()
            }
        }
    }

    pub fn detect_from_tokenizer_config(config_path: &Path) -> Option<(Vec<String>, Vec<String>)> {
        if let Ok(content) = fs::read_to_string(config_path) {
            if content.contains("enable_thinking") {
                return None;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                let mut start_tags = Vec::new();
                let mut end_tags = Vec::new();

                if let Some(t_tok) = val.get("think_token").and_then(|v| v.as_str()) {
                    start_tags.push(t_tok.to_string());
                }

                if let Some(schema) = val.get("response_schema") {
                    if let Some(regex_str) = schema.get("x-regex").and_then(|v| v.as_str()) {
                        if regex_str.contains("<\\|channel\\>thought")
                            || regex_str.contains("<|channel>thought")
                        {
                            start_tags.push("<|channel>thought".to_string());
                            end_tags.push("<channel|>".to_string());
                        }
                    }
                }

                if let Some(template) = val.get("chat_template").and_then(|v| v.as_str()) {
                    if template.contains("<|think|>") {
                        start_tags.push("<|think|>".to_string());
                    }
                    if template.contains("<|thought|>") {
                        start_tags.push("<|thought|>".to_string());
                    }
                    if template.contains("<thinking>") {
                        start_tags.push("<thinking>".to_string());
                        end_tags.push("</thinking>".to_string());
                    }
                }

                if !start_tags.is_empty() {
                    if end_tags.is_empty() {
                        for start in &start_tags {
                            if start.contains("<|") {
                                end_tags.push("<channel|>".to_string());
                                end_tags.push("<turn|>".to_string());
                                end_tags.push(start.replace("<|", "</|"));
                            } else {
                                end_tags.push(start.replace("<", "</"));
                            }
                        }
                    }
                    return Some((start_tags, end_tags));
                }
            }
        }
        None
    }

    pub fn detect_from_chat_template(jinja_path: &Path) -> Option<(Vec<String>, Vec<String>)> {
        if let Ok(content) = fs::read_to_string(jinja_path) {
            if content.contains("enable_thinking") {
                return None;
            }
            let mut start_tags = Vec::new();
            let mut end_tags = Vec::new();

            if content.contains("<|think|>") {
                start_tags.push("<|think|>".to_string());
            }
            if content.contains("<|thought|>") {
                start_tags.push("<|thought|>".to_string());
            }
            if content.contains("<|channel>thought") {
                start_tags.push("<|channel>thought".to_string());
                end_tags.push("<channel|>".to_string());
            }
            if content.contains("<thinking>") {
                start_tags.push("<thinking>".to_string());
                end_tags.push("</thinking>".to_string());
            }

            if !start_tags.is_empty() {
                if end_tags.is_empty() {
                    for start in &start_tags {
                        if start.contains("<|") {
                            end_tags.push("<channel|>".to_string());
                            end_tags.push("<turn|>".to_string());
                            end_tags.push(start.replace("<|", "</|"));
                        } else {
                            end_tags.push(start.replace("<", "</"));
                        }
                    }
                }
                return Some((start_tags, end_tags));
            }
        }
        None
    }

    /// Process a streaming text chunk. Returns the parsed content delta and whether it belongs to the thinking process.
    pub fn process_chunk(&mut self, chunk: &str) -> (String, bool) {
        if !self.has_thinking {
            return (chunk.to_string(), false);
        }

        self.pending.push_str(chunk);
        let mut result = String::new();
        let was_thinking = self.is_thinking;

        loop {
            if !self.is_thinking {
                let mut tag_opt = None;
                for tag in &self.start_tags {
                    if let Some(pos) = self.pending.find(tag) {
                        tag_opt = Some((pos, tag.len(), tag.clone()));
                        break;
                    }
                }

                if let Some((pos, len, _tag)) = tag_opt {
                    let before = self.pending[..pos].to_string();
                    result.push_str(&before);
                    self.final_buffer.push_str(&before);
                    self.is_thinking = true;
                    self.pending = self.pending[pos + len..].to_string();
                } else {
                    let mut cut_off = self.pending.len();
                    for tag in &self.start_tags {
                        for i in 1..tag.len() {
                            let suffix = &tag[..i];
                            if self.pending.ends_with(suffix) {
                                cut_off = cut_off.min(self.pending.len() - suffix.len());
                            }
                        }
                    }
                    let safe_to_emit = self.pending[..cut_off].to_string();
                    result.push_str(&safe_to_emit);
                    self.final_buffer.push_str(&safe_to_emit);
                    self.pending = self.pending[cut_off..].to_string();
                    break;
                }
            } else {
                let mut tag_opt = None;
                for tag in &self.end_tags {
                    if let Some(pos) = self.pending.find(tag) {
                        tag_opt = Some((pos, tag.len(), tag.clone()));
                        break;
                    }
                }

                if let Some((pos, len, _tag)) = tag_opt {
                    let inside = self.pending[..pos].to_string();
                    result.push_str(&inside);
                    self.thinking_buffer.push_str(&inside);
                    self.is_thinking = false;
                    self.pending = self.pending[pos + len..].to_string();
                } else {
                    let mut cut_off = self.pending.len();
                    for tag in &self.end_tags {
                        for i in 1..tag.len() {
                            let suffix = &tag[..i];
                            if self.pending.ends_with(suffix) {
                                cut_off = cut_off.min(self.pending.len() - suffix.len());
                            }
                        }
                    }
                    let safe_to_emit = self.pending[..cut_off].to_string();
                    result.push_str(&safe_to_emit);
                    self.thinking_buffer.push_str(&safe_to_emit);
                    self.pending = self.pending[cut_off..].to_string();
                    break;
                }
            }
        }

        (result, was_thinking)
    }
}
