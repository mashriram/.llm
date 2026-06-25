use llm_parser::LlmReader;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let llm_path = "gemma-4-E2B-it-Q4_K_M.llm";
    let reader = LlmReader::new(llm_path)?;
    if let Some(obj) = reader.metadata.hyperparameters.as_object() {
        for (k, v) in obj {
            if !k.contains("tokenizer.ggml.tokens") && !k.contains("tokenizer.ggml.scores") && !k.contains("tokenizer.ggml.token_type") && !k.contains("tokenizer.ggml.merges") {
                println!("{}: {}", k, v);
            }
        }
    }
    Ok(())
}
