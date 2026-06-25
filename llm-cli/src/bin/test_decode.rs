use llm_engine::runtime::TransformerRuntime;
use llm_agent::LlmTokenizer;
use llm_parser::LlmReader;
use std::sync::Arc;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let model_path = "gemma-4-E2B-it-Q4_K_M.llm";
    if !std::path::Path::new(model_path).exists() {
        println!("{} not found", model_path);
        return Ok(());
    }

    println!("Loading reader and runtime...");
    let t0 = Instant::now();
    let reader = Arc::new(LlmReader::new(model_path)?);
    println!("  LlmReader::new: {:?}", t0.elapsed());
    let t0 = Instant::now();
    let runtime = TransformerRuntime::new(reader)?;
    println!("  TransformerRuntime::new: {:?}", t0.elapsed());
    let t0 = Instant::now();
    let tokenizer = LlmTokenizer::load(
        Path::new("./shelf/tokenizers/gemma-4/tokenizer.json"),
        Path::new("./shelf/tokenizers/gemma-4/tokenizer_config.json")
    )?;
    println!("  Tokenizer::load: {:?}", t0.elapsed());

    let t0 = Instant::now();
    let mut kv = runtime.new_kv_cache(2048, runtime.kv_storage);
    println!("  new_kv_cache: {:?}", t0.elapsed());

    let mut prompt = tokenizer.encode("hi", true)?;
    if !prompt.is_empty() && prompt[0] != 2 {
        prompt.insert(0, 2);
    }
    println!("Prompt 'hi' encoded as: {:?}", prompt);
    println!("Prefill with: {:?}", prompt);
    let mut logits: Vec<f32> = Vec::new();
    let mut pos = 0;
    for &tok in &prompt {
        let t0 = Instant::now();
        logits = runtime.try_forward(&[tok], pos, &mut kv)?;
        println!("  prefill tok={} pos={}: {:?}", tok, pos, t0.elapsed());
        pos += 1;
    }

    println!("\nStarting greedy decode...");
    for step in 0..20 {
        let t0 = Instant::now();
        let mut indexed_logits: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .collect();
        indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        
        println!("Step {} ({:?}) Top 5 logits:", step, t0.elapsed());
        for i in 0..5.min(indexed_logits.len()) {
            let (tok_id, val) = indexed_logits[i];
            let decoded = tokenizer.decode(&[tok_id as u32], true).unwrap_or_else(|_| "".to_string());
            println!("  token={:<8} val={:<12.4} decoded={:?}", tok_id, val, decoded);
        }

        let next_token = indexed_logits.first().map(|&(i, _)| i as u32).unwrap_or(0);
        let decoded = tokenizer.decode(&[next_token], true)?;
        println!("  Selected: token_id={} decoded={:?}", next_token, decoded);

        if next_token == 1 {
            println!("EOS reached");
            break;
        }

        let t0 = Instant::now();
        logits = runtime.try_forward(&[next_token], pos, &mut kv)?;
        println!("  forward: {:?}", t0.elapsed());
        pos += 1;
    }

    Ok(())
}
