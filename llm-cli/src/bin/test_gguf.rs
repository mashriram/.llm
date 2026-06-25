use llm_agent::LlmTokenizer;
use llm_engine::backend::ModelBackend;
use llm_engine::gguf_model::GgufModel;
use candle_core::Device;
use std::io::BufReader;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "gemma-4-E2B-it-Q4_K_M.gguf".into());
    let tokenizer_path = std::env::args().nth(2).unwrap_or_else(|| "./shelf/tokenizers/gemma-4/tokenizer.json".into());
    let tokenizer_config = std::env::args().nth(3).unwrap_or_else(|| "./shelf/tokenizers/gemma-4/tokenizer_config.json".into());

    if !Path::new(&model_path).exists() {
        eprintln!("Model {} not found", model_path);
        return Ok(());
    }

    println!("Loading GGUF model: {}", model_path);
    let t0 = Instant::now();
    let mut f = BufReader::new(File::open(&model_path)?);
    let mut model = GgufModel::from_gguf(&mut f, &Device::Cpu)?;
    println!("  Loaded in {:?}", t0.elapsed());
    println!("  Architecture: {}", model.name());
    println!("  Vocab size: {}", model.vocab_size());

    let t0 = Instant::now();
    let tokenizer = LlmTokenizer::load(
        Path::new(&tokenizer_path),
        Path::new(&tokenizer_config),
    )?;
    println!("  Tokenizer: {:?}", t0.elapsed());

    let mut prompt = tokenizer.encode("hi", true)?;
    if !prompt.is_empty() && prompt[0] != 2 {
        prompt.insert(0, 2);
    }
    println!("Prompt 'hi' encoded as: {:?}", prompt);

    // Prefill
    let mut logits: Vec<f32> = Vec::new();
    let mut pos = 0;
    for &tok in &prompt {
        let t0 = Instant::now();
        logits = model.forward(&[tok], pos)?;
        println!("  prefill tok={} pos={}: {:?}", tok, pos, t0.elapsed());
        pos += 1;
    }

    // Decode loop
    println!("\nStarting greedy decode...");
    for step in 0..30 {
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate()
            .filter(|(_, v)| v.is_finite())
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        println!("Step {} (logits={}) Top 5:", step, logits.len());
        for i in 0..5.min(indexed.len()) {
            let (tok_id, val) = indexed[i];
            let dec = tokenizer.decode(&[tok_id as u32], true).unwrap_or_default();
            println!("  tok={:<8} val={:<10.4} {:?}", tok_id, val, dec);
        }

        let next = indexed.first().map(|&(i, _)| i as u32).unwrap_or(0);
        let dec = tokenizer.decode(&[next], true)?;
        println!("  → tok={} {:?}", next, dec);

        if next == 1 {
            println!("EOS");
            break;
        }

        let t0 = Instant::now();
        logits = model.forward(&[next], pos)?;
        println!("  forward: {:?}", t0.elapsed());
        pos += 1;
    }

    Ok(())
}
