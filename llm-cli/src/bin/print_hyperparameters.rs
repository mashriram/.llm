use llm_parser::LlmReader;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let llm_path = "gemma-4-E2B-it-Q4_K_M.llm";
    if !std::path::Path::new(llm_path).exists() {
        println!("{} not found", llm_path);
        return Ok(());
    }

    let reader = LlmReader::new(llm_path)?;
    println!("Architecture: {}", reader.metadata.architecture);
    
    if let Some(obj) = reader.metadata.hyperparameters.as_object() {
        println!("Hyperparameters:");
        for (k, v) in obj {
            if !k.contains("tokenizer") && !k.contains("tokens") && !k.contains("token_type") && !k.contains("scores") && !k.contains("merges") {
                println!("  {}: {}", k, v);
            }
        }
    }

    println!("\nLayer output scale values:");
    for i in 0..5 {
        if let Some(t) = reader.get_tensor_by_name(&format!("blk.{}.layer_output_scale.weight", i)) {
            let d = reader.get_tensor_data(t);
            let val = if t.data_type == DataType::BF16 && d.len() >= 2 {
                let bf16 = u16::from_le_bytes([d[0], d[1]]);
                f32::from_bits((bf16 as u32) << 16)
            } else if d.len() >= 4 {
                f32::from_le_bytes([d[0], d[1], d[2], d[3]])
            } else {
                0.0f32
            };
            println!("  Layer {}: type={:?} len={} bytes={:?} val={}", i, t.data_type, d.len(), d, val);
        }
    }
    Ok(())
}

use llm_parser::DataType;
