use llm_parser::LlmReader;
use std::error::Error;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("Usage: inspect_gguf <.llm path>");
        std::process::exit(1);
    });

    if !Path::new(&path).exists() {
        println!("{} not found", path);
        return Ok(());
    }
    let reader = LlmReader::new(&path)?;
    println!(".llm file: {}", path);
    println!("Architecture: {}", reader.metadata.architecture);
    if let Some(obj) = reader.metadata.hyperparameters.as_object() {
        println!("\nHyperparameters:");
        for (k, v) in obj {
            if k.contains("tokens") || k.contains("token_type") || k.contains("scores") || k.contains("merges") {
                println!("  {}: <truncated size={}>", k, v.as_array().map(|a| a.len()).unwrap_or(0));
            } else {
                println!("  {}: {}", k, v);
            }
        }
    }
    println!("\nTensors (first 20):");
    for tensor in reader.tensors.iter().take(20) {
        println!("  name={:<45} shape={:?} dtype={:?} quant={:?}", 
                 tensor.name, tensor.shape, tensor.data_type, tensor.quant_scheme);
    }
    if reader.tensors.len() > 20 {
        println!("  ... and {} more tensors", reader.tensors.len() - 20);
    }

    Ok(())
}
