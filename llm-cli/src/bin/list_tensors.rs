use llm_parser::LlmReader;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let llm_path = "gemma-4-E2B-it-Q4_K_M.llm";
    let reader = LlmReader::new(llm_path)?;
    println!("Total tensors: {}", reader.tensors.len());
    for t in &reader.tensors {
        println!("Name: {}, Shape: {:?}, DType: {:?}", t.name, t.shape, t.data_type);
    }
    Ok(())
}
