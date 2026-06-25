use llm_parser::{LlmReader, LlmWriter};
use std::fs::{self, File};
use std::hash::Hasher;
use std::io;
use std::path::Path;

pub fn init_shelf() -> io::Result<()> {
    let shelf_dir = Path::new("./shelf");
    fs::create_dir_all(shelf_dir.join("tokenizers"))?;
    fs::create_dir_all(shelf_dir.join("tensors"))?;
    fs::create_dir_all(shelf_dir.join("configs"))?;
    println!("Model Shelf initialized at ./shelf/");
    println!("  Directories created: tokenizers/, tensors/, configs/");
    Ok(())
}

fn compute_hash(data: &[u8]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write(data);
    hasher.finish()
}

pub fn add_to_shelf(model_path: &str, family: &str) -> io::Result<()> {
    let path = Path::new(model_path);
    if !path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Model file '{}' not found", model_path),
        ));
    }

    println!(
        "Adding model '{}' to shelf family '{}'...",
        model_path, family
    );

    // 1. Initialize shelf if not exists
    let shelf_dir = Path::new("./shelf");
    if !shelf_dir.exists() {
        init_shelf()?;
    }

    // 2. Load model
    let reader = LlmReader::new(model_path)?;
    let original_size = fs::metadata(model_path)?.len();

    // 3. Extract and share Tokenizer
    let model_parent = path.parent().unwrap_or_else(|| Path::new("."));
    let family_tok_dir = shelf_dir.join("tokenizers").join(family);
    fs::create_dir_all(&family_tok_dir)?;

    let tok_files = ["tokenizer.json", "tokenizer_config.json"];
    for tok_file in &tok_files {
        let src_tok = model_parent.join(tok_file);
        if src_tok.exists() {
            let dest_tok = family_tok_dir.join(tok_file);
            if !dest_tok.exists() {
                fs::copy(&src_tok, &dest_tok)?;
                println!(
                    "  [DEDUP] Saved shared tokenizer file: shelf/tokenizers/{}/{}",
                    family, tok_file
                );
            }
        }
    }

    // 4. Deduplicate Tensors
    let mut tensor_shapes = Vec::new();
    let mut total_saved_bytes = 0u64;

    for tensor in &reader.tensors {
        let name = &tensor.name;
        let data = reader.get_tensor_data(tensor);
        let size = tensor.size_bytes;

        // Only deduplicate larger weight tensors (threshold: 10KB)
        if size > 10_000 {
            let hash = compute_hash(data);
            let hash_str = format!("{:016x}", hash);
            let shared_tensor_path = shelf_dir.join("tensors").join(format!("{}.bin", hash_str));

            if !shared_tensor_path.exists() {
                fs::write(&shared_tensor_path, data)?;
            }

            // We make the external link relative to the configs folder
            let relative_link = format!("../tensors/{}.bin", hash_str);
            tensor_shapes.push((
                name.clone(),
                tensor.shape.clone(),
                tensor.data_type,
                tensor.quant_scheme,
                tensor.scale_factors.clone(),
                size,
                Some(relative_link),
            ));
            total_saved_bytes += size;
        } else {
            // Keep small bias/scale tensors inline
            tensor_shapes.push((
                name.clone(),
                tensor.shape.clone(),
                tensor.data_type,
                tensor.quant_scheme,
                tensor.scale_factors.clone(),
                size,
                None,
            ));
        }
    }

    // 5. Write lightweight model configuration descriptor
    let model_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid model file name"))?;
    let config_path = shelf_dir.join("configs").join(model_name);

    let mut config_file = File::create(&config_path)?;
    let mut writer =
        LlmWriter::start_with_links(&mut config_file, reader.metadata.clone(), &tensor_shapes)?;

    // Write inline tensors (only small ones)
    for (i, tensor) in reader.tensors.iter().enumerate() {
        if tensor_shapes[i].6.is_none() {
            let data = reader.get_tensor_data(tensor);
            writer.write_tensor_data(i, data)?;
        }
    }
    writer.finish()?;

    let light_size = fs::metadata(&config_path)?.len();
    let savings_percent = (total_saved_bytes as f64 / original_size as f64) * 100.0;

    println!("\nDeduplication Complete!");
    println!("  Original Model: {}", model_path);
    println!(
        "  Original Size:  {:.2} MB",
        original_size as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Lightweight:    shelf/configs/{}",
        config_name_of(model_path)
    );
    println!(
        "  Light Size:     {:.2} MB",
        light_size as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Storage Saved:  {:.2} MB ({:.2}%)",
        total_saved_bytes as f64 / (1024.0 * 1024.0),
        savings_percent
    );
    println!("  Family Tokenizer: shelf/tokenizers/{}/", family);

    Ok(())
}

pub fn list_shelf() -> io::Result<()> {
    let shelf_dir = Path::new("./shelf");
    let configs_dir = shelf_dir.join("configs");
    if !configs_dir.exists() {
        println!(
            "Model Shelf is empty or has not been initialized. Run 'shelf init' to get started."
        );
        return Ok(());
    }

    println!("================================================================================");
    println!("                              UIE MODEL SHELF REGISTRY                          ");
    println!("================================================================================");
    println!(
        "{:<24} | {:<12} | {:<12} | {:<20}",
        "Model Descriptor", "Light Size", "Inlined Tensors", "External Links"
    );
    println!("--------------------------------------------------------------------------------");

    let entries = fs::read_dir(configs_dir)?;
    let mut total_models = 0;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if let Ok(reader) = LlmReader::new(&path) {
                let file_name = path.file_name().unwrap().to_string_lossy();
                let light_size = fs::metadata(&path)?.len();

                let external_count = reader
                    .tensors
                    .iter()
                    .filter(|t| t.external_link.is_some())
                    .count();
                let inline_count = reader.tensors.len() - external_count;

                println!(
                    "{:<24} | {:<10.2} KB | {:<15} | {:<20}",
                    file_name,
                    light_size as f64 / 1024.0,
                    inline_count,
                    external_count
                );
                total_models += 1;
            }
        }
    }

    println!("--------------------------------------------------------------------------------");
    println!("Total Registered Models: {}", total_models);
    println!("================================================================================");
    Ok(())
}

pub fn assemble_model(lightweight_path: &str, output_path: &str) -> io::Result<()> {
    println!(
        "Assembling standalone model from lightweight descriptor '{}'...",
        lightweight_path
    );

    // 1. Read lightweight model
    let reader = LlmReader::new(lightweight_path)?;

    // 2. Prepare tensor shapes for the full writer
    let mut tensor_shapes = Vec::new();
    for tensor in &reader.tensors {
        tensor_shapes.push((
            tensor.name.clone(),
            tensor.shape.clone(),
            tensor.data_type,
            tensor.quant_scheme,
            tensor.scale_factors.clone(),
            tensor.size_bytes,
        ));
    }

    // 3. Write standalone file
    let mut output_file = File::create(output_path)?;
    let mut writer = LlmWriter::start(&mut output_file, reader.metadata.clone(), &tensor_shapes)?;

    for (i, tensor) in reader.tensors.iter().enumerate() {
        // This will load from either inline or external path transparently
        let data = reader.get_tensor_data(tensor);
        writer.write_tensor_data(i, data)?;
    }
    writer.finish()?;

    println!("Standalone model assembled successfully!");
    println!("  Output File: {}", output_path);
    println!(
        "  File Size:   {:.2} MB",
        fs::metadata(output_path)?.len() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn config_name_of(path: &str) -> String {
    Path::new(path)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
