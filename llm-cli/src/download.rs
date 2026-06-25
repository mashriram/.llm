use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::PathBuf;

pub fn download_hf_repo(
    repo_id: &str,
    filename: Option<&str>,
    output_dir: Option<&str>,
) -> io::Result<()> {
    println!(
        "Fetching repository details for '{}' from Hugging Face...",
        repo_id
    );

    let api_url = format!("https://huggingface.co/api/models/{}", repo_id);
    let agent = ureq::Agent::new();

    let resp = agent.get(&api_url).call().map_err(|e| {
        io::Error::new(
            io::ErrorKind::Other,
            format!("Failed to call HF API: {}", e),
        )
    })?;

    let json_val: serde_json::Value = serde_json::from_reader(resp.into_reader()).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to parse JSON: {}", e),
        )
    })?;

    let siblings = json_val["siblings"].as_array().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid siblings array in HF API response",
        )
    })?;

    let mut all_files = Vec::new();
    for sibling in siblings {
        if let Some(rpath) = sibling["rpath"].as_str() {
            all_files.push(rpath.to_string());
        } else if let Some(rfilename) = sibling["rfilename"].as_str() {
            all_files.push(rfilename.to_string());
        }
    }

    let files_to_download: Vec<String> = if let Some(fname) = filename {
        if !all_files.contains(&fname.to_string()) {
            println!(
                "Warning: Specified file '{}' was not found in the file list from HF API.",
                fname
            );
        }
        vec![fname.to_string()]
    } else {
        // Auto-select files
        let mut selected = Vec::new();
        let mut has_gguf = false;

        // Check if there is a GGUF file
        for file in &all_files {
            if file.ends_with(".gguf") {
                has_gguf = true;
                selected.push(file.clone());
                break; // Just download the first GGUF file to avoid downloading massive multiple quants
            }
        }

        if !has_gguf {
            // Download Safetensors, config, tokenizer
            for file in &all_files {
                if file.ends_with(".safetensors")
                    || file == "config.json"
                    || file == "tokenizer.json"
                    || file == "tokenizer_config.json"
                    || file == "generation_config.json"
                {
                    selected.push(file.clone());
                }
            }
        } else {
            // Also download tokenizer files if available
            for file in &all_files {
                if file == "tokenizer.json" || file == "tokenizer_config.json" {
                    selected.push(file.clone());
                }
            }
        }

        selected
    };

    if files_to_download.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "No matching files (.gguf, .safetensors, or configs) found to download",
        ));
    }

    // Resolve output directory
    let repo_name = repo_id.split('/').last().unwrap_or(repo_id);
    let out_dir = match output_dir {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(repo_name),
    };

    fs::create_dir_all(&out_dir)?;
    println!(
        "Downloading {} files to directory '{}'...",
        files_to_download.len(),
        out_dir.display()
    );

    for file in &files_to_download {
        let file_url = format!("https://huggingface.co/{}/resolve/main/{}", repo_id, file);
        let dest_path = out_dir.join(file);

        println!("\nDownloading '{}' from '{}'...", file, file_url);

        let file_resp = agent.get(&file_url).call().map_err(|e| {
            io::Error::new(
                io::ErrorKind::Other,
                format!("Failed to start download: {}", e),
            )
        })?;

        let content_len = file_resp
            .header("Content-Length")
            .and_then(|val| val.parse::<u64>().ok())
            .unwrap_or(0);

        let mut reader = file_resp.into_reader();
        let mut out_file = File::create(&dest_path)?;

        let mut buffer = vec![0u8; 128 * 1024]; // 128KB chunk size
        let mut downloaded = 0u64;
        let mut last_percentage = 0;

        loop {
            let bytes_read = reader.read(&mut buffer)?;
            if bytes_read == 0 {
                break;
            }
            out_file.write_all(&buffer[..bytes_read])?;
            downloaded += bytes_read as u64;

            if content_len > 0 {
                let percentage = (downloaded * 100) / content_len;
                if percentage >= last_percentage + 5 || percentage == 100 {
                    print!(
                        "\rProgress: {}% ({:.2} MB / {:.2} MB)",
                        percentage,
                        downloaded as f64 / 1_048_576.0,
                        content_len as f64 / 1_048_576.0
                    );
                    io::stdout().flush()?;
                    last_percentage = percentage;
                }
            } else {
                print!("\rDownloaded: {:.2} MB", downloaded as f64 / 1_048_576.0);
                io::stdout().flush()?;
            }
        }
        println!("\n  Successfully saved to '{}'", dest_path.display());
    }

    println!("\nAll downloads complete!");
    Ok(())
}

pub fn resolve_tokenizer(
    model_path: &str,
    reader: &llm_parser::LlmReader,
) -> io::Result<llm_agent::LlmTokenizer> {
    let model_parent = std::path::Path::new(model_path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));

    // 1. Try local model directory first
    let local_tok = model_parent.join("tokenizer.json");
    let local_cfg = model_parent.join("tokenizer_config.json");
    if local_tok.exists() && local_cfg.exists() {
        println!(
            "[Tokenizer] Found tokenizer in model directory: {}",
            model_parent.display()
        );
        return llm_agent::LlmTokenizer::load(&local_tok, &local_cfg);
    }

    // 2. Try shelf/tokenizers/<model_family_or_name>
    let model_name = std::path::Path::new(model_path)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();

    let shelf_dir = std::path::Path::new("./shelf/tokenizers");
    if shelf_dir.exists() {
        if let Ok(entries) = std::fs::read_dir(shelf_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let t_json = path.join("tokenizer.json");
                    let t_cfg = path.join("tokenizer_config.json");
                    if t_json.exists() && t_cfg.exists() {
                        let folder_name = path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_lowercase();
                        let arch = reader.metadata.architecture.to_lowercase();
                        if model_name.contains(&folder_name) || arch.contains(&folder_name) {
                            println!(
                                "[Tokenizer] Found tokenizer in shelf directory: {}",
                                path.display()
                            );
                            return llm_agent::LlmTokenizer::load(&t_json, &t_cfg);
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback: download from Hugging Face
    // Try to extract repo_id from metadata
    let mut repo_id = reader
        .metadata
        .hyperparameters
        .get("repo_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    // If not in metadata, try to extract from filename or ask user
    if repo_id.is_none() {
        if model_name.contains("gemma") {
            repo_id = Some("google/gemma-4-E2B-it".to_string());
        } else if model_name.contains("llama") {
            repo_id = Some("NousResearch/Llama-2-7b-chat-hf".to_string());
        }
    }

    // If still none, ask user via stdin
    let repo = match repo_id {
        Some(r) => {
            println!(
                "[Tokenizer] Missing tokenizer files. Found potential HF repository: {}",
                r
            );
            r
        }
        None => {
            println!(
                "\n[Tokenizer] Warning: No tokenizer files found for model '{}'.",
                model_path
            );
            print!("Please enter the Hugging Face repository ID to download tokenizer (e.g. google/gemma-2-2b-it): ");
            io::stdout().flush()?;
            let mut input = String::new();
            io::stdin().read_line(&mut input)?;
            let trimmed = input.trim().to_string();
            if trimmed.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "No tokenizer repo ID provided",
                ));
            }
            trimmed
        }
    };

    // Attempt download of tokenizer.json and tokenizer_config.json
    let download_dir = shelf_dir.join(repo.split('/').last().unwrap_or("default"));
    let tok_dest = download_dir.join("tokenizer.json");
    let cfg_dest = download_dir.join("tokenizer_config.json");

    if !tok_dest.exists() || !cfg_dest.exists() {
        println!(
            "[Tokenizer] Downloading tokenizer files from Hugging Face '{}' to '{}'...",
            repo,
            download_dir.display()
        );
        let _ = download_hf_repo(
            &repo,
            Some("tokenizer.json"),
            Some(&download_dir.to_string_lossy()),
        );
        let _ = download_hf_repo(
            &repo,
            Some("tokenizer_config.json"),
            Some(&download_dir.to_string_lossy()),
        );
    }

    if tok_dest.exists() && cfg_dest.exists() {
        llm_agent::LlmTokenizer::load(&tok_dest, &cfg_dest)
    } else {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Failed to resolve or download tokenizer from HF",
        ))
    }
}
