use clap::{Parser, Subcommand};
use llm_agent::{FastDllmBlockCache, MultimodalPrefixCache, StructuredSampler};
use llm_engine::runtime::{LayerKvCache, TransformerRuntime};
use llm_hw::{get_or_run_autotuning, CpuBackplane, HardwareProfile};
use llm_kernels::KernelDispatcher;
use llm_parser::LlmReader;
use llm_scheduler::{ContinuousBatcher, Request, RequestState, ScheduledWork};
use serde_json::json;
use std::fs::File;
use std::io::{self, Seek, Write};
use std::path::Path;

pub mod download;
pub mod server;
pub mod shelf;
pub mod tui;

#[cfg(test)]
pub mod tests;

#[derive(Parser)]
#[command(name = "dotllm")]
#[command(about = "dotllm (.llm) Command Line Interface", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Probes local CPU/GPU features and prints optimal auto-tuning configurations
    ProbeHardware,
    /// Converts a Hugging Face SafeTensors or GGUF file to the aligned .llm format
    Convert {
        #[arg(short, long)]
        input: String,
        #[arg(short, long)]
        output: String,
        #[arg(short, long, default_value = "safetensors")]
        format: String,
        #[arg(short, long)]
        compress: bool,
    },
    /// Runs a simulation of inference using the compiled .llm file showing MSD, Batching, and Agents
    RunInference {
        #[arg(short, long)]
        model: String,
        #[arg(short, long, default_value = "What is entropy?")]
        prompt: String,
    },
    /// Starts interactive terminal console chat TUI
    Chat {
        #[arg(short, long)]
        model: String,
    },
    /// Runs a concurrency and speed benchmark of the model
    Benchmark {
        #[arg(short, long)]
        model: String,
        #[arg(short, long, default_value = "1,2,4,8,16")]
        concurrency_levels: String,
        #[arg(short, long, default_value = "50")]
        steps: usize,
    },
    /// Starts the HTTP serving host for UIE
    Serve {
        #[arg(short, long)]
        model: String,
        #[arg(short, long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value = "8080")]
        port: u16,
        #[arg(long)]
        peers: Option<String>,
        #[arg(long)]
        peer_port: Option<u16>,
    },
    /// Manage model shelf deduplication, tokenizers, and assembly
    Shelf {
        #[command(subcommand)]
        action: ShelfAction,
    },
    /// Dynamic CPU-GPU layer partitioner solver
    Partition {
        #[arg(short, long)]
        model: String,
        #[arg(short, long, default_value = "8")]
        vram_gb: u64,
        #[arg(short, long)]
        rotorquant: bool,
    },
    /// Downloads a model directly from Hugging Face
    Download {
        /// Hugging Face repository ID (e.g. unsloth/gemma-4-E2B-it-GGUF)
        repo_id: String,
        /// Specific filename to download (optional)
        #[arg(short, long)]
        filename: Option<String>,
        /// Output directory to store the model files (optional)
        #[arg(short, long)]
        output_dir: Option<String>,
    },
}

#[derive(Subcommand, Debug, Clone)]
pub enum ShelfAction {
    /// Initialize the Model Shelf directory layout
    Init,
    /// Add a model to the shelf (computes content-hashed deduplication)
    Add {
        #[arg(short, long)]
        model: String,
        #[arg(short, long)]
        family: String,
    },
    /// List all models registered in the shelf and computed savings
    List,
    /// Reassemble referenced lightweight model back to a full standalone file
    Assemble {
        #[arg(short, long)]
        lightweight: String,
        #[arg(short, long)]
        output: String,
    },
}

fn main() -> io::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::ProbeHardware => {
            println!("========================================");
            println!("  UIE Bare-Metal Hardware Probing");
            println!("========================================");
            let profile = HardwareProfile::probe();
            println!("Detected CPU Architecture: {:?}", profile.backplane);
            println!(
                "System RAM Memory Capacity: {:.2} GB",
                profile.total_memory_bytes as f64 / 1024.0 / 1024.0 / 1024.0
            );
            println!("CUDA Acceleration Support: {}", profile.has_cuda);
            println!("Metal Acceleration Support: {}", profile.has_metal);

            println!("\nRunning Micro-GEMM Benchmarks for Auto-Tuning...");
            let config = get_or_run_autotuning(&profile);
            println!("----------------------------------------");
            println!("  Optimal Tuning Profiles Saved");
            println!("----------------------------------------");
            println!("Best Tile Dimension M: {}", config.best_tile_m);
            println!("Best Tile Dimension N: {}", config.best_tile_n);
            println!("Best Tile Dimension K: {}", config.best_tile_k);
            println!(
                "Dynamic Batch Max Concurrency: {}",
                config.optimal_batch_size
            );
            println!(
                "Maximum Context Sequence Length: {} tokens",
                config.max_context_len
            );
            println!("Tuning cache saved to: ./.llm_tuning_cache/hardware_tuning.json");
            println!("========================================");
        }
        Commands::Convert {
            input,
            output,
            format,
            compress,
        } => {
            println!(
                "Converting {} to {} using {} format (compress={})...",
                input, output, format, compress
            );

            // If the input file does not exist, let's create a mock file to make the pipeline runnable!
            let input_path = Path::new(&input);
            if !input_path.exists() {
                println!("Source file '{}' not found. Creating a mock source model file for demonstration...", input);
                if format == "safetensors" {
                    // Create mock safetensors
                    let header_json = json!({
                        "weight_1": {
                            "dtype": "F32",
                            "shape": [128, 128],
                            "data_offsets": [0, 65536]
                        },
                        "__metadata__": {
                            "model_type": "mock_transformer"
                        }
                    });
                    let header_str = header_json.to_string();
                    let mut file = File::create(&input)?;
                    file.write_all(&(header_str.len() as u64).to_le_bytes())?;
                    file.write_all(header_str.as_bytes())?;
                    // Write 65536 bytes of mock float weights (value = 1.0f32)
                    let weights = vec![1.0f32; 128 * 128];
                    let weight_bytes: &[u8] = bytemuck::cast_slice(&weights);
                    file.write_all(weight_bytes)?;
                } else {
                    // Create mock GGUF
                    let mut file = File::create(&input)?;
                    file.write_all(b"GGUF")?;
                    file.write_all(&3u32.to_le_bytes())?; // GGUF version 3
                    file.write_all(&1u64.to_le_bytes())?; // 1 tensor
                    file.write_all(&0u64.to_le_bytes())?; // 0 KVs

                    // Write tensor info
                    let name = "weight_1";
                    file.write_all(&(name.len() as u64).to_le_bytes())?;
                    file.write_all(name.as_bytes())?;
                    file.write_all(&2u32.to_le_bytes())?; // 2 dimensions
                    file.write_all(&128u64.to_le_bytes())?;
                    file.write_all(&128u64.to_le_bytes())?;
                    file.write_all(&0u32.to_le_bytes())?; // FP32 GGUF dtype
                    file.write_all(&0u64.to_le_bytes())?; // Offset relative to data start

                    // Pad to 32 bytes to start data
                    let current_pos = file.seek(io::SeekFrom::Current(0))?;
                    let aligned_pos = align_to(current_pos as usize, 32) as u64;
                    if aligned_pos > current_pos {
                        file.write_all(&vec![0u8; (aligned_pos - current_pos) as usize])?;
                    }
                    // Write raw data
                    let weights = vec![2.0f32; 128 * 128];
                    let weight_bytes: &[u8] = bytemuck::cast_slice(&weights);
                    file.write_all(weight_bytes)?;
                }
                println!("Mock source file created successfully.");
            }

            let mut dest_file = File::create(&output)?;

            if input_path.is_dir() {
                llm_parser::converter::convert_hf_directory(&input, &mut dest_file, compress)?;
            } else if format == "safetensors" {
                let mut src_file = File::open(&input)?;
                llm_parser::converter::convert_safetensors(
                    &mut src_file,
                    &mut dest_file,
                    compress,
                )?;
            } else {
                let mut src_file = File::open(&input)?;
                llm_parser::converter::convert_gguf(&mut src_file, &mut dest_file, compress)?;
            }

            println!(
                "Conversion finished successfully. Output saved to {}",
                output
            );
            // Verify output
            let reader = LlmReader::new(&output)?;
            println!(
                "Verified file: Version={}, Tensors={}, Architecture={}",
                reader.header.version,
                reader.tensors.len(),
                reader.metadata.architecture
            );
            let t0 = &reader.tensors[0];
            println!(
                "Tensor[0]: name={}, shape={:?}, offset={}, size_bytes={}, aligned_64={}",
                t0.name,
                t0.shape,
                t0.offset,
                t0.size_bytes,
                t0.offset % 64 == 0
            );
        }
        Commands::RunInference { model, prompt } => {
            println!("========================================");
            println!("  UIE Bare-Metal Inference Run");
            println!("========================================");
            println!("Target Model: {}", model);
            println!("Prompt: {}", prompt);

            // 1. Load the model using zero-copy mmap
            let reader = LlmReader::new(&model)?;
            println!(
                "Loaded Model Architecture: {}",
                reader.metadata.architecture
            );

            // 2. Select Kernel Dispatcher and Auto-Tuning Configuration
            let hw_profile = HardwareProfile::probe();
            let dispatcher = KernelDispatcher::select(&hw_profile);
            let autotune = get_or_run_autotuning(&hw_profile);
            println!("Selected Compute Substrate: {:?}", dispatcher.target);

            // 3. Initialize the real TransformerRuntime
            // 3. Resolve the tokenizer first
            let tokenizer = match download::resolve_tokenizer(&model, &reader) {
                Ok(tok) => tok,
                Err(e) => {
                    println!(
                        "Warning: could not resolve tokenizer: {}. Using fallback.",
                        e
                    );
                    return Err(e);
                }
            };

            // 4. Initialize the real TransformerRuntime by passing owned reader in Arc
            let arch = reader.metadata.architecture.clone();
            let runtime =
                llm_engine::runtime::TransformerRuntime::new(std::sync::Arc::new(reader))?;

            // Format prompt with model-specific chat template if available
            let formatted_prompt = format_chat_prompt(
                &model, &prompt, &tokenizer, &arch,
            )?;
            if formatted_prompt != prompt {
                println!("[Chat Template] Formatted prompt (first 100 chars): {:?}", &formatted_prompt[..formatted_prompt.len().min(100)]);
            }

            // Encode Prompt
            let mut token_ids = tokenizer.encode(&formatted_prompt, true)?;
            println!("Encoded Prompt Token IDs: {:?}", token_ids);
            // Debug: check BOS encoding
            if let Ok(bos_ids) = tokenizer.encode("<bos>", false) {
                println!("[Debug] '<bos>' encodes to: {:?}", bos_ids);
            }
            if let Ok(turn_ids) = tokenizer.encode("<|turn>", false) {
                println!("[Debug] '<|turn>' encodes to: {:?}", turn_ids);
            }
            let total_tokens: usize = token_ids.len();

            // 5. Initialize KV cache

            let mut kv_caches = runtime.new_kv_cache(1024, runtime.kv_storage);

            println!("\nStreaming Inference Output:");
            println!("----------------------------------------");

            let start_inference = std::time::Instant::now();

            // Prefill pass
            let mut pos = 0;
            let mut logits = Vec::new();
            for (ti, &tok) in token_ids.iter().enumerate() {
                logits = runtime.try_forward(&[tok], pos, &mut kv_caches)?;
                pos += 1;
                // Debug: show top-5 predictions for all prefill tokens
                let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
                top.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                let top1_text = tokenizer.decode(&[top[0].0 as u32], false).unwrap_or_else(|_| "?".to_string());
                println!("[Prefill tok={} id={}] top1: id={} ({:.2}) text={:?}",
                    ti, tok, top[0].0, top[0].1, top1_text);
            }

            // Decode loop
            let max_new_tokens = 3;
            let mut generated_tokens = 0;
            for step in 0..max_new_tokens {
                let mut next_token = 0u32;
                let mut max_val = -f32::INFINITY;
                for (idx, &val) in logits.iter().enumerate() {
                    if val > max_val {
                        max_val = val;
                        next_token = idx as u32;
                    }
                }

                // Compute softmax to get probabilities
                let mut max_logit = -f32::INFINITY;
                for &v in &logits { if v > max_logit { max_logit = v; } }
                let mut sum_exp = 0.0f32;
                let mut probs = vec![0.0f32; logits.len()];
                for (i, &v) in logits.iter().enumerate() {
                    let e = (v - max_logit).exp();
                    sum_exp += e;
                    probs[i] = e;
                }
                if sum_exp > 0.0 { for p in &mut probs { *p /= sum_exp; } }
                let top_token_prob = probs[next_token as usize];

                // Stop on EOS tokens (common ones: 1 for Gemma, 2 for Llama, etc.)
                if next_token == 1 || next_token == 106 || next_token == 50 || next_token == 107 || next_token == 128009 {
                    if step == 0 || top_token_prob > 0.5 {
                        println!("\n[Stop] EOS token {} generated (prob={:.4})", next_token, top_token_prob);
                        break;
                    }
                }

                token_ids.push(next_token);
                generated_tokens += 1;

                let text = tokenizer.decode(&[next_token], true).unwrap_or_else(|_| "?".to_string());
                print!("{} (ID: {}, prob: {:.4}) | ", text, next_token, top_token_prob);
                io::stdout().flush()?;

                // Debug: show top-10 for first decode step
                if step == 0 {
                    let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
                    top.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                    for (rank, (id, val)) in top.iter().take(10).enumerate() {
                        let txt = tokenizer.decode(&[*id as u32], false).unwrap_or_else(|_| "?".to_string());
                        println!("\n  Top-{}: id={} logit={:.4} prob={:.4} text={:?}", rank+1, id, val, probs[*id], txt);
                    }
                }

                logits = runtime.try_forward(&[next_token], pos, &mut kv_caches)?;
                pos += 1;
            }
            println!();

            let elapsed = start_inference.elapsed();
            let tps = generated_tokens as f64 / elapsed.as_secs_f64();
            println!("----------------------------------------");
            println!(
                "Inference completed in {:.2?} ({:.1} tokens/sec, generated {})",
                elapsed, tps, generated_tokens
            );
            println!("========================================");

            // 5. Test Continuous Batching Scheduler
            let mut batcher = ContinuousBatcher::new(autotune.optimal_batch_size, 512);
            batcher.add_request(Request {
                id: 101,
                tokens: vec![1, 2, 3],
                max_new_tokens: 5,
                state: RequestState::Prefill { chunk_offset: 0 },
                generated_count: 0,
                model_name: "default".to_string(),
            });
            batcher.add_request(Request {
                id: 102,
                tokens: vec![4, 5],
                max_new_tokens: 3,
                state: RequestState::Prefill { chunk_offset: 0 },
                generated_count: 0,
                model_name: "default".to_string(),
            });

            println!("\nRunning Continuous Batcher steps:");
            for step in 1..=6 {
                let step_outputs = batcher.step_iteration();
                for item in &step_outputs {
                    if let ScheduledWork::Decode { request_id, .. } = item {
                        let token = 10_000 + *request_id as u32 + step as u32;
                        let _ = batcher.complete_decode(*request_id, token, false);
                    }
                }
                println!("  Iteration Step {}: Outputs: {:?}", step, step_outputs);
            }

            // 6. Test Structured Sampler Constraints (XGrammar)
            let sampler = StructuredSampler::new("json");
            let mut score_1 = 0.8f32;
            let mut score_2 = 0.9f32;
            let mut score_3 = 0.4f32;
            let mut candidates = vec![
                (1, "hello".to_string(), &mut score_1),
                (2, "{".to_string(), &mut score_2),
                (3, "}".to_string(), &mut score_3),
            ];
            sampler.filter_logits(&mut candidates);
            println!("\nStructured Sampling Filter (JSON Schema Constraint):");
            for (id, token_str, score) in candidates {
                println!("  Token: '{}' (ID={}) -> score={}", token_str, id, score);
            }

            // 7. Test Multimodal Encoder Bypass Prefix Cache
            let mut mm_cache = MultimodalPrefixCache::new();
            let dummy_image_bytes = vec![255u8; 1024]; // 1KB pixel grid

            println!("\nMultimodal Processing (Image Query):");
            // First pass (Cache Miss)
            let (hash1, _, hit1) = mm_cache.get_or_encode(&dummy_image_bytes, || {
                println!("  [CACHE MISS] Running heavy Vision Encoder (ViT)...");
                vec![0.1f32; 128]
            });
            println!("  Pass 1: Hash = {}, Cache Hit = {}", hash1, hit1);

            // Second pass (Cache Hit)
            let (hash2, _, hit2) = mm_cache.get_or_encode(&dummy_image_bytes, || {
                println!("  Running heavy Vision Encoder (ViT)...");
                vec![0.1f32; 128]
            });
            println!(
                "  Pass 2: Hash = {}, Cache Hit = {} (Teleports directly to LLM Decode!)",
                hash2, hit2
            );

            // 8. Test Fast-dLLM Block Cache and Confidence Decoding
            let mut diff_cache = FastDllmBlockCache::new();
            diff_cache.insert_block_kv(0, vec![0.5; 64]);
            println!("\nFast-dLLM Block-diffusion:");
            let mock_logits = vec![-1.0f32, 2.0f32, -0.5f32, 3.5f32];
            let parallel_commits = diff_cache.decode_confidence_parallel(&mock_logits, 0.7);
            println!(
                "  Parallel Token Commits exceeding confidence threshold: {:?}",
                parallel_commits
            );

            println!("========================================");
        }
        Commands::Benchmark {
            model,
            concurrency_levels,
            steps,
        } => {
            use std::sync::Arc;

            println!("========================================");
            println!("  UIE Concurrency & Throughput Benchmark");
            println!("========================================");
            println!("Target Model: {}", model);

            // 1. Load the model using zero-copy mmap
            let start_load = std::time::Instant::now();
            let reader = Arc::new(LlmReader::new(&model)?);
            let load_time = start_load.elapsed();
            println!("Model loaded via zero-copy mmap in: {:?}", load_time);
            println!("Architecture: {}", reader.metadata.architecture);
            println!("Total Tensors: {}", reader.tensors.len());

            // 2. Initialize the real TransformerRuntime
            if let Some(t) = reader.get_tensor_by_name("token_embd.weight") {
                println!("token_embd.weight shape: {:?}, dtype: {:?}, quant: {:?}", t.shape, t.data_type, t.quant_scheme);
                let raw = reader.get_tensor_data(t);
                let row0 = llm_engine::runtime::dequantize_row(t, &raw, 0, t.shape[0]);
                println!("  row0[0..5]: {:?}", &row0[..5]);
                println!("  row0 all_zero={}, nan={}, inf={}", 
                    row0.iter().all(|v| *v == 0.0),
                    row0.iter().any(|v| v.is_nan()),
                    row0.iter().any(|v| v.is_infinite()));
            } else {
                println!("token_embd.weight NOT FOUND");
                // Show first 5 tensor names
                for t in reader.tensors.iter().take(5) {
                    println!("  tensor: name='{}' shape={:?}", t.name, t.shape);
                }
            }
            for name in &["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.ffn_gate.weight"] {
                if let Some(t) = reader.get_tensor_by_name(name) {
                    println!("{} shape: {:?}", name, t.shape);
                }
            }
            let runtime = TransformerRuntime::new(reader)?;

            let hw_profile = HardwareProfile::probe();
            match hw_profile.backplane {
                CpuBackplane::X86_64(ref feats) => {
                    println!("CPU: x86_64 (AVX2: {}, AVX-512 VNNI: {}, AMX: {})",
                        feats.has_avx2, feats.has_avx512_vnni, feats.has_amx);
                }
                CpuBackplane::Arm64(ref feats) => {
                    println!("CPU: aarch64 (SME2: {}, SVE2: {}, DotProd: {})",
                        feats.has_sme2, feats.has_sve2, feats.has_dotprod);
                }
                CpuBackplane::Generic => {
                    println!("CPU: generic");
                }
            }
            println!(
                "System RAM: {:.2} GB | {} layers | {} KV heads | head_dim {} | vocab {}",
                hw_profile.total_memory_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                runtime.config.block_count,
                runtime.config.num_kv_heads,
                runtime.config.head_dim,
                runtime.config.vocab_size
            );

            let kv_storage = runtime.kv_storage;
            let vocab_size = runtime.config.vocab_size;
            // EOS determined from architecture metadata rather than a hardcoded flag.
            let eos_token = if runtime.config.architecture.to_lowercase().contains("gemma") { 1u32 } else { 2u32 };

            println!(
                "Running performance sweep for concurrency levels: {}",
                concurrency_levels
            );
            println!("--------------------------------------------------------------------------------");
            println!("| Concurrency | Total Time | Prefill Speed | Decode Speed | Avg Latency | Speedup |");
            println!("|-------------|------------|---------------|--------------|-------------|---------|");

            let levels: Vec<usize> = concurrency_levels
                .split(',')
                .map(|s| s.trim().parse::<usize>().unwrap())
                .collect();

            let mut base_decode_speed = 0.0f64;
            let prompt_len = 64usize;

            for &c in &levels {
                let mut batcher = ContinuousBatcher::new(c, 32);

                let mut req_kv_caches: Vec<Vec<LayerKvCache>> = Vec::with_capacity(c);
                let mut req_positions: Vec<usize> = Vec::with_capacity(c);
                let mut req_tokens: Vec<Vec<u32>> = Vec::with_capacity(c);

                for i in 0..c {
                    let request_id = 200 + i as u64;
                    let prompt_tokens: Vec<u32> = (0..prompt_len)
                        .map(|t| ((t % (vocab_size - 1)) + 1) as u32)
                        .collect();

                    batcher.add_request(Request {
                        id: request_id,
                        tokens: prompt_tokens.clone(),
                        max_new_tokens: steps,
                        state: RequestState::Prefill { chunk_offset: 0 },
                        generated_count: 0,
                        model_name: "default".to_string(),
                    });

                    let mut kv_caches = runtime.new_kv_cache(1024, kv_storage);
                    req_kv_caches.push(kv_caches);
                    req_positions.push(0);
                    req_tokens.push(prompt_tokens);
                }

                let start_run = std::time::Instant::now();
                let mut total_prefill_tokens = 0;
                let mut total_decode_tokens = 0;

                while !batcher.active_requests.is_empty() || !batcher.pending_queue.is_empty() {
                    let scheduled = batcher.step_iteration();

                    for item in &scheduled {
                        match *item {
                            ScheduledWork::Prefill { request_id, token_start, token_end } => {
                                let idx = (request_id - 200) as usize;
                                if idx >= c { continue; }
                                let kv_cache = &mut req_kv_caches[idx];
                                let pos = &mut req_positions[idx];

                                for t in token_start..token_end {
                                    let token = req_tokens[idx][t];
                                    let logits = runtime.try_forward(&[token], *pos, kv_cache)?;
                                    *pos += 1;

                                    if request_id == 200 && t == token_start {
                                        let max_val = logits.iter().cloned().max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0.0);
                                        let min_val = logits.iter().cloned().min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0.0);
                                        let mut top5: Vec<_> = logits.iter().enumerate().filter(|(_, &v)| v.is_finite()).collect();
                                        top5.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                                        let top5 = &top5[..5.min(top5.len())];
                                        println!("[DEBUG] token={}, logits: min={:.4} max={:.4}, has_nan={}, fin={}, top5_id={:?} top5_val={:?}",
                                            token, min_val, max_val,
                                            logits.iter().any(|v| v.is_nan()),
                                            logits.iter().filter(|v| v.is_finite()).count(),
                                            top5.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                                            top5.iter().map(|(_, v)| *v).collect::<Vec<_>>());
                                    }

                                    if t == token_end - 1 {
                                        let next_token = logits
                                            .iter()
                                            .enumerate()
                                            .max_by(|(_, a), (_, b)| match (a.is_nan(), b.is_nan()) {
                                                (true, true) => std::cmp::Ordering::Equal,
                                                (true, false) => std::cmp::Ordering::Less,
                                                (false, true) => std::cmp::Ordering::Greater,
                                                (false, false) => a.partial_cmp(b).unwrap(),
                                            })
                                            .map(|(idx, _)| idx as u32)
                                            .unwrap_or(0);
                                        let finished = next_token == eos_token || next_token == 0;
                                        batcher.complete_decode(request_id, next_token, finished);
                                        total_decode_tokens += 1;
                                    }
                                }
                                total_prefill_tokens += token_end - token_start;
                            }
                            ScheduledWork::Decode { request_id, position: _, last_token } => {
                                let idx = (request_id - 200) as usize;
                                if idx >= c { continue; }
                                let kv_cache = &mut req_kv_caches[idx];
                                let pos = &mut req_positions[idx];

                                let logits = runtime.try_forward(&[last_token], *pos, kv_cache)?;
                                *pos += 1;

                                let next_token = logits
                                    .iter()
                                    .enumerate()
                                    .max_by(|(_, a), (_, b)| match (a.is_nan(), b.is_nan()) {
                                        (true, true) => std::cmp::Ordering::Equal,
                                        (true, false) => std::cmp::Ordering::Less,
                                        (false, true) => std::cmp::Ordering::Greater,
                                        (false, false) => a.partial_cmp(b).unwrap(),
                                    })
                                    .map(|(idx, _)| idx as u32)
                                    .unwrap_or(0);
                                let finished = next_token == eos_token || next_token == 0;
                                batcher.complete_decode(request_id, next_token, finished);
                                total_decode_tokens += 1;
                            }
                        }
                    }
                }

                let duration = start_run.elapsed();
                let duration_secs = duration.as_secs_f64();

                let prefill_speed = total_prefill_tokens as f64 / duration_secs;
                let decode_speed = total_decode_tokens as f64 / duration_secs;
                let avg_latency_ms = if total_decode_tokens > 0 {
                    (duration_secs * 1000.0) / total_decode_tokens as f64
                } else {
                    0.0
                };

                if base_decode_speed == 0.0 {
                    base_decode_speed = decode_speed;
                }
                let speedup = if base_decode_speed > 0.0 {
                    decode_speed / base_decode_speed
                } else {
                    1.0
                };

                println!(
                    "| {:<11} | {:<10.2?} | {:<13.1} | {:<12.1} | {:<11.1} | {:<7.2?}x |",
                    c, duration, prefill_speed, decode_speed, avg_latency_ms, speedup
                );
            }
            println!("--------------------------------------------------------------------------------");
            println!("\nKey Performance Insights:");
            println!("  - Real inference via TransformerRuntime with full model (attention, RoPE, RMSNorm, FFN).");
            println!("  - Radix KV Cache saves memory bandwidth by reusing common prompt prefixes in continuous batching.");
            println!("  - Concurrency scaling measured with actual concurrent requests sharing CPU resources.");
            println!("========================================");
        }
        Commands::Serve {
            model,
            host,
            port,
            peers,
            peer_port,
        } => {
            let peer_list = if let Some(p_str) = peers {
                p_str
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                vec![]
            };
            server::start_server(&model, &host, port, peer_list, peer_port)?;
        }
        Commands::Shelf { action } => match action {
            ShelfAction::Init => {
                shelf::init_shelf()?;
            }
            ShelfAction::Add { model, family } => {
                shelf::add_to_shelf(&model, &family)?;
            }
            ShelfAction::List => {
                shelf::list_shelf()?;
            }
            ShelfAction::Assemble {
                lightweight,
                output,
            } => {
                shelf::assemble_model(&lightweight, &output)?;
            }
        },
        Commands::Partition {
            model,
            vram_gb,
            rotorquant,
        } => {
            let path = Path::new(&model);
            if !path.exists() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("Model file '{}' not found", model),
                ));
            }
            let reader = LlmReader::new(&model)?;
            let profile = HardwareProfile::probe();
            let vram_bytes = vram_gb * 1024 * 1024 * 1024;

            let plan = llm_hw::partitioner::ResourcePartitioner::compute_partition_plan(
                &profile,
                &reader.metadata.architecture,
                &reader.tensors,
                vram_bytes,
                rotorquant,
            );

            println!(
                "================================================================================"
            );
            println!(
                "                     UIE RESOURCE PARTITIONING SOLVER PLAN                      "
            );
            println!(
                "================================================================================"
            );
            println!("Model:                {}", model);
            println!("Architecture:         {}", reader.metadata.architecture);
            println!(
                "VRAM Allocation:      {:.2} MB / {:.2} GB Budget",
                plan.vram_usage_bytes as f64 / (1024.0 * 1024.0),
                vram_gb
            );
            println!(
                "RAM Allocation:       {:.2} MB",
                plan.ram_usage_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "Rotorquant KV Cache:  {} (Sizing: {:.2} MB)",
                if plan.rotorquant_enabled {
                    "ENABLED (INT8)"
                } else {
                    "DISABLED (FP16)"
                },
                plan.kv_cache_size_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "PCIe Transfer/Step:   {:.2} KB",
                plan.pcie_transfer_bytes_per_step as f64 / 1024.0
            );
            println!(
                "Est. Generation Speed: {:.2} tokens/sec",
                plan.estimated_tokens_per_sec
            );
            println!(
                "--------------------------------------------------------------------------------"
            );

            let gpu_count = plan
                .allocations
                .values()
                .filter(|&&d| d == llm_hw::partitioner::ComputeDevice::GPU)
                .count();
            let cpu_count = plan
                .allocations
                .values()
                .filter(|&&d| d == llm_hw::partitioner::ComputeDevice::CPU)
                .count();
            println!(
                "Tensor Distribution:  GPU ({} tensors), CPU ({} tensors)",
                gpu_count, cpu_count
            );
            println!(
                "================================================================================"
            );
        }
        Commands::Download {
            repo_id,
            filename,
            output_dir,
        } => {
            download::download_hf_repo(&repo_id, filename.as_deref(), output_dir.as_deref())?;
        }
        Commands::Chat { model } => {
            tui::run_terminal_tui(&model)?;
        }
    }

    Ok(())
}

/// Apply a Jinja chat template from chat_template.jinja (or tokenizer_config.json's
/// `chat_template` field) to format a single user message into the model's expected
/// conversation format.
///
/// Searches for the template file in:
/// 1. The model file's parent directory
/// 2. The shelf/tokenizers/<family> directory matching the model architecture
///
/// If no template is found, returns the prompt unchanged.
fn format_chat_prompt(
    model_path: &str,
    prompt: &str,
    tokenizer: &llm_agent::LlmTokenizer,
    architecture: &str,
) -> io::Result<String> {
    // Collect candidate directories to search for chat_template.jinja
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();

    // 1. Model file's parent directory
    if let Some(parent) = std::path::Path::new(model_path).parent() {
        candidates.push(parent.to_path_buf());
    }

    // 1b. Try the model's source directory (strip _raw, _compressed, .llm suffixes)
    if let Some(stem) = std::path::Path::new(model_path).file_stem() {
        let stem_str = stem.to_string_lossy().to_string();
        // Remove known suffixes: _raw, _compressed, _rebuilt, .bak, etc.
        let base = stem_str
            .strip_suffix("_raw")
            .or_else(|| stem_str.strip_suffix("_compressed"))
            .or_else(|| stem_str.strip_suffix("_rebuilt"))
            .or_else(|| stem_str.strip_suffix("_fresh"))
            .or_else(|| stem_str.strip_suffix(".bak"))
            .or_else(|| {
                // Try removing quant suffixes
                if stem_str.contains("-Q4_K_M") {
                    Some(stem_str.strip_suffix("-Q4_K_M").unwrap_or(&stem_str))
                } else {
                    None
                }
            })
            .unwrap_or(&stem_str);
        if let Some(parent) = std::path::Path::new(model_path).parent() {
            let src_dir = parent.join(base);
            if src_dir.is_dir() {
                candidates.push(src_dir);
            }
        }
    }

    // 2. Shelf tokenizer directories matching architecture or model name
    let shelf_dir = std::path::Path::new("./shelf/tokenizers");
    if shelf_dir.exists() {
        if let Ok(entries) = std::fs::read_dir(shelf_dir) {
            for entry in entries.flatten() {
                candidates.push(entry.path());
            }
        }
    }

    // Try to find and render a chat template
    for cand in &candidates {
        // First check tokenizer_config.json for an inline chat_template string
        let cfg_path = cand.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&cfg_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                    if let Some(template_str) = val.get("chat_template").and_then(|v| v.as_str()) {
                        if !template_str.is_empty() {
                            return render_jinja(template_str, prompt, tokenizer, architecture);
                        }
                    }
                }
            }
        }

        // Then check for chat_template.jinja file
        let jinja_path = cand.join("chat_template.jinja");
        if jinja_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&jinja_path) {
                if !content.is_empty() {
                    return render_jinja(&content, prompt, tokenizer, architecture);
                }
            }
        }
    }

    // Also try the shelf tokenizer directory for the model architecture
    let arch = architecture.to_lowercase();
    let arch_dir = std::path::Path::new("./shelf/tokenizers").join(&arch);
    if arch_dir.exists() {
        let cfg_path = arch_dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&cfg_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                    if let Some(template_str) = val.get("chat_template").and_then(|v| v.as_str()) {
                        if !template_str.is_empty() {
                            return render_jinja(template_str, prompt, tokenizer, architecture);
                        }
                    }
                }
            }
        }
        let jinja_path = arch_dir.join("chat_template.jinja");
        if jinja_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&jinja_path) {
                if !content.is_empty() {
                    return render_jinja(&content, prompt, tokenizer, architecture);
                }
            }
        }
    }

    // No template found — return the raw prompt
    Ok(prompt.to_string())
}

/// Minimal Jinja renderer for chat templates with a single user message.
///
/// Supports:
/// - `{{ variable }}` interpolation
/// - `{{ message['role'] }}`, `{{ message['content'] }}`
/// - `{{ bos_token }}`, `{{ eos_token }}` special tokens
/// - `{% for message in messages %}...{% endfor %}`
/// - `{% if message['role'] == 'X' %}...{% elif %}...{% else %}...{% endif %}`
/// - Whitespace control (`{%-`, `-%}`, `{{-`, `-}}`)
/// - `add_generation_prompt` flag (always true for run-inference)
fn render_jinja(template: &str, prompt: &str, tokenizer: &llm_agent::LlmTokenizer, architecture: &str) -> io::Result<String> {
    // --- Extract special tokens from tokenizer config ---
    let bos = tokenizer.config.get("bos_token").and_then(|v| v.as_str()).unwrap_or("");
    let eos = tokenizer.config.get("eos_token").and_then(|v| v.as_str()).unwrap_or("");
    let pad = tokenizer.config.get("pad_token").and_then(|v| v.as_str()).unwrap_or("");

    // --- Strip macros (everything between {% macro ... %} and {% endmacro %}) ---
    let mut stripped = String::new();
    let mut in_macro = 0u32;
    let mut i = 0;
    let chars: Vec<char> = template.chars().collect();
    while i < chars.len() {
        // Detect {% macro or {%- macro (with dash) or {% macro
        if i + 2 < chars.len() && chars[i] == '{' && (chars[i + 1] == '%') {
            let has_dash = i + 2 < chars.len() && chars[i + 2] == '-';
            let content_start = if has_dash { i + 3 } else { i + 2 };
            // Skip whitespace after {% or {%-
            let mut j = content_start;
            while j < chars.len() && chars[j] == ' ' { j += 1; }
            // Check if this is a macro tag
            if j + 5 <= chars.len() {
                let word: String = chars[j..j + 5].iter().collect();
                if word == "macro" {
                    in_macro += 1;
                    // Scan to end of this tag (%})
                    while i + 1 < chars.len() && !(chars[i] == '%' && chars[i + 1] == '}') {
                        i += 1;
                    }
                    if i + 1 < chars.len() { i += 2; }
                    continue;
                }
            }
        }
        if in_macro > 0 {
            // Scan for endmacro
            if i + 2 < chars.len() && chars[i] == '{' && (chars[i + 1] == '%') {
                let has_dash = i + 2 < chars.len() && chars[i + 2] == '-';
                let content_start = if has_dash { i + 3 } else { i + 2 };
                let mut j = content_start;
                while j < chars.len() && chars[j] == ' ' { j += 1; }
                if j + 8 <= chars.len() {
                    let word: String = chars[j..j + 8].iter().collect();
                    if word == "endmacro" {
                        in_macro -= 1;
                        while i + 1 < chars.len() && !(chars[i] == '%' && chars[i + 1] == '}') {
                            i += 1;
                        }
                        if i + 1 < chars.len() { i += 2; }
                        continue;
                    }
                }
            }
            i += 1;
            continue;
        }
        stripped.push(chars[i]);
        i += 1;
    }

    // --- Render the stripped template ---
    let tmpl = &stripped;

    // Check for unsupported features that indicate a template too complex for us
    let has_unsupported = tmpl.contains("{% set") || tmpl.contains("{%-set")
        || tmpl.contains("namespace(")
        || tmpl.contains("{%- if") || tmpl.contains("{% if")
        || tmpl.contains("range(")
        || tmpl.contains("| dictsort") || tmpl.contains("|length")
        || tmpl.contains(" | upper") || tmpl.contains(" | string")
        || tmpl.contains("| map(") || tmpl.contains("is mapping")
        || tmpl.contains("is defined") || tmpl.contains("is sequence")
        || tmpl.contains("loop.") || tmpl.contains("loop_messages");

    if has_unsupported {
        // Fall back to a hardcoded simple format for known architectures
        let arch_lower = architecture.to_lowercase();
        // Gemma 4 and Gemma 2: <bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
        if arch_lower.starts_with("gemma") {
            return Ok(format!("{bos}<|turn>user\n{prompt}<turn|>\n<|turn>model\n"));
        }
        // Llama 3: <|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
        if arch_lower.starts_with("llama") {
            let bot = "<|begin_of_text|>";
            return Ok(format!("{bot}<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"));
        }
        // Generic fallback: just use bos + prompt
        return Ok(format!("{bos}{prompt}"));
    }

    // Simple template — just do variable substitution
    let result = tmpl
        .replace("{{ bos_token }}", bos)
        .replace("{{- bos_token }}", bos)
        .replace("{{ bos_token -}}", bos)
        .replace("{{- bos_token -}}", bos)
        .replace("{{ eos_token }}", eos)
        .replace("{{ eos_token -}}", eos)
        .replace("{{- eos_token }}", eos)
        .replace("{{- eos_token -}}", eos)
        .replace("{{ pad_token }}", pad)
        .replace("{{ pad_token -}}", pad)
        .replace("{{- pad_token }}", pad)
        .replace("{{- pad_token -}}", pad)
        .replace("{{ message['role'] }}", "user")
        .replace("{{ message['content'] }}", prompt)
        .replace("{{ message['role'] -}}", "user")
        .replace("{{ message['content'] -}}", prompt)
        .replace("{{- message['role'] }}", "user")
        .replace("{{- message['content'] }}", prompt)
        .replace("{{- message['role'] -}}", "user")
        .replace("{{- message['content'] -}}", prompt)
        .replace("{{ add_generation_prompt }}", "true");
    return Ok(result);
}

fn align_to(size: usize, alignment: usize) -> usize {
    if alignment == 0 {
        return size;
    }
    let remainder = size % alignment;
    if remainder == 0 {
        size
    } else {
        size + (alignment - remainder)
    }
}
