use llm_engine::distributed::DistributedCoordinator;
use llm_hw::HardwareProfile;
use llm_kernels::KernelDispatcher;
use llm_parser::LlmReader;
use std::io::{self, Write};

pub fn run_terminal_tui(model_path: &str) -> io::Result<()> {
    // 1. Probe hardware and init distributed coordinator with mock topology
    let hw_profile = HardwareProfile::probe();
    let _dispatcher = KernelDispatcher::select(&hw_profile);

    let mut coordinator = DistributedCoordinator::new(vec!["127.0.0.1:9091".to_string()]);
    // Populate a mock peer for TUI demo visualization
    let mut peers_guard = coordinator.peers.lock().unwrap();
    peers_guard.push(llm_hw::partitioner::PeerNodeProfile {
        name: "192.168.1.50:9091".to_string(),
        profile: HardwareProfile {
            backplane: llm_hw::CpuBackplane::Arm64(llm_hw::Arm64FeatureSet {
                has_sme2: true,
                has_sve2: true,
                has_dotprod: true,
            }),
            has_cuda: false,
            has_metal: true,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            benchmark: llm_hw::HardwareMicroBenchmark {
                prefill_gflops: 250.0,
                decode_gb_sec: 100.0,
                pcie_copy_gb_sec: 16.0,
                scheduler_latency_us: 1.2,
                allocator_ops_sec: 500000.0,
            },
        },
        link_type: llm_hw::partitioner::PeerLinkType::UsbC,
        ping_rtt_sec: 0.0015,
        free_vram_bytes: 8 * 1024 * 1024 * 1024,
    });
    drop(peers_guard);
    coordinator.solve_partitioning(32);

    // 2. Load model and runtime
    println!("\x1b[1;36mLoading model...\x1b[0m");
    let reader = LlmReader::new(model_path)?;
    let arch = reader.metadata.architecture.clone();
    let tokenizer = match crate::download::resolve_tokenizer(model_path, &reader) {
        Ok(tok) => tok,
        Err(e) => {
            println!("Error loading tokenizer: {}. Cannot proceed.", e);
            return Err(e);
        }
    };

    let runtime = llm_engine::runtime::TransformerRuntime::new(std::sync::Arc::new(reader))?;

    let prefix_cache = std::sync::Arc::new(std::sync::Mutex::new(
        llm_agent::MultimodalPrefixCache::new(),
    ));

    // Determine EOS tokens from architecture metadata
    let eos_tokens: Vec<u32> = {
        let a = arch.to_lowercase();
        if a.contains("gemma") {
            // Gemma-4: 1=<unk>, 106=<end_of_turn>, 107=<start_of_turn>
            // EOS is typically token 1 (</s>) but in Gemma chat it's 106
            vec![1, 106, 107]
        } else if a.contains("llama") || a.contains("mistral") {
            vec![2, 128009] // </s> and <|eot_id|>
        } else {
            vec![2] // generic EOS
        }
    };

    let simd_desc = match hw_profile.backplane {
        llm_hw::CpuBackplane::X86_64(x86) => {
            let mut features = Vec::new();
            if x86.has_amx { features.push("AMX"); }
            if x86.has_avx512_vnni { features.push("AVX512-VNNI"); }
            if x86.has_avx2 { features.push("AVX2"); }
            features.join(", ")
        }
        llm_hw::CpuBackplane::Arm64(arm) => {
            let mut features = Vec::new();
            if arm.has_sme2 { features.push("SME2"); }
            if arm.has_sve2 { features.push("SVE2"); }
            if arm.has_dotprod { features.push("DOTPROD"); }
            features.join(", ")
        }
        llm_hw::CpuBackplane::Generic => "Generic CPU".to_string(),
    };

    // 3. Clear Screen and Draw Header
    print!("\x1b[2J\x1b[1;1H");
    draw_tui_header(&simd_desc, &arch, model_path, &coordinator);

    // Conversation history for multi-turn
    let mut conversation: Vec<(String, String)> = Vec::new();

    let mut input = String::new();
    'chat_loop: loop {
        print!("\n\x1b[1;36mPrompt ❯\x1b[0m ");
        io::stdout().flush()?;

        input.clear();
        io::stdin().read_line(&mut input)?;
        let trimmed = input.trim();

        if trimmed.is_empty() {
            continue;
        }

        match trimmed {
            "/quit" | "/exit" => {
                println!("\x1b[1;33mExiting UIE playground. Goodbye!\x1b[0m");
                break;
            }
            "/clear" => {
                conversation.clear();
                print!("\x1b[2J\x1b[1;1H");
                draw_tui_header(&simd_desc, &arch, model_path, &coordinator);
                continue;
            }
            "/help" => {
                println!("\x1b[1;35mAvailable commands:\x1b[0m");
                println!("  /clear - Clear screen and reset conversation");
                println!("  /help  - Show this help message");
                println!("  /quit  - Exit");
                continue;
            }
            _ => {}
        }

        // Multimodal input detection
        let mut has_multimodal = false;
        let mut is_hit = false;
        let mut media_type = "";
        let mut media_hash = String::new();
        let prompt_lower = trimmed.to_lowercase();
        if prompt_lower.contains("<|image|>") || prompt_lower.contains(".png") || prompt_lower.contains(".jpg") {
            has_multimodal = true; media_type = "Image";
        } else if prompt_lower.contains("<|audio|>") || prompt_lower.contains(".wav") || prompt_lower.contains(".mp3") {
            has_multimodal = true; media_type = "Audio";
        } else if prompt_lower.contains("<|video|>") || prompt_lower.contains(".mp4") {
            has_multimodal = true; media_type = "Video";
        }
        if has_multimodal {
            let mock_raw_data = vec![42u8; 1024];
            let mut cache = prefix_cache.lock().unwrap();
            let (hash, _embeddings, hit) = cache.get_or_encode(&mock_raw_data, || {
                std::thread::sleep(std::time::Duration::from_millis(150));
                vec![0.5f32; 128]
            });
            is_hit = hit;
            media_hash = hash;
        }

        // Build the formatted prompt with chat template
        let formatted_prompt = match crate::format_chat_prompt(model_path, trimmed, &tokenizer, &arch) {
            Ok(p) => p,
            Err(_) => trimmed.to_string(),
        };

        println!("\x1b[2mProcessing...\x1b[0m");
        let start_instant = std::time::Instant::now();

        let token_ids = match tokenizer.encode(&formatted_prompt, true) {
            Ok(ids) => ids,
            Err(e) => {
                println!("Error encoding prompt: {}", e);
                continue;
            }
        };

        // Initialize KV caches with correct per-layer head dims
        let mut kv_caches = runtime.new_kv_cache(2048, runtime.kv_storage);

        // Prefill pass - run all prompt tokens through the model
        let mut pos = 0usize;
        let mut logits = Vec::new();
        for &tok in &token_ids {
            logits = match runtime.try_forward(&[tok], pos, &mut kv_caches) {
                Ok(l) => l,
                Err(e) => {
                    println!("\n\x1b[1;31m[Inference Error]\x1b[0m {}", e);
                    continue 'chat_loop;
                }
            };
            pos += 1;
        }
        let prefill_duration = start_instant.elapsed();

        if has_multimodal {
            if is_hit {
                println!("\x1b[1;35m[Multimodal Cache Hit] {} (Hash: {}) — bypassed encoder\x1b[0m", media_type, &media_hash[..8]);
            } else {
                println!("\x1b[1;33m[Multimodal Cache Miss] {} (Hash: {})\x1b[0m", media_type, &media_hash[..8]);
            }
        }

        let mut parser = llm_agent::reasoning::ThinkingParser::detect_from_model_path(model_path);
        if !parser.has_thinking {
            print!("\n\x1b[1;32m[Response]\x1b[0m\n");
            io::stdout().flush()?;
        }

        let decode_start = std::time::Instant::now();
        let max_new_tokens = 512;
        let mut tokens_count = 0usize;
        let mut in_thinking = false;
        let mut generated_text = String::new();

        for _ in 0..max_new_tokens {
            // Greedy decoding: pick the highest-logit token
            let next_token = logits
                .iter()
                .enumerate()
                .filter(|(_, &v)| v.is_finite())
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);

            // Stop on EOS
            if eos_tokens.contains(&next_token) {
                break;
            }

            tokens_count += 1;

            if let Ok(text) = tokenizer.decode(&[next_token], true) {
                let (delta, is_thought) = parser.process_chunk(&text);

                if parser.has_thinking {
                    if is_thought && !in_thinking {
                        print!("\n\x1b[1;33m[Thought Block]\x1b[0m\n\x1b[3m\x1b[90m");
                        in_thinking = true;
                    } else if !is_thought && in_thinking {
                        print!("\x1b[0m\n\n\x1b[1;32m[Response]\x1b[0m\n");
                        in_thinking = false;
                    }
                }

                print!("{}", delta);
                io::stdout().flush()?;
                generated_text.push_str(&delta);
            }

            logits = match runtime.try_forward(&[next_token], pos, &mut kv_caches) {
                Ok(l) => l,
                Err(e) => {
                    println!("\n\x1b[1;31m[Inference Error]\x1b[0m {}", e);
                    break;
                }
            };
            pos += 1;
        }

        if in_thinking {
            print!("\x1b[0m\n");
        }
        println!();

        // Save to conversation history
        if !generated_text.is_empty() {
            conversation.push((trimmed.to_string(), generated_text));
        }

        let decode_duration = decode_start.elapsed();
        let total_duration = start_instant.elapsed();
        let tps = if tokens_count > 0 {
            tokens_count as f64 / decode_duration.as_secs_f64()
        } else {
            0.0
        };

        println!("\x1b[2m─────────────────────────────────────────────────────────────────────────");
        println!(
            " Tokens: {}  │  Throughput: {:.1} tok/s  │  Prefill: {:.0}ms  │  Total: {:.0}ms",
            tokens_count, tps,
            prefill_duration.as_secs_f64() * 1000.0,
            total_duration.as_secs_f64() * 1000.0,
        );
        println!("─────────────────────────────────────────────────────────────────────────\x1b[0m");
    }

    Ok(())
}

fn draw_tui_header(simd: &str, arch: &str, path: &str, coordinator: &DistributedCoordinator) {
    let peers_guard = coordinator.peers.lock().unwrap();
    let peers_str = if peers_guard.is_empty() {
        "Single Node Mode".to_string()
    } else {
        peers_guard
            .iter()
            .map(|p| format!("{} ({:?})", p.name, p.link_type))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let path_short = if path.len() > 55 { &path[path.len()-55..] } else { path };

    println!("\x1b[1;34m┌────────────────────────────────────────────────────────────────────────┐");
    println!("│ \x1b[1;37mUIE Terminal Playground\x1b[1;34m                                                 │");
    println!("│ \x1b[1;30mModel:\x1b[1;32m  {:<63} \x1b[1;34m│", path_short);
    println!(
        "│ \x1b[1;30mArch:\x1b[1;36m   {:<15}\x1b[1;30m │ SIMD:\x1b[1;33m {:<38} \x1b[1;34m│",
        arch, simd
    );
    println!(
        "│ \x1b[1;30mTopology:\x1b[1;35m {:<60} \x1b[1;34m│",
        peers_str
    );
    println!("├────────────────────────────────────────────────────────────────────────┤");
    println!("│ \x1b[0mType prompts below. \x1b[1;35m/clear\x1b[0m to reset · \x1b[1;35m/help\x1b[0m for commands · \x1b[1;35m/quit\x1b[0m to exit  \x1b[1;34m│");
    println!("└────────────────────────────────────────────────────────────────────────┘\x1b[0m");
}
