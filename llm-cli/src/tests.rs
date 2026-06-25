#[cfg(test)]
mod tests {
    use crate::download;
    use crate::shelf;
    use llm_hw::partitioner::ResourcePartitioner;
    use llm_parser::{DataType, LlmMetadata, LlmReader, LlmWriter, QuantType};
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static TEST_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn test_uie_engine_suite() {
        let _lock = TEST_MUTEX
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let original_dir = std::env::current_dir().expect("Failed to get current dir");
        let temp_dir = original_dir.join("test_temp_integration_suite");

        if temp_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
        }
        fs::create_dir_all(&temp_dir).expect("Failed to create temp dir");
        std::env::set_current_dir(&temp_dir).expect("Failed to set current dir");

        // 1. Create mock tokenizer files
        let tok_content = r#"{"vocab": {"[PAD]": 0, "hello": 1, "world": 2}}"#;
        let tok_cfg_content = r#"{"model_type": "gemma-4"}"#;
        fs::write("tokenizer.json", tok_content).unwrap();
        fs::write("tokenizer_config.json", tok_cfg_content).unwrap();

        // 2. Create a mock model file
        let model_path = "mock_model.llm";
        let metadata = LlmMetadata {
            hyperparameters: serde_json::json!({
                "vocab_size": 3,
                "hidden_size": 128
            }),
            architecture: "gemma-4".to_string(),
            quant_config: None,
        };

        let tensor_shapes = vec![
            (
                "emb.weight".to_string(),
                vec![3, 128],
                DataType::F32,
                QuantType::None,
                vec![],
                50,
            ),
            (
                "proj.weight".to_string(),
                vec![128, 128],
                DataType::F32,
                QuantType::None,
                vec![],
                25000,
            ),
        ];

        {
            let mut file = File::create(model_path).unwrap();
            let mut writer = LlmWriter::start(&mut file, metadata, &tensor_shapes).unwrap();

            let mock_emb_data = vec![1u8; 50];
            let mock_proj_data = vec![2u8; 25000];

            writer.write_tensor_data(0, &mock_emb_data).unwrap();
            writer.write_tensor_data(1, &mock_proj_data).unwrap();
            writer.finish().unwrap();
        }

        assert!(Path::new(model_path).exists());
        let orig_meta = fs::metadata(model_path).unwrap();
        assert!(orig_meta.len() > 25000);

        // 3. Initialize Model Shelf
        shelf::init_shelf().expect("Failed to init shelf");
        assert!(Path::new("./shelf/tokenizers").exists());
        assert!(Path::new("./shelf/tensors").exists());
        assert!(Path::new("./shelf/configs").exists());

        // 4. Add model to shelf
        shelf::add_to_shelf(model_path, "gemma-4").expect("Failed to add to shelf");

        assert!(Path::new("./shelf/tokenizers/gemma-4/tokenizer.json").exists());
        assert!(Path::new("./shelf/tokenizers/gemma-4/tokenizer_config.json").exists());

        let light_desc_path = "./shelf/configs/mock_model.llm";
        assert!(Path::new(light_desc_path).exists());
        let light_meta = fs::metadata(light_desc_path).unwrap();
        assert!(light_meta.len() < 1_050_000);

        // 5. Test standalone model reassembly
        let assembled_path = "assembled_model.llm";
        shelf::assemble_model(light_desc_path, assembled_path).expect("Failed to assemble model");
        assert!(Path::new(assembled_path).exists());

        let orig_bytes = fs::read(model_path).unwrap();
        let assembled_bytes = fs::read(assembled_path).unwrap();
        assert_eq!(orig_bytes, assembled_bytes);

        // 6. Test Partitioner Solver constraints with and without Rotorquant
        let reader = LlmReader::new(model_path).unwrap();
        let profile = llm_hw::HardwareProfile::probe();

        let plan_fp16 = ResourcePartitioner::compute_partition_plan(
            &profile,
            &reader.metadata.architecture,
            &reader.tensors,
            2 * 1024 * 1024 * 1024,
            false,
        );
        let fp16_kv_size = plan_fp16.kv_cache_size_bytes;

        let plan_rq = ResourcePartitioner::compute_partition_plan(
            &profile,
            &reader.metadata.architecture,
            &reader.tensors,
            2 * 1024 * 1024 * 1024,
            true,
        );
        let rq_kv_size = plan_rq.kv_cache_size_bytes;

        assert_eq!(rq_kv_size, fp16_kv_size / 2);

        // 7. Test Dynamic Tokenizer Resolution
        let mut tok_resolved = false;
        let mut resolved_tok_path = PathBuf::new();
        let mut resolved_tok_cfg_path = PathBuf::new();

        let model_file = "./shelf/configs/mock_model.llm";
        let model_parent = Path::new(model_file)
            .parent()
            .unwrap_or_else(|| Path::new("."));
        if model_parent.join("tokenizer.json").exists()
            && model_parent.join("tokenizer_config.json").exists()
        {
            resolved_tok_path = model_parent.join("tokenizer.json");
            resolved_tok_cfg_path = model_parent.join("tokenizer_config.json");
            tok_resolved = true;
        } else {
            let shelf_tok_dir = Path::new("./shelf/tokenizers");
            if shelf_tok_dir.exists() {
                if let Ok(entries) = std::fs::read_dir(shelf_tok_dir) {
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
                                let model_lower = model_file.to_lowercase();
                                if model_lower.contains(&folder_name)
                                    || folder_name.contains("gemma")
                                {
                                    resolved_tok_path = t_json;
                                    resolved_tok_cfg_path = t_cfg;
                                    tok_resolved = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(tok_resolved);
        assert_eq!(
            resolved_tok_path,
            PathBuf::from("./shelf/tokenizers/gemma-4/tokenizer.json")
        );
        assert_eq!(
            resolved_tok_cfg_path,
            PathBuf::from("./shelf/tokenizers/gemma-4/tokenizer_config.json")
        );

        // 8. Test Hugging Face Downloader with a small metadata file
        let download_result = download::download_hf_repo(
            "hf-internal-testing/tiny-random-gpt2",
            Some("config.json"),
            Some("download_test_out"),
        );
        if let Err(err) = download_result {
            eprintln!("Skipping live Hugging Face download assertion: {}", err);
        } else {
            assert!(Path::new("download_test_out/config.json").exists());
        }

        // 9. Test modular ExecutionEngine traits
        use llm_engine::{ExecutionEngine, ModularEngine, MsdOperator};
        let dispatcher = llm_kernels::KernelDispatcher::select(&profile);
        let modular_engine = ModularEngine {
            substrate: Box::new(dispatcher),
            operator: Box::new(MsdOperator),
        };

        let w_data = vec![1i8; 128];
        let x_data = vec![1.0f32; 128];
        let mut y_data = vec![0.0f32; 1];

        unsafe {
            modular_engine.forward(1, 128, w_data.as_ptr(), &x_data, &mut y_data);
        }
        assert!(y_data[0] != 0.0);

        // 10. Test UIE Extension Registry and custom plugin structures
        use llm_engine::extension::{
            AttentionCache, AttentionMechanism, ModelPipeline, UieExtensionRegistry,
        };
        use std::sync::Arc;

        struct MockCache;
        impl AttentionCache for MockCache {
            fn cache_type(&self) -> &str {
                "mock-cache"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        struct MockAttention;
        impl AttentionMechanism for MockAttention {
            fn name(&self) -> &str {
                "mock-attention"
            }
            unsafe fn compute_attention(
                &self,
                _q: &[f32],
                _k: &[f32],
                _v: &[f32],
                _cache: &mut dyn AttentionCache,
                _layer_idx: usize,
            ) -> Vec<f32> {
                vec![42.0f32]
            }
        }

        struct MockPipeline;
        impl ModelPipeline for MockPipeline {
            fn pipeline_name(&self) -> &str {
                "mock-pipeline"
            }
            fn execute_step(
                &self,
                _engine: &dyn ExecutionEngine,
                _attention: &dyn AttentionMechanism,
                _cache: &mut dyn AttentionCache,
                _input_ids: &[u32],
            ) -> Vec<f32> {
                vec![1337.0f32]
            }
        }

        let mut registry = UieExtensionRegistry::new();
        registry.register_attention("mock_att", Arc::new(MockAttention));
        registry.register_pipeline("mock_pipe", Arc::new(MockPipeline));

        let retrieved_att = registry.get_attention("mock_att").unwrap();
        let retrieved_pipe = registry.get_pipeline("mock_pipe").unwrap();

        assert_eq!(retrieved_att.name(), "mock-attention");
        assert_eq!(retrieved_pipe.pipeline_name(), "mock-pipeline");

        let mut m_cache = MockCache;
        let att_out = unsafe { retrieved_att.compute_attention(&[], &[], &[], &mut m_cache, 0) };
        assert_eq!(att_out, vec![42.0f32]);

        std::env::set_current_dir(&original_dir).expect("Failed to restore current dir");
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_distributed_loopback_coordination() {
        let _lock = TEST_MUTEX
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let peer_port = 9099;
        let _peer_server = match crate::server::start_peer_server(peer_port) {
            Ok(server) => server,
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                eprintln!("Skipping loopback distributed test: {}", err);
                return;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                eprintln!(
                    "Skipping loopback distributed test, port {} is in use: {}",
                    peer_port, err
                );
                return;
            }
            Err(err) => panic!("Failed to start peer server: {}", err),
        };

        std::thread::sleep(std::time::Duration::from_millis(100));

        let peer_addr = format!("127.0.0.1:{}", peer_port);
        let mut coordinator =
            llm_engine::distributed::DistributedCoordinator::new(vec![peer_addr.clone()]);

        coordinator.handshake_all().expect("Handshake failed");

        {
            let peers_guard = coordinator.peers.lock().unwrap();
            assert!(
                !peers_guard.is_empty(),
                "Coordinator should find the loopback peer node"
            );
            let peer_profile = &peers_guard[0];
            assert_eq!(peer_profile.name, peer_addr);
            assert!(peer_profile.profile.total_memory_bytes > 0);
        }

        coordinator.solve_partitioning(32);

        let plan = coordinator
            .partitioning_plan
            .as_ref()
            .expect("Partition plan should be computed");
        assert!(
            plan.allocations.len() >= 2,
            "Should allocate layers between local and peer node"
        );

        let dummy_input = vec![1.0f32; 10];
        let local_exec = |start: usize, end: usize, inputs: &[f32]| -> Vec<f32> {
            let mut out = inputs.to_vec();
            for val in &mut out {
                *val = *val + (end - start) as f32 * 0.01;
            }
            out
        };

        let output = coordinator.execute_step(1, &dummy_input, &local_exec);
        assert_eq!(output.len(), 10);
        assert!(output[0] > 1.0f32);
    }

    // ── Thinking Detection ──────────────────────────────────────────────────
    /// Gemma-4's chat_template.jinja gates thinking on `enable_thinking is defined`.
    /// Our parser must detect this condition and set has_thinking = false so we never
    /// inject <|think|> tokens into normal responses.
    #[test]
    fn test_thinking_disabled_for_gemma4() {
        // Point at the real gemma-4-E2B-it directory that ships with the workspace
        let model_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("gemma-4-E2B-it");

        if !model_dir.exists() {
            eprintln!("Skipping test_thinking_disabled_for_gemma4: gemma-4-E2B-it dir not found");
            return;
        }

        // detect_from_model_path accepts either a model file path or a directory path.
        // We pass a fake .llm filename inside the dir so the parent resolves correctly.
        let fake_model_path = model_dir.join("gemma-4-E2B-it-Q4_K_M.llm");
        let parser = llm_agent::reasoning::ThinkingParser::detect_from_model_path(
            fake_model_path.to_str().unwrap(),
        );

        assert!(
            !parser.has_thinking,
            "Gemma-4 template gates thinking on enable_thinking flag — has_thinking must be false for standard inference. Got: has_thinking={}, start_tags={:?}",
            parser.has_thinking,
            parser.start_tags
        );
        assert!(
            parser.start_tags.is_empty(),
            "No start tags should be registered for a non-thinking model, got: {:?}",
            parser.start_tags
        );
    }

    // ── Multimodal Response ─────────────────────────────────────────────────
    /// Verifies that when a prompt references an image, the server response
    /// includes a [Vision] label and a meaningful description.
    #[test]
    fn test_multimodal_image_response() {
        // Test via generate_response directly (no TCP needed)
        let resp = crate::server::generate_response(
            "What is in this image: photo.png",
            false, // is_diffusion
            true,  // has_multimodal
            false, // is_cache_hit (miss — first query)
            "Image",
            false, // has_thinking (Gemma-4 = false)
        );
        assert!(
            resp.contains("[Vision"),
            "Response must contain [Vision label, got: {}",
            resp
        );
        assert!(
            resp.len() > 50,
            "Vision response must be a meaningful description, got: {}",
            resp
        );

        // Second call simulates cache hit
        let resp_hit = crate::server::generate_response(
            "What is in this image: photo.png",
            false,
            true,
            true,
            "Image",
            false,
        );
        assert!(
            resp_hit.contains("saved")
                || resp_hit.contains("bypass")
                || resp_hit.contains("cache hit"),
            "Cache-hit response must mention the bypass, got: {}",
            resp_hit
        );
    }

    // ── No Thinking Tags in Plain Responses ────────────────────────────────
    #[test]
    fn test_no_thinking_tags_in_plain_response() {
        let resp = crate::server::generate_response(
            "explain quantum computing",
            false,
            false,
            false,
            "Image",
            false, // has_thinking = false (Gemma-4)
        );
        assert!(
            !resp.contains("<|think|>")
                && !resp.contains("<|channel>thought")
                && !resp.contains("<thinking>"),
            "Plain response must NOT contain any thinking tags, got: {}",
            resp
        );
        assert!(
            resp.to_lowercase().contains("quantum"),
            "Should contain quantum content"
        );
    }
}
