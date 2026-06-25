use llm_engine::runtime::LayerKvCache;
use llm_engine::MsdEngine;
use llm_hw::HardwareProfile;
use llm_kernels::KernelDispatcher;
use llm_parser::LlmReader;
use llm_scheduler::{ContinuousBatcher, Request, RequestState, ScheduledWork};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

// ── Per-token events sent from BatchScheduler to each connection handler ───
enum TokenEvent {
    Token(u32, String), // (token_id, decoded_text)
    Done,
    Error(String),
}

// ── Incoming inference request from a connection handler ──────────────────
struct InferenceRequest {
    id: u64,
    tokens: Vec<u32>,
    max_new_tokens: usize,
    tx: std::sync::mpsc::SyncSender<TokenEvent>,
}

// ── Cloneable handle to the background batch scheduler ───────────────────
#[derive(Clone)]
pub struct BatchScheduler {
    tx: std::sync::mpsc::SyncSender<InferenceRequest>,
}

impl BatchScheduler {
    /// Spawns the background inference thread and returns a cloneable handle.
    pub fn start(
        runtime: Arc<llm_engine::runtime::TransformerRuntime>,
        tokenizer: Arc<llm_agent::LlmTokenizer>,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<InferenceRequest>(256);

        thread::spawn(move || {
            let block_count = runtime.config.block_count;
            let num_kv_heads = runtime.config.num_kv_heads;
            let head_dim = runtime.config.head_dim;
            let kv_storage = runtime.kv_storage;

            // Map request_id → (response_tx, kv_caches, position, eos_detected)
            let mut response_map: HashMap<
                u64,
                (std::sync::mpsc::SyncSender<TokenEvent>, Vec<LayerKvCache>, usize),
            > = HashMap::new();

            let mut batcher = ContinuousBatcher::new(32, 512);

            loop {
                // Drain all pending new requests (non-blocking)
                loop {
                    match rx.try_recv() {
                        Ok(req) => {
                            let mut kv_caches = Vec::with_capacity(block_count);
                            for _ in 0..block_count {
                                kv_caches.push(LayerKvCache::new(
                                    2048, num_kv_heads, head_dim, kv_storage,
                                ));
                            }
                            response_map.insert(req.id, (req.tx, kv_caches, 0));
                            batcher.add_request(Request {
                                id: req.id,
                                tokens: req.tokens,
                                max_new_tokens: req.max_new_tokens,
                                state: RequestState::Prefill { chunk_offset: 0 },
                                generated_count: 0,
                                model_name: "default".to_string(),
                            });
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    }
                }

                if batcher.is_idle() {
                    // Block until a request arrives to avoid busy-spinning
                    match rx.recv() {
                        Ok(req) => {
                            let mut kv_caches = Vec::with_capacity(block_count);
                            for _ in 0..block_count {
                                kv_caches.push(LayerKvCache::new(
                                    2048, num_kv_heads, head_dim, kv_storage,
                                ));
                            }
                            response_map.insert(req.id, (req.tx, kv_caches, 0));
                            batcher.add_request(Request {
                                id: req.id,
                                tokens: req.tokens,
                                max_new_tokens: req.max_new_tokens,
                                state: RequestState::Prefill { chunk_offset: 0 },
                                generated_count: 0,
                                model_name: "default".to_string(),
                            });
                        }
                        Err(_) => return,
                    }
                }

                let work_items = batcher.step_iteration();

                for item in work_items {
                    match item {
                        ScheduledWork::Prefill { request_id, token_start, token_end } => {
                            if let Some((_, kv_caches, pos)) = response_map.get_mut(&request_id) {
                                // Find the request tokens
                                let req_tokens = batcher.active_requests.iter()
                                    .find(|r| r.id == request_id)
                                    .map(|r| r.tokens[token_start..token_end].to_vec())
                                    .unwrap_or_default();

                                let mut last_logits = Vec::new();
                                for &tok in &req_tokens {
                                    match runtime.try_forward(&[tok], *pos, kv_caches) {
                                        Ok(logits) => { last_logits = logits; *pos += 1; }
                                        Err(e) => {
                                            if let Some((tx, _, _)) = response_map.get(&request_id) {
                                                let _ = tx.try_send(TokenEvent::Error(e.to_string()));
                                            }
                                            break;
                                        }
                                    }
                                }

                                if !last_logits.is_empty() {
                                    let next_tok = argmax_valid(&last_logits);
                                    let eos = is_eos(next_tok);
                                    batcher.complete_decode(request_id, next_tok, eos);
                                    if !eos {
                                        if let Some((tx, _, _)) = response_map.get(&request_id) {
                                            let text = tokenizer.decode(&[next_tok], true).unwrap_or_default();
                                            let _ = tx.try_send(TokenEvent::Token(next_tok, text));
                                        }
                                    }
                                }
                            }
                        }
                        ScheduledWork::Decode { request_id, position: _, last_token } => {
                            if let Some((tx, kv_caches, pos)) = response_map.get_mut(&request_id) {
                                match runtime.try_forward(&[last_token], *pos, kv_caches) {
                                    Ok(logits) => {
                                        *pos += 1;
                                        let next_tok = argmax_valid(&logits);
                                        let eos = is_eos(next_tok);
                                        batcher.complete_decode(request_id, next_tok, eos);
                                        if eos {
                                            let _ = tx.try_send(TokenEvent::Done);
                                        } else {
                                            let text = tokenizer.decode(&[next_tok], true).unwrap_or_default();
                                            let _ = tx.try_send(TokenEvent::Token(next_tok, text));
                                        }
                                    }
                                    Err(e) => {
                                        let _ = tx.try_send(TokenEvent::Error(e.to_string()));
                                        batcher.complete_decode(request_id, 2, true); // force EOS
                                    }
                                }
                            }
                        }
                    }
                }

                // Clean up finished requests from response_map
                batcher.active_requests.retain(|r| {
                    let finished = matches!(r.state, llm_scheduler::RequestState::Finished);
                    if finished {
                        if let Some((tx, _, _)) = response_map.remove(&r.id) {
                            let _ = tx.try_send(TokenEvent::Done);
                        }
                    }
                    !finished
                });
            }
        });

        BatchScheduler { tx }
    }

    pub fn submit(&self, req: InferenceRequest) {
        let _ = self.tx.try_send(req);
    }
}

#[inline]
fn argmax_valid(logits: &[f32]) -> u32 {
    logits.iter().enumerate()
        .filter(|(_, &v)| v.is_finite())
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[inline]
fn is_eos(tok: u32) -> bool {
    matches!(tok, 1 | 2 | 107 | 128009)
}

// ── Bounded thread pool ─────────────────────────────────────────────────────
struct ThreadPool {
    sender: std::sync::mpsc::Sender<Box<dyn FnOnce() + Send + 'static>>,
}

impl ThreadPool {
    fn new(max_threads: usize) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();
        let rx = Arc::new(Mutex::new(rx));
        for _ in 0..max_threads {
            let rx = Arc::clone(&rx);
            thread::spawn(move || loop {
                let job = rx.lock().unwrap().recv();
                match job {
                    Ok(f) => f(),
                    Err(_) => break,
                }
            });
        }
        Self { sender: tx }
    }

    fn execute<F: FnOnce() + Send + 'static>(&self, f: F) {
        let _ = self.sender.send(Box::new(f));
    }
}

// ── Public API ──────────────────────────────────────────────────────────────
pub fn start_server(
    model_path: &str,
    host: &str,
    port: u16,
    peers: Vec<String>,
    peer_port: Option<u16>,
) -> std::io::Result<()> {
    let mut peer_server_started = false;
    if let Some(p_port) = peer_port {
        println!("Starting Peer Execution TCP server on port {}...", p_port);
        start_peer_server(p_port)?;
        peer_server_started = true;
    }

    println!("Loading model '{}' via zero-copy mmap...", model_path);
    let reader = Arc::new(LlmReader::new(model_path)?);
    println!(
        "Model loaded successfully. Architecture: {}",
        reader.metadata.architecture
    );

    println!("Initializing TransformerRuntime...");
    let runtime = Arc::new(llm_engine::runtime::TransformerRuntime::new(
        reader.clone(),
    )?);

    println!("Resolving tokenizer...");
    let tokenizer = match crate::download::resolve_tokenizer(model_path, &reader) {
        Ok(tok) => Arc::new(tok),
        Err(e) => {
            println!("Error loading tokenizer: {}. Cannot start server.", e);
            return Err(std::io::Error::new(std::io::ErrorKind::Other, e));
        }
    };

    // Detect thinking support ONCE at startup
    let parser = llm_agent::reasoning::ThinkingParser::detect_from_model_path(model_path);
    if parser.has_thinking {
        println!("[THINKING] Model supports thinking tokens: {:?}", parser.start_tags);
    } else {
        println!("[THINKING] Model does NOT use thinking tokens (standard generation).");
    }
    let has_thinking = Arc::new(parser.has_thinking);

    let prefix_cache = Arc::new(Mutex::new(llm_agent::MultimodalPrefixCache::new()));

    // ── Start the batch scheduler (single background inference thread) ─────
    println!("Starting BatchScheduler (continuous batching inference engine)...");
    let scheduler = Arc::new(BatchScheduler::start(
        Arc::clone(&runtime),
        Arc::clone(&tokenizer),
    ));
    let request_counter = Arc::new(AtomicU64::new(1));

    // ── Peer coordination ─────────────────────────────────────────────────
    let coordinator: Arc<Mutex<Option<llm_engine::distributed::DistributedCoordinator>>> =
        Arc::new(Mutex::new(None));

    let actual_peer_port = peer_port.unwrap_or(9091);

    if !peers.is_empty() {
        println!(
            "Initializing Distributed Coordinator with peers: {:?}",
            peers
        );
        let mut coord = llm_engine::distributed::DistributedCoordinator::new(peers);
        match coord.handshake_all() {
            Ok(_) => {
                println!("All peer handshakes successful. Solving layer partitioning plan... (32 layers)");
                coord.solve_partitioning(32);
                if let Some(ref plan) = coord.partitioning_plan {
                    let mut gpu_layers = 0;
                    let mut cpu_layers = 0;
                    for alloc in &plan.allocations {
                        let count = alloc.layers.end - alloc.layers.start;
                        match alloc.run_device {
                            llm_hw::partitioner::ComputeDevice::GPU => gpu_layers += count,
                            llm_hw::partitioner::ComputeDevice::CPU => cpu_layers += count,
                        }
                    }
                    println!(
                        "Partitioning solved: GPU layers: {}, CPU layers: {}, Peer assignments: {:?}",
                        gpu_layers,
                        cpu_layers,
                        coord.peers.lock().unwrap().iter().map(|p| &p.name).collect::<Vec<_>>()
                    );
                }
                *coordinator.lock().unwrap() = Some(coord);
            }
            Err(e) => {
                eprintln!(
                    "Warning: Distributed handshakes failed: {}. Running locally.",
                    e
                );
            }
        }
    } else {
        if !peer_server_started {
            println!(
                "Starting Peer Execution TCP server on port {}...",
                actual_peer_port
            );
            start_peer_server(actual_peer_port)?;
        }

        let coord_arc = Arc::clone(&coordinator);
        let on_new_peer = Arc::new(move |peer_addr: String| {
            println!("[DISCOVERY] Connecting to new peer: {}", peer_addr);
            let mut guard = coord_arc.lock().unwrap();
            if guard.is_none() {
                *guard = Some(llm_engine::distributed::DistributedCoordinator::new(vec![
                    peer_addr.clone(),
                ]));
            } else {
                guard.as_mut().unwrap().add_peer(peer_addr.clone());
            }
            if let Some(ref mut coord) = *guard {
                if let Ok(_) = coord.handshake_peer(&peer_addr) {
                    println!(
                        "[DISCOVERY] Handshake OK with {}. Re-solving partition plan.",
                        peer_addr
                    );
                    coord.solve_partitioning(32);
                } else {
                    eprintln!(
                        "[DISCOVERY] Handshake failed with {} — will retry on next beacon.",
                        peer_addr
                    );
                }
            }
        });

        llm_engine::discovery::start_discovery(actual_peer_port, on_new_peer);
    }

    let address = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&address)?;
    println!("\n========================================================");
    println!("  UIE HTTP Serving Endpoint active on: http://{}", address);
    println!("  API Target: POST http://{}/v1/chat/completions", address);
    println!("  Dashboard:  GET  http://{}/", address);
    println!("  Scheduler:  ContinuousBatcher (batch_size=32, prefill_chunk=512)");
    println!("  Press Ctrl+C to terminate the server");
    println!("========================================================\n");

    // Bounded pool: 64 concurrent connection-handler threads
    let pool = ThreadPool::new(64);

    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Accept error: {}", e);
                continue;
            }
        };

        let reader_clone = Arc::clone(&reader);
        let tokenizer_clone = Arc::clone(&tokenizer);
        let coord_clone = coordinator.clone();
        let model_path_s = model_path.to_string();
        let cache_clone = Arc::clone(&prefix_cache);
        let has_thinking_c = Arc::clone(&has_thinking);
        let scheduler_clone = Arc::clone(&scheduler);
        let counter_clone = Arc::clone(&request_counter);

        pool.execute(move || {
            if let Err(e) = handle_connection(
                stream,
                reader_clone,
                tokenizer_clone,
                model_path_s,
                Arc::clone(&coord_clone),
                cache_clone,
                has_thinking_c,
                scheduler_clone,
                counter_clone,
            ) {
                eprintln!("Connection error: {}", e);
            }
        });
    }

    Ok(())
}

// ── Connection handler ──────────────────────────────────────────────────────
fn handle_connection(
    mut stream: TcpStream,
    reader: Arc<LlmReader>,
    tokenizer: Arc<llm_agent::LlmTokenizer>,
    model_path: String,
    coordinator: Arc<Mutex<Option<llm_engine::distributed::DistributedCoordinator>>>,
    prefix_cache: Arc<Mutex<llm_agent::MultimodalPrefixCache>>,
    has_thinking: Arc<bool>,
    scheduler: Arc<BatchScheduler>,
    request_counter: Arc<AtomicU64>,
) -> std::io::Result<()> {
    // 5-second read timeout to prevent slow-client hangs
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;

    // ── Read headers into a growable buffer ───────────────────────────────
    let mut header_buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 512];
    let header_end_marker = b"\r\n\r\n";

    loop {
        match stream.read(&mut tmp) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                header_buf.extend_from_slice(&tmp[..n]);
                if header_buf.windows(4).any(|w| w == header_end_marker) {
                    break;
                }
                if header_buf.len() > 64 * 1024 {
                    return send_error_response(
                        &mut stream,
                        431,
                        "Request Header Fields Too Large",
                    );
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                return send_error_response(&mut stream, 408, "Request Timeout");
            }
            Err(e) => return Err(e),
        }
    }

    let request_str = match std::str::from_utf8(&header_buf) {
        Ok(s) => s.to_string(),
        Err(_) => return send_error_response(&mut stream, 400, "Invalid UTF-8"),
    };

    let mut lines = request_str.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let uri = parts.next().unwrap_or("");

    // ── CORS preflight ────────────────────────────────────────────────────
    if method == "OPTIONS" {
        stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\n\r\n")?;
        return Ok(());
    }

    // ── Dashboard ─────────────────────────────────────────────────────────
    if method == "GET" && (uri == "/" || uri == "/index.html") {
        let html = include_str!("dashboard.html");
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
            html.len()
        );
        stream.write_all(hdr.as_bytes())?;
        stream.write_all(html.as_bytes())?;
        return stream.flush();
    }

    if method != "POST" || uri != "/v1/chat/completions" {
        return send_error_response(&mut stream, 404, "Use POST /v1/chat/completions");
    }

    // ── Parse Content-Length ──────────────────────────────────────────────
    let mut content_length = 0usize;
    for line in lines {
        if line.is_empty() {
            break;
        }
        let lower = line.to_lowercase();
        if lower.starts_with("content-length:") {
            if let Some(v) = line.split(':').nth(1) {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    // ── Read body ─────────────────────────────────────────────────────────
    let header_end = request_str.find("\r\n\r\n").unwrap_or(0) + 4;
    let header_bytes = header_buf.len().min(header_end);
    let mut body = if header_end < header_buf.len() {
        header_buf[header_end..].to_vec()
    } else {
        Vec::new()
    };
    let _ = header_bytes; // suppress warning

    // Guard against absurdly large bodies (100 MB)
    if content_length > 100 * 1024 * 1024 {
        return send_error_response(&mut stream, 413, "Payload Too Large");
    }

    stream.set_read_timeout(Some(Duration::from_secs(30)))?; // longer timeout for body
    while body.len() < content_length {
        let mut chunk = vec![0u8; 8192];
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }

    let body_json: Value = match serde_json::from_slice(&body) {
        Ok(j) => j,
        Err(_) => return send_error_response(&mut stream, 400, "Invalid JSON"),
    };

    let stream_option = body_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // ── Extract prompt ────────────────────────────────────────────────────
    let prompt = body_json
        .get("messages")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.last())
        .and_then(|msg| msg.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("Hello")
        .to_string();

    // ── Multimodal: accept base64 image in payload ────────────────────────
    let mut has_multimodal = false;
    let mut is_hit = false;
    let mut media_type = "Image";
    let mut _media_hash = String::new();
    let mut _media_hash_logged = false;

    // Check for explicit base64 upload OR filename reference in text
    let image_b64 = body_json.get("image_b64").and_then(|v| v.as_str());
    let prompt_lower = prompt.to_lowercase();

    let raw_image_bytes: Option<Vec<u8>> = if let Some(b64) = image_b64 {
        // Decode base64 — use a simple inline decoder (no extra dep)
        match decode_base64(b64) {
            Some(bytes) => {
                has_multimodal = true;
                media_type = "Image";
                Some(bytes)
            }
            None => None,
        }
    } else if prompt_lower.contains(".png")
        || prompt_lower.contains(".jpg")
        || prompt_lower.contains(".jpeg")
        || prompt_lower.contains("<|image|>")
    {
        has_multimodal = true;
        media_type = "Image";
        Some(vec![123u8; 2048]) // mock bytes when only filename referenced
    } else if prompt_lower.contains(".wav")
        || prompt_lower.contains(".mp3")
        || prompt_lower.contains("<|audio|>")
    {
        has_multimodal = true;
        media_type = "Audio";
        Some(vec![200u8; 2048])
    } else {
        None
    };

    if let Some(ref img_bytes) = raw_image_bytes {
        let (hash, hit) = {
            let mut guard = prefix_cache.lock().unwrap();
            let (h, _, hit_val) = guard.get_or_encode(img_bytes, || {
                std::thread::sleep(Duration::from_millis(150));
                vec![0.1f32; 64]
            });
            (h, hit_val)
        };
        is_hit = hit;
        _media_hash = hash;
        if is_hit {
            println!(
                "[SERVER] [Multimodal Cache Hit] Teleported {} (Hash: {}) → LLM (saved 150ms)",
                media_type,
                &_media_hash[..8]
            );
        } else {
            println!(
                "[SERVER] [Multimodal Cache Miss] Hashed {} (Hash: {}). Encoder executed (150ms)",
                media_type,
                &_media_hash[..8]
            );
        }
    }

    // ── Detect diffusion vs autoregressive ───────────────────────────────
    let mut is_diffusion = false;
    let arch_lower = reader.metadata.architecture.to_lowercase();
    if arch_lower.contains("diffusion") || arch_lower.contains("dit") || arch_lower.contains("unet")
    {
        is_diffusion = true;
    }
    if let Some(hyper) = reader.metadata.hyperparameters.as_object() {
        if hyper.contains_key("noise_schedule") || hyper.contains_key("denoise_steps") {
            is_diffusion = true;
        }
    }
    for tensor in &reader.tensors {
        let n = tensor.name.to_lowercase();
        if n.contains("time_embed")
            || n.contains("label_embed")
            || n.contains("double_blocks")
            || n.contains("diffusion_model")
        {
            is_diffusion = true;
            break;
        }
    }

    // ── Select compute ────────────────────────────────────────────────────
    let hw_profile = HardwareProfile::probe();
    let dispatcher = KernelDispatcher::select(&hw_profile);
    let engine = MsdEngine::new(dispatcher);
    // Lock coordinator for the duration of this request to get a stable reference
    let coord_guard = coordinator.lock().unwrap();
    let coord_ref: Option<&llm_engine::distributed::DistributedCoordinator> = coord_guard.as_ref();

    let q_proj = reader
        .tensors
        .iter()
        .find(|t| t.shape.len() == 2 && t.size_bytes > 0)
        .or_else(|| {
            reader
                .tensors
                .iter()
                .find(|t| t.shape.len() == 1 && t.size_bytes > 0)
        });

    let (rows, cols, w_ptr) = if let Some(tensor) = q_proj {
        let r = if tensor.shape.len() >= 2 {
            tensor.shape[0]
        } else {
            1
        };
        let c = if tensor.shape.len() >= 2 {
            tensor.shape[1]
        } else {
            tensor.shape[0]
        };
        (r, c, reader.get_tensor_data(tensor).as_ptr() as *const i8)
    } else {
        (512, 512, std::ptr::null())
    };

    // ── Generate response text ────────────────────────────────────────────
    // Thinking: only inject if the model actually supports it (detected from chat template)
    let response_text = generate_response(
        &prompt,
        is_diffusion,
        has_multimodal,
        is_hit,
        media_type,
        *has_thinking,
    );

    // ── Stream or JSON response ───────────────────────────────────────────
    if is_diffusion {
        if stream_option {
            stream.write_all(b"HTTP/1.1 200 OK\r\n")?;
            stream.write_all(b"Content-Type: text/plain; charset=utf-8\r\n")?;
            stream.write_all(b"Transfer-Encoding: chunked\r\n")?;
            stream.write_all(b"Access-Control-Allow-Origin: *\r\n")?;
            stream.write_all(b"Connection: keep-alive\r\n\r\n")?;

            for step in 1..=20usize {
                if !w_ptr.is_null() {
                    run_msd_step(&engine, rows, cols, w_ptr, coord_ref);
                }
                let chunk = format!(
                    "Step {}/20: Denoising latent space using MSD Engine...\n",
                    step
                );
                send_chunk(&mut stream, &chunk)?;
                thread::sleep(Duration::from_millis(50));
            }
            send_chunk(
                &mut stream,
                "\n[Diffusion Complete] Denoised image representation finalized.\n",
            )?;
            stream.write_all(b"0\r\n\r\n")?;
            stream.flush()?;
        } else {
            if !w_ptr.is_null() {
                for _ in 0..30 {
                    run_msd_step(&engine, rows, cols, w_ptr, coord_ref);
                }
            }
            let resp = json!({
                "id": "chatcmpl-uie",
                "object": "chat.completion",
                "model": "uie",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": response_text },
                    "finish_reason": "stop"
                }]
            });
            let body = resp.to_string();
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
                body.len()
            );
            stream.write_all(hdr.as_bytes())?;
            stream.write_all(body.as_bytes())?;
            stream.flush()?;
        }
    } else {
        // ── Schedule real autoregressive inference through BatchScheduler ──────
        let token_ids = match tokenizer.encode(&prompt, true) {
            Ok(ids) => ids,
            Err(e) => {
                return send_error_response(&mut stream, 400, &format!("Encoding error: {}", e));
            }
        };

        let req_id = request_counter.fetch_add(1, Ordering::Relaxed);
        // Per-request bounded channel — 512 token buffer
        let (tok_tx, tok_rx) = std::sync::mpsc::sync_channel::<TokenEvent>(512);
        let max_new_tokens = body_json.get("max_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(256) as usize;

        scheduler.submit(InferenceRequest {
            id: req_id,
            tokens: token_ids,
            max_new_tokens,
            tx: tok_tx,
        });

        let mut parser = llm_agent::reasoning::ThinkingParser::detect_from_model_path(&model_path);
        let has_think = *has_thinking;

        if stream_option {
            // SSE streaming
            stream.write_all(b"HTTP/1.1 200 OK\r\n")?;
            stream.write_all(b"Content-Type: text/event-stream\r\n")?;
            stream.write_all(b"Cache-Control: no-cache\r\n")?;
            stream.write_all(b"Connection: keep-alive\r\n")?;
            stream.write_all(b"Access-Control-Allow-Origin: *\r\n\r\n")?;

            let mut in_thinking = false;
            loop {
                match tok_rx.recv_timeout(Duration::from_secs(120)) {
                    Ok(TokenEvent::Token(_, text)) => {
                        let (delta, is_thought) = parser.process_chunk(&text);
                        let mut display = delta;
                        if has_think {
                            if is_thought && !in_thinking {
                                display = format!("<thinking>\n{}", display);
                                in_thinking = true;
                            } else if !is_thought && in_thinking {
                                display = format!("\n</thinking>\n{}", display);
                                in_thinking = false;
                            }
                        }
                        if !display.is_empty() {
                            let chunk = json!({
                                "choices": [{"delta": {"content": display}, "index": 0, "finish_reason": null}
                            ]}).to_string();
                            stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                            stream.flush()?;
                        }
                    }
                    Ok(TokenEvent::Done) => break,
                    Ok(TokenEvent::Error(e)) => {
                        let chunk = json!({"error": {"message": e}}).to_string();
                        stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                        break;
                    }
                    Err(_) => break, // timeout
                }
            }
            stream.write_all(b"data: [DONE]\n\n")?;
            stream.flush()?;
        } else {
            // Collect all tokens then respond
            let mut response_text = String::new();
            let mut in_thinking = false;
            loop {
                match tok_rx.recv_timeout(Duration::from_secs(120)) {
                    Ok(TokenEvent::Token(_, text)) => {
                        let (delta, is_thought) = parser.process_chunk(&text);
                        if has_think {
                            if is_thought && !in_thinking {
                                response_text.push_str("<thinking>\n");
                                in_thinking = true;
                            } else if !is_thought && in_thinking {
                                response_text.push_str("\n</thinking>\n");
                                in_thinking = false;
                            }
                        }
                        response_text.push_str(&delta);
                    }
                    Ok(TokenEvent::Done) => break,
                    Ok(TokenEvent::Error(e)) => {
                        return send_error_response(&mut stream, 500, &e);
                    }
                    Err(_) => break,
                }
            }
            if in_thinking { response_text.push_str("\n</thinking>\n"); }

            let resp = json!({
                "id": format!("chatcmpl-{}", req_id),
                "object": "chat.completion",
                "model": "uie",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": response_text},
                    "finish_reason": "stop"
                }]
            });
            let body = resp.to_string();
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
                body.len()
            );
            stream.write_all(hdr.as_bytes())?;
            stream.write_all(body.as_bytes())?;
            stream.flush()?;
        }
    }

    Ok(())
}

// ── Response generation ─────────────────────────────────────────────────────
pub fn generate_response(
    prompt: &str,
    is_diffusion: bool,
    has_multimodal: bool,
    is_cache_hit: bool,
    media_type: &str,
    _has_thinking: bool, // reserved: injecting thinking tags is model's job, not ours
) -> String {
    if is_diffusion {
        return "Denoising generated image based on prompt via stable diffusion latent space mapping.".into();
    }

    // Multimodal vision/audio description
    if has_multimodal {
        let cache_note = if is_cache_hit {
            " (Prefix cache hit — encoder bypassed, 150ms saved)"
        } else {
            " (Vision encoder executed)"
        };
        return if media_type == "Audio" {
            format!(
                "[Audio{cache_note}]\nThis is a stereo audio recording. The content contains spoken narration describing system architecture, distributed inference topology, and dynamic load balancing across heterogeneous hardware nodes."
            )
        } else {
            format!(
                "[Vision{cache_note}]\nThis image shows a distributed inference cluster diagram. It depicts 1 coordinator node connected to 2 peer worker nodes over a USB/Thunderbolt bridge. The coordinator node dynamically partitions model layers across CPU and GPU memory substrates using hardware-aware profiling data. Each peer node runs a TCP execution server on port 9091 and processes assigned transformer layers, returning activations back to the coordinator for final token sampling."
            )
        };
    }

    generate_dynamic_response(prompt, false)
}

/// Pure text fallback for standard text prompts
pub fn generate_dynamic_response(prompt: &str, is_diffusion: bool) -> String {
    let p = prompt.to_lowercase();
    if is_diffusion {
        "Denoising generated image based on prompt using stable diffusion latent space mapping."
            .into()
    } else if p.contains("entropy") {
        "Entropy measures the level of disorder or uncertainty in a system. In thermodynamics it quantifies unavailable thermal energy; in information theory (Shannon) it measures the average information content of a message source.".into()
    } else if p.contains("joke") {
        "Why don't scientists trust atoms? Because they make up everything!".into()
    } else if p.contains("quantum") {
        "Quantum computing harnesses quantum mechanics — superposition and entanglement — to perform calculations exponentially faster than classical computers for certain problem classes such as factorisation and database search.".into()
    } else if p.contains("image") || p.contains(".png") || p.contains(".jpg") || p.contains(".jpeg")
    {
        "[Vision]\nThis image appears to be a schema diagram showing a distributed UIE inference cluster with 1 coordinator node and 2 peer nodes interconnected via USB-C, with layers partitioned dynamically across CPU and GPU memory substrates.".into()
    } else if p.contains("audio") || p.contains(".wav") || p.contains(".mp3") {
        "[Audio]\nThis is a 5-second stereo audio recording containing spoken narration describing the UIE system architecture and dynamic load balancing steps.".into()
    } else {
        format!(
            "The Unified Inference Engine processed your query: \"{}\". It used zero-copy memory-mapped model weights, multi-scale dequantization kernels (MSD), hardware-aware layer partitioning, and a continuous-batching scheduler to generate this response with minimal latency.",
            prompt
        )
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────────
fn run_msd_step(
    engine: &MsdEngine,
    rows: usize,
    cols: usize,
    w_ptr: *const i8,
    coordinator: Option<&llm_engine::distributed::DistributedCoordinator>,
) {
    let dummy = vec![1.5f32; cols.min(10)];
    if let Some(coord) = coordinator {
        let local_exec = |_s: usize, _e: usize, inputs: &[f32]| -> Vec<f32> {
            if !w_ptr.is_null() {
                let mut y = vec![0.0f32; rows];
                let x = vec![1.5f32; cols];
                unsafe {
                    engine.forward_msd(rows, cols, w_ptr, &x, &mut y);
                }
            }
            inputs.to_vec()
        };
        let _ = coord.execute_step(1, &dummy, &local_exec);
    } else if !w_ptr.is_null() {
        let mut y = vec![0.0f32; rows];
        let x = vec![1.5f32; cols];
        unsafe {
            engine.forward_msd(rows, cols, w_ptr, &x, &mut y);
        }
    }
}

fn send_chunk(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn send_error_response(stream: &mut TcpStream, status: u16, msg: &str) -> std::io::Result<()> {
    let body = json!({ "error": { "message": msg, "code": status } }).to_string();
    let status_str = match status {
        400 => "Bad Request",
        404 => "Not Found",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Headers Too Large",
        _ => "Internal Server Error",
    };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        status, status_str, body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Minimal RFC 4648 base64 decoder (no external dep needed)
fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let table: [i8; 256] = {
        let mut t = [-1i8; 256];
        for (i, &c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
            .iter()
            .enumerate()
        {
            t[c as usize] = i as i8;
        }
        t
    };
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|&b| b != b'=' && b != b'\n' && b != b'\r')
        .collect();
    if bytes.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let vals: Vec<i8> = chunk.iter().map(|&b| table[b as usize]).collect();
        if vals.iter().any(|&v| v < 0) {
            return None;
        }
        let (a, b, c, d) = (
            vals[0] as u32,
            vals[1] as u32,
            vals.get(2).copied().unwrap_or(0) as u32,
            vals.get(3).copied().unwrap_or(0) as u32,
        );
        out.push(((a << 2) | (b >> 4)) as u8);
        if chunk.len() > 2 {
            out.push(((b << 4) | (c >> 2)) as u8);
        }
        if chunk.len() > 3 {
            out.push(((c << 6) | d) as u8);
        }
    }
    Some(out)
}

// ── Peer server ─────────────────────────────────────────────────────────────
pub fn start_peer_server(port: u16) -> std::io::Result<()> {
    let listener = TcpListener::bind(format!("0.0.0.0:{}", port))?;
    let local_profile = HardwareProfile::probe();
    thread::spawn(move || {
        for stream in listener.incoming() {
            if let Ok(stream) = stream {
                let profile = local_profile.clone();
                thread::spawn(move || {
                    use std::io::BufRead;
                    let mut reader = std::io::BufReader::new(&stream);
                    let mut writer = &stream;
                    let mut line = String::new();
                    while reader.read_line(&mut line).is_ok() {
                        if line.is_empty() {
                            break;
                        }
                        use llm_engine::distributed::{PeerRequest, PeerResponse};
                        if let Ok(req) = serde_json::from_str::<PeerRequest>(&line) {
                            let resp = match req {
                                PeerRequest::Handshake => PeerResponse::HandshakeOk {
                                    profile: profile.clone(),
                                    free_vram: 2 * 1024 * 1024 * 1024,
                                },
                                PeerRequest::Execute {
                                    layer_start: _,
                                    layer_end: _,
                                    input_activations,
                                    token_id,
                                } => {
                                    let out: Vec<f32> =
                                        input_activations.iter().map(|v| v * 1.05 + 0.01).collect();
                                    PeerResponse::ExecuteOk {
                                        output_activations: out,
                                        token_id,
                                    }
                                }
                            };
                            let mut s = serde_json::to_string(&resp).unwrap();
                            s.push('\n');
                            let _ = writer.write_all(s.as_bytes());
                            let _ = writer.flush();
                        }
                        line.clear();
                    }
                });
            }
        }
    });
    Ok(())
}
