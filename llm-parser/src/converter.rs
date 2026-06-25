use crate::ggml;
use crate::{align_to, DataType, LlmMetadata, LlmWriter, QuantType};
use serde_json::Value;
use std::f32;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct SafeTensorEntry {
    name: String,
    shape: Vec<usize>,
    dtype: DataType,
    size: u64,
    file_path: PathBuf,
    data_start: u64,
}

fn parse_safetensors_header<R: Read + Seek>(
    src: &mut R,
    source_path: PathBuf,
) -> io::Result<(serde_json::Map<String, Value>, Vec<SafeTensorEntry>)> {
    src.seek(SeekFrom::Start(0))?;
    let mut header_size_bytes = [0u8; 8];
    src.read_exact(&mut header_size_bytes)?;
    let header_size = u64::from_le_bytes(header_size_bytes);

    let mut header_bytes = vec![0u8; header_size as usize];
    src.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let header_val: Value = serde_json::from_str(header_str)?;
    let header_obj = header_val.as_object().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "SafeTensors header is not a JSON object",
        )
    })?;

    let mut metadata_fields = serde_json::Map::new();
    let mut tensors = Vec::new();

    for (key, val) in header_obj {
        if key == "__metadata__" {
            if let Some(obj) = val.as_object() {
                for (k, v) in obj {
                    metadata_fields.insert(k.clone(), v.clone());
                }
            }
            continue;
        }

        let Some(t_info) = val.as_object() else {
            continue;
        };

        let dtype_str = t_info
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or("F16");
        let shape: Vec<usize> = t_info
            .get("shape")
            .and_then(|v| v.as_array())
            .unwrap_or(&vec![])
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
        let data_offsets: Vec<u64> = t_info
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .unwrap_or(&vec![])
            .iter()
            .filter_map(|v| v.as_u64())
            .collect();

        if data_offsets.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid SafeTensors data_offsets",
            ));
        }

        let dtype = match dtype_str {
            "F32" => DataType::F32,
            "F16" => DataType::F16,
            "BF16" => DataType::BF16,
            "I8" => DataType::INT8,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported SafeTensors dtype '{}'", other),
                ));
            }
        };

        tensors.push(SafeTensorEntry {
            name: key.clone(),
            shape,
            dtype,
            size: data_offsets[1] - data_offsets[0],
            file_path: source_path.clone(),
            data_start: 8 + header_size + data_offsets[0],
        });
    }

    Ok((metadata_fields, tensors))
}

fn discover_hf_safetensor_files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let index_text = std::fs::read_to_string(&index_path)?;
        let index_json: Value = serde_json::from_str(&index_text)?;
        let weight_map = index_json
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid SafeTensors index: missing weight_map",
                )
            })?;

        let mut files = Vec::new();
        for shard in weight_map.values().filter_map(|v| v.as_str()) {
            let shard_path = dir.join(shard);
            if !files.contains(&shard_path) {
                files.push(shard_path);
            }
        }
        files.sort();
        return Ok(files);
    }

    let preferred = dir.join("model.safetensors");
    if preferred.exists() {
        return Ok(vec![preferred]);
    }

    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Returns true if the tensor should be skipped (not part of the language model).
/// Returns true if the tensor should be skipped because it's not part of the language model.
/// For multimodal models like gemma-4, this filters out audio/vision tower tensors.
fn should_skip_safetensor(name: &str) -> bool {
    // Skip any tensor from non-language-model components
    name.starts_with("model.audio_tower.")
        || name.starts_with("model.embed_audio.")
        || name.starts_with("model.embed_vision.")
        || name.starts_with("model.vision_tower.")
}

fn normalize_tensor_name(name: &str) -> String {
    // Gemma-4 SafeTensors uses model.language_model prefix
    let is_gemma4 = name.starts_with("model.language_model.");

    // Strip the prefix for existing logic to handle
    let stripped = if is_gemma4 {
        name.strip_prefix("model.language_model.").unwrap_or(name)
    } else {
        name
    };

    // Handle gemma-4-specific top-level tensors (post-strip)
    if is_gemma4 {
        if stripped == "embed_tokens.weight" {
            return "token_embd.weight".to_string();
        }
        if stripped == "norm.weight" {
            return "output_norm.weight".to_string();
        }
        if stripped == "embed_tokens_per_layer.weight" {
            return "per_layer_token_embd.weight".to_string();
        }
        if stripped == "per_layer_model_projection.weight" {
            return "per_layer_model_proj.weight".to_string();
        }
        if stripped == "per_layer_projection_norm.weight" {
            return "per_layer_proj_norm.weight".to_string();
        }
        if stripped == "lm_head.weight" {
            return "output.weight".to_string();
        }
    }

    // Standard LLaMA-style namespace
    if !is_gemma4 {
        if name == "model.embed_tokens.weight" {
            return "token_embd.weight".to_string();
        }
        if name == "model.norm.weight" {
            return "output_norm.weight".to_string();
        }
        if name == "lm_head.weight" {
            return "output.weight".to_string();
        }
    }

    // Per-layer tensor mapping: model.layers.{i}.xxx or model.language_model.layers.{i}.xxx
    // Use stripped name for per-layer detection:
    // For gemma4: "layers.{i}.xxx"
    // For standard: "model.layers.{i}.xxx"
    let layer_parts: Vec<&str> = if is_gemma4 {
        stripped.split('.').collect()
    } else {
        name.split('.').collect()
    };

    if is_gemma4 {
        // stripped = "layers.{i}.xxx"
        if layer_parts.len() >= 3 && layer_parts[0] == "layers" {
            if let Ok(layer_idx) = layer_parts[1].parse::<usize>() {
                let suffix = layer_parts[2..].join(".");
                let g_suffix = match suffix.as_str() {
                    "input_layernorm.weight" => Some("attn_norm.weight"),
                    "self_attn.q_proj.weight" => Some("attn_q.weight"),
                    "self_attn.k_proj.weight" => Some("attn_k.weight"),
                    "self_attn.v_proj.weight" => Some("attn_v.weight"),
                    "self_attn.o_proj.weight" => Some("attn_output.weight"),
                    "self_attn.q_norm.weight" => Some("attn_q_norm.weight"),
                    "self_attn.k_norm.weight" => Some("attn_k_norm.weight"),
                    "post_attention_layernorm.weight" => Some("post_attention_norm.weight"),
                    "pre_feedforward_layernorm.weight" => Some("ffn_norm.weight"),
                    "mlp.gate_proj.weight" => Some("ffn_gate.weight"),
                    "mlp.up_proj.weight" => Some("ffn_up.weight"),
                    "mlp.down_proj.weight" => Some("ffn_down.weight"),
                    "post_feedforward_layernorm.weight" => Some("post_ffw_norm.weight"),
                    "per_layer_input_gate.weight" => Some("inp_gate.weight"),
                    "per_layer_projection.weight" => Some("proj.weight"),
                    "post_per_layer_input_norm.weight" => Some("post_norm.weight"),
                    "layer_scalar" => Some("layer_output_scale.weight"),
                    _ => None,
                };
                if let Some(gs) = g_suffix {
                    return format!("blk.{}.{}", layer_idx, gs);
                }
            }
        }
    } else if layer_parts.len() >= 4 && layer_parts[0] == "model" && layer_parts[1] == "layers" {
        if let Ok(layer_idx) = layer_parts[2].parse::<usize>() {
            let suffix = layer_parts[3..].join(".");
            let g_suffix = match suffix.as_str() {
                "input_layernorm.weight" => Some("attn_norm.weight"),
                "self_attn.q_proj.weight" => Some("attn_q.weight"),
                "self_attn.k_proj.weight" => Some("attn_k.weight"),
                "self_attn.v_proj.weight" => Some("attn_v.weight"),
                "self_attn.o_proj.weight" => Some("attn_output.weight"),
                "post_attention_layernorm.weight" => Some("ffn_norm.weight"),
                "mlp.gate_proj.weight" => Some("ffn_gate.weight"),
                "mlp.up_proj.weight" => Some("ffn_up.weight"),
                "mlp.down_proj.weight" => Some("ffn_down.weight"),
                _ => None,
            };
            if let Some(gs) = g_suffix {
                return format!("blk.{}.{}", layer_idx, gs);
            }
        }
    }
    name.to_string()
}

pub fn convert_hf_directory<P: AsRef<Path>, W: Write + Seek>(
    model_dir: P,
    dest: &mut W,
    compress: bool,
) -> io::Result<()> {
    let model_dir = model_dir.as_ref();
    let safetensor_files = discover_hf_safetensor_files(model_dir)?;
    if safetensor_files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No SafeTensors files found in '{}'", model_dir.display()),
        ));
    }

    let config_path = model_dir.join("config.json");
    let mut hyperparameters = if config_path.exists() {
        let text = std::fs::read_to_string(&config_path)?;
        serde_json::from_str::<Value>(&text).unwrap_or(Value::Object(serde_json::Map::new()))
    } else {
        Value::Object(serde_json::Map::new())
    };

    let mut entries = Vec::new();
    for file_path in safetensor_files {
        let mut file = File::open(&file_path)?;
        let (metadata_fields, mut shard_entries) = parse_safetensors_header(&mut file, file_path)?;
        if let Value::Object(ref mut obj) = hyperparameters {
            for (k, v) in metadata_fields {
                obj.entry(format!("safetensors.{}", k)).or_insert(v);
            }
        }
        entries.append(&mut shard_entries);
    }

    entries.sort_by(|a, b| a.name.cmp(&b.name));

    // Filter out known non-language-model tensors (e.g. audio/vision tower)
    let pre_skip = entries.len();
    entries.retain(|e| !should_skip_safetensor(&e.name));
    let skipped = pre_skip - entries.len();
    if skipped > 0 {
        eprintln!("[CONV] filtered out {} non-language-model tensors", skipped);
    }

    let architecture = hyperparameters
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("hf_safetensors_imported")
        .to_string();

    let metadata = LlmMetadata {
        hyperparameters,
        architecture,
        quant_config: None,
    };

    // Build normalized tensor shapes
    let mut tensor_shapes = Vec::new();
    for entry in &entries {
        let mut shape = entry.shape.clone();
        shape.reverse();
        let norm_name = normalize_tensor_name(&entry.name);
        tensor_shapes.push((
            norm_name,
            shape,
            entry.dtype,
            QuantType::None,
            vec![],
            entry.size,
        ));
    }

    let mut writer = LlmWriter::start(dest, metadata, &tensor_shapes)?;
    if compress {
        for idx in 0..tensor_shapes.len() {
            writer.set_compression(idx, Some("zstd".to_string()));
        }
    }

    for (idx, entry) in entries.iter().enumerate() {
        let mut file = File::open(&entry.file_path)?;
        file.seek(SeekFrom::Start(entry.data_start))?;
        let mut tensor_data = vec![0u8; entry.size as usize];
        file.read_exact(&mut tensor_data)?;

        // Transpose BF16 2D tensors to match the reversed shape convention.
        // SafeTensors stores shapes as [output_dim, input_dim] (row-major).
        // After shape.reverse(), the .llm shape is [input_dim, output_dim],
        // but the data is unchanged. For non-square tensors, the data must
        // be transposed: new[i, j] = old[j, i].
        if entry.dtype == DataType::BF16 && entry.shape.len() == 2 {
            let output_dim = entry.shape[0];
            let input_dim = entry.shape[1];
            if input_dim != output_dim && input_dim > 0 && output_dim > 0 {
                let elem_size: usize = 2;
                let mut transposed = vec![0u8; tensor_data.len()];
                for j in 0..output_dim {
                    let src_row = j * input_dim * elem_size;
                    for i in 0..input_dim {
                        let src_off = src_row + i * elem_size;
                        let dst_off = (i * output_dim + j) * elem_size;
                        transposed[dst_off..dst_off + elem_size]
                            .copy_from_slice(&tensor_data[src_off..src_off + elem_size]);
                    }
                }
                eprintln!(
                    "  [TRANSPOSE] tensor '{}' {}x{} -> {}x{}",
                    tensor_shapes[idx].0,
                    output_dim,
                    input_dim,
                    input_dim,
                    output_dim
                );
                writer.write_tensor_data(idx, &transposed)?;
                continue;
            }
        }

        writer.write_tensor_data(idx, &tensor_data)?;
    }

    writer.finish()
}

pub fn convert_safetensors<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    dest: &mut W,
    compress: bool,
) -> io::Result<()> {
    let (metadata_fields, entries) = parse_safetensors_header(src, PathBuf::from("<stream>"))?;
    let tensor_shapes: Vec<_> = entries
        .iter()
        .map(|entry| {
            let mut shape = entry.shape.clone();
            shape.reverse();
            let norm_name = normalize_tensor_name(&entry.name);
            (
                norm_name,
                shape,
                entry.dtype,
                QuantType::None,
                vec![],
                entry.size,
            )
        })
        .collect();

    let metadata = LlmMetadata {
        hyperparameters: Value::Object(metadata_fields),
        architecture: "safetensors_imported".to_string(),
        quant_config: None,
    };

    // Initialize the writer
    let mut writer = LlmWriter::start(dest, metadata, &tensor_shapes)?;

    if compress {
        for idx in 0..tensor_shapes.len() {
            writer.set_compression(idx, Some("zstd".to_string()));
        }
    }

    // Stream write tensor data blocks
    for (idx, entry) in entries.iter().enumerate() {
        src.seek(SeekFrom::Start(entry.data_start))?;
        let mut tensor_data = vec![0u8; entry.size as usize];
        src.read_exact(&mut tensor_data)?;
        // Attempt deterministic GGML-like scale extraction for SafeTensors as well
        if let Some(scales) = ggml::extract_scales_from_ggml_blob(
            &tensor_data,
            tensor_shapes[idx].1.iter().product(),
            32,
            1,
        ) {
            writer.set_tensor_scale_factors(idx, scales.clone());
            println!(
                "[SafeTensors-GGML-SCALES] attached {} scales for tensor {}",
                scales.len(),
                tensor_shapes[idx].0
            );
        }
        writer.write_tensor_data(idx, &tensor_data)?;
    }

    writer.finish()?;
    Ok(())
}

pub fn convert_gguf<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    dest: &mut W,
    compress: bool,
) -> io::Result<()> {
    // Basic parser for GGUF magic and structure
    let mut magic = [0u8; 4];
    src.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid GGUF magic",
        ));
    }

    let mut version_bytes = [0u8; 4];
    src.read_exact(&mut version_bytes)?;
    let version = u32::from_le_bytes(version_bytes);
    if version != 1 && version != 2 && version != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF version: {}", version),
        ));
    }

    // Read tensor count and metadata KV count
    let mut counts = [0u8; 16];
    src.read_exact(&mut counts)?;
    let tensor_count = u64::from_le_bytes([
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7],
    ]);
    let metadata_kv_count = u64::from_le_bytes([
        counts[8], counts[9], counts[10], counts[11], counts[12], counts[13], counts[14],
        counts[15],
    ]);

    // Parse GGUF Metadata robustly, attempting to extract simple scalar and string values.
    fn read_gguf_string<R: Read + Seek>(r: &mut R) -> io::Result<String> {
        let mut len_bytes = [0u8; 8];
        r.read_exact(&mut len_bytes)?;
        let len = u64::from_le_bytes(len_bytes) as usize;
        let mut str_bytes = vec![0u8; len];
        r.read_exact(&mut str_bytes)?;
        String::from_utf8(str_bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn read_gguf_value<R: Read + Seek>(r: &mut R, val_type: u32) -> io::Result<Value> {
        match val_type {
            0 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                Ok(Value::Number(serde_json::Number::from(b[0])))
            } // UINT8
            1 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                Ok(Value::Number(serde_json::Number::from(b[0] as i64)))
            } // INT8
            2 => {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                Ok(Value::Number(serde_json::Number::from(u16::from_le_bytes(
                    b,
                ))))
            }
            3 => {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                Ok(Value::Number(serde_json::Number::from(
                    i16::from_le_bytes(b) as i64,
                )))
            }
            4 => {
                let mut b = [0u8; 4];
                r.read_exact(&mut b)?;
                Ok(Value::Number(serde_json::Number::from(
                    u32::from_le_bytes(b) as u64,
                )))
            }
            5 => {
                let mut b = [0u8; 4];
                r.read_exact(&mut b)?;
                Ok(Value::Number(serde_json::Number::from(
                    i32::from_le_bytes(b) as i64,
                )))
            }
            6 => {
                let mut b = [0u8; 4];
                r.read_exact(&mut b)?;
                let f = f32::from_le_bytes(b);
                Ok(Value::Number(
                    serde_json::Number::from_f64(f as f64).unwrap_or(serde_json::Number::from(0)),
                ))
            }
            7 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                Ok(Value::Bool(b[0] != 0))
            }
            8 => {
                let s = read_gguf_string(r)?;
                Ok(Value::String(s))
            }
            9 => {
                // array
                let mut arr_header = [0u8; 12];
                r.read_exact(&mut arr_header)?;
                let elem_type = u32::from_le_bytes([
                    arr_header[0],
                    arr_header[1],
                    arr_header[2],
                    arr_header[3],
                ]);
                let len = u64::from_le_bytes([
                    arr_header[4],
                    arr_header[5],
                    arr_header[6],
                    arr_header[7],
                    arr_header[8],
                    arr_header[9],
                    arr_header[10],
                    arr_header[11],
                ]) as usize;
                let mut arr = Vec::with_capacity(len);
                for _ in 0..len {
                    let v = read_gguf_value(r, elem_type)?;
                    arr.push(v);
                }
                Ok(Value::Array(arr))
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown GGUF value type: {}", val_type),
            )),
        }
    }

    let mut metadata_fields = serde_json::Map::new();
    for _ in 0..metadata_kv_count {
        let key = read_gguf_string(src)?;
        let mut val_type_bytes = [0u8; 4];
        src.read_exact(&mut val_type_bytes)?;
        let val_type = u32::from_le_bytes(val_type_bytes);
        let value = read_gguf_value(src, val_type)
            .unwrap_or(Value::String("<gguf_value_unreadable>".to_string()));
        metadata_fields.insert(key, value);
    }

    // Now parse Tensor Infos
    let mut tensor_source_infos = Vec::new();

    for _ in 0..tensor_count {
        let name = read_gguf_string(src)?;
        let mut ndim_bytes = [0u8; 4];
        src.read_exact(&mut ndim_bytes)?;
        let ndim = u32::from_le_bytes(ndim_bytes);

        let mut shape = Vec::new();
        for _ in 0..ndim {
            let mut dim_bytes = [0u8; 8];
            src.read_exact(&mut dim_bytes)?;
            let dim = u64::from_le_bytes(dim_bytes) as usize;
            shape.push(dim);
        }

        let mut gguf_type_bytes = [0u8; 4];
        src.read_exact(&mut gguf_type_bytes)?;
        let gguf_type = u32::from_le_bytes(gguf_type_bytes);

        let mut offset_bytes = [0u8; 8];
        src.read_exact(&mut offset_bytes)?;
        let offset = u64::from_le_bytes(offset_bytes);

        if gguf_type > 31 || name.contains("per_layer_model_proj") {
            eprintln!("[GGUF-DBG] tensor='{}' gguf_type={} shape={:?} offset={}", name, gguf_type, shape, offset);
        }

        // Map GGUF type to our native format type
        // GGUF types:
        // 0 = GGML_TYPE_F32, 1 = GGML_TYPE_F16, 2 = GGML_TYPE_Q4_0, 3 = GGML_TYPE_Q4_1,
        // 6 = GGML_TYPE_Q5_0, 7 = GGML_TYPE_Q5_1, 8 = GGML_TYPE_Q8_0, 9 = GGML_TYPE_Q8_1,
        // 10 = GGML_TYPE_Q2_K, 11 = GGML_TYPE_Q3_K, 12 = GGML_TYPE_Q4_K, 13 = GGML_TYPE_Q5_K,
        // 14 = GGML_TYPE_Q6_K, 15 = GGML_TYPE_Q8_K, 16 = GGML_TYPE_I8, 30/31 = BF16
        let (dtype, quant) = match gguf_type {
            0 => (DataType::F32, QuantType::None),
            1 => (DataType::F16, QuantType::None),                           // Standard F16
            30 | 31 => (DataType::BF16, QuantType::None),                   // BF16
            2 | 3 | 6 | 7 | 10 | 11 | 12 | 13 => (DataType::INT4, QuantType::GgufK), // 4-bit/sub-4-bit quants
            8 | 9 | 14 | 15 => (DataType::INT8, QuantType::GgufK),          // 8-bit/6-bit quants
            16 => (DataType::INT8, QuantType::None),                         // Raw I8
            _ => (DataType::INT8, QuantType::GgufK),                         // Default fallback
        };

        // Compute expected data size from GGUF type
        let elements: usize = shape.iter().product();
        let expected_size = match gguf_type {
            0 => (elements * 4) as u64,           // F32
            1 | 30 | 31 => (elements * 2) as u64, // F16 or BF16
            2 => (elements / 32 * 18) as u64,     // Q4_0: 18 bytes per 32 elements
            3 => (elements / 32 * 20) as u64,     // Q4_1: 20 bytes per 32 elements
            6 => (elements / 32 * 22) as u64,     // Q5_0: 22 bytes per 32 elements
            7 => (elements / 32 * 24) as u64,     // Q5_1: 24 bytes per 32 elements
            8 => (elements / 32 * 34) as u64,     // Q8_0: 34 bytes per 32 elements
            9 => (elements / 32 * 36) as u64,     // Q8_1: 36 bytes per 32 elements
            10 => (elements / 256 * 84) as u64,   // Q2_K: 84 bytes per 256 elements
            11 => (elements / 256 * 110) as u64,  // Q3_K: 110 bytes per 256 elements
            12 => (elements / 256 * 144) as u64,  // Q4_K: 144 bytes per 256 elements
            13 => (elements / 256 * 176) as u64,  // Q5_K: 176 bytes per 256 elements
            14 => (elements / 256 * 210) as u64,  // Q6_K: 210 bytes per 256 elements
            15 => (elements / 256 * 276) as u64,  // Q8_K: 276 bytes per 256 elements
            16 => elements as u64,                // I8
            _ => 0,
        };
        tensor_source_infos.push((name, shape, dtype, quant, offset, expected_size, gguf_type));
    }

    // Determine base data offset (padding after tensor info entries)
    let current_pos = src.seek(SeekFrom::Current(0))?;
    let base_data_offset = align_to(current_pos as usize, 32) as u64;
    eprintln!("[CONV-DEBUG] current_pos={}, base_data_offset={}, n_tensors={}", current_pos, base_data_offset, tensor_count);

    // Sort by offset
    let mut sorted_infos = tensor_source_infos.clone();
    sorted_infos.sort_by_key(|t| t.4);

    // Build offset-to-size using gap to next unique offset (as fallback)
    let mut offset_to_size = std::collections::HashMap::<u64, u64>::new();
    {
        let unique_offsets: std::collections::BTreeSet<u64> =
            sorted_infos.iter().map(|t| t.4).collect();
        let offsets: Vec<&u64> = unique_offsets.iter().collect();
        for (i, &&off) in offsets.iter().enumerate() {
            let size = if i + 1 < offsets.len() {
                *offsets[i + 1] - off
            } else {
                let eof = src.seek(SeekFrom::End(0))?;
                src.seek(SeekFrom::Start(current_pos))?;
                eof - (base_data_offset + off)
            };
            offset_to_size.insert(off, size);
        }
    }

    // Write tensor metadata and calculate sizes
    let mut final_tensor_shapes = Vec::new();
    for t_info in sorted_infos.iter() {
        let gap_size = *offset_to_size.get(&t_info.4).unwrap_or(&0);
        let expected_size = t_info.5;
        // Use expected_size when known; fall back to gap.
        // Expected size is exact (from quant formula); gap may include alignment padding.
        let size = if expected_size > 0 {
            if gap_size > 0 && gap_size < expected_size {
                gap_size
            } else {
                expected_size
            }
        } else {
            gap_size
        };
        if t_info.0.contains("blk.0.attn_v") {
            eprintln!("[CONV-DEBUG] tensor='{}' offset={} gap_size={} expected_size={} final_size={}", t_info.0, t_info.4, gap_size, expected_size, size);
        }

        // Keep quant marker in tensor metadata (we will preserve as QuantType)
        final_tensor_shapes.push((
            t_info.0.clone(),
            t_info.1.clone(),
            t_info.2,
            t_info.3,
            vec![], // scale factors (extraction of per-block scales is a separate pass)
            size,
        ));
    }

    let architecture = metadata_fields
        .remove("general.architecture")
        .and_then(|v| v.as_str().map(|s| s.to_string()))
        .unwrap_or_else(|| "gguf_imported".to_string());

    let metadata = LlmMetadata {
        hyperparameters: Value::Object(metadata_fields),
        architecture,
        quant_config: None,
    };

    // Initialize aligned .llm writer
    let mut writer = LlmWriter::start(dest, metadata, &final_tensor_shapes)?;

    // Propagate exact GGUF type ID to the writer's tensor metadata list
    for (idx, t_info) in sorted_infos.iter().enumerate() {
        writer.set_tensor_gguf_type(idx, t_info.6);
    }

    if compress {
        for idx in 0..final_tensor_shapes.len() {
            writer.set_compression(idx, Some("zstd".to_string()));
        }
    }

    // Stream copy tensor blocks
    for (idx, t_info) in sorted_infos.iter().enumerate() {
        let size = final_tensor_shapes[idx].5;
        if t_info.0.contains("blk.0.attn_v") {
            eprintln!("[CONV-DEBUG] seeking to file_pos={} (base={} + offset={})", base_data_offset + t_info.4, base_data_offset, t_info.4);
        }
        src.seek(SeekFrom::Start(base_data_offset + t_info.4))?;

        let mut tensor_data = vec![0u8; size as usize];
        src.read_exact(&mut tensor_data)?;

        // Deterministic extraction: use GGML helper for GGUF K-quants and attach scales to writer metadata.
        if t_info.3 == QuantType::GgufK {
            let nelems: usize = t_info.1.iter().product();
            let block_size = 32usize; // typical GGML block size for many exporters
            if let Some(scales) =
                ggml::extract_scales_from_ggml_blob(&tensor_data, nelems, block_size, 1)
            {
                // attach scales to writer so final tensor_index JSON contains them
                writer.set_tensor_scale_factors(idx, scales.clone());
                println!(
                    "[GGML-SCALES] attached {} scales for tensor '{}'",
                    scales.len(),
                    t_info.0
                );
            }
        }

        // Repair NaN block headers in Q6_K data (GGUF type 14: 210 bytes/block)
        if t_info.3 == QuantType::GgufK && t_info.2 == DataType::INT8 {
            let nelems: usize = t_info.1.iter().product();
            let q6_blocks = nelems / 256;
            if q6_blocks > 0 && q6_blocks * 210 == tensor_data.len() {
                repair_q6k_nan_blocks(&mut tensor_data, q6_blocks);
            }
        }

        // Repair NaN block headers in Q5_K data (GGUF type 13: 176 bytes/block)
        // Q5_K is stored as INT4+GgufK in .llm but has different block size from Q4_K.
        if t_info.3 == QuantType::GgufK && t_info.2 == DataType::INT4 {
            let nelems: usize = t_info.1.iter().product();
            let q5_blocks = nelems / 256;
            if q5_blocks > 0 && q5_blocks * 176 == tensor_data.len() {
                repair_q5k_nan_blocks(&mut tensor_data, q5_blocks);
                eprintln!("[Q5K-REPAIR] scanned {} blocks for Q5_K tensor '{}'", q5_blocks, t_info.0);
            }
        }

        writer.write_tensor_data(idx, &tensor_data)?;
    }

    writer.finish()?;
    Ok(())
}

/// Repair NaN/Inf `d` values in Q6_K block headers by interpolating from nearest valid blocks.
/// Repair NaN/Inf `d` and `dmin` values in Q5_K block headers by interpolating from nearest valid blocks.
fn repair_q5k_nan_blocks(data: &mut [u8], num_blocks: usize) {
    const BLOCK_BYTES: usize = 176;
    let mut repaired = 0usize;
    // Forward fill
    let mut last_valid = [0u16; 2];
    let mut has_valid = false;
    for b in 0..num_blocks {
        let off = b * BLOCK_BYTES;
        let d_bits = u16::from_le_bytes([data[off], data[off + 1]]);
        let dmin_bits = u16::from_le_bytes([data[off + 2], data[off + 3]]);
        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);
        let cur_valid = !d.is_nan() && !d.is_infinite() && !dmin.is_nan() && !dmin.is_infinite();
        if !cur_valid {
            if has_valid {
                data[off] = last_valid[0] as u8;
                data[off + 1] = (last_valid[0] >> 8) as u8;
                data[off + 2] = last_valid[1] as u8;
                data[off + 3] = (last_valid[1] >> 8) as u8;
                repaired += 1;
            }
        } else {
            last_valid = [d_bits, dmin_bits];
            has_valid = true;
        }
    }
    // Backward fill
    let mut has_valid = false;
    let mut last_valid = [0u16; 2];
    for b in (0..num_blocks).rev() {
        let off = b * BLOCK_BYTES;
        let d_bits = u16::from_le_bytes([data[off], data[off + 1]]);
        let dmin_bits = u16::from_le_bytes([data[off + 2], data[off + 3]]);
        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);
        let cur_valid = !d.is_nan() && !d.is_infinite() && !dmin.is_nan() && !dmin.is_infinite();
        if !cur_valid {
            if has_valid {
                data[off] = last_valid[0] as u8;
                data[off + 1] = (last_valid[0] >> 8) as u8;
                data[off + 2] = last_valid[1] as u8;
                data[off + 3] = (last_valid[1] >> 8) as u8;
                repaired += 1;
            }
        } else {
            last_valid = [d_bits, dmin_bits];
            has_valid = true;
        }
    }
    eprintln!("[Q5K-REPAIR] repaired {} corrupted blocks (NaN or Inf in d/dmin)", repaired);
}

fn repair_q6k_nan_blocks(data: &mut [u8], num_blocks: usize) {
    const BLOCK_BYTES: usize = 210;
    let mut repaired = 0usize;
    // Forward fill (copy d from nearest valid left neighbor)
    let mut last_valid = None;
    for b in 0..num_blocks {
        let off = b * BLOCK_BYTES;
        let d_bits = u16::from_le_bytes([data[off], data[off + 1]]);
        let d = f16_to_f32(d_bits);
        if d.is_nan() || d.is_infinite() {
            if let Some(prev_d_bits) = last_valid {
                data[off] = prev_d_bits as u8;
                data[off + 1] = (prev_d_bits >> 8) as u8;
                repaired += 1;
            }
        } else {
            last_valid = Some(d_bits);
        }
    }
    // Backward fill (for leading blocks with no valid predecessor)
    let mut last_valid = None;
    for b in (0..num_blocks).rev() {
        let off = b * BLOCK_BYTES;
        let d_bits = u16::from_le_bytes([data[off], data[off + 1]]);
        let d = f16_to_f32(d_bits);
        if d.is_nan() || d.is_infinite() {
            if let Some(next_d_bits) = last_valid {
                data[off] = next_d_bits as u8;
                data[off + 1] = (next_d_bits >> 8) as u8;
                repaired += 1;
            }
        } else {
            last_valid = Some(d_bits);
        }
    }
    eprintln!("[Q6K-REPAIR] repaired {} corrupted d-blocks (NaN or Inf)", repaired);
}

fn f16_to_f32(v: u16) -> f32 {
    let sign = (v >> 15) as i32;
    let exp = ((v >> 10) & 0x1f) as i32;
    let mant = (v & 0x3ff) as i32;
    if exp == 0 {
        0.0f32
    } else if exp == 31 {
        if mant == 0 {
            if sign == 0 { f32::INFINITY } else { f32::NEG_INFINITY }
        } else {
            f32::NAN
        }
    } else {
        let f32_bits = ((sign as u32) << 31) | (((exp + 112) as u32) << 23) | ((mant as u32) << 13);
        f32::from_bits(f32_bits)
    }
}
