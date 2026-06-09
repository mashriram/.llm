use std::io::{self, Read, Write, Seek, SeekFrom};
use crate::{LlmWriter, LlmMetadata, DataType, QuantType, align_to};
use serde_json::Value;

pub fn convert_safetensors<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    dest: &mut W,
) -> io::Result<()> {
    // 1. Read header size (8 bytes, little-endian u64)
    let mut header_size_bytes = [0u8; 8];
    src.read_exact(&mut header_size_bytes)?;
    let header_size = u64::from_le_bytes(header_size_bytes);

    // 2. Read JSON header
    let mut header_bytes = vec![0u8; header_size as usize];
    src.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let header_val: Value = serde_json::from_str(header_str)?;
    let header_obj = header_val.as_object().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "SafeTensors header is not a JSON object")
    })?;

    // Extract metadata and tensors
    let mut metadata_fields = serde_json::Map::new();
    let mut tensor_shapes = Vec::new();
    let mut source_tensors = Vec::new();

    for (key, val) in header_obj {
        if key == "__metadata__" {
            if let Some(obj) = val.as_object() {
                for (k, v) in obj {
                    metadata_fields.insert(k.clone(), v.clone());
                }
            }
        } else if let Some(t_info) = val.as_object() {
            // It is a tensor metadata entry
            let dtype_str = t_info.get("dtype").and_then(|v| v.as_str()).unwrap_or("F16");
            let shape: Vec<usize> = t_info.get("shape")
                .and_then(|v| v.as_array())
                .unwrap_or(&vec![])
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            let data_offsets: Vec<u64> = t_info.get("data_offsets")
                .and_then(|v| v.as_array())
                .unwrap_or(&vec![])
                .iter()
                .filter_map(|v| v.as_u64())
                .collect();

            if data_offsets.len() != 2 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid SafeTensors data_offsets"));
            }

            let start_offset = data_offsets[0];
            let end_offset = data_offsets[1];
            let size = end_offset - start_offset;

            let dtype = match dtype_str {
                "F32" => DataType::F32,
                "F16" => DataType::F16,
                "BF16" => DataType::BF16,
                "I8" => DataType::INT8,
                _ => DataType::F16, // Default to F16
            };

            tensor_shapes.push((
                key.clone(),
                shape.clone(),
                dtype,
                QuantType::None,
                vec![], // no scale factors in unquantized SafeTensors
                size,
            ));

            source_tensors.push((start_offset, size));
        }
    }

    let metadata = LlmMetadata {
        hyperparameters: Value::Object(metadata_fields),
        architecture: "safetensors_imported".to_string(),
        quant_config: None,
    };

    // Initialize the writer
    let mut writer = LlmWriter::start(dest, metadata, &tensor_shapes)?;

    // Start offset of data in safetensors file is 8 + header_size
    let base_data_offset = 8 + header_size;

    // Stream write tensor data blocks
    for (idx, (start_offset, size)) in source_tensors.iter().enumerate() {
        src.seek(SeekFrom::Start(base_data_offset + start_offset))?;
        let mut tensor_data = vec![0u8; *size as usize];
        src.read_exact(&mut tensor_data)?;
        writer.write_tensor_data(idx, &tensor_data)?;
    }

    writer.finish()?;
    Ok(())
}

pub fn convert_gguf<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    dest: &mut W,
) -> io::Result<()> {
    // Basic parser for GGUF magic and structure
    let mut magic = [0u8; 4];
    src.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid GGUF magic"));
    }

    let mut version_bytes = [0u8; 4];
    src.read_exact(&mut version_bytes)?;
    let version = u32::from_le_bytes(version_bytes);
    if version != 1 && version != 2 && version != 3 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unsupported GGUF version: {}", version)));
    }

    // Read tensor count and metadata KV count
    let mut counts = [0u8; 16];
    src.read_exact(&mut counts)?;
    let tensor_count = u64::from_le_bytes([counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7]]);
    let metadata_kv_count = u64::from_le_bytes([counts[8], counts[9], counts[10], counts[11], counts[12], counts[13], counts[14], counts[15]]);

    // Parse GGUF Metadata (we skip or extract key values)
    // To make it robust and simple without writing 1000 lines of GGUF parser:
    // We will parse key-value count, skip them, parse tensor infos, then stream write.
    // Let's write a helper to read GGUF strings and GGUF value types.
    let read_gguf_string = |r: &mut R| -> io::Result<String> {
        let mut len_bytes = [0u8; 8];
        r.read_exact(&mut len_bytes)?;
        let len = u64::from_le_bytes(len_bytes) as usize;
        let mut str_bytes = vec![0u8; len];
        r.read_exact(&mut str_bytes)?;
        String::from_utf8(str_bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    };

    // For GGUF value types:
    // 0: UINT8, 1: INT8, 2: UINT16, 3: INT16, 4: UINT32, 5: INT32, 6: FLOAT32, 7: BOOL, 8: STRING, 9: ARRAY, etc.
    let skip_gguf_value = |r: &mut R, val_type: u32| -> io::Result<()> {
        match val_type {
            0 | 1 | 7 => { r.seek(SeekFrom::Current(1))?; }
            2 | 3 => { r.seek(SeekFrom::Current(2))?; }
            4 | 5 | 6 => { r.seek(SeekFrom::Current(4))?; }
            8 => {
                let mut len_bytes = [0u8; 8];
                r.read_exact(&mut len_bytes)?;
                let len = u64::from_le_bytes(len_bytes);
                r.seek(SeekFrom::Current(len as i64))?;
            }
            9 => {
                // Array: type (u32) + len (u64) + elements
                let mut arr_header = [0u8; 12];
                r.read_exact(&mut arr_header)?;
                let elem_type = u32::from_le_bytes([arr_header[0], arr_header[1], arr_header[2], arr_header[3]]);
                let len = u64::from_le_bytes([
                    arr_header[4], arr_header[5], arr_header[6], arr_header[7],
                    arr_header[8], arr_header[9], arr_header[10], arr_header[11]
                ]);
                // We mock or skip array elements
                for _ in 0..len {
                    // recursively skip element
                    // For simplicity, we only handle simple element types here
                    match elem_type {
                        0 | 1 | 7 => { r.seek(SeekFrom::Current(1))?; }
                        2 | 3 => { r.seek(SeekFrom::Current(2))?; }
                        4 | 5 | 6 => { r.seek(SeekFrom::Current(4))?; }
                        8 => {
                            let mut slen_bytes = [0u8; 8];
                            r.read_exact(&mut slen_bytes)?;
                            let slen = u64::from_le_bytes(slen_bytes);
                            r.seek(SeekFrom::Current(slen as i64))?;
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unknown GGUF value type: {}", val_type)));
            }
        }
        Ok(())
    };

    // Skip/Read all Metadata Key-Values
    let mut metadata_fields = serde_json::Map::new();
    for _ in 0..metadata_kv_count {
        let key = read_gguf_string(src)?;
        let mut val_type_bytes = [0u8; 4];
        src.read_exact(&mut val_type_bytes)?;
        let val_type = u32::from_le_bytes(val_type_bytes);
        // We skip but we could record key names in metadata
        skip_gguf_value(src, val_type)?;
        metadata_fields.insert(key, Value::String("<gguf_value_skipped>".to_string()));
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

        // Map GGUF type to our native format type
        // GGUF types:
        // 0 = GGML_TYPE_F32, 1 = GGML_TYPE_F16, 2 = GGML_TYPE_Q4_0, 3 = GGML_TYPE_Q4_1,
        // 6 = GGML_TYPE_Q8_0, 7 = GGML_TYPE_Q8_1,
        // 10 = GGML_TYPE_Q2_K, 11 = GGML_TYPE_Q3_K, 12 = GGML_TYPE_Q4_K, 13 = GGML_TYPE_Q5_K,
        // 14 = GGML_TYPE_Q6_K, 15 = GGML_TYPE_Q8_K, 16 = GGML_TYPE_I8
        let (dtype, quant) = match gguf_type {
            0 => (DataType::F32, QuantType::None),
            1 => (DataType::F16, QuantType::None),
            2 | 3 | 10 | 11 | 12 | 13 => (DataType::INT4, QuantType::GgufK), // 4-bit/sub-4-bit quants
            6 | 7 | 14 | 15 => (DataType::INT8, QuantType::GgufK),           // 8-bit/6-bit quants
            16 => (DataType::INT8, QuantType::None),                         // Raw I8
            _ => (DataType::INT8, QuantType::GgufK),                         // Default fallback
        };

        // Size calculation for GGUF tensors:
        // In GGUF, tensors are blocked. Let's calculate the expected size.
        // For simplicity, we can read size from the file later or estimate based on typical layouts.
        // Wait, GGUF stores tensor size implicitly by the layout or relative offset.
        // Let's store these infos for the second pass.
        tensor_source_infos.push((name, shape, dtype, quant, offset));
    }

    // The starting position of tensor data blocks in GGUF is padded to 32 bytes (or configured alignment).
    let current_pos = src.seek(SeekFrom::Current(0))?;
    let base_data_offset = align_to(current_pos as usize, 32) as u64;

    // We sort the tensor source infos by offset to compute sizes
    let mut sorted_infos = tensor_source_infos.clone();
    sorted_infos.sort_by_key(|t| t.4);

    // Write tensor metadata and calculate sizes
    let mut final_tensor_shapes = Vec::new();
    for (i, t_info) in sorted_infos.iter().enumerate() {
        let size = if i + 1 < sorted_infos.len() {
            sorted_infos[i+1].4 - t_info.4
        } else {
            // Last tensor, read until EOF
            let eof = src.seek(SeekFrom::End(0))?;
            src.seek(SeekFrom::Start(current_pos))?; // restore
            eof - (base_data_offset + t_info.4)
        };

        final_tensor_shapes.push((
            t_info.0.clone(),
            t_info.1.clone(),
            t_info.2,
            t_info.3,
            vec![], // scale factors (can be extracted from blocks, here we preserve them in raw data)
            size,
        ));
    }

    let metadata = LlmMetadata {
        hyperparameters: Value::Object(metadata_fields),
        architecture: "gguf_imported".to_string(),
        quant_config: None,
    };

    // Initialize aligned .llm writer
    let mut writer = LlmWriter::start(dest, metadata, &final_tensor_shapes)?;

    // Stream copy tensor blocks
    for (idx, t_info) in sorted_infos.iter().enumerate() {
        let size = final_tensor_shapes[idx].5;
        src.seek(SeekFrom::Start(base_data_offset + t_info.4))?;

        let mut tensor_data = vec![0u8; size as usize];
        src.read_exact(&mut tensor_data)?;
        writer.write_tensor_data(idx, &tensor_data)?;
    }

    writer.finish()?;
    Ok(())
}
