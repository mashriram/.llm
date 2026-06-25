use llm_parser::converter;
use llm_parser::LlmReader;
use std::io::Write;
use tempfile::NamedTempFile;

fn write_safetensors_file(path: &std::path::Path, tensors: serde_json::Value, data: &[u8]) {
    let header_str = tensors.to_string();
    let mut file = std::fs::File::create(path).expect("create safetensors shard");
    file.write_all(&(header_str.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_str.as_bytes()).unwrap();
    file.write_all(data).unwrap();
    file.flush().unwrap();
}

#[test]
fn safetensors_convert_roundtrip() {
    // Build a minimal SafeTensors-like blob in memory
    // Format: [u64 header_size][header_json][raw tensor data blocks]

    // Create header JSON describing two tiny tensors
    let header_obj = serde_json::json!({
        "__metadata__": {"model": "test"},
        "weight_1": {"dtype": "F32", "shape": [2,2], "data_offsets": [0,16]},
        "weight_2": {"dtype": "F32", "shape": [1,2], "data_offsets": [16,24]}
    });
    let header_str = header_obj.to_string();
    let header_size = header_str.len() as u64;

    // Prepare raw data (4 bytes per F32)
    let mut data = vec![];
    // weight_1: 4 values -> 16 bytes
    data.extend(&[0u8; 16]);
    // weight_2: 2 values -> 8 bytes
    data.extend(&[1u8; 8]);

    let mut src_blob = Vec::new();
    src_blob.extend(&header_size.to_le_bytes());
    src_blob.extend(header_str.as_bytes());
    src_blob.extend(&data);

    // Write to temp source file
    let mut src_file = NamedTempFile::new().expect("create src temp file");
    src_file.write_all(&src_blob).expect("write src");
    src_file.flush().unwrap();

    // Destination temp file
    let dest_file = NamedTempFile::new().expect("create dest temp file");

    // Reopen for read/seek
    let mut src_reopen = std::fs::File::open(src_file.path()).expect("open src");
    let mut dest_reopen = std::fs::File::create(dest_file.path()).expect("create dest");

    // Run conversion
    converter::convert_safetensors(&mut src_reopen, &mut dest_reopen, false).expect("convert");

    // Read back using LlmReader
    let reader = LlmReader::new(dest_file.path()).expect("read llm");
    // Expect metadata architecture and two tensors
    assert_eq!(reader.metadata.architecture, "safetensors_imported");
    assert!(reader.get_tensor_by_name("weight_1").is_some());
    assert!(reader.get_tensor_by_name("weight_2").is_some());
}

#[test]
fn hf_directory_sharded_convert_roundtrip() {
    let dir = tempfile::tempdir().expect("create temp model dir");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "tiny-transformer",
            "hidden_size": 2
        })
        .to_string(),
    )
    .unwrap();

    write_safetensors_file(
        &dir.path().join("model-00001-of-00002.safetensors"),
        serde_json::json!({
            "embed.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]}
        }),
        &[1u8; 8],
    );
    write_safetensors_file(
        &dir.path().join("model-00002-of-00002.safetensors"),
        serde_json::json!({
            "lm_head.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]}
        }),
        &[2u8; 8],
    );

    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::json!({
            "metadata": {"total_size": 16},
            "weight_map": {
                "embed.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();

    let dest = NamedTempFile::new().expect("create dest temp file");
    let mut dest_file = std::fs::File::create(dest.path()).expect("open dest");
    converter::convert_hf_directory(dir.path(), &mut dest_file, false).expect("convert hf dir");

    let reader = LlmReader::new(dest.path()).expect("read llm");
    assert_eq!(reader.metadata.architecture, "tiny-transformer");
    // "embed.weight" is not a known HF layer name, stays as-is
    assert!(reader.get_tensor_by_name("embed.weight").is_some());
    // "lm_head.weight" is normalized → "output.weight" by normalize_tensor_name
    assert!(reader.get_tensor_by_name("output.weight").is_some());

    let embed = reader.get_tensor_by_name("embed.weight").unwrap();
    let lm_head = reader.get_tensor_by_name("output.weight").unwrap();
    assert_eq!(reader.get_tensor_data(embed), &[1u8; 8]);
    assert_eq!(reader.get_tensor_data(lm_head), &[2u8; 8]);
}
