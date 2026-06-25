use llm_parser::{align_to, DataType, LlmMetadata, LlmReader, LlmWriter, QuantType};
use serde_json::json;
use std::io::Cursor;

#[test]
fn test_aligned_read_write() {
    let metadata = LlmMetadata {
        hyperparameters: json!({
            "num_attention_heads": 32,
            "hidden_size": 4096
        }),
        architecture: "test_arch".to_string(),
        quant_config: None,
    };

    let tensor_shapes = vec![
        (
            "weight_1".to_string(),
            vec![128, 128],
            DataType::F32,
            QuantType::None,
            vec![],
            128 * 128 * 4,
        ),
        (
            "weight_2".to_string(),
            vec![256, 256],
            DataType::F16,
            QuantType::None,
            vec![],
            256 * 256 * 2,
        ),
    ];

    let mut buffer = Cursor::new(Vec::new());

    // Write aligned data
    let mut writer = LlmWriter::start(&mut buffer, metadata.clone(), &tensor_shapes).unwrap();

    let data_1 = vec![1.0f32; 128 * 128];
    let bytes_1: &[u8] = bytemuck::cast_slice(&data_1);
    writer.write_tensor_data(0, bytes_1).unwrap();

    let data_2 = vec![2u16; 256 * 256];
    let bytes_2: &[u8] = bytemuck::cast_slice(&data_2);
    writer.write_tensor_data(1, bytes_2).unwrap();

    writer.finish().unwrap();

    // Now write buffer to temp file to test mmap
    let temp_dir = std::env::temp_dir();
    let temp_file_path = temp_dir.join("test_model.llm");
    std::fs::write(&temp_file_path, buffer.into_inner()).unwrap();

    // Read and verify
    let reader = LlmReader::new(&temp_file_path).unwrap();

    assert_eq!(reader.header.version, 1);
    assert_eq!(reader.metadata.architecture, "test_arch");
    assert_eq!(reader.tensors.len(), 2);

    let t1 = reader.get_tensor_by_name("weight_1").unwrap();
    assert_eq!(t1.offset % 64, 0);
    assert_eq!(t1.size_bytes, 128 * 128 * 4);

    let t2 = reader.get_tensor_by_name("weight_2").unwrap();
    assert_eq!(t2.offset % 64, 0);
    assert_eq!(t2.size_bytes, 256 * 256 * 2);

    let read_bytes_1 = reader.get_tensor_data(t1);
    let read_data_1: &[f32] = bytemuck::cast_slice(read_bytes_1);
    assert_eq!(read_data_1[0], 1.0);
    assert_eq!(read_data_1[128], 1.0);

    let read_bytes_2 = reader.get_tensor_data(t2);
    let read_data_2: &[u16] = bytemuck::cast_slice(read_bytes_2);
    assert_eq!(read_data_2[0], 2);

    // Clean up
    let _ = std::fs::remove_file(temp_file_path);
}

#[test]
fn test_align_helper() {
    assert_eq!(align_to(0, 64), 0);
    assert_eq!(align_to(5, 64), 64);
    assert_eq!(align_to(64, 64), 64);
    assert_eq!(align_to(65, 64), 128);
}
