use llm_parser::converter;
use llm_parser::LlmReader;
use std::io::Write;
use tempfile::NamedTempFile;

fn write_gguf_blob(path: &std::path::Path, tensor_name: &str, gguf_type: u32, data: &[u8]) {
    use std::fs::File;
    use std::io::Seek;
    let mut f = File::create(path).expect("create gguf");
    // Magic
    f.write_all(b"GGUF").unwrap();
    // version 1
    f.write_all(&1u32.to_le_bytes()).unwrap();
    // tensor_count = 1, metadata_kv_count = 1
    let tensor_count = 1u64.to_le_bytes();
    let metadata_kv_count = 1u64.to_le_bytes();
    let mut counts = Vec::new();
    counts.extend_from_slice(&tensor_count);
    counts.extend_from_slice(&metadata_kv_count);
    f.write_all(&counts).unwrap();

    // Metadata KV: key = "model" (string), value = "gguf-test"
    let key = "model".as_bytes();
    f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
    f.write_all(key).unwrap();
    // value type = STRING (8)
    f.write_all(&8u32.to_le_bytes()).unwrap();
    // write string value
    let v = "gguf-test".as_bytes();
    f.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
    f.write_all(v).unwrap();

    // Tensor infos
    // name
    let name = tensor_name.as_bytes();
    f.write_all(&(name.len() as u64).to_le_bytes()).unwrap();
    f.write_all(name).unwrap();
    // ndim = 2
    f.write_all(&2u32.to_le_bytes()).unwrap();
    // shape [1, N]
    f.write_all(&1u64.to_le_bytes()).unwrap();
    f.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
    // gguf_type
    f.write_all(&gguf_type.to_le_bytes()).unwrap();
    // offset (0)
    f.write_all(&0u64.to_le_bytes()).unwrap();

    // Align to 32 bytes
    use llm_parser::align_to;
    let cur = f.seek(std::io::SeekFrom::Current(0)).unwrap() as usize;
    let aligned = align_to(cur, 32);
    if aligned > cur {
        f.write_all(&vec![0u8; aligned - cur]).unwrap();
    }

    // Write tensor data
    f.write_all(data).unwrap();
    f.flush().unwrap();
}

#[test]
fn gguf_convert_roundtrip() {
    let mut src = NamedTempFile::new().unwrap();
    let mut dest = NamedTempFile::new().unwrap();
    let tensor_data = vec![5u8; 16];
    write_gguf_blob(src.path(), "weight", 0u32, &tensor_data);

    let mut src_f = std::fs::File::open(src.path()).unwrap();
    let mut dest_f = std::fs::File::create(dest.path()).unwrap();
    converter::convert_gguf(&mut src_f, &mut dest_f, false).expect("convert gguf");

    let reader = LlmReader::new(dest.path()).expect("read llm");
    assert_eq!(reader.metadata.architecture, "gguf_imported");
    assert!(reader.get_tensor_by_name("weight").is_some());
}

#[test]
fn gguf_quant_preserve_marker() {
    let mut src = NamedTempFile::new().unwrap();
    let mut dest = NamedTempFile::new().unwrap();
    // gguf_type 12 maps to GgufK per converter mapping
    // make tensor data and append fake per-block f32 scales (nblocks = ceil(nelems/block_size))
    let mut tensor_data = vec![9u8; 32];
    let block_size = 32usize;
    let nelems = 32usize; // shape chosen in writer
    let nblocks = (nelems + block_size - 1) / block_size;
    for i in 0..nblocks {
        let s = (i as f32 + 1.0) * 0.5f32;
        tensor_data.extend(&s.to_le_bytes());
    }
    write_gguf_blob(src.path(), "q_weight", 12u32, &tensor_data);

    let mut src_f = std::fs::File::open(src.path()).unwrap();
    let mut dest_f = std::fs::File::create(dest.path()).unwrap();
    converter::convert_gguf(&mut src_f, &mut dest_f, false).expect("convert gguf quant");

    let reader = LlmReader::new(dest.path()).expect("read llm");
    let t = reader
        .get_tensor_by_name("q_weight")
        .expect("tensor exists");
    assert_eq!(t.quant_scheme, llm_parser::QuantType::GgufK);
}
