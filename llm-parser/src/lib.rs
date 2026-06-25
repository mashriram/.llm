use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use tempfile::tempfile;

pub mod converter;
pub mod ggml;

pub const LLM_MAGIC: &[u8; 4] = b"LLM\0";
pub const ALIGNMENT_BYTES: usize = 64;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DataType {
    F32,
    F16,
    BF16,
    INT8,
    INT4,
    MXFP4,
    MsdInt8,
    MsdMxfp4,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum QuantType {
    None,
    GgufK,
    Awq,
    Gptq,
    Msd,
    Rotorquant,
}

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LlmFileHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub metadata_len: u64,
    pub tensor_index_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMetadata {
    pub name: String,
    pub shape: Vec<usize>,
    pub data_type: DataType,
    pub quant_scheme: QuantType,
    pub offset: u64, // Absolute byte offset in the file (64-byte aligned)
    pub size_bytes: u64,
    pub scale_factors: Vec<f32>, // Blockwise scale factors if quantized (supports Rotorquant, MSD, GGUF)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_link: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression: Option<String>,
    #[serde(default)]
    pub content_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf_type: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmMetadata {
    pub hyperparameters: serde_json::Value,
    pub architecture: String,
    pub quant_config: Option<serde_json::Value>, // Rotorquant and other configurations
}

pub struct LlmReader {
    mmap: Mmap,
    pub header: LlmFileHeader,
    pub metadata: LlmMetadata,
    pub tensors: Vec<TensorMetadata>,
    pub external_mmaps: std::collections::HashMap<String, Mmap>,
    pub decompressed_tensors: std::collections::HashMap<String, Vec<u8>>,
}

impl LlmReader {
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(&path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < 24 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "File too small to contain header",
            ));
        }

        // Parse header
        let magic = [mmap[0], mmap[1], mmap[2], mmap[3]];
        if magic != *LLM_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid magic number",
            ));
        }

        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        let metadata_len = u64::from_le_bytes([
            mmap[8], mmap[9], mmap[10], mmap[11], mmap[12], mmap[13], mmap[14], mmap[15],
        ]);
        let tensor_index_len = u64::from_le_bytes([
            mmap[16], mmap[17], mmap[18], mmap[19], mmap[20], mmap[21], mmap[22], mmap[23],
        ]);

        let header = LlmFileHeader {
            magic,
            version,
            metadata_len,
            tensor_index_len,
        };

        // Parse Metadata Block
        let metadata_start = 24;
        let metadata_end = metadata_start + metadata_len as usize;
        if mmap.len() < metadata_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Metadata block out of bounds",
            ));
        }
        let metadata_json = std::str::from_utf8(&mmap[metadata_start..metadata_end])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let metadata: LlmMetadata = serde_json::from_str(metadata_json)?;

        // Parse Tensor Index Block
        // Tensor index should start at a 64-byte aligned boundary
        let tensor_index_start = align_to(metadata_end, ALIGNMENT_BYTES);
        let tensor_index_end = tensor_index_start + tensor_index_len as usize;
        if mmap.len() < tensor_index_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Tensor index block out of bounds",
            ));
        }
        let tensor_index_json = std::str::from_utf8(&mmap[tensor_index_start..tensor_index_end])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tensors: Vec<TensorMetadata> = serde_json::from_str(tensor_index_json)?;

        // Resolve relative paths with respect to the model directory
        let model_dir = Path::new(path.as_ref())
            .parent()
            .unwrap_or_else(|| Path::new("."));

        // Mmap all external tensors
        let mut external_mmaps = std::collections::HashMap::new();
        for tensor in &tensors {
            if let Some(ref link) = tensor.external_link {
                if !external_mmaps.contains_key(link) {
                    let full_path = if Path::new(link).is_absolute() {
                        Path::new(link).to_path_buf()
                    } else {
                        model_dir.join(link)
                    };
                    let ext_file = File::open(&full_path).map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!(
                                "Failed to open external link '{}' (resolved as '{:?}'): {}",
                                link, full_path, e
                            ),
                        )
                    })?;
                    let ext_mmap = unsafe { Mmap::map(&ext_file)? };
                    external_mmaps.insert(link.clone(), ext_mmap);
                }
            }
        }

        // Validate that all tensors data offsets are 64-byte aligned (for internal weights)
        for tensor in &tensors {
            if tensor.external_link.is_some() {
                continue;
            }
            if tensor.offset % 64 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Tensor {} offset {} is not 64-byte aligned",
                        tensor.name, tensor.offset
                    ),
                ));
            }
            if tensor.offset as usize + tensor.size_bytes as usize > mmap.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Tensor {} data out of bounds", tensor.name),
                ));
            }
        }

        // Pre-decompress Zstd compressed tensors
        let mut decompressed_tensors = std::collections::HashMap::new();
        for tensor in &tensors {
            if let Some(ref comp) = tensor.compression {
                if comp == "zstd" {
                    let compressed_data = if let Some(ref link) = tensor.external_link {
                        let mmap_ref = external_mmaps.get(link).ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::NotFound,
                                format!("External link '{}' not loaded", link),
                            )
                        })?;
                        let start = tensor.offset as usize;
                        let end = start + tensor.size_bytes as usize;
                        &mmap_ref[start..end]
                    } else {
                        let start = tensor.offset as usize;
                        let end = start + tensor.size_bytes as usize;
                        &mmap[start..end]
                    };

                    let uncompressed_len = match tensor.data_type {
                        DataType::F32 => tensor.shape.iter().product::<usize>() * 4,
                        DataType::F16 | DataType::BF16 => {
                            tensor.shape.iter().product::<usize>() * 2
                        }
                        _ => tensor.shape.iter().product::<usize>(),
                    };

                    let decompressed =
                        match zstd::bulk::decompress(compressed_data, uncompressed_len) {
                            Ok(d) => d,
                            Err(_) => {
                                let d = zstd::decode_all(std::io::Cursor::new(compressed_data))
                                    .map_err(|err| {
                                        io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            format!(
                                                "Failed to decompress tensor {}: {}",
                                                tensor.name, err
                                            ),
                                        )
                                    })?;
                                decompressed_tensors.insert(tensor.name.clone(), d.clone());
                                d
                            }
                        };

                    decompressed_tensors.insert(tensor.name.clone(), decompressed);
                }
            }
        }

        Ok(Self {
            mmap,
            header,
            metadata,
            tensors,
            external_mmaps,
            decompressed_tensors,
        })
    }

    pub fn get_tensor_data(&self, tensor: &TensorMetadata) -> &[u8] {
        if let Some(ref comp) = tensor.compression {
            if comp == "zstd" {
                if let Some(data) = self.decompressed_tensors.get(&tensor.name) {
                    return data;
                }
            }
        }
        if let Some(ref link) = tensor.external_link {
            if let Some(mmap) = self.external_mmaps.get(link) {
                let start = tensor.offset as usize;
                let end = start + tensor.size_bytes as usize;
                if end <= mmap.len() {
                    return &mmap[start..end];
                } else {
                    return &mmap[0..tensor.size_bytes as usize];
                }
            }
        }
        let start = tensor.offset as usize;
        let end = start + tensor.size_bytes as usize;
        &self.mmap[start..end]
    }

    pub fn get_tensor_by_name(&self, name: &str) -> Option<&TensorMetadata> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

pub fn align_to(size: usize, alignment: usize) -> usize {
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

pub fn validate_alignment<T>(ptr: *const T) -> bool {
    (ptr as usize) % ALIGNMENT_BYTES == 0
}

pub struct LlmWriter<'a, W: Write + Seek> {
    writer: &'a mut W,
    metadata: LlmMetadata,
    tensors: Vec<TensorMetadata>,
    header_pos: u64,
    pub dedup_map: std::collections::HashMap<String, (u64, u64)>,
    // Temporary storage for tensor payloads until we can write the tensor index
    temp_data: std::fs::File,
    // For each tensor, the temp file offset and size (if internal)
    temp_locations: Vec<Option<(u64, u64)>>,
}

impl<'a, W: Write + Seek> LlmWriter<'a, W> {
    pub fn start(
        writer: &'a mut W,
        metadata: LlmMetadata,
        tensor_shapes: &[(String, Vec<usize>, DataType, QuantType, Vec<f32>, u64)],
    ) -> io::Result<Self> {
        let mapped: Vec<_> = tensor_shapes
            .iter()
            .map(|(name, shape, dtype, quant, scales, size)| {
                (
                    name.clone(),
                    shape.clone(),
                    *dtype,
                    *quant,
                    scales.clone(),
                    *size,
                    None,
                )
            })
            .collect();
        Self::start_with_links(writer, metadata, &mapped)
    }

    pub fn start_with_links(
        writer: &'a mut W,
        metadata: LlmMetadata,
        tensor_shapes: &[(
            String,
            Vec<usize>,
            DataType,
            QuantType,
            Vec<f32>,
            u64,
            Option<String>,
        )],
    ) -> io::Result<Self> {
        let header_pos = writer.seek(SeekFrom::Current(0))?;

        // 1. Write dummy header
        let dummy_header = [0u8; 24];
        writer.write_all(&dummy_header)?;

        // 2. Write metadata
        let metadata_json = serde_json::to_string(&metadata)?;
        let metadata_bytes = metadata_json.as_bytes();
        writer.write_all(metadata_bytes)?;

        // Pad to 64 bytes
        let pos_after_meta = writer.seek(SeekFrom::Current(0))?;
        let aligned_pos_after_meta = align_to(pos_after_meta as usize, ALIGNMENT_BYTES) as u64;
        if aligned_pos_after_meta > pos_after_meta {
            let padding = vec![0u8; (aligned_pos_after_meta - pos_after_meta) as usize];
            writer.write_all(&padding)?;
        }

        // 3. Reserve tensor index position (no pre-allocation). We'll write the tensor index
        // into this position during `finish()` after collecting all tensor payloads in a
        // temporary data file. The reader expects the tensor index to begin at a 64-byte
        // aligned boundary immediately after the metadata block, so record that position.
        let _tensor_index_pos = writer.seek(SeekFrom::Current(0))?;

        let mut tensors = Vec::new();
        for (name, shape, dtype, quant, scales, size, link) in tensor_shapes {
            tensors.push(TensorMetadata {
                name: name.clone(),
                shape: shape.clone(),
                data_type: *dtype,
                quant_scheme: *quant,
                offset: 0,
                size_bytes: *size,
                scale_factors: scales.clone(),
                external_link: link.clone(),
                compression: None,
                content_hash: String::new(),
                gguf_type: None,
            });
        }
        // Create a temporary file to stream tensor payloads into while we build the
        // tensor index. We'll copy from this temp file into the final writer after
        // writing the tensor index at `tensor_index_pos`.
        let temp_file = tempfile()?;
        let temp_locations = vec![None; tensors.len()];

        Ok(Self {
            writer,
            metadata,
            tensors,
            header_pos,
            dedup_map: std::collections::HashMap::new(),
            temp_data: temp_file,
            temp_locations,
        })
    }

    pub fn set_compression(&mut self, index: usize, compression: Option<String>) {
        if index < self.tensors.len() {
            self.tensors[index].compression = compression;
        }
    }

    pub fn set_tensor_gguf_type(&mut self, index: usize, gguf_type: u32) {
        if index < self.tensors.len() {
            self.tensors[index].gguf_type = Some(gguf_type);
        }
    }

    pub fn set_tensor_scale_factors(&mut self, index: usize, scales: Vec<f32>) {
        if index < self.tensors.len() {
            self.tensors[index].scale_factors = scales;
        }
    }

    pub fn write_tensor_data(&mut self, index: usize, data: &[u8]) -> io::Result<()> {
        use sha2::{Digest, Sha256};

        if index >= self.tensors.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Tensor index out of bounds",
            ));
        }

        if self.tensors[index].external_link.is_some() {
            return Ok(());
        }

        // Calculate content hash of the original raw uncompressed data
        let mut hasher = Sha256::new();
        hasher.update(data);
        let hash_str = format!("{:x}", hasher.finalize());
        self.tensors[index].content_hash = hash_str.clone();

        // Check deduplication map (maps hash -> (temp_offset, size))
        if let Some(&(existing_offset, existing_size)) = self.dedup_map.get(&hash_str) {
            let tensor_name = &self.tensors[index].name;
            println!(
                "  [DEDUP] Tensor '{}' matches existing content hash. Reusing temp offset: {}",
                tensor_name, existing_offset
            );
            self.temp_locations[index] = Some((existing_offset, existing_size));
            self.tensors[index].size_bytes = existing_size;
            return Ok(());
        }

        // Compress if configured (store compressed blob in temp file)
        let final_data = if let Some(ref comp) = self.tensors[index].compression {
            if comp == "zstd" {
                // Use faster compression level for conversion speed (tunable)
                zstd::bulk::compress(data, 1)?
            } else {
                data.to_vec()
            }
        } else {
            data.to_vec()
        };

        // Write into temp file aligned to 64 bytes
        let temp_pos = self.temp_data.seek(SeekFrom::End(0))?;
        let aligned_temp_pos = align_to(temp_pos as usize, ALIGNMENT_BYTES) as u64;
        if aligned_temp_pos > temp_pos {
            let padding = vec![0u8; (aligned_temp_pos - temp_pos) as usize];
            self.temp_data.write_all(&padding)?;
        }

        let start_offset = self.temp_data.seek(SeekFrom::Current(0))?;
        self.temp_data.write_all(&final_data)?;

        // Update the tensor metadata (offset will be finalized in finish())
        self.temp_locations[index] = Some((start_offset, final_data.len() as u64));
        self.tensors[index].size_bytes = final_data.len() as u64;

        // Save to deduplication mapping (temp offsets)
        self.dedup_map
            .insert(hash_str, (start_offset, final_data.len() as u64));

        Ok(())
    }

    pub fn finish(self) -> io::Result<()> {
        // We'll compute final tensor offsets by reading sizes from temp_locations
        // and iterating to account for the length of the tensor index itself (which
        // affects where tensor data will start). This may require a couple of
        // iterations to reach a fixed point.
        let metadata_json = serde_json::to_string(&self.metadata)?;
        let metadata_len = metadata_json.len() as u64;

        let meta_end = 24u64 + metadata_len; // header is 24 bytes
        let tensor_index_start = align_to(meta_end as usize, ALIGNMENT_BYTES) as u64;

        // Prepare a helper to compute tensor index length given provisional offsets
        let mut provisional_tensors = self.tensors.clone();

        // Map from content-hash to final offset to handle deduplication
        let mut final_hash_to_offset: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();

        // Extract sizes from temp_locations; if an internal tensor was never written,
        // size_bytes should already reflect expected size (from shapes), but prefer
        // temp location sizes when available.
        for (i, loc_opt) in self.temp_locations.iter().enumerate() {
            if let Some((_, size)) = loc_opt {
                provisional_tensors[i].size_bytes = *size;
            }
        }

        // Iterate to fixed point
        let mut tensor_index_len_est = 0usize;
        for _ in 0..10 {
            // compute where tensor data would start given current estimate
            let tensor_data_start = align_to(
                (tensor_index_start + tensor_index_len_est as u64) as usize,
                ALIGNMENT_BYTES,
            ) as u64;

            // assign offsets
            let mut current = tensor_data_start;
            final_hash_to_offset.clear();
            for t in &mut provisional_tensors {
                if t.external_link.is_some() {
                    t.offset = 0;
                    continue;
                }
                if !t.content_hash.is_empty() {
                    if let Some(&existing) = final_hash_to_offset.get(&t.content_hash) {
                        t.offset = existing;
                        continue;
                    }
                }
                current = align_to(current as usize, ALIGNMENT_BYTES) as u64;
                t.offset = current;
                current += t.size_bytes;
                if !t.content_hash.is_empty() {
                    final_hash_to_offset.insert(t.content_hash.clone(), t.offset);
                }
            }

            let json = serde_json::to_string(&provisional_tensors)?;
            let new_len = json.as_bytes().len();
            if new_len == tensor_index_len_est {
                break;
            }
            tensor_index_len_est = new_len;
        }

        let tensor_index_json = serde_json::to_string(&provisional_tensors)?;
        let tensor_index_bytes = tensor_index_json.as_bytes();
        let new_tensor_index_len = tensor_index_bytes.len() as u64;

        // Now write tensor index at the reserved position (tensor_index_start)
        self.writer.seek(SeekFrom::Start(tensor_index_start))?;
        self.writer.write_all(tensor_index_bytes)?;

        // Pad to alignment after index to start writing tensor data
        let pos_after_index = self.writer.seek(SeekFrom::Current(0))?;
        let aligned_after_index = align_to(pos_after_index as usize, ALIGNMENT_BYTES) as u64;
        if aligned_after_index > pos_after_index {
            let padding = vec![0u8; (aligned_after_index - pos_after_index) as usize];
            self.writer.write_all(&padding)?;
        }

        // Copy tensor data from temp file into final writer in the same order as offsets
        // computed in provisional_tensors. Write sequentially to avoid many seeks on
        // the destination file; only seek if the writer position diverges from the
        // expected offset (which is uncommon).
        let mut final_hash_to_offset: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();
        // Rewind temp file for reads
        let mut temp = self.temp_data;

        // Ensure writer is positioned at the start of tensor data
        let mut cur_writer_pos = self.writer.seek(SeekFrom::Current(0))?;
        for (i, t) in provisional_tensors.iter().enumerate() {
            if t.external_link.is_some() {
                continue;
            }

            if !t.content_hash.is_empty() {
                if final_hash_to_offset.contains_key(&t.content_hash) {
                    // duplicate content: point to existing offset
                    continue;
                }
            }

            // Find temp location for this tensor
            let loc = self.temp_locations.get(i).and_then(|o| *o);
            if loc.is_none() {
                // Nothing was written for this internal tensor; skip copying
                continue;
            }
            let (temp_off, temp_size) = loc.unwrap();

            // If writer isn't at the expected final offset, seek once
            if cur_writer_pos != t.offset {
                self.writer.seek(SeekFrom::Start(t.offset))?;
                cur_writer_pos = t.offset;
            }

            // Copy from temp to writer sequentially
            temp.seek(SeekFrom::Start(temp_off))?;
            let mut remaining = temp_size;
            let mut buf = vec![0u8; 1 << 20];
            while remaining > 0 {
                let read_len = std::cmp::min(buf.len() as u64, remaining) as usize;
                temp.read_exact(&mut buf[..read_len])?;
                self.writer.write_all(&buf[..read_len])?;
                remaining -= read_len as u64;
                cur_writer_pos += read_len as u64;
            }

            if !t.content_hash.is_empty() {
                final_hash_to_offset.insert(t.content_hash.clone(), t.offset);
            }
        }

        // Finally write the header with final lengths
        self.writer.seek(SeekFrom::Start(self.header_pos))?;
        self.writer.write_all(LLM_MAGIC)?;
        self.writer.write_all(&1u32.to_le_bytes())?; // version 1
        self.writer.write_all(&metadata_len.to_le_bytes())?;
        self.writer.write_all(&new_tensor_index_len.to_le_bytes())?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_helper() {
        assert_eq!(align_to(0, 64), 0);
        assert_eq!(align_to(5, 64), 64);
        assert_eq!(align_to(64, 64), 64);
        assert_eq!(align_to(65, 64), 128);
        // Edge cases
        assert_eq!(align_to(1, 1), 1);
        assert_eq!(align_to(0, 1), 0);
        assert_eq!(align_to(128, 64), 128);
    }

    #[test]
    fn test_metadata_serde() {
        let meta = LlmMetadata {
            hyperparameters: serde_json::json!({"num_attention_heads": 8}),
            architecture: "gemma".to_string(),
            quant_config: None,
        };
        let serialized = serde_json::to_string(&meta).unwrap();
        let deserialized: LlmMetadata = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.architecture, "gemma");
        assert_eq!(deserialized.hyperparameters["num_attention_heads"], 8);
    }

    #[test]
    fn test_data_type_discriminants() {
        assert_eq!(DataType::F32 as u8, 0);
        assert_eq!(DataType::F16 as u8, 1);
        assert_eq!(DataType::BF16 as u8, 2);
        assert_eq!(DataType::INT8 as u8, 3);
        assert_eq!(DataType::INT4 as u8, 4);
        assert_eq!(DataType::MXFP4 as u8, 5);
        assert_eq!(DataType::MsdInt8 as u8, 6);
        assert_eq!(DataType::MsdMxfp4 as u8, 7);
    }

    #[test]
    fn test_quant_type_discriminants() {
        assert_eq!(QuantType::None as u8, 0);
        assert_eq!(QuantType::GgufK as u8, 1);
        assert_eq!(QuantType::Awq as u8, 2);
        assert_eq!(QuantType::Gptq as u8, 3);
        assert_eq!(QuantType::Msd as u8, 4);
        assert_eq!(QuantType::Rotorquant as u8, 5);
    }

    #[test]
    fn test_large_align_boundary() {
        // Test alignment at large offsets
        let large: usize = usize::MAX / 2;
        let aligned = align_to(large, 64);
        assert!(aligned >= large);
        assert_eq!(aligned % 64, 0);
    }

    #[test]
    fn test_tensor_metadata_defaults() {
        let meta = TensorMetadata {
            name: "test.weight".to_string(),
            shape: vec![64, 64],
            data_type: DataType::F32,
            quant_scheme: QuantType::None,
            offset: 0,
            size_bytes: 16384,
            scale_factors: vec![],
            external_link: None,
            compression: None,
            content_hash: String::new(),
            gguf_type: None,
        };
        assert!(meta.external_link.is_none());
        assert!(meta.compression.is_none());
        assert!(meta.content_hash.is_empty());
    }

    #[test]
    fn test_tensor_metadata_with_all_fields() {
        let meta = TensorMetadata {
            name: "quant.weight".to_string(),
            shape: vec![1024, 4096],
            data_type: DataType::INT4,
            quant_scheme: QuantType::GgufK,
            offset: 4096,
            size_bytes: 1048576,
            scale_factors: vec![1.0, 2.0, 3.0],
            external_link: Some("shard-01.llm".to_string()),
            compression: Some("zstd".to_string()),
            content_hash: "abc123".to_string(),
            gguf_type: None,
        };
        assert_eq!(meta.external_link.unwrap(), "shard-01.llm");
        assert_eq!(meta.scale_factors.len(), 3);
    }

    #[test]
    fn test_llm_file_header_layout() {
        let header = LlmFileHeader {
            magic: *LLM_MAGIC,
            version: 1,
            metadata_len: 256,
            tensor_index_len: 1024,
        };
        assert_eq!(header.magic, [0x4C, 0x4C, 0x4D, 0x00]); // "LLM\0"
        assert_eq!(header.version, 1);
        // Verify alignment of the struct
        assert_eq!(std::mem::align_of::<LlmFileHeader>(), 64);
        assert_eq!(std::mem::size_of::<LlmFileHeader>(), 64);
    }

    #[test]
    fn test_invalid_magic_rejected() {
        let temp_dir = std::env::temp_dir();
        let bad_path = temp_dir.join("bad_magic.llm");
        std::fs::write(&bad_path, b"NOT\0").unwrap();
        let result = LlmReader::new(&bad_path);
        assert!(result.is_err());
        let _ = std::fs::remove_file(bad_path);
    }

    #[test]
    fn test_file_too_small_rejected() {
        let temp_dir = std::env::temp_dir();
        let small_path = temp_dir.join("small.llm");
        std::fs::write(&small_path, b"LL").unwrap();
        let result = LlmReader::new(&small_path);
        assert!(result.is_err());
        let _ = std::fs::remove_file(small_path);
    }

    #[test]
    fn test_tensor_dedup_roundtrip() {
        use std::io::Cursor;
        let metadata = LlmMetadata {
            hyperparameters: serde_json::json!({"test": true}),
            architecture: "dedup_test".to_string(),
            quant_config: None,
        };

        let shapes = vec![
            ("dup_a".to_string(), vec![4], DataType::F32, QuantType::None, vec![], 16u64),
            ("dup_b".to_string(), vec![4], DataType::F32, QuantType::None, vec![], 16u64),
        ];

        let mut buf = Cursor::new(Vec::new());
        let mut writer = LlmWriter::start(&mut buf, metadata, &shapes).unwrap();
        let data = vec![42u8; 16];
        writer.write_tensor_data(0, &data).unwrap();
        writer.write_tensor_data(1, &data).unwrap();
        writer.finish().unwrap();

        let written = buf.into_inner();

        // Write to temp file and read back
        let temp_dir = std::env::temp_dir();
        let llm_path = temp_dir.join("dedup_test.llm");
        std::fs::write(&llm_path, &written).unwrap();

        let reader = LlmReader::new(&llm_path).unwrap();
        let t_a = reader.get_tensor_by_name("dup_a").unwrap();
        let t_b = reader.get_tensor_by_name("dup_b").unwrap();

        // Both should have same content hash
        assert_eq!(t_a.content_hash, t_b.content_hash);
        assert!(!t_a.content_hash.is_empty());

        let _ = std::fs::remove_file(llm_path);
    }

    #[test]
    fn test_compressed_tensor_write_and_read() {
        use std::io::Cursor;
        let metadata = LlmMetadata {
            hyperparameters: serde_json::json!({}),
            architecture: "compress_test".to_string(),
            quant_config: None,
        };
        let shapes = vec![
            ("cweight".to_string(), vec![32], DataType::F32, QuantType::None, vec![], 128u64),
        ];

        let mut buf = Cursor::new(Vec::new());
        let mut writer = LlmWriter::start(&mut buf, metadata, &shapes).unwrap();
        writer.set_compression(0, Some("zstd".to_string()));

        let data = vec![1.0f32; 32];
        let bytes: &[u8] = bytemuck::cast_slice(&data);
        writer.write_tensor_data(0, bytes).unwrap();
        writer.finish().unwrap();

        let temp_dir = std::env::temp_dir();
        let llm_path = temp_dir.join("compressed_test.llm");
        std::fs::write(&llm_path, buf.into_inner()).unwrap();

        let reader = LlmReader::new(&llm_path).unwrap();
        let t = reader.get_tensor_by_name("cweight").unwrap();
        assert!(t.compression.is_some());
        let read_data = reader.get_tensor_data(t);
        let read_f32: &[f32] = bytemuck::cast_slice(read_data);
        for i in 0..32 {
            assert!((read_f32[i] - 1.0).abs() < 1e-4);
        }
        let _ = std::fs::remove_file(llm_path);
    }
}
