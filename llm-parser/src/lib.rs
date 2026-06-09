use std::fs::File;
use std::io::{self, Write, Seek, SeekFrom};
use std::path::Path;
use memmap2::Mmap;
use serde::{Serialize, Deserialize};

pub mod converter;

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
    pub offset: u64,             // Absolute byte offset in the file (64-byte aligned)
    pub size_bytes: u64,
    pub scale_factors: Vec<f32>, // Blockwise scale factors if quantized (supports Rotorquant, MSD, GGUF)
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
}

impl LlmReader {
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < 24 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "File too small to contain header"));
        }

        // Parse header
        let magic = [mmap[0], mmap[1], mmap[2], mmap[3]];
        if magic != *LLM_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid magic number"));
        }

        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        let metadata_len = u64::from_le_bytes([
            mmap[8], mmap[9], mmap[10], mmap[11], mmap[12], mmap[13], mmap[14], mmap[15]
        ]);
        let tensor_index_len = u64::from_le_bytes([
            mmap[16], mmap[17], mmap[18], mmap[19], mmap[20], mmap[21], mmap[22], mmap[23]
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
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Metadata block out of bounds"));
        }
        let metadata_json = std::str::from_utf8(&mmap[metadata_start..metadata_end])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let metadata: LlmMetadata = serde_json::from_str(metadata_json)?;

        // Parse Tensor Index Block
        // Tensor index should start at a 64-byte aligned boundary
        let tensor_index_start = align_to(metadata_end, ALIGNMENT_BYTES);
        let tensor_index_end = tensor_index_start + tensor_index_len as usize;
        if mmap.len() < tensor_index_end {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Tensor index block out of bounds"));
        }
        let tensor_index_json = std::str::from_utf8(&mmap[tensor_index_start..tensor_index_end])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tensors: Vec<TensorMetadata> = serde_json::from_str(tensor_index_json)?;

        // Validate that all tensors data offsets are 64-byte aligned
        for tensor in &tensors {
            if tensor.offset % 64 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Tensor {} offset {} is not 64-byte aligned", tensor.name, tensor.offset)
                ));
            }
            if tensor.offset as usize + tensor.size_bytes as usize > mmap.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Tensor {} data out of bounds", tensor.name)
                ));
            }
        }

        Ok(Self {
            mmap,
            header,
            metadata,
            tensors,
        })
    }

    pub fn get_tensor_data(&self, tensor: &TensorMetadata) -> &[u8] {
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
    tensor_index_pos: u64,
    tensor_index_len: u64,
}

impl<'a, W: Write + Seek> LlmWriter<'a, W> {
    pub fn start(writer: &'a mut W, metadata: LlmMetadata, tensor_shapes: &[(String, Vec<usize>, DataType, QuantType, Vec<f32>, u64)]) -> io::Result<Self> {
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

        // 3. Write dummy tensor index space
        let tensor_index_pos = writer.seek(SeekFrom::Current(0))?;
        
        // Construct initial tensor metadata with 0 offsets (will be updated)
        let mut tensors = Vec::new();
        // Reserve space for index. A reasonably safe buffer.
        let reserved_index_len = 1024 * 1024; // 1MB to accommodate large model tensor lists
        writer.write_all(&vec![0u8; reserved_index_len])?;

        for (name, shape, dtype, quant, scales, size) in tensor_shapes {
            tensors.push(TensorMetadata {
                name: name.clone(),
                shape: shape.clone(),
                data_type: *dtype,
                quant_scheme: *quant,
                offset: 0, // to be updated
                size_bytes: *size,
                scale_factors: scales.clone(),
            });
        }

        // Pad to 64 bytes to start tensor data
        let pos_after_index = writer.seek(SeekFrom::Current(0))?;
        let aligned_pos_after_index = align_to(pos_after_index as usize, ALIGNMENT_BYTES) as u64;
        if aligned_pos_after_index > pos_after_index {
            let padding = vec![0u8; (aligned_pos_after_index - pos_after_index) as usize];
            writer.write_all(&padding)?;
        }

        // Now update tensor offsets to start at aligned_pos_after_index
        let mut current_offset = aligned_pos_after_index;
        for t in &mut tensors {
            current_offset = align_to(current_offset as usize, ALIGNMENT_BYTES) as u64;
            t.offset = current_offset;
            current_offset += t.size_bytes;
        }

        Ok(Self {
            writer,
            metadata,
            tensors,
            header_pos,
            tensor_index_pos,
            tensor_index_len: reserved_index_len as u64,
        })
    }

    pub fn write_tensor_data(&mut self, index: usize, data: &[u8]) -> io::Result<()> {
        let tensor = &self.tensors[index];
        let current_pos = self.writer.seek(SeekFrom::Current(0))?;

        if current_pos > tensor.offset {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Writer out of sync for tensor {}. Expected offset {}, current {}", tensor.name, tensor.offset, current_pos)
            ));
        }

        if tensor.offset > current_pos {
            let padding = vec![0u8; (tensor.offset - current_pos) as usize];
            self.writer.write_all(&padding)?;
        }

        self.writer.write_all(data)?;
        Ok(())
    }

    pub fn finish(self) -> io::Result<()> {
        // Rewrite header and tensor index with correct offsets
        let metadata_json = serde_json::to_string(&self.metadata)?;
        let metadata_len = metadata_json.len() as u64;

        let tensor_index_json = serde_json::to_string(&self.tensors)?;
        let tensor_index_bytes = tensor_index_json.as_bytes();
        let new_tensor_index_len = tensor_index_bytes.len() as u64;

        if new_tensor_index_len > self.tensor_index_len {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "New tensor index is larger than pre-allocated slot. Implementation error."
            ));
        }

        // Seek back to header position
        self.writer.seek(SeekFrom::Start(self.header_pos))?;
        
        // Write actual header
        self.writer.write_all(LLM_MAGIC)?;
        self.writer.write_all(&1u32.to_le_bytes())?; // version 1
        self.writer.write_all(&metadata_len.to_le_bytes())?;
        self.writer.write_all(&new_tensor_index_len.to_le_bytes())?;

        // Seek to tensor index position
        self.writer.seek(SeekFrom::Start(self.tensor_index_pos))?;
        self.writer.write_all(tensor_index_bytes)?;

        // If new index is shorter, pad the remaining bytes in the pre-allocated slot
        let bytes_written = tensor_index_bytes.len() as u64;
        if bytes_written < self.tensor_index_len {
            let padding = vec![0u8; (self.tensor_index_len - bytes_written) as usize];
            self.writer.write_all(&padding)?;
        }

        Ok(())
    }
}
