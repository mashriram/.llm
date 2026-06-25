use clap::Parser;
use llm_parser::converter;
use std::fs::File;
use std::io::{BufReader, BufWriter, Seek};
use std::path::Path;

#[derive(Parser)]
struct Args {
    /// Source model file (GGUF or SafeTensors)
    src: String,
    /// Destination .llm file path
    dest: String,
    /// Compress tensors in the .llm using zstd
    #[clap(long)]
    compress: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    if Path::new(&args.src).is_dir() {
        println!("Detected Hugging Face SafeTensors directory, converting all shards...");
        let dest_f = File::create(&args.dest)?;
        converter::convert_hf_directory(&args.src, &mut BufWriter::new(dest_f), args.compress)?;
        println!("Conversion complete: {} -> {}", args.src, args.dest);
        return Ok(());
    }

    let mut src_f = File::open(&args.src)?;
    let dest_f = File::create(&args.dest)?;

    // Detect GGUF by magic
    let mut magic = [0u8; 4];
    use std::io::Read;
    src_f.read_exact(&mut magic)?;
    src_f.rewind()?;

    if &magic == b"GGUF" {
        println!("Detected GGUF format, converting...");
        converter::convert_gguf(
            &mut BufReader::new(src_f),
            &mut BufWriter::new(dest_f),
            args.compress,
        )?;
        println!("Conversion complete: {} -> {}", args.src, args.dest);
        return Ok(());
    }

    // Heuristic for SafeTensors: first 8 bytes = header size (u64), followed by '{'
    let mut header_size_bytes = [0u8; 8];
    src_f.read_exact(&mut header_size_bytes)?;
    let header_size = u64::from_le_bytes(header_size_bytes) as usize;
    let mut peek = vec![0u8; 1];
    src_f.read_exact(&mut peek)?;
    src_f.rewind()?;
    if peek[0] == b'{' || header_size > 0 {
        println!("Detected SafeTensors-like format, converting...");
        converter::convert_safetensors(
            &mut BufReader::new(src_f),
            &mut BufWriter::new(dest_f),
            args.compress,
        )?;
        println!("Conversion complete: {} -> {}", args.src, args.dest);
        return Ok(());
    }

    anyhow::bail!(
        "Unrecognized source format for '{}', supported: GGUF, SafeTensors",
        args.src
    );
}
