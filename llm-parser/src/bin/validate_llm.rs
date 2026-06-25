use std::env;
use std::fs::File;
use std::io::Read;
use std::process::exit;

fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap())
}
fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().unwrap())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: validate_llm <file.llm>");
        exit(2);
    }
    let path = &args[1];

    let mut f = match File::open(path) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("failed to open {}: {}", path, e);
            exit(2)
        }
    };

    let mut header = [0u8; 24];
    if let Err(e) = f.read_exact(&mut header) {
        eprintln!("failed to read header: {}", e);
        exit(2)
    }

    let magic = &header[0..4];
    let ver = read_u32_le(&header[4..8]);
    let meta_len = read_u64_le(&header[8..16]);
    let idx_len = read_u64_le(&header[16..24]);

    println!(
        "magic={:?} ver={} meta_len={} idx_len={}",
        magic, ver, meta_len, idx_len
    );

    let mut meta = vec![0u8; meta_len as usize];
    if let Err(e) = f.read_exact(&mut meta) {
        eprintln!("failed to read metadata: {}", e);
        exit(2)
    }

    match serde_json::from_slice::<serde_json::Value>(&meta) {
        Ok(v) => println!(
            "metadata keys: {:?}",
            v.as_object()
                .map(|o| o.keys().collect::<Vec<_>>())
                .unwrap_or_default()
        ),
        Err(e) => eprintln!("failed to parse metadata JSON: {}", e),
    }

    // Read raw index bytes
    let mut idxraw = vec![0u8; idx_len as usize];
    if let Err(e) = f.read_exact(&mut idxraw) {
        eprintln!("failed to read tensor index bytes: {}", e);
        exit(2)
    }

    // Stream-parse tensor objects by matching braces so we can tolerate a truncated trailing object.
    let start = idxraw
        .iter()
        .position(|&b| b != 0 && b != b'\n' && b != b' ' && b != b'\t' && b != b'\r')
        .unwrap_or(0);
    let data = &idxraw[start..];

    let mut in_string = false;
    let mut escape = false;
    let mut depth: i32 = 0;
    let mut objs_parsed = 0usize;
    let mut with_scales = 0usize;
    let mut with_scales_via_search = 0usize;
    let mut sample_with_scales: Option<String> = None;
    let mut first_name: Option<String> = None;

    let mut obj_start: Option<usize> = None;
    for (i, &b) in data.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        match b {
            b'\\' if in_string => {
                escape = true;
            }
            b'"' => {
                in_string = !in_string;
            }
            b'{' if !in_string => {
                if depth == 0 {
                    obj_start = Some(i);
                }
                depth += 1;
            }
            b'}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = obj_start {
                        let obj_end = i;
                        let slice = &data[s..=obj_end];
                        match serde_json::from_slice::<serde_json::Value>(slice) {
                            Ok(val) => {
                                objs_parsed += 1;
                                if let Some(obj) = val.as_object() {
                                    if first_name.is_none() {
                                        if let Some(n) = obj.get("name") {
                                            first_name = Some(n.to_string());
                                        }
                                    }
                                    if let Some(meta) = obj.get("meta") {
                                        if meta.get("scale_factors").is_some() {
                                            with_scales += 1
                                        }
                                    }
                                    // also accept top-level `scale_factors` on the tensor object
                                    if obj.get("scale_factors").is_some() {
                                        with_scales += 1
                                    }
                                    // fallback: search the serialized object for the key name
                                    let s = serde_json::to_string(obj).unwrap_or_default();
                                    if s.contains("scale_factors") {
                                        with_scales_via_search += 1;
                                        if sample_with_scales.is_none() {
                                            sample_with_scales =
                                                Some(s.chars().take(400).collect());
                                        }
                                    }
                                }
                            }
                            Err(_e) => {
                                // stop parsing further on first malformed object
                                break;
                            }
                        }
                    }
                    obj_start = None;
                }
            }
            _ => {}
        }
    }

    println!("stream-parsed complete tensor objects = {}", objs_parsed);
    println!("tensors with 'scale_factors' in meta: {}", with_scales);
    println!(
        "tensors with 'scale_factors' (text search): {}",
        with_scales_via_search
    );
    if let Some(s) = sample_with_scales {
        println!("sample object containing scale_factors (truncated): {}", s);
    }
    if let Some(n) = first_name {
        println!("first tensor name: {}", n);
    }
}
