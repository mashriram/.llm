/// GGML helper utilities.
///
/// Note: This module implements a deterministic extractor for a common GGML
/// block layout used by some quantized exporters: the tensor payload is
/// stored as quantized bytes followed by a contiguous array of f32 scales
/// (one per block). This implementation is explicit and conservative: it
/// validates sizes and value ranges before returning scales. It is NOT a
/// full GGML parser for every variant; for full coverage a spec-driven
/// parser would be required.

/// Try extracting per-block f32 scales assuming layout: [quant_payload][scales...]
/// where scales are f32 little-endian values at the end of the buffer.
pub fn extract_scales_from_ggml_blob(
    data: &[u8],
    nelems: usize,
    block_size: usize,
    elem_bytes: usize,
) -> Option<Vec<f32>> {
    if elem_bytes == 0 || block_size == 0 || nelems == 0 {
        return None;
    }

    let nblocks = (nelems + block_size - 1) / block_size;
    let scales_bytes = nblocks.checked_mul(4)?; // f32 per block
    if data.len() < scales_bytes {
        return None;
    }

    let payload_len = data.len() - scales_bytes;
    // payload should be consistent with quantized layout: at least one byte per quant element
    if payload_len == 0 {
        return None;
    }

    // Extract scales
    let start = payload_len;
    let mut scales = Vec::with_capacity(nblocks);
    for i in 0..nblocks {
        let off = start + i * 4;
        if off + 4 > data.len() {
            return None;
        }
        let b = &data[off..off + 4];
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        scales.push(v);
    }

    // Sanity: average scale magnitude
    let avg: f64 = scales.iter().map(|s| *s as f64).sum::<f64>() / scales.len() as f64;
    if !(avg > 1e-6 && avg < 1e6) {
        return None;
    }

    Some(scales)
}
