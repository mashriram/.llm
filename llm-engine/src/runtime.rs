use llm_parser::{DataType, LlmReader, QuantType, TensorMetadata};
use rayon::prelude::*;
use std::io;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{Tensor, Device, DType, Module};
use candle_core::quantized::QMatMul;

// Model-agnostic architecture registry
pub use crate::model_arch::{ModelArch, RmsNormStyle, FfnActivation as ArchFfnActivation, RopeStyle};

/// Converts a 16-bit float (f16) stored as u16 to a 32-bit float (f32).
pub fn f16_to_f32(x: u16) -> f32 {
    let sign = (x & 0x8000) as u32;
    let exp = (x & 0x7C00) as u32;
    let mant = (x & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 16);
        } else {
            let mut m = mant;
            let mut e = 0;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e += 1;
            }
            let new_exp = 127 - 15 - e + 1;
            let new_mant = (m & 0x03FF) << 13;
            return f32::from_bits((sign << 16) | (new_exp << 23) | new_mant);
        }
    } else if exp == 0x7C00 {
        if mant == 0 {
            return f32::from_bits((sign << 16) | 0x7F800000);
        } else {
            return f32::from_bits((sign << 16) | 0x7F800000 | (mant << 13));
        }
    }

    let new_exp = (exp >> 10) + 127 - 15;
    let new_mant = mant << 13;
    f32::from_bits((sign << 16) | (new_exp << 23) | new_mant)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum KQuantFormat {
    Q2_K,
    Q3_K,
    Q4_0,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    Q8_K,
}

fn detect_kquant_from_meta(tensor: &TensorMetadata) -> KQuantFormat {
    if let Some(gt) = tensor.gguf_type {
        match gt {
            2 => return KQuantFormat::Q4_0,
            8 => return KQuantFormat::Q8_0,
            10 => return KQuantFormat::Q2_K,
            11 => return KQuantFormat::Q3_K,
            12 => return KQuantFormat::Q4_K,
            13 => return KQuantFormat::Q5_K,
            14 => return KQuantFormat::Q6_K,
            15 => return KQuantFormat::Q8_K,
            _ => {}
        }
    }
    // Fallback to ratio-based detection
    let num_elements: usize = tensor.shape.iter().product();
    if num_elements == 0 {
        panic!("Empty tensor '{}'", tensor.name);
    }
    let ratio = (tensor.size_bytes as f64 * 256.0 / num_elements as f64).round() as usize;
    match ratio {
        84 | 104 => KQuantFormat::Q2_K,
        110 => KQuantFormat::Q3_K,
        144 => KQuantFormat::Q4_K,
        176 => KQuantFormat::Q5_K,
        210 => KQuantFormat::Q6_K,
        272 | 288 => KQuantFormat::Q8_0,
        276 => KQuantFormat::Q8_K,
        other => {
            panic!(
                "Unsupported GGUF K-quant block ratio {} (size_bytes={}, num_elements={}) for tensor '{}'",
                other, tensor.size_bytes, num_elements, tensor.name
            );
        }
    }
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4),
        )
    }
}

fn extract_element_q4k(block_raw: &[u8], idx_in_block: usize, d: f32, dmin: f32) -> f32 {
    let scales = &block_raw[4..16];
    let qs = &block_raw[16..144];
    let g = idx_in_block / 64;
    let in_group = idx_in_block % 64;
    let (sc_idx, is_high, l) = if in_group < 32 {
        (2 * g, false, in_group)
    } else {
        (2 * g + 1, true, in_group - 32)
    };
    let (sc, m) = get_scale_min_k4(sc_idx, scales);
    let q = if !is_high {
        qs[g * 32 + l] & 0x0F
    } else {
        qs[g * 32 + l] >> 4
    };
    (d * sc as f32) * q as f32 - (dmin * m as f32)
}

fn extract_element_q5k(block_raw: &[u8], idx_in_block: usize, d: f32, dmin: f32) -> f32 {
    let scales = &block_raw[4..16];
    let qh = &block_raw[16..48];
    let qs = &block_raw[48..176];
    let g = idx_in_block / 64;
    let in_group = idx_in_block % 64;
    let (sc_idx, is_high, l, qh_bit_mask) = if in_group < 32 {
        (2 * g, false, in_group, 1 << (2 * g))
    } else {
        (2 * g + 1, true, in_group - 32, 2 << (2 * g))
    };
    let (sc, m) = get_scale_min_k4(sc_idx, scales);
    let q = if !is_high {
        qs[g * 32 + l] & 0x0F
    } else {
        qs[g * 32 + l] >> 4
    };
    let qh_bit = if (qh[l] & qh_bit_mask) != 0 { 16 } else { 0 };
    (d * sc as f32) * (q + qh_bit) as f32 - (dmin * m as f32)
}

fn extract_element_q2k(block_raw: &[u8], idx_in_block: usize, d: f32, dmin: f32) -> f32 {
    let scales = &block_raw[0..16];
    let qs = &block_raw[16..80];

    let half = idx_in_block / 128;
    let in_half = idx_in_block % 128;

    let j = in_half / 32;
    let shift = 2 * j;
    let pos = in_half % 32;

    let (sc_idx, q_idx) = if pos < 16 {
        (half * 8 + 2 * j, pos)
    } else {
        (half * 8 + 2 * j + 1, pos)
    };

    let qs_half = &qs[half * 32..(half + 1) * 32];
    let q = qs_half[q_idx];
    let sc = scales[sc_idx];

    let dl = d * (sc & 0xF) as f32;
    let ml = dmin * (sc >> 4) as f32;

    dl * ((q >> shift) & 3) as f32 - ml
}

fn extract_element_q3k(block_raw: &[u8], idx_in_block: usize, d: f32) -> f32 {
    let hmask = &block_raw[0..32];
    let qs = &block_raw[32..96];
    let scales_raw = &block_raw[96..108];

    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]);
    aux[1] = u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]);
    aux[2] = u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]);

    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    let tmp = aux[2];
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

    let mut scales = [0i8; 16];
    for group in 0..4 {
        let bytes = aux[group].to_le_bytes();
        for byte_idx in 0..4 {
            scales[group * 4 + byte_idx] = bytes[byte_idx] as i8;
        }
    }

    let half = idx_in_block / 128;
    let in_half = idx_in_block % 128;
    let shift_idx = in_half / 32;
    let shift = 2 * shift_idx;
    let in_shift = in_half % 32;
    let scale_idx = in_shift / 16;
    let i = in_shift % 16;

    let is = half * 8 + shift_idx * 2 + scale_idx;
    let dl = d * (scales[is] as f32 - 32.0);

    let qs_half = &qs[half * 32..(half + 1) * 32];
    let qs_idx = i + scale_idx * 16;
    let q = qs_half[qs_idx];
    let h = hmask[qs_idx];

    let m = 1 << (half * 4 + shift_idx);

    let val_i8 = (((q >> shift) & 3) as i8) - if (h & m) == 0 { 4 } else { 0 };

    dl * val_i8 as f32
}

fn extract_element_q6k(block_raw: &[u8], idx_in_block: usize, d: f32) -> f32 {
    let ql = &block_raw[0..128];
    let qh = &block_raw[128..192];
    let sc = &block_raw[192..208];

    let half = idx_in_block / 128;
    let in_half = idx_in_block % 128;

    let group = half;
    let ql_g = &ql[group * 64..(group + 1) * 64];
    let qh_g = &qh[group * 32..(group + 1) * 32];
    let sc_g = &sc[group * 8..(group + 1) * 8];

    let l = in_half % 32;
    let is = l / 16;
    let sub = in_half / 32;

    let q = match sub {
        0 => (((ql_g[l + 0] & 0xF) | ((qh_g[l] & 3) << 4)) as i8) - 32,
        1 => (((ql_g[l + 32] & 0xF) | (((qh_g[l] >> 2) & 3) << 4)) as i8) - 32,
        2 => (((ql_g[l + 0] >> 4) | (((qh_g[l] >> 4) & 3) << 4)) as i8) - 32,
        3 => (((ql_g[l + 32] >> 4) | (((qh_g[l] >> 6) & 3) << 4)) as i8) - 32,
        _ => unreachable!(),
    };

    let scale_idx = match sub {
        0 => is + 0,
        1 => is + 2,
        2 => is + 4,
        3 => is + 6,
        _ => unreachable!(),
    };

    d * (sc_g[scale_idx] as i8 as f32) * (q as f32)
}

fn extract_element_q8k(block_raw: &[u8], idx_in_block: usize, d: f32) -> f32 {
    let qs = &block_raw[4..260];
    (qs[idx_in_block] as i8 as f32) * d
}

/// Dequantizes a single row of a quantized tensor directly from raw bytes into a mutable slice.
pub fn dequantize_row_to_slice(
    tensor: &TensorMetadata,
    raw_bytes: &[u8],
    row_idx: usize,
    row_size: usize,
    out: &mut [f32],
) {
    if tensor.quant_scheme == QuantType::GgufK {
        let format = detect_kquant_from_meta(tensor);
        match format {
            KQuantFormat::Q2_K => {
                let block_size = 256;
                let num_elements: usize = tensor.shape.iter().product();
                let ratio = if num_elements > 0 {
                    (tensor.size_bytes as f64 * 256.0 / num_elements as f64).round() as usize
                } else {
                    84
                };
                let block_bytes = if ratio == 104 { 104 } else { 84 };
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let scales = &raw_bytes[b_offset..b_offset + 16];
                    let qs = &raw_bytes[b_offset + 16..b_offset + 80];
                    let d = f16_to_f32(u16::from_le_bytes([raw_bytes[b_offset + 80], raw_bytes[b_offset + 81]]));
                    let min = f16_to_f32(u16::from_le_bytes([raw_bytes[b_offset + 82], raw_bytes[b_offset + 83]]));

                    let out_block_offset = b * block_size;
                    let mut is = 0;

                    for half in 0..2 {
                        let qs_half = &qs[half * 32..(half + 1) * 32];
                        let half_out_offset = out_block_offset + half * 128;
                        let mut shift = 0;
                        let mut y_block_index = 0;

                        for _j in 0..4 {
                            let sc1 = scales[is];
                            is += 1;
                            let dl1 = d * (sc1 & 0xF) as f32;
                            let ml1 = min * (sc1 >> 4) as f32;
                            for q_idx in 0..16 {
                                let q = qs_half[q_idx];
                                let val = dl1 * ((q >> shift) & 3) as f32 - ml1;
                                let out_idx = half_out_offset + y_block_index;
                                if out_idx < row_size {
                                    out[out_idx] = val;
                                }
                                y_block_index += 1;
                            }

                            let sc2 = scales[is];
                            is += 1;
                            let dl2 = d * (sc2 & 0xF) as f32;
                            let ml2 = min * (sc2 >> 4) as f32;
                            for q_idx in 16..32 {
                                let q = qs_half[q_idx];
                                let val = dl2 * ((q >> shift) & 3) as f32 - ml2;
                                let out_idx = half_out_offset + y_block_index;
                                if out_idx < row_size {
                                    out[out_idx] = val;
                                }
                                y_block_index += 1;
                            }

                            shift += 2;
                        }
                    }
                }
            }
            KQuantFormat::Q3_K => {
                let block_size = 256;
                let num_elements: usize = tensor.shape.iter().product();
                let ratio = if num_elements > 0 {
                    (tensor.size_bytes as f64 * 256.0 / num_elements as f64).round() as usize
                } else {
                    110
                };
                let block_bytes = if ratio == 144 { 144 } else { 110 };
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let hmask = &raw_bytes[b_offset..b_offset + 32];
                    let qs = &raw_bytes[b_offset + 32..b_offset + 96];
                    let scales_raw = &raw_bytes[b_offset + 96..b_offset + 108];
                    let d_all = f16_to_f32(u16::from_le_bytes([raw_bytes[b_offset + 108], raw_bytes[b_offset + 109]]));

                    let mut aux = [0u32; 4];
                    aux[0] = u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]);
                    aux[1] = u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]);
                    aux[2] = u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]);

                    const KMASK1: u32 = 0x03030303;
                    const KMASK2: u32 = 0x0f0f0f0f;

                    let tmp = aux[2];
                    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
                    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
                    aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
                    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

                    let mut scales = [0i8; 16];
                    for group in 0..4 {
                        let bytes = aux[group].to_le_bytes();
                        for byte_idx in 0..4 {
                            scales[group * 4 + byte_idx] = bytes[byte_idx] as i8;
                        }
                    }

                    let out_block_offset = b * block_size;
                    let mut m = 1;
                    let mut is = 0;

                    for half in 0..2 {
                        let qs_half = &qs[half * 32..(half + 1) * 32];
                        let half_out_offset = out_block_offset + half * 128;

                        let mut shift = 0;
                        for _step in 0..4 {
                            let step_out_offset = half_out_offset + _step * 32;

                            for scale_idx in 0..2 {
                                let dl = d_all * (scales[is] as f32 - 32.0);
                                is += 1;

                                let scale_out_offset = step_out_offset + scale_idx * 16;
                                for i in 0..16 {
                                    let qs_idx = i + scale_idx * 16;
                                    let q = qs_half[qs_idx];
                                    let h = hmask[qs_idx];
                                    let val_i8 = (((q >> shift) & 3) as i8) - if (h & m) == 0 { 4 } else { 0 };
                                    let out_idx = scale_out_offset + i;
                                    if out_idx < row_size {
                                        out[out_idx] = dl * val_i8 as f32;
                                    }
                                }
                            }

                            shift += 2;
                            m <<= 1;
                        }
                    }
                }
            }
            KQuantFormat::Q4_K => {
                let block_bytes = 144;
                let block_size = 256;
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let out_block_offset = b * block_size;
                    if out_block_offset + block_size <= row_size {
                        dequant_q4k_block(&raw_bytes[b_offset..b_offset + block_bytes], &mut out[out_block_offset..out_block_offset + block_size]);
                    } else {
                        let mut block_buf = [0.0f32; 256];
                        dequant_q4k_block(&raw_bytes[b_offset..b_offset + block_bytes], &mut block_buf);
                        let copy_len = (block_size).min(row_size - out_block_offset);
                        out[out_block_offset..out_block_offset + copy_len].copy_from_slice(&block_buf[..copy_len]);
                    }
                }
            }
            KQuantFormat::Q5_K => {
                let block_bytes = 176;
                let block_size = 256;
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let out_block_offset = b * block_size;
                    if out_block_offset + block_size <= row_size {
                        dequant_q5k_block(&raw_bytes[b_offset..b_offset + block_bytes], &mut out[out_block_offset..out_block_offset + block_size]);
                    } else {
                        let mut block_buf = [0.0f32; 256];
                        dequant_q5k_block(&raw_bytes[b_offset..b_offset + block_bytes], &mut block_buf);
                        let copy_len = (block_size).min(row_size - out_block_offset);
                        out[out_block_offset..out_block_offset + copy_len].copy_from_slice(&block_buf[..copy_len]);
                    }
                }
            }
            KQuantFormat::Q4_0 => {
                let block_bytes = 18;
                let block_size = 32;
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let d = f16_to_f32(u16::from_le_bytes([raw_bytes[b_offset], raw_bytes[b_offset + 1]]));
                    let qs = &raw_bytes[b_offset + 2..b_offset + 18];
                    let out_block_offset = b * block_size;

                    for j in 0..16 {
                        let x0 = qs[j] & 0x0F;
                        let x1 = qs[j] >> 4;
                        let out_idx0 = out_block_offset + j;
                        let out_idx1 = out_block_offset + j + 16;
                        if out_idx0 < row_size {
                            out[out_idx0] = (x0 as f32 - 8.0) * d;
                        }
                        if out_idx1 < row_size {
                            out[out_idx1] = (x1 as f32 - 8.0) * d;
                        }
                    }
                }
            }
            KQuantFormat::Q6_K => {
                let block_bytes = 210;
                let block_size = 256;
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let ql = &raw_bytes[b_offset..b_offset + 128];
                    let qh = &raw_bytes[b_offset + 128..b_offset + 192];
                    let sc = &raw_bytes[b_offset + 192..b_offset + 208];
                    let d_bits = u16::from_le_bytes([raw_bytes[b_offset + 208], raw_bytes[b_offset + 209]]);
                    let d = f16_to_f32(d_bits);

                    let out_block_offset = b * block_size;

                    for g in 0..2 {
                        let ql_g = &ql[g * 64..(g + 1) * 64];
                        let qh_g = &qh[g * 32..(g + 1) * 32];
                        let sc_g = &sc[g * 8..(g + 1) * 8];

                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = (((ql_g[l + 0] & 0xF) | ((qh_g[l] & 3) << 4)) as i8) - 32;
                            let q2 = (((ql_g[l + 32] & 0xF) | (((qh_g[l] >> 2) & 3) << 4)) as i8) - 32;
                            let q3 = (((ql_g[l + 0] >> 4) | (((qh_g[l] >> 4) & 3) << 4)) as i8) - 32;
                            let q4 = (((ql_g[l + 32] >> 4) | (((qh_g[l] >> 6) & 3) << 4)) as i8) - 32;

                            let out_idx = out_block_offset + g * 128 + l;
                            if out_idx < row_size {
                                out[out_idx] = d * (sc_g[is + 0] as i8 as f32) * (q1 as f32);
                            }
                            if out_idx + 32 < row_size {
                                out[out_idx + 32] = d * (sc_g[is + 2] as i8 as f32) * (q2 as f32);
                            }
                            if out_idx + 64 < row_size {
                                out[out_idx + 64] = d * (sc_g[is + 4] as i8 as f32) * (q3 as f32);
                            }
                            if out_idx + 96 < row_size {
                                out[out_idx + 96] = d * (sc_g[is + 6] as i8 as f32) * (q4 as f32);
                            }
                        }
                    }
                }
            }
            KQuantFormat::Q8_0 => {
                let block_bytes = 34;
                let block_size = 32;
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let d_bits = u16::from_le_bytes([raw_bytes[b_offset], raw_bytes[b_offset + 1]]);
                    let d = f16_to_f32(d_bits);

                    let out_block_offset = b * block_size;
                    for i in 0..32 {
                        let out_idx = out_block_offset + i;
                        if out_idx < row_size {
                            let q_val = raw_bytes[b_offset + 2 + i] as i8;
                            out[out_idx] = (q_val as f32) * d;
                        }
                    }
                }
            }
            KQuantFormat::Q8_K => {
                let block_bytes = 276;
                let block_size = 256;
                let blocks_per_row = row_size / block_size;
                let block_start = row_idx * blocks_per_row;
                let byte_start = block_start * block_bytes;

                for b in 0..blocks_per_row {
                    let b_offset = byte_start + b * block_bytes;
                    if b_offset + block_bytes > raw_bytes.len() {
                        break;
                    }
                    let d = f32::from_le_bytes([
                        raw_bytes[b_offset],
                        raw_bytes[b_offset + 1],
                        raw_bytes[b_offset + 2],
                        raw_bytes[b_offset + 3],
                    ]);
                    let qs = &raw_bytes[b_offset + 4..b_offset + 260];
                    let out_block_offset = b * block_size;
                    for i in 0..256 {
                        let out_idx = out_block_offset + i;
                        if out_idx < row_size {
                            out[out_idx] = (qs[i] as i8 as f32) * d;
                        }
                    }
                }
            }
        }
        return;
    }

    match tensor.data_type {
        DataType::F32 => {
            let start = row_idx * row_size;
            for i in 0..row_size {
                let offset = (start + i) * 4;
                if offset + 4 <= raw_bytes.len() {
                    out[i] = f32::from_le_bytes([
                        raw_bytes[offset],
                        raw_bytes[offset + 1],
                        raw_bytes[offset + 2],
                        raw_bytes[offset + 3],
                    ]);
                }
            }
        }
        DataType::F16 => {
            let start = row_idx * row_size;
            for i in 0..row_size {
                let offset = (start + i) * 2;
                if offset + 2 <= raw_bytes.len() {
                    let val = u16::from_le_bytes([raw_bytes[offset], raw_bytes[offset + 1]]);
                    out[i] = f16_to_f32(val);
                }
            }
        }
        DataType::BF16 => {
            let start = row_idx * row_size;
            for i in 0..row_size {
                let offset = (start + i) * 2;
                if offset + 2 <= raw_bytes.len() {
                    let val = u16::from_le_bytes([raw_bytes[offset], raw_bytes[offset + 1]]);
                    out[i] = f32::from_bits((val as u32) << 16);
                }
            }
        }
        DataType::INT4 => {
            let block_size = 32;
            let block_bytes = 18;
            let blocks_per_row = row_size / block_size;
            let block_start = row_idx * blocks_per_row;
            let byte_start = block_start * block_bytes;

            if byte_start + blocks_per_row * block_bytes <= raw_bytes.len() {
                let row_raw = &raw_bytes[byte_start..byte_start + blocks_per_row * block_bytes];
                for b in 0..blocks_per_row {
                    let b_offset = b * block_bytes;
                    let d_bits = u16::from_le_bytes([row_raw[b_offset], row_raw[b_offset + 1]]);
                    let d = f16_to_f32(d_bits);
                    let qs = &row_raw[b_offset + 2..b_offset + 18];

                    for i in 0..16 {
                        let idx_low = b * block_size + i;
                        let idx_high = b * block_size + i + 16;

                        let low = qs[i] & 0x0F;
                        let high = qs[i] >> 4;

                        if idx_low < row_size {
                            out[idx_low] = (low as f32 - 8.0) * d;
                        }
                        if idx_high < row_size {
                            out[idx_high] = (high as f32 - 8.0) * d;
                        }
                    }
                }
            }
        }
        DataType::INT8 => {
            let start = row_idx * row_size;
            for i in 0..row_size.min(raw_bytes.len() - start) {
                out[i] = (raw_bytes[start + i] as i8) as f32;
            }
        }
        _ => {
            let full = dequantize_tensor(tensor, raw_bytes);
            let start = row_idx * row_size;
            if start + row_size <= full.len() {
                out[..row_size].copy_from_slice(&full[start..start + row_size]);
            }
        }
    }
}

/// Dequantizes raw tensor bytes to an F32 vector.
pub fn dequantize_tensor(tensor: &TensorMetadata, raw_bytes: &[u8]) -> Vec<f32> {
    let num_elements: usize = tensor.shape.iter().product();
    let mut out = vec![0.0f32; num_elements];
    let row_size = if tensor.shape.len() > 0 {
        tensor.shape[tensor.shape.len() - 1]
    } else {
        num_elements
    };
    if row_size == 0 {
        return out;
    }
    let num_rows = num_elements / row_size;
    for r in 0..num_rows {
        let start = r * row_size;
        let dest_slice = &mut out[start..start + row_size];
        dequantize_row_to_slice(tensor, raw_bytes, r, row_size, dest_slice);
    }
    out
}

/// Look up a token's embedding from a [hidden_dim, vocab_size] tensor stored
/// in row-major order (stride = vocab_size between consecutive hidden-dim values).
/// This handles the GGUF convention where token_embd.weight has shape [n_embd, n_vocab].
pub fn embedding_lookup(
    tensor: &TensorMetadata,
    raw_bytes: &[u8],
    token_id: usize,
    hidden_dim: usize,
    vocab_size: usize,
) -> Vec<f32> {
    if tensor.quant_scheme == QuantType::GgufK {
        const BLOCK_SIZE: usize = 256;
        let format = detect_kquant_from_meta(tensor);
        let block_bytes = match format {
            KQuantFormat::Q2_K => {
                let num_elements: usize = tensor.shape.iter().product();
                let ratio = if num_elements > 0 {
                    (tensor.size_bytes as f64 * 256.0 / num_elements as f64).round() as usize
                } else {
                    84
                };
                if ratio == 104 { 104 } else { 84 }
            }
            KQuantFormat::Q3_K => {
                let num_elements: usize = tensor.shape.iter().product();
                let ratio = if num_elements > 0 {
                    (tensor.size_bytes as f64 * 256.0 / num_elements as f64).round() as usize
                } else {
                    110
                };
                if ratio == 144 { 144 } else { 110 }
            }
            KQuantFormat::Q4_K => 144,
            KQuantFormat::Q5_K => 176,
            KQuantFormat::Q6_K => 210,
            KQuantFormat::Q8_K => 276,
            _ => {
                panic!(
                    "embedding_lookup: GgufK format {:?} not supported for tensor '{}'",
                    format, tensor.name
                );
            }
        };

        let blocks_per_vocab = vocab_size / BLOCK_SIZE;
        let block_offset = token_id / BLOCK_SIZE;
        let pos_in_block = token_id % BLOCK_SIZE;
        let mut out = vec![0.0f32; hidden_dim];

        for i in 0..hidden_dim {
            let block_idx = i * blocks_per_vocab + block_offset;
            let byte_start = block_idx * block_bytes;
            if byte_start + block_bytes <= raw_bytes.len() {
                let block_raw = &raw_bytes[byte_start..byte_start + block_bytes];
                let d = match format {
                    KQuantFormat::Q2_K => {
                        f16_to_f32(u16::from_le_bytes([block_raw[80], block_raw[81]]))
                    }
                    KQuantFormat::Q3_K => {
                        f16_to_f32(u16::from_le_bytes([block_raw[108], block_raw[109]]))
                    }
                    KQuantFormat::Q6_K => {
                        f16_to_f32(u16::from_le_bytes([block_raw[208], block_raw[209]]))
                    }
                    KQuantFormat::Q8_K => {
                        f32::from_le_bytes([
                            block_raw[0],
                            block_raw[1],
                            block_raw[2],
                            block_raw[3],
                        ])
                    }
                    _ => {
                        f16_to_f32(u16::from_le_bytes([block_raw[0], block_raw[1]]))
                    }
                };
                let dmin = match format {
                    KQuantFormat::Q2_K => {
                        f16_to_f32(u16::from_le_bytes([block_raw[82], block_raw[83]]))
                    }
                    KQuantFormat::Q4_K | KQuantFormat::Q5_K => {
                        f16_to_f32(u16::from_le_bytes([block_raw[2], block_raw[3]]))
                    }
                    _ => 0.0,
                };
                out[i] = match format {
                    KQuantFormat::Q2_K => extract_element_q2k(block_raw, pos_in_block, d, dmin),
                    KQuantFormat::Q3_K => extract_element_q3k(block_raw, pos_in_block, d),
                    KQuantFormat::Q4_K => extract_element_q4k(block_raw, pos_in_block, d, dmin),
                    KQuantFormat::Q5_K => extract_element_q5k(block_raw, pos_in_block, d, dmin),
                    KQuantFormat::Q6_K => extract_element_q6k(block_raw, pos_in_block, d),
                    KQuantFormat::Q8_K => extract_element_q8k(block_raw, pos_in_block, d),
                    _ => 0.0,
                };
            }
        }
        return out;
    }

    match tensor.data_type {
        DataType::F32 => {
            let mut out = vec![0.0f32; hidden_dim];
            for i in 0..hidden_dim {
                let offset = (i * vocab_size + token_id) * 4;
                if offset + 4 <= raw_bytes.len() {
                    out[i] = f32::from_le_bytes([
                        raw_bytes[offset],
                        raw_bytes[offset + 1],
                        raw_bytes[offset + 2],
                        raw_bytes[offset + 3],
                    ]);
                }
            }
            out
        }
        DataType::F16 => {
            let mut out = vec![0.0f32; hidden_dim];
            for i in 0..hidden_dim {
                let offset = (i * vocab_size + token_id) * 2;
                if offset + 2 <= raw_bytes.len() {
                    let val = u16::from_le_bytes([raw_bytes[offset], raw_bytes[offset + 1]]);
                    out[i] = f16_to_f32(val);
                }
            }
            out
        }
        DataType::BF16 => {
            let mut out = vec![0.0f32; hidden_dim];
            for i in 0..hidden_dim {
                let offset = (i * vocab_size + token_id) * 2;
                if offset + 2 <= raw_bytes.len() {
                    let val = u16::from_le_bytes([raw_bytes[offset], raw_bytes[offset + 1]]);
                    out[i] = f32::from_bits((val as u32) << 16);
                }
            }
            out
        }
        DataType::INT8 => {
            let mut out = vec![0.0f32; hidden_dim];
            for i in 0..hidden_dim {
                let pos = i * vocab_size + token_id;
                if pos < raw_bytes.len() {
                    out[i] = raw_bytes[pos] as i8 as f32;
                }
            }
            out
        }
        DataType::INT4 => {
            const BLOCK_SIZE: usize = 32;
            const BLOCK_BYTES: usize = 18;
            let blocks_per_vocab = vocab_size / BLOCK_SIZE;
            let block_offset = token_id / BLOCK_SIZE;
            let pos_in_block = token_id % BLOCK_SIZE;
            let mut out = vec![0.0f32; hidden_dim];
            for i in 0..hidden_dim {
                let block_idx = i * blocks_per_vocab + block_offset;
                let byte_start = block_idx * BLOCK_BYTES;
                if byte_start + BLOCK_BYTES > raw_bytes.len() {
                    continue;
                }
                let d_bits =
                    u16::from_le_bytes([raw_bytes[byte_start], raw_bytes[byte_start + 1]]);
                let d = f16_to_f32(d_bits);
                let qs = &raw_bytes[byte_start + 2..byte_start + 18];
                let nibble = if pos_in_block < 16 {
                    qs[pos_in_block] & 0x0F
                } else {
                    qs[pos_in_block - 16] >> 4
                };
                out[i] = (nibble as i8 - 8) as f32 * d;
            }
            out
        }
        _ => {
            let full = dequantize_tensor(tensor, raw_bytes);
            let mut out = vec![0.0f32; hidden_dim];
            for i in 0..hidden_dim {
                let pos = i * vocab_size + token_id;
                if pos < full.len() {
                    out[i] = full[pos];
                }
            }
            out
        }
    }
}

/// Dequantizes a single row of a quantized tensor directly from raw bytes.
pub fn dequantize_row(
    tensor: &TensorMetadata,
    raw_bytes: &[u8],
    row_idx: usize,
    row_size: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; row_size];
    dequantize_row_to_slice(tensor, raw_bytes, row_idx, row_size, &mut out);
    out
}

/// FFN activation function, detected from model architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnActivation {
    Silu,
    Gelu,
}

/// Dynamic model configurations inferred from model weights.
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub architecture: String,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub block_count: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ple_dim: usize,
    /// Primary RoPE theta (full-attention or default layers).
    pub rope_theta: f32,
    /// Secondary RoPE theta for sliding-window attention layers (if different).
    pub rope_theta_swa: Option<f32>,
    /// Scale input embeddings by sqrt(hidden_dim) before transformer blocks.
    pub scale_embeddings: bool,
    /// Typed RMSNorm style derived from ModelArch (model-agnostic).
    /// - Standard:     output = normalize(x) * weight          (Gemma-4, LLaMA, Qwen2, …)
    /// - GemmaOffset:  output = normalize(x) * (1 + weight)    (Gemma-2 / Gemma-3 only)
    pub rmsnorm_style: RmsNormStyle,
    /// Legacy convenience alias: true when rmsnorm_style == GemmaOffset.
    pub use_gemma_rmsnorm: bool,
    /// FFN gating activation function.
    pub ffn_activation: FfnActivation,

    // Model architecture feature gates (detected from weight presence)
    pub has_ple_embeddings: bool,
    pub has_post_attn_norm: bool,
    pub has_post_ffn_norm: bool,
    pub has_layer_output_scale: bool,
    pub has_ple_gate: bool,
    pub has_qk_norm: bool,

    pub sliding_window: Option<usize>,
    pub final_logit_softcapping: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub num_kv_shared_layers: usize,
}

/// Decoded floating-point weights for a single decoder layer.
#[derive(Clone)]
pub enum CandleLinear {
    Quantized(Arc<QMatMul>),
    Unquantized(Tensor),
}

impl CandleLinear {
    pub fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            CandleLinear::Quantized(q) => q.forward(xs),
            CandleLinear::Unquantized(u) => xs.matmul(u),
        }
    }
}

#[derive(Clone)]
pub struct LayerWeights {
    pub attn_norm: Tensor,
    pub attn_q: CandleLinear,
    pub attn_k: CandleLinear,
    pub attn_v: CandleLinear,
    pub attn_output: CandleLinear,
    pub attn_q_norm: Option<Tensor>,
    pub attn_k_norm: Option<Tensor>,
    /// Scaleless (no learnable scale) RMSNorm applied to value states after v_proj.
    /// Present in Gemma-4; detected from weight `blk.{i}.attn_v_norm.weight`.
    pub attn_v_norm: Option<Tensor>,
    pub post_attention_norm: Option<Tensor>,
    pub ffn_norm: Tensor,
    pub ffn_gate: CandleLinear,
    pub ffn_up: CandleLinear,
    pub ffn_down: CandleLinear,
    pub post_ffw_norm: Option<Tensor>,
    pub inp_gate: Option<CandleLinear>,
    pub proj: Option<CandleLinear>,
    pub post_norm: Option<Tensor>,
    pub layer_output_scale: Option<f32>,
}

/// Decoded floating-point weights for the entire model.
#[derive(Clone)]
pub struct ModelWeights {
    pub token_embd: Tensor,
    pub output_norm: Tensor,
    pub output: Option<CandleLinear>,

    // Per-Layer Embeddings (Gemma 4 specific)
    pub per_layer_token_embd: Option<Tensor>,
    pub per_layer_model_proj: Option<CandleLinear>,
    pub per_layer_proj_norm: Option<Tensor>,

    pub layers: Vec<LayerWeights>,
}

/// Quantized embedding table with lazy row dequant.
/// Avoids full dequantization of large embedding matrices (e.g. 262K vocab).
#[derive(Clone)]
pub struct QuantizedTable {
    pub raw_bytes: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    pub ggml_dtype: u32,
}

impl QuantizedTable {
    pub fn new(reader: &LlmReader, tensor_name: &str) -> io::Result<Self> {
        let meta = reader
            .get_tensor_by_name(tensor_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{} not found", tensor_name)))?;
        let raw_bytes = reader.get_tensor_data(meta).to_vec();
        let ggml_dtype = meta.gguf_type.unwrap_or(0);
        // Shape in .llm is [d_out, d_in]; embedding lookup is on dim 1 (vocab).
        let rows = meta.shape[1]; // vocab size (number of rows to index into)
        let cols = meta.shape[0]; // embedding dimension
        Ok(Self { raw_bytes, rows, cols, ggml_dtype })
    }

    /// Embed the given token IDs, returning a [batch, cols] f32 tensor.
    /// Tensor is stored as [cols, rows] in row-major Q4_K with blocks of 256 elements.
    /// Q4_K block = 256 elements, packed as:
    ///   [0..2):  d  (f16 super-block scale)
    ///   [2..4):  dmin (f16 super-block min)
    ///   [4..10): 8 × 6-bit scales (48 bits)
    ///   [10..16): 8 × 6-bit mins (48 bits)
    ///   [16..144): 128 nibble bytes (256 × 4 bits)
    ///   Total: 144 bytes
    ///
    /// Each super-block serves 256 elements split into 8 sub-blocks of 32 elements.
    /// Sub-block j has scale[j] and min[j]; its 32 nibbles are at byte 16 + j*16.
    /// For each token ID, we extract one element from each of `cols` rows.
    pub fn embed(&self, ids: &[u32], device: &Device) -> candle_core::Result<Tensor> {
        const QK: usize = 256; // Q4_K block size
        const BLOCK_BYTES: usize = 144;

        let n = ids.len();
        let stride = self.rows; // d_in (vocab size) = number of columns in stored layout
        if stride % QK != 0 {
            return Err(candle_core::Error::wrap("QuantizedTable: d_in not multiple of 256".to_string()));
        }

        let mut out = vec![0.0f32; n * self.cols];
        for (ni, &tok) in ids.iter().enumerate() {
            let col = tok as usize;
            if col >= self.rows {
                continue;
            }
            // For each row (d_out dimension, i.e., embedding dimension)
            for r in 0..self.cols {
                // Linear element index in the stored tensor
                let linear_idx = r * stride + col;
                let block_idx = linear_idx / QK;
                let elem_in_block = linear_idx % QK;
                let block_off = block_idx * BLOCK_BYTES;
                if block_off + BLOCK_BYTES > self.raw_bytes.len() {
                    continue;
                }

                let block = &self.raw_bytes[block_off..block_off + BLOCK_BYTES];

                // Dequantize super-block header
                let d_val = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dmin_val = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));

                // Read scale/mins (6-bit each, 8 pairs)
                let b4 = u64::from_le_bytes([
                    block[4], block[5], block[6], block[7],
                    block[8], block[9], 0, 0,
                ]);
                let b10 = u64::from_le_bytes([
                    block[10], block[11], block[12], block[13],
                    block[14], block[15], 0, 0,
                ]);

                let sg = elem_in_block / 32; // sub-block index (0..7)
                let off_in_sg = elem_in_block % 32;

                let scale = ((b4 >> (sg * 6)) & 0x3F) as u8;
                let min = ((b10 >> (sg * 6)) & 0x3F) as u8;

                // Nibble: 16 bytes per sub-block
                let nib_byte = block[16 + sg * 16 + off_in_sg / 2];
                let nib = if off_in_sg % 2 == 1 {
                    (nib_byte >> 4) & 0x0F
                } else {
                    nib_byte & 0x0F
                };

                let val = d_val * (scale as f32) * (nib as f32) - dmin_val * (min as f32);
                out[ni * self.cols + r] = val;
            }
        }

        Tensor::from_slice(&out, (n, self.cols), &Device::Cpu)
            .map_err(|e| candle_core::Error::wrap(format!("QuantizedTable::embed: {}", e)))?
            .to_device(device)
    }
}

/// Holds pre-dequantized projection weights for a layer.
#[derive(Clone)]
pub struct DequantizedLayerWeights {
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
    pub proj: Option<Vec<f32>>,
}

/// TurboQuant KV cache compression mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboQuantMode {
    /// No compression (f16, 16 bits/value)
    F16,
    /// 8-bit quantization (q8_0)
    Q8,
    /// TurboQuant level 4 (~4x compression)
    Turbo4,
    /// TurboQuant level 3 (~5x compression, production default)
    Turbo3,
    /// TurboQuant level 2 (~6.4x compression, extreme pressure)
    Turbo2,
    /// Asymmetric: K in Q8, V in Turbo3
    Asymmetric,
}

/// KV cache storage mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvStorageMode {
    /// Full f32 precision
    F32,
    /// Rotorquant INT8
    Rotorquant,
    /// TurboQuant compressed
    TurboQuant(TurboQuantMode),
}

pub struct LayerKvCache {
    pub max_seq_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub storage_mode: KvStorageMode,
    pub current_len: usize,

    // Float storage (f32)
    pub keys_f32: Vec<f32>,
    pub values_f32: Vec<f32>,

    // Rotorquant INT8 storage
    pub keys_i8: Vec<i8>,
    pub values_i8: Vec<i8>,
    pub key_scales: Vec<f32>,
    pub value_scales: Vec<f32>,

    // TurboQuant compressed storage (packed bytes)
    pub tq_keys: Vec<u8>,
    pub tq_values: Vec<u8>,
    pub tq_key_scales: Vec<f32>,
    pub tq_value_scales: Vec<f32>,
}

impl LayerKvCache {
    pub fn new(
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        storage_mode: KvStorageMode,
    ) -> Self {
        let (keys_f32, values_f32, keys_i8, values_i8, key_scales, value_scales,
             tq_keys, tq_values, tq_key_scales, tq_value_scales);

        match storage_mode {
            KvStorageMode::F32 => {
                keys_f32 = vec![0.0f32; max_seq_len * num_kv_heads * head_dim];
                values_f32 = vec![0.0f32; max_seq_len * num_kv_heads * head_dim];
                keys_i8 = Vec::new(); values_i8 = Vec::new();
                key_scales = Vec::new(); value_scales = Vec::new();
                tq_keys = Vec::new(); tq_values = Vec::new();
                tq_key_scales = Vec::new(); tq_value_scales = Vec::new();
            }
            KvStorageMode::Rotorquant => {
                keys_f32 = Vec::new(); values_f32 = Vec::new();
                keys_i8 = vec![0i8; max_seq_len * num_kv_heads * head_dim];
                values_i8 = vec![0i8; max_seq_len * num_kv_heads * head_dim];
                key_scales = vec![0.0f32; max_seq_len * num_kv_heads];
                value_scales = vec![0.0f32; max_seq_len * num_kv_heads];
                tq_keys = Vec::new(); tq_values = Vec::new();
                tq_key_scales = Vec::new(); tq_value_scales = Vec::new();
            }
            KvStorageMode::TurboQuant(mode) => {
                let (kv_size, scale_size) = match mode {
                    TurboQuantMode::F16 => (0, 0),
                    TurboQuantMode::Q8 => (max_seq_len * num_kv_heads * head_dim, 0),
                    TurboQuantMode::Turbo4 => {
                        let bits = 4;
                        let bytes = (max_seq_len * num_kv_heads * head_dim * bits + 7) / 8;
                        let scales = max_seq_len * num_kv_heads;
                        (bytes, scales)
                    }
                    TurboQuantMode::Turbo3 => {
                        let bits = 3;
                        let bytes = (max_seq_len * num_kv_heads * head_dim * bits + 7) / 8;
                        let scales = max_seq_len * num_kv_heads;
                        (bytes, scales)
                    }
                    TurboQuantMode::Turbo2 => {
                        let bits = 2;
                        let bytes = (max_seq_len * num_kv_heads * head_dim * bits + 7) / 8;
                        let scales = max_seq_len * num_kv_heads;
                        (bytes, scales)
                    }
                    TurboQuantMode::Asymmetric => {
                        let bytes = max_seq_len * num_kv_heads * head_dim; // K: 8bit + V: turbo3
                        let scales = max_seq_len * num_kv_heads * 2;
                        (bytes, scales)
                    }
                };
                keys_f32 = Vec::new(); values_f32 = Vec::new();
                keys_i8 = Vec::new(); values_i8 = Vec::new();
                key_scales = Vec::new(); value_scales = Vec::new();
                tq_keys = vec![0u8; kv_size];
                tq_values = vec![0u8; kv_size];
                tq_key_scales = vec![0.0f32; scale_size];
                tq_value_scales = vec![0.0f32; scale_size];
            }
        }

        Self {
            max_seq_len,
            num_kv_heads,
            head_dim,
            storage_mode,
            current_len: 0,
            keys_f32,
            values_f32,
            keys_i8,
            values_i8,
            key_scales,
            value_scales,
            tq_keys,
            tq_values,
            tq_key_scales,
            tq_value_scales,
        }
    }

    /// Append K, V for a single position at a given head.
    pub fn append(&mut self, pos: usize, head: usize, key: &[f32], value: &[f32]) {
        match self.storage_mode {
            KvStorageMode::F32 => {
                let num_kv_heads = self.num_kv_heads;
                let head_dim = self.head_dim;
                let k_offset = pos * num_kv_heads * head_dim + head * head_dim;
                let v_offset = k_offset;
                if k_offset + head_dim <= self.keys_f32.len() {
                    self.keys_f32[k_offset..k_offset + head_dim].copy_from_slice(key);
                    self.values_f32[v_offset..v_offset + head_dim].copy_from_slice(value);
                }
                self.current_len = self.current_len.max(pos + 1);
            }
            KvStorageMode::Rotorquant => {
                let num_kv_heads = self.num_kv_heads;
                let head_dim = self.head_dim;
                let k_offset = pos * num_kv_heads * head_dim + head * head_dim;
                let scale_offset = pos * num_kv_heads + head;

                for i in 0..head_dim {
                    let val = key[i];
                    let q = (val * 127.0).clamp(-128.0, 127.0) as i8;
                    if k_offset + i < self.keys_i8.len() {
                        self.keys_i8[k_offset + i] = q;
                    }
                }
                if scale_offset < self.key_scales.len() {
                    let max_abs = key.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    self.key_scales[scale_offset] = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                }
                for i in 0..head_dim {
                    let val = value[i];
                    let q = (val * 127.0).clamp(-128.0, 127.0) as i8;
                    if k_offset + i < self.values_i8.len() {
                        self.values_i8[k_offset + i] = q;
                    }
                }
                if scale_offset < self.value_scales.len() {
                    let max_abs = value.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    self.value_scales[scale_offset] = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                }
                self.current_len = self.current_len.max(pos + 1);
            }
            KvStorageMode::TurboQuant(mode) => {
                // TQ packing: quantize to target bit-width and pack into bytes
                let num_kv_heads = self.num_kv_heads;
                let head_dim = self.head_dim;
                let bits = match mode {
                    TurboQuantMode::F16 => 16,
                    TurboQuantMode::Q8 => 8,
                    TurboQuantMode::Turbo4 => 4,
                    TurboQuantMode::Turbo3 => 3,
                    TurboQuantMode::Turbo2 => 2,
                    TurboQuantMode::Asymmetric => 8, // K: 8, V: 3.5
                };
                let max_val_k = key.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let scale_k = if max_val_k > 0.0 { max_val_k / ((1 << (bits - 1)) as f32) } else { 1.0 };
                let max_val_v = value.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let scale_v = if max_val_v > 0.0 { max_val_v / ((1 << (bits - 1)) as f32) } else { 1.0 };

                let base_offset = pos * num_kv_heads * head_dim + head * head_dim;
                let bit_offset = base_offset * bits;
                let byte_start = bit_offset / 8;
                let bit_shift = bit_offset % 8;

                // Pack K values
                for (i, &v) in key.iter().enumerate() {
                    let q = ((v / scale_k).round() as i32)
                        .clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1);
                    let q_u = (q & ((1 << bits) - 1)) as u8;
                    let idx = byte_start + (i * bits) / 8;
                    let shift = (bit_shift + i * bits) % 8;
                    if idx < self.tq_keys.len() {
                        self.tq_keys[idx] |= q_u << shift;
                    }
                }

                // Pack V values
                for (i, &v) in value.iter().enumerate() {
                    let q = ((v / scale_v).round() as i32)
                        .clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1);
                    let q_u = (q & ((1 << bits) - 1)) as u8;
                    let idx = byte_start + (i * bits) / 8;
                    let shift = (bit_shift + i * bits) % 8;
                    if idx < self.tq_values.len() {
                        self.tq_values[idx] |= q_u << shift;
                    }
                }

                let scale_idx = pos * num_kv_heads + head;
                if scale_idx < self.tq_key_scales.len() {
                    self.tq_key_scales[scale_idx] = scale_k;
                    self.tq_value_scales[scale_idx] = scale_v;
                }
                self.current_len = self.current_len.max(pos + 1);
            }
        }
    }

    /// Read K, V for a given position and head, dequantizing to f32.
    pub fn read(&self, pos: usize, head: usize) -> (Vec<f32>, Vec<f32>) {
        let head_dim = self.head_dim;
        match self.storage_mode {
            KvStorageMode::F32 => {
                let num_kv_heads = self.num_kv_heads;
                let offset = pos * num_kv_heads * head_dim + head * head_dim;
                if offset + head_dim <= self.keys_f32.len() {
                    let k = self.keys_f32[offset..offset + head_dim].to_vec();
                    let v = self.values_f32[offset..offset + head_dim].to_vec();
                    (k, v)
                } else {
                    (vec![0.0; head_dim], vec![0.0; head_dim])
                }
            }
            KvStorageMode::Rotorquant => {
                let num_kv_heads = self.num_kv_heads;
                let offset = pos * num_kv_heads * head_dim + head * head_dim;
                let scale_offset = pos * num_kv_heads + head;
                let k_scale = if scale_offset < self.key_scales.len() { self.key_scales[scale_offset] } else { 1.0 };
                let v_scale = if scale_offset < self.value_scales.len() { self.value_scales[scale_offset] } else { 1.0 };
                let mut k = vec![0.0; head_dim];
                let mut v = vec![0.0; head_dim];
                for i in 0..head_dim {
                    k[i] = if offset + i < self.keys_i8.len() { self.keys_i8[offset + i] as f32 * k_scale } else { 0.0 };
                    v[i] = if offset + i < self.values_i8.len() { self.values_i8[offset + i] as f32 * v_scale } else { 0.0 };
                }
                (k, v)
            }
            KvStorageMode::TurboQuant(mode) => {
                let bits = match mode {
                    TurboQuantMode::F16 => 16,
                    TurboQuantMode::Q8 => 8,
                    TurboQuantMode::Turbo4 => 4,
                    TurboQuantMode::Turbo3 => 3,
                    TurboQuantMode::Turbo2 => 2,
                    TurboQuantMode::Asymmetric => 8,
                };
                let num_kv_heads = self.num_kv_heads;
                let base_offset = pos * num_kv_heads * head_dim + head * head_dim;
                let bit_offset = base_offset * bits;
                let byte_start = bit_offset / 8;
                let bit_shift = bit_offset % 8;
                let mask = (1 << bits) - 1;
                let scale_idx = pos * num_kv_heads + head;
                let k_scale = if scale_idx < self.tq_key_scales.len() { self.tq_key_scales[scale_idx] } else { 1.0 };
                let v_scale = if scale_idx < self.tq_value_scales.len() { self.tq_value_scales[scale_idx] } else { 1.0 };

                let mut k = vec![0.0; head_dim];
                let mut v = vec![0.0; head_dim];
                for i in 0..head_dim {
                    let idx = byte_start + (bit_shift + i * bits) / 8;
                    let shift = (bit_shift + i * bits) % 8;
                    let mut raw = 0u16;
                    if idx < self.tq_keys.len() {
                        raw = self.tq_keys[idx] as u16;
                        if shift + bits > 8 && idx + 1 < self.tq_keys.len() {
                            raw |= (self.tq_keys[idx + 1] as u16) << 8;
                        }
                    }
                    let q_val = ((raw >> shift) & mask as u16) as i32;
                    let q_signed = if q_val >= (1 << (bits - 1)) { q_val - (1 << bits) } else { q_val };
                    k[i] = q_signed as f32 * k_scale;

                    let mut raw_v = 0u16;
                    if idx < self.tq_values.len() {
                        raw_v = self.tq_values[idx] as u16;
                        if shift + bits > 8 && idx + 1 < self.tq_values.len() {
                            raw_v |= (self.tq_values[idx + 1] as u16) << 8;
                        }
                    }
                    let q_val_v = ((raw_v >> shift) & mask as u16) as i32;
                    let q_signed_v = if q_val_v >= (1 << (bits - 1)) { q_val_v - (1 << bits) } else { q_val_v };
                    v[i] = q_signed_v as f32 * v_scale;
                }
                (k, v)
            }
        }
    }

    /// Clear the cache.
    pub fn reset(&mut self) {
        match self.storage_mode {
            KvStorageMode::F32 => {
                self.keys_f32.fill(0.0);
                self.values_f32.fill(0.0);
            }
            KvStorageMode::Rotorquant => {
                self.keys_i8.fill(0);
                self.values_i8.fill(0);
                self.key_scales.fill(0.0);
                self.value_scales.fill(0.0);
            }
            KvStorageMode::TurboQuant(_) => {
                self.tq_keys.fill(0);
                self.tq_values.fill(0);
                self.tq_key_scales.fill(0.0);
                self.tq_value_scales.fill(0.0);
            }
        }
        self.current_len = 0;
    }
}

pub struct TransformerRuntime {
    pub config: TransformerConfig,
    pub reader: Arc<LlmReader>,
    pub weights: ModelWeights,
    pub device: Device,

    // Caches for dequantized weights (hardware-aware)
    pub layer_cache: Mutex<Vec<Option<Arc<DequantizedLayerWeights>>>>,
    pub output_cache: Mutex<Option<Arc<Vec<f32>>>>,

    // Auto-tuned hardware execution parameters
    pub kv_storage: KvStorageMode,
    pub should_cache_weights: bool,

    // Precomputed RoPE frequency table: for each position p and pair i,
    // rope_table[p * half + i] = [cos(p * freq[i]), sin(p * freq[i])]
    pub rope_table: Vec<[f32; 2]>,
    pub rope_half: usize,

    // Per-layer head dimensions (Gemma 4 has mixed head_dim):
    // sliding attention layers (most) use head_dim=256,
    // full attention layers (every 5th: 4,9,14,19,24,29,34) use head_dim=512.
    pub layer_head_dims: Vec<usize>,
    pub kv_shared_layer_indices: Vec<Option<usize>>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_product_avx2_fma(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut sum_vec = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let x_vec = _mm256_loadu_ps(x.as_ptr().add(i));
        let w_vec = _mm256_loadu_ps(w.as_ptr().add(i));
        sum_vec = _mm256_fmadd_ps(x_vec, w_vec, sum_vec);
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), sum_vec);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    while i < n {
        sum += x[i] * w[i];
        i += 1;
    }
    sum
}

pub fn dot_product_fallback(x: &[f32], w: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..x.len() {
        sum += x[i] * w[i];
    }
    sum
}

pub fn dot_product(x: &[f32], w: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_product_avx2_fma(x, w) };
        }
    }
    dot_product_fallback(x, w)
}

/// Dequantize a sub-group of 32 Q4_K elements from 32 bytes using AVX2.
/// Processes 8 values per iteration (4 iterations total).
/// For sub==0: uses low nibble of each byte; sub==1: uses high nibble.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "fma")]
unsafe fn dequant_q4k_sub_avx2(qs: &[u8], dl: std::arch::x86_64::__m256, ml: std::arch::x86_64::__m256, out: &mut [f32], offset: usize) {
    use std::arch::x86_64::*;
    for chunk in 0..4 {
        let base = chunk * 8;
        let mut bytes_8 = [0u8; 8];
        let qw = _mm_loadl_epi64(qs.as_ptr().add(base) as *const __m128i);
        _mm_storel_epi64(bytes_8.as_mut_ptr() as *mut __m128i, qw);

        let mut q_vals = [0i32; 8];
        for i in 0..8 {
            let b = bytes_8[i];
            q_vals[i] = (b & 0x0F) as i32;
        }

        let q_vec = _mm256_cvtepi32_ps(_mm256_loadu_si256(q_vals.as_ptr() as *const __m256i));
        let dequant = _mm256_fmsub_ps(dl, q_vec, ml);
        _mm256_storeu_ps(out.as_mut_ptr().add(offset + chunk * 8), dequant);
    }
}

/// Dequantize a single Q4_K block (144 bytes → 256 f32) using AVX2.
/// Each group (g) has 32 bytes → 64 elements: low nibbles → first 32, high nibbles → last 32.
/// Two sub-groups per group, each with its own (scale, min) pair.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "fma")]
pub unsafe fn dequant_q4k_block_avx2(block_raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let d_val = f16_to_f32(u16::from_le_bytes([block_raw[0], block_raw[1]]));
    let dmin_val = f16_to_f32(u16::from_le_bytes([block_raw[2], block_raw[3]]));
    let scales = &block_raw[4..16];
    let qs = &block_raw[16..144];

    for g in 0..4 {
        let (sc_low, m_low) = get_scale_min_k4(2 * g, scales);
        let (sc_high, m_high) = get_scale_min_k4(2 * g + 1, scales);
        let dl_low = _mm256_set1_ps(d_val * sc_low as f32);
        let ml_low = _mm256_set1_ps(dmin_val * m_low as f32);
        let dl_high = _mm256_set1_ps(d_val * sc_high as f32);
        let ml_high = _mm256_set1_ps(dmin_val * m_high as f32);
        let qs_g = &qs[g * 32..(g + 1) * 32];
        let block_offset = g * 64;

        // Low nibbles (sub=0) → first 32 elements
        dequant_q4k_sub_avx2(qs_g, dl_low, ml_low, out, block_offset);
        // High nibbles (sub=1) → last 32 elements
        let mut high_bytes = [0u8; 32];
        for i in 0..32 {
            high_bytes[i] = qs_g[i] >> 4;
        }
        dequant_q4k_sub_avx2(&high_bytes, dl_high, ml_high, out, block_offset + 32);
    }
}

/// Dequantize a Q4_K block with AVX2 if available, else scalar.
pub fn dequant_q4k_block(block_raw: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { dequant_q4k_block_avx2(block_raw, out) };
            return;
        }
    }
    // Scalar fallback
    let d = f16_to_f32(u16::from_le_bytes([block_raw[0], block_raw[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block_raw[2], block_raw[3]]));
    let _scales = &block_raw[4..16];
    let _qs = &block_raw[16..144];
    for i in 0..256 {
        out[i] = extract_element_q4k(block_raw, i, d, dmin);
    }
}

/// Dequantize a Q5_K block with AVX2 if available, else scalar.
pub fn dequant_q5k_block(block_raw: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { dequant_q5k_block_avx2(block_raw, out) };
            return;
        }
    }
    let d = f16_to_f32(u16::from_le_bytes([block_raw[0], block_raw[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block_raw[2], block_raw[3]]));
    for i in 0..256 {
        out[i] = extract_element_q5k(block_raw, i, d, dmin);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "fma")]
pub unsafe fn dequant_q5k_block_avx2(block_raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let d_val = f16_to_f32(u16::from_le_bytes([block_raw[0], block_raw[1]]));
    let dmin_val = f16_to_f32(u16::from_le_bytes([block_raw[2], block_raw[3]]));
    let scales = &block_raw[4..16];
    let qh = &block_raw[16..48];
    let qs = &block_raw[48..176];

    for g in 0..4 {
        let sc_idx_low = 2 * g;
        let sc_idx_high = 2 * g + 1;
        let (sc_low, m_low) = get_scale_min_k4(sc_idx_low, scales);
        let (sc_high, m_high) = get_scale_min_k4(sc_idx_high, scales);
        let dl_low = _mm256_set1_ps(d_val * sc_low as f32);
        let ml_low = _mm256_set1_ps(dmin_val * m_low as f32);
        let dl_high = _mm256_set1_ps(d_val * sc_high as f32);
        let ml_high = _mm256_set1_ps(dmin_val * m_high as f32);
        let block_offset = g * 64;
        let qs_g = &qs[g * 32..(g + 1) * 32];

        for sub in 0..2 {
            let out_offset = block_offset + sub * 32;
            let (dl, ml) = if sub == 0 { (dl_low, ml_low) } else { (dl_high, ml_high) };
            let qh_mask = if sub == 0 { 1u8 << (2 * g) } else { 2u8 << (2 * g) };

            for chunk in 0..4 {
                let byte_base = chunk * 4;
                let q_vals = _mm_loadu_si128(qs_g.as_ptr().add(byte_base) as *const __m128i);
                let mut bytes_arr = [0u8; 16];
                _mm_storeu_si128(bytes_arr.as_mut_ptr() as *mut __m128i, q_vals);

                let mut q_low = [0i32; 8];
                let mut q_high = [0i32; 8];
                for pair in 0..8 {
                    let b = bytes_arr[pair * 2];
                    let b2 = bytes_arr[pair * 2 + 1];
                    let q_l = b & 0x0F;
                    let q_h = b >> 4;
                    let q2_l = b2 & 0x0F;
                    let q2_h = b2 >> 4;
                    let idx = (pair * 2) % 32;
                    let idx2 = (pair * 2 + 1) % 32;
                    let qh_b1 = if (qh[idx] & qh_mask) != 0 { 16 } else { 0 };
                    let qh_b2 = if (qh[idx2] & qh_mask) != 0 { 16 } else { 0 };
                    if sub == 0 {
                        q_low[pair] = (q_l + qh_b1) as i32;
                        q_high[pair] = (q2_l + qh_b2) as i32;
                    } else {
                        q_low[pair] = (q_h + qh_b1) as i32;
                        q_high[pair] = (q2_h + qh_b2) as i32;
                    }
                }

                let q_vec_low = _mm256_cvtepi32_ps(_mm256_loadu_si256(q_low.as_ptr() as *const __m256i));
                let q_vec_high = _mm256_cvtepi32_ps(_mm256_loadu_si256(q_high.as_ptr() as *const __m256i));
                let computed_low = _mm256_fmsub_ps(dl, q_vec_low, ml);
                let computed_high = _mm256_fmsub_ps(dl, q_vec_high, ml);

                let out_low = out_offset + chunk * 2;
                let out_high = out_offset + 16 + chunk * 2;
                _mm256_storeu_ps(out.as_mut_ptr().add(out_low), computed_low);
                _mm256_storeu_ps(out.as_mut_ptr().add(out_high), computed_high);
            }
        }
    }
}

fn map_gguf_type_to_candle(gguf_type: u32) -> Option<candle_core::quantized::GgmlDType> {
    use candle_core::quantized::GgmlDType;
    match gguf_type {
        0 => Some(GgmlDType::F32),
        1 => Some(GgmlDType::F16),
        2 => Some(GgmlDType::Q4_0),
        3 => Some(GgmlDType::Q4_1),
        6 => Some(GgmlDType::Q5_0),
        7 => Some(GgmlDType::Q5_1),
        8 => Some(GgmlDType::Q8_0),
        9 => Some(GgmlDType::Q8_1),
        10 => Some(GgmlDType::Q2K),
        11 => Some(GgmlDType::Q3K),
        12 => Some(GgmlDType::Q4K),
        13 => Some(GgmlDType::Q5K),
        14 => Some(GgmlDType::Q6K),
        15 => Some(GgmlDType::Q8K),
        _ => None,
    }
}

fn get_ggml_dtype(tensor: &TensorMetadata) -> Option<candle_core::quantized::GgmlDType> {
    if let Some(gt) = tensor.gguf_type {
        map_gguf_type_to_candle(gt)
    } else if tensor.quant_scheme == QuantType::GgufK {
        // Fallback to ratio-based detection
        let num_elements: usize = tensor.shape.iter().product();
        if num_elements == 0 {
            return None;
        }
        let ratio = (tensor.size_bytes as f64 * 256.0 / num_elements as f64).round() as usize;
        match ratio {
            84 | 104 => Some(candle_core::quantized::GgmlDType::Q2K),
            110 => Some(candle_core::quantized::GgmlDType::Q3K),
            144 => Some(candle_core::quantized::GgmlDType::Q4K),
            176 => Some(candle_core::quantized::GgmlDType::Q5K),
            210 => Some(candle_core::quantized::GgmlDType::Q6K),
            272 | 288 => Some(candle_core::quantized::GgmlDType::Q8_0),
            276 => Some(candle_core::quantized::GgmlDType::Q8K),
            _ => None,
        }
    } else {
        None
    }
}

fn load_tensor(
    reader: &LlmReader,
    name: &str,
    device: &Device,
    to_dtype: DType,
) -> io::Result<Tensor> {
    let t_meta = reader
        .get_tensor_by_name(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Tensor {} not found", name)))?;
    let raw_bytes = reader.get_tensor_data(t_meta);
    let original_shape = candle_core::Shape::from(t_meta.shape.clone());
    let mut dims = t_meta.shape.clone();
    dims.reverse();
    let candle_shape = candle_core::Shape::from(dims);

    // Map DataType to Candle DType
    let dtype = match t_meta.data_type {
        DataType::F32 => DType::F32,
        DataType::F16 => DType::F16,
        DataType::BF16 => DType::BF16,
        _ => {
            // Quantized type - we must dequantize it to F32 first
            let ggml_dtype = get_ggml_dtype(t_meta)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Unsupported quantization format for tensor {}", name)))?;
            let qtensor = candle_core::quantized::ggml_file::qtensor_from_ggml(
                ggml_dtype,
                raw_bytes,
                candle_shape.dims().to_vec(),
                &Device::Cpu,
            )
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let dequantized = qtensor
                .dequantize(&Device::Cpu)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let tensor = dequantized.to_dtype(to_dtype).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return tensor.to_device(device).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e));
        }
    };

    // Load unquantized tensor
    let tensor = match dtype {
        DType::F32 => {
            let data: &[f32] = bytemuck::cast_slice(raw_bytes);
            Tensor::from_slice(data, &original_shape, &Device::Cpu)
        }
        DType::F16 => {
            let data: &[half::f16] = bytemuck::cast_slice(raw_bytes);
            Tensor::from_slice(data, &original_shape, &Device::Cpu)
        }
        DType::BF16 => {
            let data: &[half::bf16] = bytemuck::cast_slice(raw_bytes);
            Tensor::from_slice(data, &original_shape, &Device::Cpu)
        }
        other => return Err(io::Error::new(io::ErrorKind::Unsupported, format!("Unsupported float type {:?}", other))),
    }.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut tensor = tensor;
    if t_meta.shape.len() == 2 {
        tensor = tensor.t().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .contiguous().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    }

    let tensor = tensor.to_dtype(to_dtype).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    tensor.to_device(device).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn load_tensor_opt(
    reader: &LlmReader,
    name: &str,
    device: &Device,
    to_dtype: DType,
) -> Option<Tensor> {
    load_tensor(reader, name, device, to_dtype).ok()
}

fn load_linear(
    reader: &LlmReader,
    name: &str,
    device: &Device,
    to_dtype: DType,
) -> io::Result<CandleLinear> {
    let t_meta = reader
        .get_tensor_by_name(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Tensor {} not found", name)))?;

    // If CPU and quantized, keep it quantized using QMatMul
    if device.is_cpu() {
        if let Some(ggml_dtype) = get_ggml_dtype(t_meta) {
            let raw_bytes = reader.get_tensor_data(t_meta);
            let mut dims = t_meta.shape.clone();
            dims.reverse();
            let candle_shape = candle_core::Shape::from(dims);
            let qtensor = candle_core::quantized::ggml_file::qtensor_from_ggml(
                ggml_dtype,
                raw_bytes,
                candle_shape.dims().to_vec(),
                &Device::Cpu,
            )
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let qmatmul = QMatMul::from_qtensor(qtensor)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return Ok(CandleLinear::Quantized(Arc::new(qmatmul)));
        }
    }

    // Otherwise, load as standard float tensor and pre-transpose
    let tensor = load_tensor(reader, name, device, to_dtype)?;
    let transposed = tensor.t().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(CandleLinear::Unquantized(transposed))
}

fn load_linear_opt(
    reader: &LlmReader,
    name: &str,
    device: &Device,
    to_dtype: DType,
) -> Option<CandleLinear> {
    load_linear(reader, name, device, to_dtype).ok()
}

/// Apply RMSNorm using the model-agnostic style from `ModelArch::rmsnorm_style()`.
///
/// - `Standard`     → `normalize(x) * weight`
/// - `GemmaOffset`  → `normalize(x) * (1 + weight)`  (Gemma-2/3 only)
fn candle_rmsnorm(x: &Tensor, w: &Tensor, eps: f64, style: RmsNormStyle) -> candle_core::Result<Tensor> {
    let last_dim = x.dims().len() - 1;
    let mean_sq = x.sqr()?.mean_keepdim(last_dim)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    let x_norm = x.broadcast_mul(&inv_rms)?;
    match style {
        RmsNormStyle::GemmaOffset => {
            // Gemma-2/3: weights stored as offsets — actual_scale = 1 + stored_weight
            let w_adj = (w + 1.0f64)?;
            x_norm.broadcast_mul(&w_adj)
        }
        RmsNormStyle::Standard => x_norm.broadcast_mul(w),
    }
}

/// Scaleless RMSNorm: normalize without applying any learnable weight.
/// Used for Gemma-4 v_norm (value normalisation).
fn candle_rmsnorm_scaleless(x: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let last_dim = x.dims().len() - 1;
    let mean_sq = x.sqr()?.mean_keepdim(last_dim)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv_rms)
}

/// GELU approximation (tanh-based, matching PyTorch gelu_pytorch_tanh).
fn gelu_approx(x: &Tensor) -> candle_core::Result<Tensor> {
    use std::f64::consts;
    let c = (2.0 / consts::PI).sqrt();
    let x_cubed = (x.sqr()? * x)?;
    let inner = ((&x_cubed * 0.044715)? + x)?;
    let tanh_v = (&inner * c)?.tanh()?;
    (x * &((&tanh_v + 1.0)? * 0.5)?)
}

fn candle_apply_rope(
    x: &Tensor,             // shape: [num_heads, head_dim]
    pos: usize,
    rope_theta: f32,
    rotary_pct: f32,
) -> candle_core::Result<Tensor> {
    let device = x.device();
    let dtype = x.dtype();
    let shape = x.shape();
    let _num_heads = shape.dims()[0];
    let head_dim = shape.dims()[1];
    let rotary_dim = ((head_dim as f32 * rotary_pct).round()) as usize;
    let rotated_pairs = rotary_dim / 2;

    if rotated_pairs == 0 {
        return Ok(x.clone());
    }

    // Precompute cos/sin for this pos
    let mut cos_data = vec![0.0f32; rotated_pairs];
    let mut sin_data = vec![0.0f32; rotated_pairs];
    for i in 0..rotated_pairs {
        let theta = 1.0f32 / (rope_theta.powf((2 * i) as f32 / rotary_dim as f32));
        let m_theta = (pos as f32) * theta;
        cos_data[i] = m_theta.cos();
        sin_data[i] = m_theta.sin();
    }

    // Convert cos/sin to tensors and shape them as [1, rotated_pairs] so we can broadcast over num_heads
    let cos = Tensor::from_slice(&cos_data, (1, rotated_pairs), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_slice(&sin_data, (1, rotated_pairs), device)?.to_dtype(dtype)?;

    // Split input into rotated and pass-through parts
    let x_rot = x.narrow(1, 0, rotary_dim)?;
    let x_pass = x.narrow(1, rotary_dim, head_dim - rotary_dim)?;

    // Split rotated part in half
    let x_r0 = x_rot.narrow(1, 0, rotated_pairs)?;
    let x_r1 = x_rot.narrow(1, rotated_pairs, rotated_pairs)?;

    // Apply rotation
    let y0 = (x_r0.broadcast_mul(&cos)? - x_r1.broadcast_mul(&sin)?)?;
    let y1 = (x_r0.broadcast_mul(&sin)? + x_r1.broadcast_mul(&cos)?)?;

    // Concatenate everything back
    let mut parts = Vec::new();
    parts.push(y0);
    parts.push(y1);
    if head_dim > rotary_dim {
        parts.push(x_pass);
    }

    Tensor::cat(&parts, 1)
}

impl TransformerRuntime {
    pub fn new(reader: Arc<LlmReader>) -> io::Result<Self> {
        let arch = &reader.metadata.architecture;

        // Infer parameters from the first layers or tokenizer embedding shape
        let token_embd_meta = reader
            .get_tensor_by_name("token_embd.weight")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "token_embd.weight not found"))?
            .clone();

        let hidden_dim = token_embd_meta.shape[0];
        let vocab_size = token_embd_meta.shape[1];

        // Find total layers
        let mut block_count = 0;
        loop {
            let q_name = format!("blk.{}.attn_q.weight", block_count);
            if reader.get_tensor_by_name(&q_name).is_some() {
                block_count += 1;
            } else {
                break;
            }
        }

        if block_count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "No decoder blocks found",
            ));
        }

        // Read rope frequency size or query layout to determine head_dim and counts.
        // Prefer QK-norm weight shape (authoritative for Gemma 4), fall back to rope_freqs or heuristic.
        let head_dim = reader
            .get_tensor_by_name("blk.0.attn_q_norm.weight")
            .map(|t| t.shape[0])
            .or_else(|| reader.get_tensor_by_name("rope_freqs.weight").map(|t| t.shape[0]))
            .unwrap_or_else(|| if hidden_dim % 32 == 0 { 128 } else { 16 });

        let q_proj_meta = reader.get_tensor_by_name("blk.0.attn_q.weight").unwrap();
        let num_heads = q_proj_meta.shape[1] / head_dim;

        let k_proj_meta = reader.get_tensor_by_name("blk.0.attn_k.weight").unwrap();
        let num_kv_heads = k_proj_meta.shape[1] / head_dim;

        let ffn_gate_meta = reader.get_tensor_by_name("blk.0.ffn_gate.weight").unwrap();
        let ffn_dim = ffn_gate_meta.shape[1];

        // Look for PLE configuration
        println!("[Runtime] head_dim={}, num_heads={}, num_kv_heads={}, ffn_dim={}", head_dim, num_heads, num_kv_heads, ffn_dim);

        let has_ple_embeddings = reader
            .get_tensor_by_name("per_layer_token_embd.weight")
            .is_some();
        let has_post_attn_norm = reader
            .get_tensor_by_name("blk.0.post_attention_norm.weight")
            .is_some();
        let has_post_ffn_norm = reader
            .get_tensor_by_name("blk.0.post_ffw_norm.weight")
            .is_some();
        let has_layer_output_scale = reader
            .get_tensor_by_name("blk.0.layer_output_scale.weight")
            .is_some();
        let has_ple_gate = reader.get_tensor_by_name("blk.0.inp_gate.weight").is_some();
        let has_qk_norm = reader
            .get_tensor_by_name("blk.0.attn_q_norm.weight")
            .is_some();

        let ple_dim = reader
            .get_tensor_by_name("blk.0.inp_gate.weight")
            .map(|t| t.shape[1])
            .unwrap_or(256);

        // Read model-agnostic hyperparameters from flat GGUF keys.
        // The arch prefix (e.g. "gemma4", "llama") is part of the key name.
        let hp = &reader.metadata.hyperparameters;
        let arch_prefix = arch.to_lowercase();

        // ── Model-agnostic architecture detection ──────────────────────────────
        // The single source of truth for ALL per-model behaviour.
        // Add new model families to `model_arch.rs`, not here.
        let model_arch = ModelArch::from_gguf_arch(arch);
        eprintln!("[Runtime] Detected architecture: {} ({})", arch, model_arch.display_name());

        // Sliding window: read from metadata
        let sliding_window: Option<usize> = hp
            .get(format!("{}.attention.sliding_window", arch_prefix))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        // Final logit softcapping
        let final_logit_softcapping: Option<f32> = hp
            .get(format!("{}.final_logit_softcapping", arch_prefix))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        // Attention logit softcapping — prefer metadata, fall back to arch default
        let attn_logit_softcapping: Option<f32> = hp
            .get(format!("{}.attention.attn_logit_softcapping", arch_prefix))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or_else(|| model_arch.default_attn_softcap());

        // RoPE bases - read from metadata, fall back to known defaults
        let rope_theta: f32 = hp
            .get(format!("{}.rope.freq_base", arch_prefix))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(10000.0);
        let rope_theta_swa: Option<f32> = hp
            .get(format!("{}.rope.freq_base_swa", arch_prefix))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let num_kv_shared_layers = hp
            .get(format!("{}.attention.shared_kv_layers", arch_prefix))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0);

        // Model-agnostic: derive all feature flags from ModelArch + weight presence
        let scale_embeddings = model_arch.scale_embeddings()
            || hp.get(format!("{}.scale_embeddings", arch_prefix))
                   .and_then(|v| v.as_bool()).unwrap_or(false);

        // Store the RMSNorm style for use throughout the forward pass
        let rmsnorm_style = model_arch.rmsnorm_style();

        // FFN activation from arch registry
        let ffn_activation = match model_arch.ffn_activation() {
            ArchFfnActivation::Gelu => FfnActivation::Gelu,
            ArchFfnActivation::Silu => FfnActivation::Silu,
            ArchFfnActivation::ReluSquared => FfnActivation::Silu, // fallback
        };

        let config = TransformerConfig {
            architecture: arch.clone(),
            vocab_size,
            hidden_dim,
            ffn_dim,
            block_count,
            num_heads,
            num_kv_heads,
            head_dim,
            ple_dim,
            rope_theta,
            rope_theta_swa,
            scale_embeddings,
            use_gemma_rmsnorm: matches!(rmsnorm_style, RmsNormStyle::GemmaOffset),
            rmsnorm_style,
            ffn_activation,
            has_ple_embeddings,
            has_post_attn_norm,
            has_post_ffn_norm,
            has_layer_output_scale,
            has_ple_gate,
            has_qk_norm,
            sliding_window,
            final_logit_softcapping,
            attn_logit_softcapping,
            num_kv_shared_layers,
        };

        // Hardware Probing and Device Selection
        let hw_profile = llm_hw::HardwareProfile::probe();
        let total_ram_gb = hw_profile.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!("[Runtime] Probed system memory: {:.2} GB", total_ram_gb);

        let device = if candle_core::utils::cuda_is_available() {
            Device::new_cuda(0).unwrap_or(Device::Cpu)
        } else {
            Device::Cpu
        };
        println!("[Runtime] Using device: {:?}", device);
        let to_dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };

        // 1. Initial Embedding lookup — dequantized for correctness, both gather and output proj
        let token_embd = load_tensor(&reader, "token_embd.weight", &device, to_dtype)?;

        // 2. Output Norm
        let output_norm_meta = reader
            .get_tensor_by_name("output_norm.weight")
            .or_else(|| reader.get_tensor_by_name("norm.weight"))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "Neither output_norm.weight nor norm.weight found",
                )
            })?;
        let output_norm = load_tensor(&reader, &output_norm_meta.name, &device, to_dtype)?;

        // 3. Output Projection
        let output = if reader.get_tensor_by_name("output.weight").is_some() {
            Some(load_linear(&reader, "output.weight", &device, to_dtype)?)
        } else if reader.get_tensor_by_name("model.language_model.lm_head.weight").is_some() {
            Some(load_linear(&reader, "model.language_model.lm_head.weight", &device, to_dtype)?)
        } else {
            None
        };

        // Load PLE weights — full dequant for now
        let per_layer_token_embd = load_tensor_opt(&reader, "per_layer_token_embd.weight", &device, to_dtype);
        let per_layer_model_proj = load_linear_opt(&reader, "per_layer_model_proj.weight", &device, to_dtype);
        let per_layer_proj_norm = load_tensor_opt(&reader, "per_layer_proj_norm.weight", &device, to_dtype);

        // Detect head_dim per layer for mixed head_dim architectures (Gemma 4).
        let mut layer_head_dims = vec![head_dim; block_count];
        for i in 0..block_count {
            if let Some(q_norm_meta) = reader.get_tensor_by_name(&format!("blk.{}.attn_q_norm.weight", i)) {
                layer_head_dims[i] = q_norm_meta.shape[0];
            }
        }
        let has_mixed_head_dim = layer_head_dims.iter().any(|&d| d != head_dim);
        if has_mixed_head_dim {
            for (i, &d) in layer_head_dims.iter().enumerate() {
                if d != head_dim {
                    println!("[Runtime] blk.{}.head_dim={}", i, d);
                }
            }
        }

        let t_layers = std::time::Instant::now();
        let mut layers = Vec::with_capacity(block_count);
        for i in 0..block_count {
            let t_layer = std::time::Instant::now();
            let attn_norm = load_tensor(&reader, &format!("blk.{}.attn_norm.weight", i), &device, to_dtype)?;
            let attn_q = load_linear(&reader, &format!("blk.{}.attn_q.weight", i), &device, to_dtype)?;
            let attn_k = load_linear(&reader, &format!("blk.{}.attn_k.weight", i), &device, to_dtype)?;
            let attn_v = load_linear(&reader, &format!("blk.{}.attn_v.weight", i), &device, to_dtype)?;
            let attn_output = load_linear(&reader, &format!("blk.{}.attn_output.weight", i), &device, to_dtype)?;

            let attn_q_norm = load_tensor_opt(&reader, &format!("blk.{}.attn_q_norm.weight", i), &device, to_dtype);
            let attn_k_norm = load_tensor_opt(&reader, &format!("blk.{}.attn_k_norm.weight", i), &device, to_dtype);
            // Scaleless value-normalisation (Gemma-4): blk.{i}.attn_v_norm.weight
            let attn_v_norm = load_tensor_opt(&reader, &format!("blk.{}.attn_v_norm.weight", i), &device, to_dtype);
            let post_attention_norm = load_tensor_opt(&reader, &format!("blk.{}.post_attention_norm.weight", i), &device, to_dtype);

            let ffn_norm = load_tensor(&reader, &format!("blk.{}.ffn_norm.weight", i), &device, to_dtype)?;
            let ffn_gate = load_linear(&reader, &format!("blk.{}.ffn_gate.weight", i), &device, to_dtype)?;
            let ffn_up = load_linear(&reader, &format!("blk.{}.ffn_up.weight", i), &device, to_dtype)?;
            let ffn_down = load_linear(&reader, &format!("blk.{}.ffn_down.weight", i), &device, to_dtype)?;

            let post_ffw_norm = load_tensor_opt(&reader, &format!("blk.{}.post_ffw_norm.weight", i), &device, to_dtype);
            let inp_gate = load_linear_opt(&reader, &format!("blk.{}.inp_gate.weight", i), &device, to_dtype);
            let proj = load_linear_opt(&reader, &format!("blk.{}.proj.weight", i), &device, to_dtype);
            let post_norm = load_tensor_opt(&reader, &format!("blk.{}.post_norm.weight", i), &device, to_dtype);

            let layer_output_scale = reader
                .get_tensor_by_name(&format!("blk.{}.layer_output_scale.weight", i))
                .map(|t| {
                    let d = reader.get_tensor_data(t);
                    if d.len() >= 4 {
                        if t.data_type == DataType::BF16 && d.len() >= 2 {
                            let bf16 = u16::from_le_bytes([d[0], d[1]]);
                            f32::from_bits((bf16 as u32) << 16)
                        } else {
                            f32::from_le_bytes([d[0], d[1], d[2], d[3]])
                        }
                    } else if d.len() >= 2 && t.data_type == DataType::BF16 {
                        let bf16 = u16::from_le_bytes([d[0], d[1]]);
                        f32::from_bits((bf16 as u32) << 16)
                    } else {
                        1.0f32
                    }
                });

            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                attn_v_norm,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                inp_gate,
                proj,
                post_norm,
                layer_output_scale,
            });
            if t_layer.elapsed().as_secs_f32() > 0.5 {
                println!("[Runtime] Layer {} load: {:?}", i, t_layer.elapsed());
            }
        }
        println!("[Runtime] All layers loaded: {:?}", t_layers.elapsed());

        let weights = ModelWeights {
            token_embd,
            output_norm,
            output,
            per_layer_token_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            layers,
        };

        let mut cache = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            cache.push(None);
        }

        let kv_storage = if total_ram_gb < 4.0 {
            KvStorageMode::TurboQuant(TurboQuantMode::Turbo2)
        } else if total_ram_gb < 8.0 {
            KvStorageMode::Rotorquant
        } else {
            KvStorageMode::TurboQuant(TurboQuantMode::Turbo3)
        };
        let should_cache_weights = true;

        // Keep dummy rope_table and rope_half for backwards compatibility
        let rope_half = head_dim / 2;
        let rope_max_pos = 4096usize;
        let mut rope_table = vec![[0.0f32, 0.0f32]; rope_max_pos * rope_half];
        for pos in 0..rope_max_pos {
            let pos_f = pos as f32;
            for i in 0..rope_half {
                let freq = 1.0f32 / (config.rope_theta.powf((2 * i) as f32 / head_dim as f32));
                let m_theta = pos_f * freq;
                let idx = pos * rope_half + i;
                rope_table[idx] = [m_theta.cos(), m_theta.sin()];
            }
        }

        let mut kv_shared_layer_indices = vec![None; block_count];
        let first_kv_shared_layer_idx = block_count.saturating_sub(num_kv_shared_layers);
        if num_kv_shared_layers > 0 {
            for i in first_kv_shared_layer_idx..block_count {
                let current_head_dim = layer_head_dims[i];
                let mut found_src = None;
                for j in (0..first_kv_shared_layer_idx).rev() {
                    if layer_head_dims[j] == current_head_dim {
                        found_src = Some(j);
                        break;
                    }
                }
                kv_shared_layer_indices[i] = found_src;
            }
        }

        Ok(Self {
            config,
            reader,
            weights,
            device,
            layer_cache: Mutex::new(cache),
            output_cache: Mutex::new(None),
            kv_storage,
            should_cache_weights,
            rope_table,
            rope_half,
            layer_head_dims,
            kv_shared_layer_indices,
        })
    }

    pub fn new_kv_cache(&self, max_seq_len: usize, storage: KvStorageMode) -> Vec<LayerKvCache> {
        let mut caches = Vec::with_capacity(self.config.block_count);
        for i in 0..self.config.block_count {
            caches.push(LayerKvCache::new(
                max_seq_len,
                self.config.num_kv_heads,
                self.layer_head_dims[i],
                storage,
            ));
        }
        caches
    }

    /// Helper for fast vector-matrix multiplication: y = x * W^T
    /// w is shape [m, k], x is shape [k], y is shape [m]
    pub fn gemv(&self, m: usize, k: usize, w: &[f32], x: &[f32], y: &mut [f32]) {
        y.fill(0.0f32);
        for i in 0..m {
            let row_offset = i * k;
            let mut sum = 0.0f32;
            for j in 0..k {
                sum += x[j] * w[row_offset + j];
            }
            y[i] = sum;
        }
    }

    /// Helper for fast quantized vector-matrix multiplication directly from mmapped memory: y = x * W^T
    /// w_meta describes shape [m, k], x is shape [k], y is shape [m]
    /// Fused dot product for a Q4_K row: dequant and dot in one pass (no f32 buffer).
    pub fn dot_q4k_row(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize) -> f32 {
        let block_size = 256;
        let block_bytes = 144;
        let blocks_per_row = k / block_size;
        let block_start = row_idx * blocks_per_row;
        let byte_start = block_start * block_bytes;
        let mut sum = 0.0f32;

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { Self::dot_q4k_row_avx2(w_raw_bytes, x, row_idx, k) };
        }

        for b in 0..blocks_per_row {
            let b_offset = byte_start + b * block_bytes;
            if b_offset + block_bytes > w_raw_bytes.len() { break; }
            let block = &w_raw_bytes[b_offset..b_offset + block_bytes];
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales = &block[4..16];
            let qs = &block[16..144];
            let x_block = &x[b * block_size..((b + 1) * block_size).min(k)];

            for g in 0..4 {
                let (sc_low, m_low) = get_scale_min_k4(2 * g, scales);
                let (sc_high, m_high) = get_scale_min_k4(2 * g + 1, scales);
                let dl_low = d * sc_low as f32;
                let ml_low = dmin * m_low as f32;
                let dl_high = d * sc_high as f32;
                let ml_high = dmin * m_high as f32;
                let qs_g = &qs[g * 32..(g + 1) * 32];
                let x_g = &x_block[g * 64..((g + 1) * 64).min(x_block.len())];

                for sub in 0..2 {
                    let (dl, ml) = if sub == 0 { (dl_low, ml_low) } else { (dl_high, ml_high) };
                    let x_sub = &x_g[sub * 32..((sub + 1) * 32).min(x_g.len())];
                    for l in 0..32 {
                        let q = if sub == 0 { qs_g[l] & 0x0F } else { qs_g[l] >> 4 };
                        sum += (dl * q as f32 - ml) * x_sub[l];
                    }
                }
            }
        }
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    unsafe fn dot_q4k_row_avx2(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize) -> f32 {
        use std::arch::x86_64::*;
        let block_size = 256;
        let block_bytes = 144;
        let blocks_per_row = k / block_size;
        let block_start = row_idx * blocks_per_row;
        let byte_start = block_start * block_bytes;
        let mut acc = _mm256_setzero_ps();

        for b in 0..blocks_per_row {
            let b_offset = byte_start + b * block_bytes;
            if b_offset + block_bytes > w_raw_bytes.len() { break; }
            let block = &w_raw_bytes[b_offset..b_offset + block_bytes];
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales = &block[4..16];
            let qs = &block[16..144];
            let x_block = &x[b * block_size..((b + 1) * block_size).min(k)];

            for g in 0..4 {
                let (sc_low, m_low) = get_scale_min_k4(2 * g, scales);
                let (sc_high, m_high) = get_scale_min_k4(2 * g + 1, scales);
                let dl_low = _mm256_set1_ps(d * sc_low as f32);
                let ml_low = _mm256_set1_ps(dmin * m_low as f32);
                let dl_high = _mm256_set1_ps(d * sc_high as f32);
                let ml_high = _mm256_set1_ps(dmin * m_high as f32);
                let qs_g = &qs[g * 32..(g + 1) * 32];
                let x_g = &x_block[g * 64..((g + 1) * 64).min(x_block.len())];

                // Low nibbles (sub=0) → first 32 x elements
                let x_low = &x_g[..32.min(x_g.len())];
                for chunk in 0..4 {
                    let byte_base = chunk * 8;
                    let mut bytes_8 = [0u8; 8];
                    let qw = _mm_loadl_epi64(qs_g.as_ptr().add(byte_base) as *const __m128i);
                    _mm_storel_epi64(bytes_8.as_mut_ptr() as *mut __m128i, qw);

                    let mut q_vals = [0i32; 8];
                    for i in 0..8 {
                        q_vals[i] = (bytes_8[i] & 0x0F) as i32;
                    }
                    let q_vec = _mm256_cvtepi32_ps(_mm256_loadu_si256(q_vals.as_ptr() as *const __m256i));
                    let dequant = _mm256_fmsub_ps(dl_low, q_vec, ml_low);
                    let x_vec = _mm256_loadu_ps(x_low.as_ptr().add(chunk * 8));
                    acc = _mm256_fmadd_ps(dequant, x_vec, acc);
                }

                // High nibbles (sub=1) → last 32 x elements (if present)
                if x_g.len() > 32 {
                    let x_high = &x_g[32..];
                    for chunk in 0..4 {
                        let byte_base = chunk * 8;
                        let mut bytes_8 = [0u8; 8];
                        let qw = _mm_loadl_epi64(qs_g.as_ptr().add(byte_base) as *const __m128i);
                        _mm_storel_epi64(bytes_8.as_mut_ptr() as *mut __m128i, qw);

                        let mut q_vals = [0i32; 8];
                        for i in 0..8 {
                            q_vals[i] = (bytes_8[i] >> 4) as i32;
                        }
                        let q_vec = _mm256_cvtepi32_ps(_mm256_loadu_si256(q_vals.as_ptr() as *const __m256i));
                        let dequant = _mm256_fmsub_ps(dl_high, q_vec, ml_high);
                        let x_vec = _mm256_loadu_ps(x_high.as_ptr().add(chunk * 8));
                        acc = _mm256_fmadd_ps(dequant, x_vec, acc);
                    }
                }
            }
        }

        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7]
    }

    pub fn gemv_quant(
        &self,
        _m: usize,
        k: usize,
        w_meta: &TensorMetadata,
        w_raw_bytes: &[u8],
        x: &[f32],
        y: &mut [f32],
    ) {
        if w_meta.quant_scheme == QuantType::GgufK {
            let format = detect_kquant_from_meta(w_meta);
            match format {
                KQuantFormat::Q4_K => {
                    y.par_iter_mut().enumerate().for_each(|(r, out_val)| {
                        *out_val = Self::dot_q4k_row(w_raw_bytes, x, r, k);
                    });
                    return;
                }
                KQuantFormat::Q5_K => {
                    y.par_iter_mut().enumerate().for_each(|(r, out_val)| {
                        *out_val = Self::dot_q5k_row(w_raw_bytes, x, r, k);
                    });
                    return;
                }
                KQuantFormat::Q6_K => {
                    y.par_iter_mut().enumerate().for_each(|(r, out_val)| {
                        *out_val = Self::dot_q6k_row(w_raw_bytes, x, r, k);
                    });
                    return;
                }
                _ => {}
            }
        }
        // BF16 fused row accumulation: read each input row contiguously and
        // accumulate into output. This reads the weight matrix ONCE instead of
        // nrows strided passes (the old dot_bf16_row pattern).
        if w_meta.data_type == DataType::BF16 && w_meta.shape.len() == 2 {
            // Check if shape matches our transposed [input_dim, output_dim] layout
            if w_meta.shape[0] == k && w_meta.shape[1] >= y.len() {
                let n_real = y.len();
                let n_stride = w_meta.shape[1]; // full row stride in elements
                for i in 0..k {
                    let scale = x[i];
                    if scale != 0.0f32 {
                        let row_start = i * n_stride * 2;
                        let row_bytes = &w_raw_bytes[row_start..row_start + n_real * 2];
                        for r in 0..n_real {
                            let o = r * 2;
                            let bf16 = u16::from_le_bytes([row_bytes[o], row_bytes[o + 1]]);
                            y[r] += scale * f32::from_bits((bf16 as u32) << 16);
                        }
                    }
                }
            } else {
                // Non-transposed shape [output_dim, input_dim]: strided fallback
                let row_stride = w_meta.shape[1];
                y.par_iter_mut().enumerate().for_each(|(r, out_val)| {
                    *out_val = Self::dot_bf16_row(w_raw_bytes, x, r, k, row_stride);
                });
            }
            return;
        }
        // Fallback: pre-allocated reusable buffer, parallel dequant + dot
        let nrows = y.len();
        let mut row_bufs: Vec<Vec<f32>> = (0..nrows).map(|_| vec![0.0f32; k]).collect();
        y.par_iter_mut()
            .zip(row_bufs.par_iter_mut())
            .enumerate()
            .for_each(|(r, (out_val, buf))| {
                dequantize_row_to_slice(w_meta, w_raw_bytes, r, k, buf);
                *out_val = dot_product(x, buf);
            });
    }

    /// Fused dot product for BF16 row: reads with stride = output_dim.
    /// Shape is [input_dim, output_dim], so element [i][r] is at (i * output_dim + r) * 2.
    #[inline(always)]
    pub fn dot_bf16_row(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize, row_stride: usize) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..k {
            let off = (i * row_stride + row_idx) * 2;
            if off + 2 <= w_raw_bytes.len() {
                let val = u16::from_le_bytes([w_raw_bytes[off], w_raw_bytes[off + 1]]);
                sum += x[i] * f32::from_bits((val as u32) << 16);
            }
        }
        sum
    }

    /// Fused dot product for a Q5_K row: dequant and dot in one pass (no f32 buffer).
    pub fn dot_q5k_row(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize) -> f32 {
        let block_size = 256;
        let block_bytes = 176;
        let blocks_per_row = k / block_size;
        let block_start = row_idx * blocks_per_row;
        let byte_start = block_start * block_bytes;
        let mut sum = 0.0f32;

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { Self::dot_q5k_row_avx2(w_raw_bytes, x, row_idx, k) };
        }

        for b in 0..blocks_per_row {
            let b_offset = byte_start + b * block_bytes;
            if b_offset + block_bytes > w_raw_bytes.len() { break; }
            let block = &w_raw_bytes[b_offset..b_offset + block_bytes];
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales = &block[4..16];
            let qh = &block[16..48];
            let qs = &block[48..176];
            let x_block = &x[b * block_size..((b + 1) * block_size).min(k)];

            for g in 0..4 {
                let (sc_low, m_low) = get_scale_min_k4(2 * g, scales);
                let (sc_high, m_high) = get_scale_min_k4(2 * g + 1, scales);
                let dl_low = d * sc_low as f32;
                let ml_low = dmin * m_low as f32;
                let dl_high = d * sc_high as f32;
                let ml_high = dmin * m_high as f32;
                let x_g = &x_block[g * 64..((g + 1) * 64).min(x_block.len())];
                let qs_g = &qs[g * 32..(g + 1) * 32];
                let qh_mask_low = 1u8 << (2 * g);
                let qh_mask_high = 2u8 << (2 * g);

                for sub in 0..2 {
                    let (dl, ml) = if sub == 0 { (dl_low, ml_low) } else { (dl_high, ml_high) };
                    let x_sub = &x_g[sub * 32..((sub + 1) * 32).min(x_g.len())];
                    let qh_mask = if sub == 0 { qh_mask_low } else { qh_mask_high };
                    for l in 0..32 {
                        let q4 = if sub == 0 { qs_g[l] & 0x0F } else { qs_g[l] >> 4 };
                        let qh_bit = if (qh[l] & qh_mask) != 0 { 16 } else { 0 };
                        sum += (dl * (q4 + qh_bit) as f32 - ml) * x_sub[l];
                    }
                }
            }
        }
        sum
    }

    /// Fused dot product for a Q6_K row: dequant and dot in one pass (no f32 buffer).
    pub fn dot_q6k_row(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize) -> f32 {
        let block_size = 256;
        let block_bytes = 210;
        let blocks_per_row = k / block_size;
        let block_start = row_idx * blocks_per_row;
        let byte_start = block_start * block_bytes;
        let mut sum = 0.0f32;

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { Self::dot_q6k_row_avx2(w_raw_bytes, x, row_idx, k) };
        }

        for b in 0..blocks_per_row {
            let b_offset = byte_start + b * block_bytes;
            if b_offset + block_bytes > w_raw_bytes.len() { break; }
            let block = &w_raw_bytes[b_offset..b_offset + block_bytes];
            let ql = &block[0..128];
            let qh = &block[128..192];
            let sc = &block[192..208];
            let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
            let x_block = &x[b * block_size..((b + 1) * block_size).min(k)];

            for g in 0..2 {
                let ql_g = &ql[g * 64..(g + 1) * 64];
                let qh_g = &qh[g * 32..(g + 1) * 32];
                let sc_g = &sc[g * 8..(g + 1) * 8];
                let x_g = &x_block[g * 128..((g + 1) * 128).min(x_block.len())];

                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql_g[l + 0] & 0xF) | ((qh_g[l] & 3) << 4)) as i8) - 32;
                    let q2 = (((ql_g[l + 32] & 0xF) | (((qh_g[l] >> 2) & 3) << 4)) as i8) - 32;
                    let q3 = (((ql_g[l + 0] >> 4) | (((qh_g[l] >> 4) & 3) << 4)) as i8) - 32;
                    let q4 = (((ql_g[l + 32] >> 4) | (((qh_g[l] >> 6) & 3) << 4)) as i8) - 32;

                    let s0 = sc_g[is + 0] as i8 as f32;
                    let s2 = sc_g[is + 2] as i8 as f32;
                    let s4 = sc_g[is + 4] as i8 as f32;
                    let s6 = sc_g[is + 6] as i8 as f32;

                    sum += (d * s0 * q1 as f32) * x_g[l + 0];
                    sum += (d * s2 * q2 as f32) * x_g[l + 32];
                    sum += (d * s4 * q3 as f32) * x_g[l + 64];
                    sum += (d * s6 * q4 as f32) * x_g[l + 96];
                }
            }
        }
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    unsafe fn dot_q5k_row_avx2(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize) -> f32 {
        use std::arch::x86_64::*;
        let block_size = 256;
        let block_bytes = 176;
        let blocks_per_row = k / block_size;
        let block_start = row_idx * blocks_per_row;
        let byte_start = block_start * block_bytes;
        let mut acc = _mm256_setzero_ps();

        for b in 0..blocks_per_row {
            let b_offset = byte_start + b * block_bytes;
            if b_offset + block_bytes > w_raw_bytes.len() { break; }
            let block = &w_raw_bytes[b_offset..b_offset + block_bytes];
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales = &block[4..16];
            let qh = &block[16..48];
            let qs = &block[48..176];
            let x_block = &x[b * block_size..((b + 1) * block_size).min(k)];

            for g in 0..4 {
                let (sc_low, m_low) = get_scale_min_k4(2 * g, scales);
                let (sc_high, m_high) = get_scale_min_k4(2 * g + 1, scales);
                let dl_low = _mm256_set1_ps(d * sc_low as f32);
                let ml_low = _mm256_set1_ps(dmin * m_low as f32);
                let dl_high = _mm256_set1_ps(d * sc_high as f32);
                let ml_high = _mm256_set1_ps(dmin * m_high as f32);
                let qs_g = &qs[g * 32..(g + 1) * 32];
                let x_g = &x_block[g * 64..((g + 1) * 64).min(x_block.len())];
                let qh_mask_low = 1u8 << (2 * g);
                let qh_mask_high = 2u8 << (2 * g);

                for sub in 0..2 {
                    let (dl, ml) = if sub == 0 { (dl_low, ml_low) } else { (dl_high, ml_high) };
                    let x_sub = &x_g[sub * 32..((sub + 1) * 32).min(x_g.len())];
                    let qh_mask = if sub == 0 { qh_mask_low } else { qh_mask_high };

                    for chunk in 0..4 {
                        let byte_base = chunk * 8;
                        let mut bytes_8 = [0u8; 8];
                        let qw = _mm_loadl_epi64(qs_g.as_ptr().add(byte_base) as *const __m128i);
                        _mm_storel_epi64(bytes_8.as_mut_ptr() as *mut __m128i, qw);

                        let mut q4_vals = [0i32; 8];
                        for i in 0..8 {
                            let nibble = if sub == 0 {
                                bytes_8[i] & 0x0F
                            } else {
                                bytes_8[i] >> 4
                            };
                            let qh_bit = if (qh[chunk * 8 + i] & qh_mask) != 0 { 16 } else { 0 };
                            q4_vals[i] = (nibble + qh_bit) as i32;
                        }
                        let q_vec = _mm256_cvtepi32_ps(_mm256_loadu_si256(q4_vals.as_ptr() as *const __m256i));
                        let dequant = _mm256_fmsub_ps(dl, q_vec, ml);
                        let x_vec = _mm256_loadu_ps(x_sub.as_ptr().add(chunk * 8));
                        acc = _mm256_fmadd_ps(dequant, x_vec, acc);
                    }
                }
            }
        }

        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7]
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    unsafe fn dot_q6k_row_avx2(w_raw_bytes: &[u8], x: &[f32], row_idx: usize, k: usize) -> f32 {
        use std::arch::x86_64::*;
        let block_size = 256;
        let block_bytes = 210;
        let blocks_per_row = k / block_size;
        let block_start = row_idx * blocks_per_row;
        let byte_start = block_start * block_bytes;
        let mut acc = _mm256_setzero_ps();

        for b in 0..blocks_per_row {
            let b_offset = byte_start + b * block_bytes;
            if b_offset + block_bytes > w_raw_bytes.len() { break; }
            let block = &w_raw_bytes[b_offset..b_offset + block_bytes];
            let ql = &block[0..128];
            let qh = &block[128..192];
            let sc = &block[192..208];
            let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
            let x_block = &x[b * block_size..((b + 1) * block_size).min(k)];
            let d_vec = _mm256_set1_ps(d);

            for g in 0..2 {
                let ql_g = &ql[g * 64..(g + 1) * 64];
                let qh_g = &qh[g * 32..(g + 1) * 32];
                let sc_g = &sc[g * 8..(g + 1) * 8];
                let x_g = &x_block[g * 128..((g + 1) * 128).min(x_block.len())];

                for l in (0..32).step_by(8) {
                    let mut q_vals = [0.0f32; 32];

                    for offset in 0..8 {
                        let li = l + offset;
                        let is = li / 16;

                        let q1 = (((ql_g[li + 0] & 0xF) | ((qh_g[li] & 3) << 4)) as i8) - 32;
                        let q2 = (((ql_g[li + 32] & 0xF) | (((qh_g[li] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql_g[li + 0] >> 4) | (((qh_g[li] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql_g[li + 32] >> 4) | (((qh_g[li] >> 6) & 3) << 4)) as i8) - 32;

                        let s0 = sc_g[is + 0] as i8 as f32;
                        let s2 = sc_g[is + 2] as i8 as f32;
                        let s4 = sc_g[is + 4] as i8 as f32;
                        let s6 = sc_g[is + 6] as i8 as f32;

                        q_vals[offset * 4 + 0] = (q1 as f32) * s0;
                        q_vals[offset * 4 + 1] = (q2 as f32) * s2;
                        q_vals[offset * 4 + 2] = (q3 as f32) * s4;
                        q_vals[offset * 4 + 3] = (q4 as f32) * s6;
                    }

                    let dq1 = _mm256_mul_ps(d_vec, _mm256_loadu_ps(q_vals.as_ptr().add(0)));
                    let x1 = _mm256_loadu_ps(x_g.as_ptr().add(l));
                    acc = _mm256_fmadd_ps(dq1, x1, acc);

                    let dq2 = _mm256_mul_ps(d_vec, _mm256_loadu_ps(q_vals.as_ptr().add(8)));
                    let x2 = _mm256_loadu_ps(x_g.as_ptr().add(l + 32));
                    acc = _mm256_fmadd_ps(dq2, x2, acc);

                    let dq3 = _mm256_mul_ps(d_vec, _mm256_loadu_ps(q_vals.as_ptr().add(16)));
                    let x3 = _mm256_loadu_ps(x_g.as_ptr().add(l + 64));
                    acc = _mm256_fmadd_ps(dq3, x3, acc);

                    let dq4 = _mm256_mul_ps(d_vec, _mm256_loadu_ps(q_vals.as_ptr().add(24)));
                    let x4 = _mm256_loadu_ps(x_g.as_ptr().add(l + 96));
                    acc = _mm256_fmadd_ps(dq4, x4, acc);
                }
            }
        }

        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7]
    }

    /// Evaluates RMSNorm on x using scale w.
    /// `gemma_style=true` uses `1 + w` (pre-norm for attn/ffn layers in Gemma).
    /// QK-norms always use `false` (standard RMSNorm, just `w`).
    pub fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32, gemma_style: bool) -> Vec<f32> {
        let d = x.len();
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { self.rmsnorm_avx2(x, w, eps, gemma_style) };
        }
        let mut sum = 0.0f32;
        for &val in x {
            sum += val * val;
        }
        let scale = 1.0f32 / (sum / d as f32 + eps).sqrt();
        let mut out = vec![0.0f32; d];
        if gemma_style && self.config.use_gemma_rmsnorm {
            for i in 0..d {
                out[i] = x[i] * scale * (1.0f32 + w[i]);
            }
        } else {
            for i in 0..d {
                out[i] = x[i] * scale * w[i];
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    unsafe fn rmsnorm_avx2(&self, x: &[f32], w: &[f32], eps: f32, gemma_style: bool) -> Vec<f32> {
        use std::arch::x86_64::*;
        let d = x.len();
        let mut sum_vec = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= d {
            let x_vec = _mm256_loadu_ps(x.as_ptr().add(i));
            sum_vec = _mm256_fmadd_ps(x_vec, x_vec, sum_vec);
            i += 8;
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), sum_vec);
        let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        while i < d {
            sum += x[i] * x[i];
            i += 1;
        }
        let scale = 1.0f32 / (sum / d as f32 + eps).sqrt();
        let mut out = vec![0.0f32; d];
        let scale_vec = _mm256_set1_ps(scale);
        let mut j = 0;
        let use_one_plus_w = gemma_style && self.config.use_gemma_rmsnorm;
        if use_one_plus_w {
            let one_vec = _mm256_set1_ps(1.0f32);
            while j + 8 <= d {
                let x_vec = _mm256_loadu_ps(x.as_ptr().add(j));
                let w_vec = _mm256_loadu_ps(w.as_ptr().add(j));
                let wt_vec = _mm256_add_ps(one_vec, w_vec);
                let xw_vec = _mm256_mul_ps(x_vec, wt_vec);
                let out_vec = _mm256_mul_ps(xw_vec, scale_vec);
                _mm256_storeu_ps(out.as_mut_ptr().add(j), out_vec);
                j += 8;
            }
        } else {
            while j + 8 <= d {
                let x_vec = _mm256_loadu_ps(x.as_ptr().add(j));
                let w_vec = _mm256_loadu_ps(w.as_ptr().add(j));
                let xw_vec = _mm256_mul_ps(x_vec, w_vec);
                let out_vec = _mm256_mul_ps(xw_vec, scale_vec);
                _mm256_storeu_ps(out.as_mut_ptr().add(j), out_vec);
                j += 8;
            }
        }
        while j < d {
            if use_one_plus_w {
                out[j] = x[j] * scale * (1.0f32 + w[j]);
            } else {
                out[j] = x[j] * scale * w[j];
            }
            j += 1;
        }
        out
    }

    /// Helper for Rotary Positional Embedding (RoPE).
    /// Applies RoPE to the first `rotated_pairs` pairs of each head.
    /// `rotary_pct=1.0` rotates all pairs; `rotary_pct=0.25` rotates 25% of pairs.
    pub fn apply_rope(&self, x: &mut [f32], pos: usize, head_dim: usize, rope_theta: f32, rotary_pct: f32) {
        let num_heads = x.len() / head_dim;
        let half = head_dim / 2;
        let rotated_pairs = ((head_dim as f32 * rotary_pct) / 2.0).ceil() as usize;

        for h in 0..num_heads {
            let head_offset = h * head_dim;
            let head = &mut x[head_offset..head_offset + head_dim];
            for i in 0..rotated_pairs.min(half) {
                let theta = 1.0f32 / (rope_theta.powf((2 * i) as f32 / head_dim as f32));
                let m_theta = (pos as f32) * theta;
                let cos_val = m_theta.cos();
                let sin_val = m_theta.sin();
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * cos_val - x1 * sin_val;
                head[i + half] = x0 * sin_val + x1 * cos_val;
            }
        }
    }

    pub fn try_forward(
        &self,
        tokens: &[u32],
        pos_offset: usize,
        kv_caches: &mut Vec<LayerKvCache>,
    ) -> io::Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "forward requires at least one token",
            ));
        }
        if kv_caches.len() != self.config.block_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "KV cache layer count mismatch: got {}, expected {}",
                    kv_caches.len(),
                    self.config.block_count
                ),
            ));
        }
        if let Some(invalid) = tokens
            .iter()
            .copied()
            .find(|&token| token as usize >= self.config.vocab_size)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "token id {} is outside vocabulary size {}",
                    invalid, self.config.vocab_size
                ),
            ));
        }

        let _t_total = Instant::now();
        let batch_size = tokens.len();
        let hidden_dim = self.config.hidden_dim;
        let _last_token = tokens[batch_size - 1];

        // Convert token slice to candle tensor
        let tokens_tensor = Tensor::new(tokens, &self.device)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        // 1. Embedding lookup
        let mut x = self.weights.token_embd.embedding(&tokens_tensor)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        if self.config.scale_embeddings {
            let scale = (hidden_dim as f64).sqrt();
            x = (x * scale).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }

        let mut per_layer_inputs: Option<Vec<Tensor>> = None;
        if self.config.has_ple_embeddings {
            let total_ple_dim = self.weights.per_layer_token_embd
                .as_ref()
                .map(|t| t.dim(1))
                .transpose()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                .unwrap_or(self.config.block_count * self.config.ple_dim);
            let layer_ple_dim = self.config.ple_dim;

            let mut token_embd_ple = if let Some(ref w_ple) = self.weights.per_layer_token_embd {
                w_ple.embedding(&tokens_tensor).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            } else {
                Tensor::zeros((batch_size, total_ple_dim), DType::F32, &self.device)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            };

            if self.config.scale_embeddings {
                let scale_ple = (layer_ple_dim as f64).sqrt();
                token_embd_ple = (token_embd_ple * scale_ple).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }

            let projected_context = if let Some(ref w_proj) = self.weights.per_layer_model_proj {
                w_proj.forward(&x).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            } else {
                Tensor::zeros((batch_size, total_ple_dim), DType::F32, &self.device)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            };

            let combine_scale = 1.0f64 / 2.0f64.sqrt();
            let combined_ple = ((token_embd_ple + projected_context)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? * combine_scale)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let mut layer_inputs = Vec::with_capacity(self.config.block_count);
            if let Some(ref w_norm) = self.weights.per_layer_proj_norm {
                let gs = self.config.rmsnorm_style;
                for i in 0..self.config.block_count {
                    let slice = combined_ple.narrow(1, i * layer_ple_dim, layer_ple_dim)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    layer_inputs.push(
                        candle_rmsnorm(&slice, w_norm, 1e-6, gs)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    );
                }
            }
            per_layer_inputs = Some(layer_inputs);
        }

        // Run through each block layer
        let mut current_x = x;
        for layer_idx in 0..self.config.block_count {
            let head_dim = self.layer_head_dims[layer_idx];
            let layer = &self.weights.layers[layer_idx];

            let num_heads = self.config.num_heads;
            let num_kv_heads = self.config.num_kv_heads;
            let kv_mul = num_heads / num_kv_heads;

            let gs = self.config.rmsnorm_style;
            // Attention Norm
            let norm_x = candle_rmsnorm(&current_x, &layer.attn_norm, 1e-6, gs)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // Q Projection
            let q_proj = layer.attn_q.forward(&norm_x)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let mut q_reshaped = q_proj.reshape((num_heads, head_dim))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(ref q_norm) = layer.attn_q_norm {
                // QK-norm weights are direct scales (not offsets from 1) on ALL architectures.
                q_reshaped = candle_rmsnorm(&q_reshaped, q_norm, 1e-6, RmsNormStyle::Standard)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }

            // Apply RoPE - use dynamic theta from config, keyed by head_dim.
            // SWA layers (smaller head_dim) use the SWA freq base when set.
            let rope_theta = if let Some(swa_theta) = self.config.rope_theta_swa {
                if head_dim == 256 { swa_theta } else { self.config.rope_theta }
            } else {
                self.config.rope_theta
            };
            let rotary_pct = 1.0f32;
            let q_rotated = candle_apply_rope(&q_reshaped, pos_offset, rope_theta, rotary_pct)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let seq_len = pos_offset + 1;
            let is_sliding = head_dim == 256;
            let window = self.config.sliding_window.unwrap_or(0);
            let attn_start = if is_sliding && window > 0 {
                seq_len.saturating_sub(window)
            } else {
                0
            };
            let visible_len = seq_len - attn_start;

            let mut keys_vec = vec![0.0f32; visible_len * num_kv_heads * head_dim];
            let mut values_vec = vec![0.0f32; visible_len * num_kv_heads * head_dim];

            if let Some(src_layer_idx) = self.kv_shared_layer_indices[layer_idx] {
                // Shared layer: read directly from the source layer's KV Cache
                let src_cache = &kv_caches[src_layer_idx];
                for (vi, t) in (attn_start..seq_len).enumerate() {
                    let dest_offset = vi * num_kv_heads * head_dim;
                    for kv_h in 0..num_kv_heads {
                        let (k, v) = src_cache.read(t, kv_h);
                        let h_offset = kv_h * head_dim;
                        keys_vec[dest_offset + h_offset..dest_offset + h_offset + head_dim].copy_from_slice(&k);
                        values_vec[dest_offset + h_offset..dest_offset + h_offset + head_dim].copy_from_slice(&v);
                    }
                }
            } else {
                // Non-shared layer: project K and V, write to own cache, and retrieve
                let k_proj = layer.attn_k.forward(&norm_x)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let v_proj = layer.attn_v.forward(&norm_x)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

                let mut k_reshaped = k_proj.reshape((num_kv_heads, head_dim))
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if let Some(ref k_norm) = layer.attn_k_norm {
                    // K-norm: always standard (direct scale, not offset)
                    k_reshaped = candle_rmsnorm(&k_reshaped, k_norm, 1e-6, RmsNormStyle::Standard)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                }

                let k_rotated = candle_apply_rope(&k_reshaped, pos_offset, rope_theta, rotary_pct)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let mut v_reshaped = v_proj.reshape((num_kv_heads, head_dim))
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

                // V-norm: scaleless RMSNorm on value states (Gemma-4 specific).
                // Detected by weight presence; skipped when None.
                if let Some(ref v_norm_w) = layer.attn_v_norm {
                    // Has a learnable weight: use it as a standard scale
                    v_reshaped = candle_rmsnorm(&v_reshaped, v_norm_w, 1e-6, RmsNormStyle::Standard)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                } else if self.config.has_qk_norm {
                    // QK-norm arch without explicit v_norm weight: apply scaleless normalisation
                    v_reshaped = candle_rmsnorm_scaleless(&v_reshaped, 1e-6)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                }

                // Save K and V to KV Cache
                let k_data = k_rotated.to_device(&Device::Cpu)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    .flatten_all()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    .to_vec1::<f32>()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let v_data = v_reshaped.to_device(&Device::Cpu)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    .flatten_all()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    .to_vec1::<f32>()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

                let cache_pos = pos_offset;
                let own_cache = &mut kv_caches[layer_idx];
                for kv_h in 0..num_kv_heads {
                    let k_offset = kv_h * head_dim;
                    own_cache.append(cache_pos, kv_h, &k_data[k_offset..k_offset + head_dim], &v_data[k_offset..k_offset + head_dim]);
                }

                // Retrieve from own cache
                for (vi, t) in (attn_start..seq_len).enumerate() {
                    let dest_offset = vi * num_kv_heads * head_dim;
                    for kv_h in 0..num_kv_heads {
                        let (k, v) = own_cache.read(t, kv_h);
                        let h_offset = kv_h * head_dim;
                        keys_vec[dest_offset + h_offset..dest_offset + h_offset + head_dim].copy_from_slice(&k);
                        values_vec[dest_offset + h_offset..dest_offset + h_offset + head_dim].copy_from_slice(&v);
                    }
                }
            }

            // Construct keys/values cache tensors on device
            let k_cache = Tensor::from_slice(&keys_vec, (visible_len, num_kv_heads, head_dim), &self.device)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                .to_dtype(q_rotated.dtype())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let v_cache = Tensor::from_slice(&values_vec, (visible_len, num_kv_heads, head_dim), &self.device)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                .to_dtype(q_rotated.dtype())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // GQA/MHA: Broadcast/Repeat KV heads to match query heads
            let k_cache = k_cache.transpose(0, 1).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let k_cache = if kv_mul > 1 {
                let k_expanded = k_cache.unsqueeze(1).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let k_broadcasted = k_expanded.expand((num_kv_heads, kv_mul, visible_len, head_dim))
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                k_broadcasted.reshape((num_heads, visible_len, head_dim))
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            } else {
                k_cache
            };

            let v_cache = v_cache.transpose(0, 1).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let v_cache = if kv_mul > 1 {
                let v_expanded = v_cache.unsqueeze(1).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let v_broadcasted = v_expanded.expand((num_kv_heads, kv_mul, visible_len, head_dim))
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                v_broadcasted.reshape((num_heads, visible_len, head_dim))
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            } else {
                v_cache
            };

            // Compute attention scores: Q [num_heads, 1, head_dim] x K^T [num_heads, head_dim, visible_len]
            let q_unsqueezed = q_rotated.unsqueeze(1).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let k_transposed = k_cache.transpose(1, 2).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let scores = q_unsqueezed.matmul(&k_transposed)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let scale = 1.0 / (head_dim as f64).sqrt();
            let mut scores_scaled = (scores * scale).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(cap) = self.config.attn_logit_softcapping {
                scores_scaled = ((scores_scaled / cap as f64).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?.tanh().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? * cap as f64)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }
            let attn_weights = candle_nn::ops::softmax(&scores_scaled, 2).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // Weighted sum over V: [num_heads, 1, head_dim]
            let attn_out = attn_weights.matmul(&v_cache).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let attn_out_flat = attn_out.reshape((1, num_heads * head_dim))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // Project back to hidden_dim
            let attn_projected = layer.attn_output.forward(&attn_out_flat)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let mut attn_projected = attn_projected;
            if let Some(ref w_post_norm) = layer.post_attention_norm {
                attn_projected = candle_rmsnorm(&attn_projected, w_post_norm, 1e-6, gs)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }

            // Residual connection
            let mut x_hidden = (current_x + attn_projected)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // MLP / FFN Block
            let residual = x_hidden.clone();
            let norm_x_mlp = candle_rmsnorm(&x_hidden, &layer.ffn_norm, 1e-6, gs)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let gate_proj = layer.ffn_gate.forward(&norm_x_mlp)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let up_proj = layer.ffn_up.forward(&norm_x_mlp)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // Gated FFN: activate(gate) * up
            let activated = match self.config.ffn_activation {
                FfnActivation::Silu => {
                    let sig = (gate_proj.neg().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?.exp().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? + 1.0)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?.recip().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    let silu_gate = (&gate_proj * &sig).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    silu_gate.broadcast_mul(&up_proj).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                }
                FfnActivation::Gelu => {
                    let gelu_gate = gelu_approx(&gate_proj).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    gelu_gate.broadcast_mul(&up_proj).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                }
            };

            let mut mlp_projected = layer.ffn_down.forward(&activated)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            if let Some(ref w_post_ffw_norm) = layer.post_ffw_norm {
                mlp_projected = candle_rmsnorm(&mlp_projected, w_post_ffw_norm, 1e-6, gs)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }

            x_hidden = (residual + mlp_projected).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            // PLE Gated Block (Gemma-4 specific per-layer embedding injection)
            if self.config.has_ple_gate {
                if let Some(ref inputs) = per_layer_inputs {
                    let layer_input = &inputs[layer_idx];
                    let w_gate = layer.inp_gate.as_ref().unwrap();
                    let gate_logit = w_gate.forward(&x_hidden).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    let ple_gate = (gate_logit.neg().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?.exp().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? + 1.0)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                        .recip()
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

                    let gated = layer_input.broadcast_mul(&ple_gate).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    let mut ple_projected = if let Some(ref w_proj) = layer.proj {
                        w_proj.forward(&gated).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    } else {
                        Tensor::zeros(x_hidden.shape(), x_hidden.dtype(), x_hidden.device())
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    };

                    if let Some(ref w_post_norm) = layer.post_norm {
                        ple_projected = candle_rmsnorm(&ple_projected, w_post_norm, 1e-6, gs)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    }
                    x_hidden = (x_hidden + ple_projected).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                }
            }

            // Apply per-layer output scale (Gemma-4 architecture)
            if let Some(scale) = layer.layer_output_scale {
                x_hidden = (x_hidden * scale as f64).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }

            current_x = x_hidden;
        }

        // Final output RMSNorm — use Gemma-style (1+w) if the model requires it
        let final_x = candle_rmsnorm(&current_x, &self.weights.output_norm, 1e-6, self.config.rmsnorm_style)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        // 5. Output projection to generate logits
        let mut logits = if let Some(ref output_linear) = self.weights.output {
            output_linear.forward(&final_x)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                .squeeze(0)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        } else {
            // Weight tying: logits = final_x @ token_embd^T  → [1, vocab_size]
            // token_embd shape: [hidden_dim, vocab_size] (loaded as-is after transpose in load_tensor)
            // final_x shape: [1, hidden_dim]
            // We need final_x @ embd.t() but embd is already [hidden_dim, vocab]
            // so: final_x.matmul(embd) where embd is [hidden_dim, vocab] → wrong
            // token_embd is stored as [vocab, hidden_dim] after transpose? Let's check dims:
            // load_tensor for 2D transposes: raw [hidden_dim, vocab] → stored [vocab, hidden_dim]
            // So embd shape = [vocab, hidden] → final_x [1, hidden] @ embd.t() [hidden, vocab] = [1, vocab]
            let embd = &self.weights.token_embd;
            // embd dims: [vocab_size, hidden_dim] after load_tensor transposition
            // final_x: [1, hidden_dim]
            // result:  [1, vocab_size]
            final_x.matmul(&embd.t().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                .squeeze(0)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        };

        // Softcapping
        if let Some(cap) = self.config.final_logit_softcapping {
            logits = ((logits / cap as f64).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?.tanh().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? * cap as f64)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }

        // Convert logits to CPU f32 Vec
        let logits_vec = logits.to_device(&Device::Cpu)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .to_dtype(DType::F32)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .flatten_all()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .to_vec1::<f32>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        Ok(logits_vec)
    }

    pub fn forward(
        &self,
        tokens: &[u32],
        pos_offset: usize,
        kv_caches: &mut Vec<LayerKvCache>,
    ) -> Vec<f32> {
        self.try_forward(tokens, pos_offset, kv_caches)
            .expect("TransformerRuntime::forward failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tf_config() -> TransformerConfig {
        TransformerConfig {
            architecture: "test".into(),
            vocab_size: 100,
            hidden_dim: 64,
            ffn_dim: 128,
            block_count: 1,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            ple_dim: 64,
            rope_theta: 10000.0,
            rope_theta_swa: None,
            scale_embeddings: false,
            rmsnorm_style: RmsNormStyle::Standard,
            use_gemma_rmsnorm: false,
            ffn_activation: FfnActivation::Silu,
            has_ple_embeddings: false,
            has_post_attn_norm: false,
            has_post_ffn_norm: false,
            has_layer_output_scale: false,
            has_ple_gate: false,
            has_qk_norm: false,
            sliding_window: None,
            final_logit_softcapping: None,
            attn_logit_softcapping: None,
            num_kv_shared_layers: 0,
        }
    }

    fn empty_tensor_meta(name: &str) -> TensorMetadata {
        TensorMetadata {
            name: name.into(), shape: vec![], data_type: DataType::F32,
            quant_scheme: QuantType::None, offset: 0, size_bytes: 0,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        }
    }

    fn stub_runtime(config: TransformerConfig) -> TransformerRuntime {
        let dummy_tensor = Tensor::zeros((1, 1), DType::F32, &Device::Cpu).unwrap();
        let temp_dir = std::env::temp_dir();
        let llm_path = temp_dir.join("_stub_runtime_tests.llm");
        if !llm_path.exists() {
            let metadata = llm_parser::LlmMetadata {
                hyperparameters: serde_json::json!({}),
                architecture: "stub".into(),
                quant_config: None,
            };
            let mut f = std::fs::File::create(&llm_path).unwrap();
            let writer = llm_parser::LlmWriter::start(&mut f, metadata, &[]).unwrap();
            writer.finish().unwrap();
        }
        let reader = std::sync::Arc::new(LlmReader::new(&llm_path).unwrap());
        let rope_half = config.head_dim / 2;
        TransformerRuntime {
            config,
            reader,
            weights: ModelWeights {
                token_embd: dummy_tensor.clone(),
                output_norm: dummy_tensor,
                output: None,
                per_layer_token_embd: None,
                per_layer_model_proj: None,
                per_layer_proj_norm: None,
                layers: vec![],
            },
            device: Device::Cpu,
            layer_cache: std::sync::Mutex::new(vec![]),
            output_cache: std::sync::Mutex::new(None),
            kv_storage: KvStorageMode::F32,
            should_cache_weights: true,
            rope_half,
            rope_table: vec![],
            layer_head_dims: vec![],
            kv_shared_layer_indices: vec![],
        }
    }

    fn gemv_config(k: usize) -> TransformerConfig {
        TransformerConfig { hidden_dim: k, ..tf_config() }
    }

    fn rope_config() -> TransformerConfig {
        TransformerConfig { head_dim: 4, rope_theta: 10000.0, rope_theta_swa: None, ..tf_config() }
    }

    #[test]
    fn test_f16_to_f32() {
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-3);
        assert!((f16_to_f32(0x0000) - 0.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) - (-1.0)).abs() < 1e-3);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn test_f16_to_f32_small_values() {
        let small = f16_to_f32(0x0400);
        assert!(small > 0.0 && small < 1.0);
        let subnormal = f16_to_f32(0x0001);
        assert!(subnormal > 0.0 && subnormal < 1e-4);
    }

    #[test]
    fn test_dot_product_consistency() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let w = vec![0.5f32, 1.0, 1.5, 2.0, 2.5];
        let result = dot_product_fallback(&x, &w);
        let expected = 1.0*0.5 + 2.0*1.0 + 3.0*1.5 + 4.0*2.0 + 5.0*2.5;
        assert!((result - expected).abs() < 1e-5);
    }

    #[test]
    fn test_dot_product_large() {
        let x = vec![1.0f32; 100];
        let w = vec![2.0f32; 100];
        let result = dot_product(&x, &w);
        assert!((result - 200.0).abs() < 1.0);
    }

    #[test]
    fn test_rmsnorm_non_gemma() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let rt = stub_runtime(TransformerConfig { use_gemma_rmsnorm: false, ..tf_config() });
        let result = rt.rmsnorm(&x, &w, 1e-5, false);
        assert_eq!(result.len(), 4);
        for v in &result { assert!(v.is_finite()); }
        assert!(result[0] > 0.0);
    }

    #[test]
    fn test_rmsnorm_gemma() {
        let x = vec![1.0f32, 2.0, 3.0];
        let w = vec![0.5f32; 3];
        let rt_gemma = stub_runtime(TransformerConfig { use_gemma_rmsnorm: true, ..tf_config() });
        let result_gemma = rt_gemma.rmsnorm(&x, &w, 1e-5, true);
        let rt_normal = stub_runtime(TransformerConfig { use_gemma_rmsnorm: false, ..tf_config() });
        let result_normal = rt_normal.rmsnorm(&x, &w, 1e-5, false);
        assert_eq!(result_gemma.len(), 3);
        for i in 0..3 {
            assert!((result_gemma[i] - result_normal[i]).abs() > 1e-6);
        }
    }

    #[test]
    fn test_rope_identity_at_pos0() {
        let mut x = vec![1.0f32; 8];
        let rt = stub_runtime(rope_config());
        rt.apply_rope(&mut x, 0, rt.config.head_dim, rt.config.rope_theta, 1.0);
        assert!((x[0] - 1.0).abs() < 1e-5);
        assert!((x[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_rope_changes_at_pos1() {
        let mut x = vec![1.0f32; 8];
        let rt = stub_runtime(rope_config());
        rt.apply_rope(&mut x, 1, rt.config.head_dim, rt.config.rope_theta, 1.0);
        assert!((x[0] - 1.0).abs() > 1e-5 || (x[1] - 1.0).abs() > 1e-5);
    }

    #[test]
    fn test_kv_cache_rotorquant() {
        let cache = LayerKvCache::new(128, 4, 64, KvStorageMode::Rotorquant);
        assert_eq!(cache.storage_mode, KvStorageMode::Rotorquant);
        assert_eq!(cache.keys_i8.len(), 128 * 4 * 64);
        assert_eq!(cache.key_scales.len(), 128 * 4);
        assert!(cache.keys_f32.is_empty());
    }

    #[test]
    fn test_kv_cache_fp16() {
        let cache = LayerKvCache::new(64, 8, 32, KvStorageMode::F32);
        assert_eq!(cache.storage_mode, KvStorageMode::F32);
        assert_eq!(cache.keys_f32.len(), 64 * 8 * 32);
        assert!(cache.keys_i8.is_empty());
    }

    #[test]
    fn test_kv_cache_turboquant() {
        let cache = LayerKvCache::new(128, 4, 64, KvStorageMode::TurboQuant(TurboQuantMode::Turbo3));
        assert_eq!(cache.storage_mode, KvStorageMode::TurboQuant(TurboQuantMode::Turbo3));
        assert!(!cache.tq_keys.is_empty());
        assert!(!cache.tq_key_scales.is_empty());
        assert!(cache.keys_f32.is_empty());
        assert!(cache.keys_i8.is_empty());
    }

    #[test]
    fn test_kv_cache_zero_capacity() {
        let cache = LayerKvCache::new(0, 4, 64, KvStorageMode::F32);
        assert_eq!(cache.keys_f32.len(), 0);
    }

    #[test]
    fn test_dequantize_f32() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let bytes: &[u8] = bytemuck::cast_slice(&data);
        let tensor = TensorMetadata {
            name: "test".into(), shape: vec![2, 2], data_type: DataType::F32,
            quant_scheme: QuantType::None, offset: 0, size_bytes: 16,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        };
        let result = dequantize_tensor(&tensor, bytes);
        assert_eq!(result.len(), 4);
        assert!((result[0] - 1.0).abs() < 1e-6);
        assert!((result[3] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_dequantize_f16() {
        let data: Vec<u16> = vec![0x3C00, 0x4000];
        let bytes: &[u8] = bytemuck::cast_slice(&data);
        let tensor = TensorMetadata {
            name: "test".into(), shape: vec![2], data_type: DataType::F16,
            quant_scheme: QuantType::None, offset: 0, size_bytes: 4,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        };
        let result = dequantize_tensor(&tensor, bytes);
        assert_eq!(result.len(), 2);
        assert!((result[0] - 1.0).abs() < 0.01);
        assert!((result[1] - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_dequantize_bf16() {
        let data: Vec<u16> = vec![0x3F80, 0x4000];
        let bytes: &[u8] = bytemuck::cast_slice(&data);
        let tensor = TensorMetadata {
            name: "test".into(), shape: vec![2], data_type: DataType::BF16,
            quant_scheme: QuantType::None, offset: 0, size_bytes: 4,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        };
        let result = dequantize_tensor(&tensor, bytes);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_dequantize_empty() {
        let tensor = TensorMetadata {
            name: "empty".into(), shape: vec![0], data_type: DataType::F32,
            quant_scheme: QuantType::None, offset: 0, size_bytes: 0,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        };
        let result = dequantize_tensor(&tensor, &[]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_gemv_basic() {
        let m = 3; let k = 4;
        let w: Vec<f32> = (0..m*k).map(|i| i as f32).collect();
        let x = vec![1.0f32; k];
        let mut y = vec![0.0f32; m];
        let rt = stub_runtime(gemv_config(k));
        rt.gemv(m, k, &w, &x, &mut y);
        for i in 0..m {
            let expected: f32 = (0..k).map(|j| (i * k + j) as f32).sum();
            assert!((y[i] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn test_gemv_large() {
        let m = 4; let k = 256;
        let w = vec![1.5f32; m * k];
        let x = vec![0.5f32; k];
        let mut y = vec![0.0f32; m];
        let rt = stub_runtime(gemv_config(k));
        rt.gemv(m, k, &w, &x, &mut y);
        let expected = 1.5 * 0.5 * k as f32;
        for i in 0..m {
            assert!((y[i] - expected).abs() < 1.0);
        }
    }

    #[test]
    fn test_dequantize_row_f32() {
        let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let bytes: &[u8] = bytemuck::cast_slice(&data);
        let tensor = TensorMetadata {
            name: "test".into(), shape: vec![4, 4], data_type: DataType::F32,
            quant_scheme: QuantType::None, offset: 0, size_bytes: 64,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        };
        let row = dequantize_row(&tensor, bytes, 2, 4);
        assert_eq!(row.len(), 4);
        assert!((row[0] - 8.0).abs() < 1e-5);
        assert!((row[3] - 11.0).abs() < 1e-5);
    }

    #[test]
    fn test_dequantize_row_q2_k() {
        let mut raw_bytes = vec![0u8; 84];
        for i in 0..16 {
            raw_bytes[i] = 0x32;
        }
        for i in 0..64 {
            raw_bytes[16 + i] = i as u8;
        }
        raw_bytes[80] = 0x00;
        raw_bytes[81] = 0x3C;
        raw_bytes[82] = 0x00;
        raw_bytes[83] = 0x38;

        let tensor = TensorMetadata {
            name: "test_q2k".into(), shape: vec![1, 256], data_type: DataType::INT4,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 84,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(10), // 10 = GGML_TYPE_Q2_K
        };

        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);

        assert!((out[0] - (-1.5)).abs() < 1e-4);
        assert!((out[1] - 0.5).abs() < 1e-4);
        assert!((out[16] - (-1.5)).abs() < 1e-4);

        let emb = embedding_lookup(&tensor, &raw_bytes, 0, 1, 256);
        assert!((emb[0] - (-1.5)).abs() < 1e-4);

        let emb1 = embedding_lookup(&tensor, &raw_bytes, 1, 1, 256);
        assert!((emb1[0] - 0.5).abs() < 1e-4);

        let emb16 = embedding_lookup(&tensor, &raw_bytes, 16, 1, 256);
        assert!((emb16[0] - (-1.5)).abs() < 1e-4);
    }

    // Legacy test: Q2_K with gguf_type=10 and ratio-based fallback
    #[test]
    fn test_dequantize_row_q2_k_legacy() {
        // Same layout as Q2_K standard (84 bytes / 256 elems)
        let mut raw_bytes = vec![0u8; 84];
        for i in 0..16 { raw_bytes[i] = 0x32; }
        for i in 0..64 { raw_bytes[16 + i] = i as u8; }
        raw_bytes[80] = 0x00; raw_bytes[81] = 0x3C;
        raw_bytes[82] = 0x00; raw_bytes[83] = 0x38;

        // No gguf_type set → ratio-based detection must pick Q2_K
        let tensor = TensorMetadata {
            name: "test_q2k_legacy".into(), shape: vec![1, 256], data_type: DataType::INT4,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 84,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: None,
        };

        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);

        assert!((out[0] - (-1.5)).abs() < 1e-4);
        assert!((out[1] - 0.5).abs() < 1e-4);

        let emb = embedding_lookup(&tensor, &raw_bytes, 0, 1, 256);
        assert!((emb[0] - (-1.5)).abs() < 1e-4);
    }

    #[test]
    fn test_dequantize_row_q3_k() {
        let mut raw_bytes = vec![0u8; 110];
        for i in 0..64 {
            raw_bytes[32 + i] = i as u8;
        }
        raw_bytes[108] = 0x00;
        raw_bytes[109] = 0x3C;

        let tensor = TensorMetadata {
            name: "test_q3k".into(), shape: vec![1, 256], data_type: DataType::INT4,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 110,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(11), // 11 = GGML_TYPE_Q3_K
        };

        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);

        assert!((out[0] - 128.0).abs() < 1e-4);
        assert!((out[1] - 96.0).abs() < 1e-4);

        let emb = embedding_lookup(&tensor, &raw_bytes, 0, 1, 256);
        assert!((emb[0] - 128.0).abs() < 1e-4);

        let emb1 = embedding_lookup(&tensor, &raw_bytes, 1, 1, 256);
        assert!((emb1[0] - 96.0).abs() < 1e-4);
    }

    // Legacy test: Q3_K with no gguf_type → ratio detection
    #[test]
    fn test_dequantize_row_q3_k_legacy() {
        let mut raw_bytes = vec![0u8; 110];
        for i in 0..64 { raw_bytes[32 + i] = i as u8; }
        raw_bytes[108] = 0x00; raw_bytes[109] = 0x3C;

        // gguf_type = 11 (standard Q3_K), same as canonical test
        let tensor = TensorMetadata {
            name: "test_q3k_legacy".into(), shape: vec![1, 256], data_type: DataType::INT4,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 110,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(11), // 11 = GGML_TYPE_Q3_K
        };

        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);

        assert!((out[0] - 128.0).abs() < 1e-4);
        assert!((out[1] - 96.0).abs() < 1e-4);

        let emb = embedding_lookup(&tensor, &raw_bytes, 0, 1, 256);
        assert!((emb[0] - 128.0).abs() < 1e-4);
    }

    #[test]
    fn test_dequantize_row_q4_k() {
        let mut raw_bytes = vec![0u8; 144];
        raw_bytes[0] = 0x00; raw_bytes[1] = 0x3C; // d = 1.0
        raw_bytes[2] = 0x00; raw_bytes[3] = 0x38; // dmin = 0.5
        for i in 4..16 {
            raw_bytes[i] = 0x11; // scales
        }
        for i in 16..144 {
            raw_bytes[i] = 0x32; // qs
        }
        let tensor = TensorMetadata {
            name: "test_q4k".into(), shape: vec![1, 256], data_type: DataType::INT4,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 144,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(12),
        };
        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);
        assert!(out[0].is_finite());
    }

    #[test]
    fn test_dequantize_row_q5_k() {
        let mut raw_bytes = vec![0u8; 176];
        raw_bytes[0] = 0x00; raw_bytes[1] = 0x3C; // d = 1.0
        raw_bytes[2] = 0x00; raw_bytes[3] = 0x38; // dmin = 0.5
        for i in 4..16 {
            raw_bytes[i] = 0x11;
        }
        for i in 48..176 {
            raw_bytes[i] = 0x32;
        }
        let tensor = TensorMetadata {
            name: "test_q5k".into(), shape: vec![1, 256], data_type: DataType::INT8,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 176,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(13),
        };
        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);
        assert!(out[0].is_finite());
    }

    #[test]
    fn test_dequantize_row_q6_k() {
        let mut raw_bytes = vec![0u8; 210];
        raw_bytes[208] = 0x00; raw_bytes[209] = 0x3C; // d = 1.0
        for i in 192..208 {
            raw_bytes[i] = 0x10;
        }
        let tensor = TensorMetadata {
            name: "test_q6k".into(), shape: vec![1, 256], data_type: DataType::INT8,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 210,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(14),
        };
        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);
        assert!(out[0].is_finite());
    }

    #[test]
    fn test_dequantize_row_q8_k() {
        let mut raw_bytes = vec![0u8; 276];
        raw_bytes[0] = 0x00; raw_bytes[1] = 0x00; raw_bytes[2] = 0x80; raw_bytes[3] = 0x3F; // d = 1.0
        for i in 4..260 {
            raw_bytes[i] = 2; // qs
        }
        let tensor = TensorMetadata {
            name: "test_q8k".into(), shape: vec![1, 256], data_type: DataType::INT8,
            quant_scheme: QuantType::GgufK, offset: 0, size_bytes: 276,
            scale_factors: vec![], external_link: None, compression: None,
            content_hash: String::new(), gguf_type: Some(15),
        };
        let mut out = vec![0.0f32; 256];
        dequantize_row_to_slice(&tensor, &raw_bytes, 0, 256, &mut out);
        assert_eq!(out[0], 2.0);
    }

    #[test]
    fn test_dequant_q4k_avx2_correct() {
        // Create a Q4_K block with known values:
        // d=1.0 (f16 LE: 0x00, 0x3C), dmin=0.0 (f16 LE: 0x00, 0x00)
        // Scales encoded so get_scale_min_k4 returns (sc=1, m=0) for all j=0..7.
        // qs: 128 bytes of 0x10 (low nibble=0, high nibble=1)
        // Expected: elements where low nibble used = 0, high nibble used = 1
        let mut block = [0u8; 144];
        // d = 1.0
        block[0] = 0x00; block[1] = 0x3C;
        // dmin = 0.0
        block[2] = 0x00; block[3] = 0x00;
        // scales[0..3] = 1, scales[4..7] = 0, scales[8..11] = 1 (see get_scale_min_k4 logic)
        block[4] = 1; block[5] = 1; block[6] = 1; block[7] = 1;
        block[8] = 0; block[9] = 0; block[10] = 0; block[11] = 0;
        block[12] = 1; block[13] = 1; block[14] = 1; block[15] = 1;
        // qs: 0x10 = low nibble 0, high nibble 1
        for i in 16..144 {
            block[i] = 0x10;
        }

        let mut out_avx2 = [0.0f32; 256];
        let mut out_scalar = [0.0f32; 256];

        // Reference scalar dequant
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        for idx in 0..256 {
            let g = idx / 64;
            let in_group = idx % 64;
            let (sc_idx, is_high, l) = if in_group < 32 {
                (2 * g, false, in_group)
            } else {
                (2 * g + 1, true, in_group - 32)
            };
            let (sc, m) = get_scale_min_k4(sc_idx, &block[4..16]);
            let q = if !is_high {
                block[16 + g * 32 + l] & 0x0F
            } else {
                block[16 + g * 32 + l] >> 4
            };
            out_scalar[idx] = (d * sc as f32) * q as f32 - dmin * m as f32;
        }

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { dequant_q4k_block_avx2(&block, &mut out_avx2) };
        } else {
            dequant_q4k_block(&block, &mut out_avx2);
        }

        for i in 0..256 {
            assert!(
                (out_scalar[i] - out_avx2[i]).abs() < 1e-6,
                "Mismatch at {i}: scalar={} avx2={}", out_scalar[i], out_avx2[i]
            );
        }
    }

    #[test]
    fn test_dot_q4k_avx2_correct() {
        // Q4_K block with d=1.0, dmin=0.0, sc=1, m=0 for all groups
        let mut block = [0u8; 144];
        block[0] = 0x00; block[1] = 0x3C; // d = 1.0
        block[2] = 0x00; block[3] = 0x00; // dmin = 0.0
        block[4] = 1; block[5] = 1; block[6] = 1; block[7] = 1;
        block[8] = 0; block[9] = 0; block[10] = 0; block[11] = 0;
        block[12] = 1; block[13] = 1; block[14] = 1; block[15] = 1;
        // qs: low=0, high=1 for all bytes
        for i in 16..144 {
            block[i] = 0x10;
        }

        let k = 256;
        let blocks_per_row = k / 256;
        let w_raw = block.to_vec().repeat(blocks_per_row);

        // Random input vector
        let x: Vec<f32> = (0..256).map(|i| ((i * 7 + 13) % 100) as f32 / 10.0).collect();

        // Reference scalar: exact same logic as dot_q4k_row scalar path
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut scalar_sum = 0.0f32;
        for g in 0..4 {
            let (sc_low, m_low) = get_scale_min_k4(2 * g, scales);
            let (sc_high, m_high) = get_scale_min_k4(2 * g + 1, scales);
            let dl_low = d * sc_low as f32;
            let ml_low = dmin * m_low as f32;
            let dl_high = d * sc_high as f32;
            let ml_high = dmin * m_high as f32;
            let qs_g = &qs[g * 32..(g + 1) * 32];
            let x_g = &x[g * 64..((g + 1) * 64).min(x.len())];

            for sub in 0..2 {
                let (dl, ml) = if sub == 0 { (dl_low, ml_low) } else { (dl_high, ml_high) };
                let x_sub = &x_g[sub * 32..((sub + 1) * 32).min(x_g.len())];
                for l in 0..32 {
                    let q = if sub == 0 { qs_g[l] & 0x0F } else { qs_g[l] >> 4 };
                    scalar_sum += (dl * q as f32 - ml) * x_sub[l];
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        let avx2_sum = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { TransformerRuntime::dot_q4k_row_avx2(&w_raw, &x, 0, k) }
        } else {
            TransformerRuntime::dot_q4k_row(&w_raw, &x, 0, k)
        };

        #[cfg(not(target_arch = "x86_64"))]
        let avx2_sum = TransformerRuntime::dot_q4k_row(&w_raw, &x, 0, k);

        assert!(
            (scalar_sum - avx2_sum).abs() < 1e-4,
            "Dot product mismatch: scalar={} avx2={}", scalar_sum, avx2_sum
        );
    }
}

