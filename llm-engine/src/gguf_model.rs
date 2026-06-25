use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{Device, Tensor, DType};
use candle_nn::Module;
use std::io::Read;
use std::io;

use crate::backend::ModelBackend;

/// A universal GGUF model backend.
/// Dispatches to the right architecture implementation based on GGUF metadata.
pub enum GgufModel {
    Llama(Box<candle_transformers::models::quantized_llama::ModelWeights>),
    Phi(Box<candle_transformers::models::quantized_phi::ModelWeights>),
    Phi3(Box<candle_transformers::models::quantized_phi3::ModelWeights>),
    Qwen2(Box<candle_transformers::models::quantized_qwen2::ModelWeights>),
    Gemma4(Box<Gemma4Model>),
}

/// Metadata helpers for GGUF
fn meta_str(md: &gguf_file::Content, key: &str) -> Option<String> {
    Some(md.metadata.get(key)?.to_string().ok()?.clone())
}
fn meta_u(md: &gguf_file::Content, key: &str) -> Option<usize> {
    Some(md.metadata.get(key)?.to_u32().ok()? as usize)
}
fn meta_f(md: &gguf_file::Content, key: &str) -> Option<f32> {
    md.metadata.get(key)?.to_f32().ok()
}

impl GgufModel {
    pub fn from_gguf<R: Read + io::Seek>(
        reader: &mut R,
        device: &Device,
    ) -> io::Result<Self> {
        let content = gguf_file::Content::read(reader)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let arch = meta_str(&content, "general.architecture").unwrap_or_default();
        match arch.as_str() {
            "llama" => {
                let m = candle_transformers::models::quantized_llama::ModelWeights::from_gguf(content, reader, device)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                Ok(Self::Llama(Box::new(m)))
            }
            "phi2" | "phi" => {
                let m = candle_transformers::models::quantized_phi::ModelWeights::from_gguf(content, reader, device)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                Ok(Self::Phi(Box::new(m)))
            }
            "phi3" | "phi3small" => {
                let m = candle_transformers::models::quantized_phi3::ModelWeights::from_gguf(false, content, reader, device)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                Ok(Self::Phi3(Box::new(m)))
            }
            "qwen2" => {
                let m = candle_transformers::models::quantized_qwen2::ModelWeights::from_gguf(content, reader, device)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                Ok(Self::Qwen2(Box::new(m)))
            }
            "gemma4" | "gemma" | "gemma2" | "gemma3" => {
                let m = Gemma4Model::from_gguf(content, reader, device)?;
                Ok(Self::Gemma4(Box::new(m)))
            }
            other => Err(io::Error::new(io::ErrorKind::Unsupported,
                format!("unsupported GGUF architecture: {other}"))),
        }
    }
}

impl ModelBackend for GgufModel {
    fn forward(&mut self, tokens: &[u32], _pos_offset: usize) -> io::Result<Vec<f32>> {
        let device = Device::Cpu;
        let t = Tensor::new(tokens, &device)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let logits = match self {
            Self::Llama(m) => m.forward(&t, _pos_offset),
            Self::Phi(m) => m.forward(&t, _pos_offset),
            Self::Phi3(m) => m.forward(&t, _pos_offset),
            Self::Qwen2(m) => m.forward(&t, _pos_offset),
            Self::Gemma4(m) => m.forward(tokens, _pos_offset),
        }.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        logits.to_device(&Device::Cpu)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .to_vec1::<f32>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn vocab_size(&self) -> usize {
        // These models have private tok_embeddings; introspect via metadata from GGUF header.
        // For now return a large enough default; callers should use metadata.
        65536
    }

    fn hidden_dim(&self) -> usize {
        match self {
            Self::Gemma4(m) => m.hidden_dim(),
            _ => 4096,
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Llama(_) => "llama (gguf)",
            Self::Phi(_) => "phi (gguf)",
            Self::Phi3(_) => "phi3 (gguf)",
            Self::Qwen2(_) => "qwen2 (gguf)",
            Self::Gemma4(_) => "gemma4 (gguf)",
        }
    }
}

// ─── Gemma-4 GGUF model (not in candle 0.8.4) ──────────────────────────

struct Gemma4Layer {
    attn_norm: candle_nn::RmsNorm,
    attn_q: QMatMul,
    attn_k: QMatMul,
    attn_v: QMatMul,
    attn_o: QMatMul,
    attn_q_norm: Option<Tensor>,
    attn_k_norm: Option<Tensor>,
    attn_v_norm: Option<Tensor>,
    ffn_norm: candle_nn::RmsNorm,
    ffn_gate: QMatMul,
    ffn_up: QMatMul,
    ffn_down: QMatMul,
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    post_attn_norm: Option<Tensor>,
    post_ffn_norm: Option<Tensor>,
    layer_output_scale: Option<f32>,
    cos: Tensor,
    sin: Tensor,
    kv_cache: Option<(Tensor, Tensor)>,
}

pub struct Gemma4Model {
    tok_embeddings: Tensor,
    output_norm: candle_nn::RmsNorm,
    output: Option<QMatMul>,
    layers: Vec<Gemma4Layer>,
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    block_count: usize,
    hidden_dim: usize,
    model_vocab_size: usize,
    attn_softcap: Option<f32>,
    final_logit_softcap: Option<f32>,
    has_ple: bool,
    ple_dim: usize,
    per_layer_token_embd: Option<Tensor>,
    per_layer_model_proj: Option<QMatMul>,
    per_layer_proj_norm: Option<Tensor>,
    neg_inf: Tensor,
}

fn qt<R: Read + io::Seek>(ct: &gguf_file::Content, r: &mut R, n: &str, d: &Device) -> io::Result<QTensor> {
    ct.tensor(r, n, d).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
fn dt<R: Read + io::Seek>(ct: &gguf_file::Content, r: &mut R, n: &str, d: &Device) -> io::Result<Tensor> {
    qt(ct, r, n, d)?.dequantize(d).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
fn qm<R: Read + io::Seek>(ct: &gguf_file::Content, r: &mut R, n: &str, d: &Device) -> io::Result<QMatMul> {
    QMatMul::from_qtensor(qt(ct, r, n, d)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
fn dt_opt<R: Read + io::Seek>(ct: &gguf_file::Content, r: &mut R, n: &str, d: &Device) -> Option<Tensor> {
    dt(ct, r, n, d).ok()
}

impl Gemma4Model {
    pub fn from_gguf<R: Read + io::Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> io::Result<Self> {
        let n_head = meta_u(&ct, "gemma.attention.head_count")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "gemma.attention.head_count"))?;
        let n_kv_head = meta_u(&ct, "gemma.attention.head_count_kv")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "gemma.attention.head_count_kv"))?;
        let block_count = meta_u(&ct, "gemma.block_count")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "gemma.block_count"))?;
        let hidden_dim = meta_u(&ct, "gemma.embedding_length")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "gemma.embedding_length"))?;
        let head_dim = meta_u(&ct, "gemma.rope.dimension_count")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "gemma.rope.dimension_count"))?;
        let rms_norm_eps = meta_f(&ct, "gemma.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f64;
        let rope_freq_base = meta_f(&ct, "gemma.rope.freq_base").unwrap_or(10000.0);
        let attn_softcap = meta_f(&ct, "gemma.attention.softcap");
        let final_logit_softcap = meta_f(&ct, "gemma.final_logit_softcap");
        let ple_dim = meta_u(&ct, "gemma.ple.dim").unwrap_or(0);
        let has_ple = ple_dim > 0;

        let tok_emb = dt(&ct, reader, "token_embd.weight", device)?;
        let model_vocab_size = tok_emb.dim(0)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let output_norm = norm_from_qt(qt(&ct, reader, "output_norm.weight", device)?, rms_norm_eps);

        let output = qt(&ct, reader, "output.weight", device).ok()
            .map(|t| QMatMul::from_qtensor(t)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
            .transpose()?;

        let pte = dt_opt(&ct, reader, "per_layer_token_embd.weight", device);
        let pmp = qt(&ct, reader, "per_layer_model_proj.weight", device).ok()
            .map(|t| QMatMul::from_qtensor(t)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
            .transpose()?;
        let ppn = dt_opt(&ct, reader, "per_layer_proj_norm.weight", device);

        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mut layers = Vec::with_capacity(block_count);
        for i in 0..block_count {
            let p = format!("blk.{i}");
            let (cos, sin) = precompute_freqs(head_dim, rope_freq_base, device)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            layers.push(Gemma4Layer {
                attn_norm: norm_from_qt(qt(&ct, reader, &format!("{p}.attn_norm.weight"), device)?, rms_norm_eps),
                attn_q: qm(&ct, reader, &format!("{p}.attn_q.weight"), device)?,
                attn_k: qm(&ct, reader, &format!("{p}.attn_k.weight"), device)?,
                attn_v: qm(&ct, reader, &format!("{p}.attn_v.weight"), device)?,
                attn_o: qm(&ct, reader, &format!("{p}.attn_output.weight"), device)?,
                attn_q_norm: dt_opt(&ct, reader, &format!("{p}.attn_q_norm.weight"), device),
                attn_k_norm: dt_opt(&ct, reader, &format!("{p}.attn_k_norm.weight"), device),
                attn_v_norm: dt_opt(&ct, reader, &format!("{p}.attn_v_norm.weight"), device),
                ffn_norm: norm_from_qt(qt(&ct, reader, &format!("{p}.ffn_norm.weight"), device)?, rms_norm_eps),
                ffn_gate: qm(&ct, reader, &format!("{p}.ffn_gate.weight"), device)?,
                ffn_up: qm(&ct, reader, &format!("{p}.ffn_up.weight"), device)?,
                ffn_down: qm(&ct, reader, &format!("{p}.ffn_down.weight"), device)?,
                post_attn_norm: dt_opt(&ct, reader, &format!("{p}.post_attention_norm.weight"), device),
                post_ffn_norm: dt_opt(&ct, reader, &format!("{p}.post_ffw_norm.weight"), device),
                layer_output_scale: dt_opt(&ct, reader, &format!("{p}.layer_output_scale.weight"), device)
                    .and_then(|t| t.to_vec1::<f32>().ok()?.first().copied()),
                head_dim, n_head, n_kv_head, cos, sin, kv_cache: None,
            });
        }

        Ok(Self {
            tok_embeddings: tok_emb, output_norm, output, layers,
            head_dim, n_head, n_kv_head, block_count, hidden_dim, model_vocab_size,
            attn_softcap, final_logit_softcap,
            has_ple, ple_dim,
            per_layer_token_embd: pte, per_layer_model_proj: pmp, per_layer_proj_norm: ppn,
            neg_inf,
        })
    }

    pub fn vocab_size(&self) -> usize { self.model_vocab_size }
    pub fn hidden_dim(&self) -> usize { self.hidden_dim }

    pub fn forward(&mut self, tokens: &[u32], pos_offset: usize) -> candle_core::Result<Tensor> {
        let device = Device::Cpu;
        let b_sz = 1usize;
        let seq_len = tokens.len();
        let hd = self.hidden_dim;

        let t_tok = Tensor::new(tokens, &device)?;
        let mut x = self.tok_embeddings.embedding(&t_tok)?;
        x = (x * (hd as f64).sqrt())?;
        let mut x = x.reshape((b_sz, seq_len, hd))?;

        // PLE
        let mut ple: Vec<Tensor> = Vec::new();
        if self.has_ple && self.per_layer_token_embd.is_some() {
            let pte = self.per_layer_token_embd.as_ref().unwrap();
            let embd = pte.embedding(&t_tok)?;
            let proj = if let Some(ref p) = self.per_layer_model_proj {
                p.forward(&x)?
            } else {
                Tensor::zeros((b_sz, seq_len, self.ple_dim * self.block_count), DType::F32, &device)?
            };
            let combined = ((embd + proj.reshape((b_sz * seq_len, self.ple_dim * self.block_count))?)? * (1.0f64 / 2.0f64.sqrt()))?;
            if let Some(ref nw) = self.per_layer_proj_norm {
                for i in 0..self.block_count {
                    let sl = combined.narrow(1, i * self.ple_dim, self.ple_dim)?;
                    ple.push(rms_norm_simple(&sl, nw, 1e-6)?);
                }
            }
        }

        for i in 0..self.block_count {
            let layer = &mut self.layers[i];
            let mut res = x.clone();

            // PLE add (first layer only for simplicity)
            if i < ple.len() && self.ple_dim == hd {
                res = (res + ple[i].reshape((b_sz, seq_len, hd))?)?;
            }

            let nx = layer.attn_norm.forward(&res)?;
            let mut q = layer.attn_q.forward(&nx)?;
            let mut k = layer.attn_k.forward(&nx)?;
            let mut v = layer.attn_v.forward(&nx)?;

            let hl = layer.head_dim;
            q = q.reshape((b_sz, seq_len, self.n_head, hl))?.transpose(1, 2)?;
            k = k.reshape((b_sz, seq_len, self.n_kv_head, hl))?.transpose(1, 2)?;
            v = v.reshape((b_sz, seq_len, self.n_kv_head, hl))?.transpose(1, 2)?;

            // QK-norm
            if let Some(ref qn) = layer.attn_q_norm {
                q = rms_norm_simple(&q.flatten(0, 1)?, qn, 1e-6)?.reshape(q.shape())?;
            }
            if let Some(ref kn) = layer.attn_k_norm {
                k = rms_norm_simple(&k.flatten(0, 1)?, kn, 1e-6)?.reshape(k.shape())?;
            }

            // RoPE
            q = rope(&q, &layer.cos, &layer.sin, pos_offset)?;
            k = rope(&k, &layer.cos, &layer.sin, pos_offset)?;

            // v-norm
            if let Some(ref vn) = layer.attn_v_norm {
                v = rms_norm_simple(&v.flatten(0, 1)?, vn, 1e-6)?.reshape(v.shape())?;
            }

            // KV cache
            (k, v) = match &layer.kv_cache {
                None => (k, v),
                Some((kc, vc)) => {
                    (Tensor::cat(&[kc, &k], 2)?, Tensor::cat(&[vc, &v], 2)?)
                }
            };
            layer.kv_cache = Some((k.clone(), v.clone()));

            // MQA rep (simplified: just use k,v as-is; K and V are broadcast during matmul)
            // actual group_size = n_head / n_kv_head; handled by shape compatibility

            let tl = k.dim(2)?;
            let att = (q.matmul(&k.t()?)? / (hl as f64).sqrt())?;
            let att = if let Some(cap) = self.attn_softcap { (att.tanh()? * (cap as f64))? } else { att };
            let mask = make_mask(tl, seq_len, pos_offset, &device)?;
            let att = (att + mask)?;
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let mut o = att.matmul(&v.contiguous()?)?;
            o = o.transpose(1, 2)?.reshape((b_sz, seq_len, self.n_head * hl))?;
            o = layer.attn_o.forward(&o)?;
            if let Some(ref pan) = layer.post_attn_norm { o = (o * pan)?; }
            if let Some(s) = layer.layer_output_scale { o = (o * s as f64)?; }
            x = (x + o)?;

            // FFN
            let nx = layer.ffn_norm.forward(&x)?;
            let g = candle_nn::ops::silu(&layer.ffn_gate.forward(&nx)?)?;
            let u = layer.ffn_up.forward(&nx)?;
            let mut f = layer.ffn_down.forward(&(g * u)?)?;
            if let Some(ref pfn) = layer.post_ffn_norm { f = (f * pfn)?; }
            x = (x + f)?;
        }

        let x = self.output_norm.forward(&x)?;
        let last = x.narrow(1, seq_len - 1, 1)?.squeeze(1)?;
        let logits = match self.output {
            Some(ref o) => o.forward(&last)?,
            None => last.matmul(&self.tok_embeddings.t()?)?,
        };
        let logits = if let Some(cap) = self.final_logit_softcap {
            ((logits / cap as f64)?.tanh()? * cap as f64)?
        } else { logits };
        Ok(logits)
    }
}

fn norm_from_qt(qt: QTensor, eps: f64) -> candle_nn::RmsNorm {
    let w = qt.dequantize(&qt.device()).expect("dequant rms_norm weight");
    candle_nn::RmsNorm::new(w, eps)
}

fn rms_norm_simple(x: &Tensor, w: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let xs = x.sqr()?.mean_keepdim(1)?;
    let xs = (xs + eps)?.powf(-0.5)?;
    (x * xs)?.broadcast_mul(w)
}

fn precompute_freqs(head_dim: usize, theta: f32, device: &Device) -> candle_core::Result<(Tensor, Tensor)> {
    const MAX: usize = 131072;
    let freqs: Vec<f32> = (0..head_dim).step_by(2)
        .map(|i| 1.0 / theta.powf(i as f32 / head_dim as f32))
        .collect();
    let f = Tensor::from_vec(freqs, head_dim / 2, device)?;
    let idx = Tensor::arange(0u32, MAX as u32, device)?.to_dtype(DType::F32)?.reshape((MAX, 1))?;
    let t = idx.matmul(&f.reshape((1, head_dim / 2))?)?;
    Ok((t.cos()?, t.sin()?))
}

fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
    let (_b, _h, seq, d) = x.dims4()?;
    let h = d / 2;
    let c = cos.narrow(0, pos, seq)?;
    let s = sin.narrow(0, pos, seq)?;
    let x0 = x.narrow(3, 0, h)?;
    let x1 = x.narrow(3, h, h)?;
    let o0 = Tensor::sub(
        &x0.broadcast_mul(&c.reshape((1, 1, seq, h))?)?,
        &x1.broadcast_mul(&s.reshape((1, 1, seq, h))?)?,
    )?;
    let o1 = Tensor::add(
        &x0.broadcast_mul(&s.reshape((1, 1, seq, h))?)?,
        &x1.broadcast_mul(&c.reshape((1, 1, seq, h))?)?,
    )?;
    Tensor::cat(&[&o0, &o1], 3)
}

fn make_mask(total: usize, qlen: usize, pos: usize, device: &Device) -> candle_core::Result<Tensor> {
    let mut m = vec![0.0f32; total * qlen];
    for qi in 0..qlen {
        for ki in 0..total {
            if ki > pos + qi { m[qi * total + ki] = f32::NEG_INFINITY; }
        }
    }
    Tensor::from_slice(&m, (qlen, total), device)
}
