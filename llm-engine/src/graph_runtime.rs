use crate::model_config::{FfnAct, ModelConfig, PosEnc};
use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, Tensor};
use candle_nn::Module;
use std::io;
use std::io::Read;
use std::sync::Arc;

// ─── GELU ─────────────────────────────────────────────────────────────────

fn gelu(x: &Tensor) -> candle_core::Result<Tensor> {
    let x3 = (x * x * x)?;
    let inner = ((0.7978845608028654f64 * (x + (0.044715f64 * x3)?)?)?.tanh()? + 1.0f64)?;
    (x * inner)? * 0.5f64
}

// ─── Norm ─────────────────────────────────────────────────────────────────

enum Norm {
    RmsNorm(candle_nn::RmsNorm),
    LayerNorm(candle_nn::LayerNorm),
}

impl Norm {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Norm::RmsNorm(n) => n.forward(x),
            Norm::LayerNorm(n) => n.forward(x),
        }
    }
}

fn build_norm(w: &Tensor, eps: f64, cfg: &ModelConfig) -> Norm {
    if cfg.norm_is_rms {
        Norm::RmsNorm(candle_nn::RmsNorm::new(w.clone(), eps))
    } else {
        let bias = Tensor::zeros(w.shape(), w.dtype(), w.device()).expect("zeros");
        Norm::LayerNorm(candle_nn::LayerNorm::new(w.clone(), bias, eps))
    }
}

// ─── RoPE ─────────────────────────────────────────────────────────────────

struct RopeCache {
    cos: Tensor,
    sin: Tensor,
}

impl RopeCache {
    fn new(hd: usize, theta: f32, max: usize, dev: &Device) -> candle_core::Result<Arc<Self>> {
        let freqs: Vec<f32> = (0..hd).step_by(2)
            .map(|i| 1.0 / theta.powf(i as f32 / hd as f32))
            .collect();
        let f = Tensor::from_vec(freqs, hd / 2, dev)?;
        let idx = Tensor::arange(0u32, max as u32, dev)?
            .to_dtype(DType::F32)?.reshape((max, 1))?;
        let t = idx.matmul(&f.reshape((1, hd / 2))?)?;
        Ok(Arc::new(Self { cos: t.cos()?, sin: t.sin()? }))
    }

    fn apply(&self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        let (_b, _h, seq, d) = x.dims4()?;
        let h = d / 2;
        let c = self.cos.narrow(0, pos, seq)?;
        let s = self.sin.narrow(0, pos, seq)?;
        let x0 = x.narrow(3, 0, h)?;
        let x1 = x.narrow(3, h, h)?;
        let c_ = c.reshape((1, 1, seq, h))?;
        let s_ = s.reshape((1, 1, seq, h))?;
        let o0 = (x0.broadcast_mul(&c_)? - x1.broadcast_mul(&s_)?)?;
        let o1 = (x0.broadcast_mul(&s_)? + x1.broadcast_mul(&c_)?)?;
        Tensor::cat(&[&o0, &o1], 3)
    }
}

fn prefix(l: usize) -> String { format!("blk.{l}") }

// ─── Attention layer ──────────────────────────────────────────────────────

struct AttenLayer {
    q: QMatMul,
    k: QMatMul,
    v: QMatMul,
    o: QMatMul,
    q_norm: Option<Norm>,
    k_norm: Option<Norm>,
    v_norm: Option<Norm>,
    kv_cache: Option<(Tensor, Tensor)>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    softcap: Option<f32>,
    rope: Option<Arc<RopeCache>>,
}

impl AttenLayer {
    fn forward(&mut self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        let hl = self.head_dim;

        let mut q = self.q.forward(x)?;
        let mut k = self.k.forward(x)?;
        let mut v = self.v.forward(x)?;

        q = q.reshape((b, seq, self.n_head, hl))?.transpose(1, 2)?;
        k = k.reshape((b, seq, self.n_kv_head, hl))?.transpose(1, 2)?;
        v = v.reshape((b, seq, self.n_kv_head, hl))?.transpose(1, 2)?;

        if let Some(ref n) = self.q_norm {
            q = n.forward(&q.flatten(0, 1)?)?.reshape(q.shape())?;
        }
        if let Some(ref n) = self.k_norm {
            k = n.forward(&k.flatten(0, 1)?)?.reshape(k.shape())?;
        }
        if let Some(ref rope) = self.rope {
            q = rope.apply(&q, pos)?;
            k = rope.apply(&k, pos)?;
        }
        if let Some(ref n) = self.v_norm {
            v = n.forward(&v.flatten(0, 1)?)?.reshape(v.shape())?;
        }

        let (k, v) = match &self.kv_cache {
            None => (k, v),
            Some((kc, vc)) => (Tensor::cat(&[kc, &k], 2)?, Tensor::cat(&[vc, &v], 2)?),
        };
        self.kv_cache = Some((k.clone(), v.clone()));

        let tl = k.dim(2)?;
        let sc = (hl as f64).sqrt();
        let mut att = q.matmul(&k.t()?)?;
        att = (att / sc)?;
        if let Some(cap) = self.softcap {
            att = (att.tanh()? * (cap as f64))?;
        }

        let mask = make_causal_mask(tl, seq, pos)?;
        att = (att + mask)?;
        att = candle_nn::ops::softmax_last_dim(&att)?;

        let mut o = att.matmul(&v.contiguous()?)?;
        o = o.transpose(1, 2)?.reshape((b, seq, self.n_head * hl))?;
        self.o.forward(&o)
    }
}

// ─── FFN ──────────────────────────────────────────────────────────────────

struct FFnBlock {
    gate: Option<QMatMul>,
    up: QMatMul,
    down: QMatMul,
    act: FfnAct,
}

impl FFnBlock {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let up = self.up.forward(x)?;
        let hidden = match &self.gate {
            Some(g) => {
                let g = g.forward(x)?;
                match self.act {
                    FfnAct::Silu => (candle_nn::ops::silu(&g)? * up)?,
                    FfnAct::Gelu => (gelu(&g)? * up)?,
                    FfnAct::ReluSquared => {
                        let r = g.relu()?;
                        ((r * r)? * up)?
                    }
                }
            }
            None => match self.act {
                FfnAct::Silu => candle_nn::ops::silu(&up)?,
                FfnAct::Gelu => gelu(&up)?,
                FfnAct::ReluSquared => {
                    let r = up.relu()?;
                    (r * r)?
                }
            }
        };
        self.down.forward(&hidden)
    }
}

// ─── Mamba SSM placeholder ────────────────────────────────────────────────

struct MambaBlock {
    ssm_out: QMatMul,
}

impl MambaBlock {
    fn forward(&self, x: &Tensor, _pos: usize) -> candle_core::Result<Tensor> {
        self.ssm_out.forward(x)
    }
}

// ─── Layer enum ───────────────────────────────────────────────────────────

enum LayerKind {
    Atten(AttenLayer),
    FFN(FFnBlock),
    Mamba(MambaBlock),
}

pub struct GraphLayer {
    pre_norm: Option<Norm>,
    post_norm: Option<Tensor>,
    layer_scale: Option<f32>,
    kind: LayerKind,
}

impl GraphLayer {
    fn forward(&mut self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        let res = x.clone();
        let nx = match &self.pre_norm {
            Some(n) => n.forward(x)?,
            None => x.clone(),
        };
        let out = match &mut self.kind {
            LayerKind::Atten(l) => l.forward(&nx, pos)?,
            LayerKind::Mamba(l) => l.forward(&nx, pos)?,
            LayerKind::FFN(l) => l.forward(&nx)?,
        };
        let out = match (&self.post_norm, self.layer_scale) {
            (Some(pn), _) => (out * pn)?,
            (None, Some(ls)) => (out * (ls as f64))?,
            _ => out,
        };
        (res + out)
    }
}

// ─── GraphRuntime ─────────────────────────────────────────────────────────

pub struct GraphRuntime {
    pub config: ModelConfig,
    token_embd: Tensor,
    output_norm: Norm,
    output: Option<QMatMul>,
    pub layers: Vec<GraphLayer>,
}

fn load_qt<R: Read + io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> io::Result<QTensor> {
    ct.tensor(reader, name, device)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn load_qm<R: Read + io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> io::Result<QMatMul> {
    let qt = load_qt(ct, reader, name, device)?;
    QMatMul::from_qtensor(qt)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn load_dq<R: Read + io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> io::Result<Tensor> {
    let qt = load_qt(ct, reader, name, device)?;
    qt.dequantize(device)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn load_qt_opt<R: Read + io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    device: &Device,
) -> Option<QTensor> {
    load_qt(ct, reader, name, device).ok()
}

impl GraphRuntime {
    /// Build from GGUF Content by reading tensors lazily.
    pub fn build_from_gguf<R: Read + io::Seek>(
        ct: &gguf_file::Content,
        reader: &mut R,
        device: &Device,
        config: ModelConfig,
    ) -> io::Result<Self> {
        let token_embd = load_dq(ct, reader, "token_embd.weight", device)?;
        let onw = load_dq(ct, reader, "output_norm.weight", device)?;
        let output_norm = build_norm(&onw, config.rms_norm_eps, &config);
        let output = load_qt_opt(ct, reader, "output.weight", device)
            .map(|qt| QMatMul::from_qtensor(qt)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
            .transpose()?;

        let rope = if config.position_encoding == PosEnc::RoPE {
            Some(RopeCache::new(
                config.rope_dimension_count, config.rope_freq_base,
                config.context_length, device,
            ).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?)
        } else { None };

        let mut layers = Vec::with_capacity(config.block_count);
        for i in 0..config.block_count {
            let p = prefix(i);
            let pnw = load_dq(ct, reader, &format!("{p}.attn_norm.weight"), device).ok()
                .or_else(|| load_dq(ct, reader, &format!("{p}.input_norm.weight"), device).ok());
            let pre_norm = pnw.map(|w| build_norm(&w, config.rms_norm_eps, &config));

            let pon = load_dq(ct, reader, &format!("{p}.post_attention_norm.weight"), device).ok();
            let ls = load_dq(ct, reader, &format!("{p}.layer_output_scale.weight"), device).ok()
                .and_then(|t| t.to_vec1::<f32>().ok()?.first().copied());

            let has_q = load_qt_opt(ct, reader, &format!("{p}.attn_q.weight"), device).is_some();
            let has_ssm = load_qt_opt(ct, reader, &format!("{p}.ssm_conv1d.weight"), device).is_some();

            let kind: LayerKind = if has_ssm {
                LayerKind::Mamba(MambaBlock {
                    ssm_out: load_qm(ct, reader, &format!("{p}.ssm_out.weight"), device)?,
                })
            } else if has_q {
                LayerKind::Atten(AttenLayer {
                    q: load_qm(ct, reader, &format!("{p}.attn_q.weight"), device)?,
                    k: load_qm(ct, reader, &format!("{p}.attn_k.weight"), device)?,
                    v: load_qm(ct, reader, &format!("{p}.attn_v.weight"), device)?,
                    o: load_qm(ct, reader, &format!("{p}.attn_output.weight"), device)?,
                    q_norm: load_dq(ct, reader, &format!("{p}.attn_q_norm.weight"), device).ok()
                        .map(|w| build_norm(&w, config.rms_norm_eps, &config)),
                    k_norm: load_dq(ct, reader, &format!("{p}.attn_k_norm.weight"), device).ok()
                        .map(|w| build_norm(&w, config.rms_norm_eps, &config)),
                    v_norm: load_dq(ct, reader, &format!("{p}.attn_v_norm.weight"), device).ok()
                        .map(|w| build_norm(&w, config.rms_norm_eps, &config)),
                    kv_cache: None,
                    n_head: config.head_count,
                    n_kv_head: config.head_count_kv,
                    head_dim: config.rope_dimension_count,
                    softcap: config.attn_logit_softcap,
                    rope: rope.clone(),
                })
            } else {
                return Err(io::Error::new(io::ErrorKind::InvalidData,
                    format!("layer {i}: no attn_q or ssm_conv1d found")));
            };

            layers.push(GraphLayer { pre_norm, post_norm: pon, layer_scale: ls, kind });
        }

        Ok(Self { config, token_embd, output_norm, output, layers })
    }

    pub fn forward(&mut self, tokens: &[u32], pos_offset: usize) -> candle_core::Result<Tensor> {
        let device = Device::Cpu;
        let b_sz = 1usize; let seq_len = tokens.len(); let hd = self.config.embedding_length;

        let t_tok = Tensor::new(tokens, &device)?;
        let mut x = self.token_embd.embedding(&t_tok)?;
        if self.config.scale_embeddings { x = (x * (hd as f64).sqrt())?; }
        let mut x = x.reshape((b_sz, seq_len, hd))?;

        for i in 0..self.config.block_count {
            x = self.layers[i].forward(&x, pos_offset)?;
        }

        let x = self.output_norm.forward(&x)?;
        let last = x.narrow(1, seq_len - 1, 1)?.squeeze(1)?;
        let logits = match self.output {
            Some(ref o) => o.forward(&last)?,
            None => last.matmul(&self.token_embd.t()?)?,
        };
        if let Some(cap) = self.config.final_logit_softcap {
            ((logits / cap as f64)?.tanh()? * cap as f64)
        } else { Ok(logits) }
    }

    pub fn reset_kv_cache(&mut self) {
        for layer in &mut self.layers {
            if let LayerKind::Atten(ref mut a) = layer.kind {
                a.kv_cache = None;
            }
        }
    }
}

fn make_causal_mask(total: usize, qlen: usize, pos: usize) -> candle_core::Result<Tensor> {
    let device = Device::Cpu;
    let mut m = vec![0.0f32; total * qlen];
    for qi in 0..qlen {
        for ki in 0..total {
            if ki > pos + qi { m[qi * total + ki] = f32::NEG_INFINITY; }
        }
    }
    Tensor::from_slice(&m, (qlen, total), &device)
}
