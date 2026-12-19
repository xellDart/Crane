//! Query reader: a ModernBERT encoder with a ColBERT-style head (linear projection,
//! L2 norm, learned per-token weights folded into the vectors). Reads the
//! sentence-transformers folder layout. One query at a time, no padding; f32 on any device.
//!
//! Output: one vector per non-special token, `w_i * normalize(P h_i)`. Score a page with
//! `sum_i max_j <q_i, p_j>`.

use candle_core::{DType, Device, Result, Tensor, D};
use tokenizers::Tokenizer;

struct Layer {
    attn_norm: Option<Tensor>,
    qkv: Tensor,
    attn_out: Tensor,
    mlp_norm: Tensor,
    mlp_in: Tensor,
    mlp_out: Tensor,
}

pub struct QueryReader {
    dev: Device,
    tok: Tokenizer,
    emb: Tensor,
    emb_norm: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    proj: Tensor,
    weight: Tensor,
    weight_bias: f32,
    cos: Tensor,
    sin: Tensor,
    heads: usize,
    inter: usize,
    global_every: usize,
    window: usize,
    eps: f64,
    special: Vec<u32>,
}

fn err<E: std::fmt::Display>(e: E) -> candle_core::Error {
    candle_core::Error::Msg(e.to_string())
}

impl QueryReader {
    /// `dims`: output width (a prefix of the projection, renormalised).
    pub fn load(dir: &str, dims: usize, dev: &Device) -> Result<Self> {
        let json = |p: &str| -> Result<serde_json::Value> { serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{p}"))?).map_err(err) };
        let cfg = json("config.json")?;
        let n = |k: &str| cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| err(format!("config.json: missing {k}")));
        let theta = cfg["rope_parameters"]["full_attention"]["rope_theta"].as_f64().or(cfg["global_rope_theta"].as_f64()).unwrap_or(160000.0);
        let head = json("3_ColNanoVDRWeighting/config.json")?;
        let special = head["special_token_ids"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()).unwrap_or_default();
        let load = |p: &str| candle_core::safetensors::load(format!("{dir}/{p}"), &Device::Cpu);
        let (body, dense, wh) = (load("model.safetensors")?, load("1_Dense/model.safetensors")?, load("3_ColNanoVDRWeighting/model.safetensors")?);
        let get = |m: &std::collections::HashMap<String, Tensor>, k: &str| m.get(k).cloned().ok_or_else(|| err(format!("missing tensor {k}")));
        let t = |k: &str| get(&body, k)?.to_dtype(DType::F32)?.to_device(dev);
        // Linear weights are stored transposed and contiguous: y = x @ w.
        let lin = |k: &str| t(k)?.t()?.contiguous();
        let (hidden, heads) = (n("hidden_size")?, n("num_attention_heads")?);
        let layers = (0..n("num_hidden_layers")?).map(|i| {
            Ok(Layer {
                attn_norm: t(&format!("layers.{i}.attn_norm.weight")).ok(),
                qkv: lin(&format!("layers.{i}.attn.Wqkv.weight"))?,
                attn_out: lin(&format!("layers.{i}.attn.Wo.weight"))?,
                mlp_norm: t(&format!("layers.{i}.mlp_norm.weight"))?,
                mlp_in: lin(&format!("layers.{i}.mlp.Wi.weight"))?,
                mlp_out: lin(&format!("layers.{i}.mlp.Wo.weight"))?,
            })
        }).collect::<Result<Vec<_>>>()?;
        let hd = hidden / heads;
        let max_len = 512usize;
        let inv: Vec<f32> = (0..hd).step_by(2).map(|i| 1f32 / theta.powf(i as f64 / hd as f64) as f32).collect();
        let freqs: Vec<f32> = (0..max_len).flat_map(|p| inv.iter().map(move |f| p as f32 * f)).collect();
        let freqs = Tensor::from_vec(freqs, (max_len, hd / 2), dev)?;
        let mut tok = Tokenizer::from_file(format!("{dir}/tokenizer.json")).map_err(err)?;
        tok.with_padding(None);
        Ok(Self {
            dev: dev.clone(),
            tok,
            emb: t("embeddings.tok_embeddings.weight")?,
            emb_norm: t("embeddings.norm.weight")?,
            layers,
            final_norm: t("final_norm.weight")?,
            proj: get(&dense, "linear.weight")?.narrow(0, 0, dims)?.to_dtype(DType::F32)?.t()?.contiguous()?.to_device(dev)?,
            weight: get(&wh, "weight_head.weight")?.to_dtype(DType::F32)?.t()?.contiguous()?.to_device(dev)?,
            weight_bias: get(&wh, "weight_head.bias")?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?[0],
            cos: freqs.cos()?, sin: freqs.sin()?,
            heads,
            inter: n("intermediate_size")?,
            global_every: n("global_attn_every_n_layers")?,
            window: n("local_attention")? / 2,
            eps: cfg["norm_eps"].as_f64().unwrap_or(1e-5),
            special,
        })
    }

    fn norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let c = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let var = c.sqr()?.mean_keepdim(D::Minus1)?;
        c.broadcast_div(&(var + self.eps)?.sqrt()?)?.broadcast_mul(w)
    }

    /// Token ids (with the tokenizer's special tokens) for a text.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, true).map_err(err)?.get_ids().to_vec())
    }

    /// (tokens without specials, dims) f32.
    pub fn encode(&self, text: &str) -> Result<Tensor> {
        self.encode_ids(&self.tokenize(text)?)
    }

    pub fn encode_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let n = ids.len();
        let (h, hd) = (self.heads, self.emb.dim(1)? / self.heads);
        let idt = Tensor::from_vec(ids.to_vec(), n, &self.dev)?;
        let mut x = self.norm(&self.emb.index_select(&idt, 0)?, &self.emb_norm)?;
        let (cos, sin) = (self.cos.narrow(0, 0, n)?.contiguous()?, self.sin.narrow(0, 0, n)?.contiguous()?);
        let local = if n > self.window + 1 {
            let m: Vec<f32> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| if i.abs_diff(j) > self.window { f32::NEG_INFINITY } else { 0.0 }).collect();
            Some(Tensor::from_vec(m, (1, 1, n, n), &self.dev)?)
        } else {
            None
        };
        let scale = (hd as f64).powf(-0.5);
        for (i, l) in self.layers.iter().enumerate() {
            let y = match &l.attn_norm { Some(w) => self.norm(&x, w)?, None => x.clone() };
            let qkv = y.matmul(&l.qkv)?.reshape((n, 3, h, hd))?.permute((1, 2, 0, 3))?;
            let part = |k: usize| qkv.narrow(0, k, 1)?.contiguous();
            let q = candle_nn::rotary_emb::rope(&part(0)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&part(1)?, &cos, &sin)?;
            let mut att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
            if let (Some(m), true) = (&local, i % self.global_every != 0) {
                att = att.broadcast_add(m)?;
            }
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let o = att.matmul(&part(2)?)?.squeeze(0)?.transpose(0, 1)?.contiguous()?.reshape((n, h * hd))?;
            x = (x + o.matmul(&l.attn_out)?)?;
            let m = self.norm(&x, &l.mlp_norm)?.matmul(&l.mlp_in)?;
            let m = (m.narrow(1, 0, self.inter)?.gelu_erf()? * m.narrow(1, self.inter, self.inter)?)?;
            x = (x + m.contiguous()?.matmul(&l.mlp_out)?)?;
        }
        let x = self.norm(&x, &self.final_norm)?;
        // Scoring tokens only: the special ones carry weight zero.
        let keep: Vec<u32> = (0..n as u32).filter(|&i| !self.special.contains(&ids[i as usize])).collect();
        if keep.is_empty() {
            return Tensor::zeros((0, self.proj.dim(1)?), DType::F32, &self.dev);
        }
        let x = x.index_select(&Tensor::from_vec(keep.clone(), keep.len(), &self.dev)?, 0)?;
        let v = x.matmul(&self.proj)?;
        let v = v.broadcast_div(&v.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-12)?)?;
        let w = candle_nn::ops::softmax(&(x.matmul(&self.weight)? + self.weight_bias as f64)?, 0)?;
        v.broadcast_mul(&w)
    }
}
