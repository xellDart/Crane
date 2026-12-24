//! Page student: a ViT backbone (prefix tokens, learned position table) followed by a 2x2
//! merge, a few mixer blocks and a small output head. One L2-normalised vector per
//! (2*patch)^2 pixel cell. CUDA only: bf16 GEMMs, flash attention, f32 residual stream.
//!
//! Weights come from a safetensors file with f32 tensors (layer scales already folded
//! into `proj` / `fc2`) plus a `config.json`.

use crate::utils::page_orient::{turn_rgb, PageOrient, Turn};
use crate::fused_ops::{self as fo, lt::{lt_linear, LtWeight}};
use candle_core::{DType, Device, Result, Tensor};
use std::collections::HashMap;
use std::sync::Mutex;

struct Block {
    ln1: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
    qkv: (LtWeight, Tensor),
    proj: (LtWeight, Tensor),
    fc1: (LtWeight, Tensor),
    fc2: (LtWeight, Tensor),
}

/// A decoded page, resized for the model: RGB bytes, height, width.
pub struct Page {
    pub rgb: Vec<u8>,
    pub h: usize,
    pub w: usize,
    /// The turn applied to put the page upright, when auto-orient is on and it was needed.
    pub turn: Option<Turn>,
}

impl Drop for Page {
    fn drop(&mut self) {
        // Page buffers are several MB: recycle them instead of faulting in new ones.
        crate::utils::bufpool::give(std::mem::take(&mut self.rgb));
    }
}

pub struct PageStudent {
    dev: Device,
    blocks: Vec<Block>,
    mix: Vec<Block>,
    embed: LtWeight,
    zero_bias: Tensor,
    pos: Vec<f32>,
    pos_side: usize,
    pre: Tensor,
    norm: (Tensor, Tensor),
    merge: (LtWeight, Tensor),
    onorm: (Tensor, Tensor),
    out: (LtWeight, Tensor),
    mean: Tensor,
    std: Tensor,
    dim: usize,
    heads: usize,
    mix_dim: usize,
    mix_heads: usize,
    patch: usize,
    max_pixels: usize,
    min_pixels: usize,
    grid: Mutex<HashMap<(usize, usize), Tensor>>,
    uploader: Mutex<fo::Uploader>,
    orient: Option<(PageOrient, f32)>,
}

/// JPEG data goes through `utils::jpeg`, which reproduces libjpeg-turbo (and so Pillow) bit for
/// bit. `None`: not a JPEG, or a stream that decoder leaves to the generic one.
fn decode_jpeg(bytes: &[u8]) -> Option<(Vec<u8>, usize, usize)> {
    if bytes.len() < 3 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut rgb = crate::utils::bufpool::take(0);
    match crate::utils::jpeg::decode_rgb_into(bytes, &mut rgb) {
        Ok(Some((w, h))) => Some((rgb, h, w)),
        // Unsupported or damaged: let the generic decoder decide.
        Ok(None) | Err(_) => None,
    }
}

/// Head size the attention runs at. FlashAttention has kernels for 64 and 96 and, in the copy
/// vendored here, 80: heads of 65..79 are widened to 80 (`CRANE_STUDENT_PAD_HEADS=0` leaves
/// them on the 96 kernel). Same output bit for bit, about 13 % less attention time.
fn padded_head(hd: usize) -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| cfg!(feature = "flash-attn") && std::env::var("CRANE_STUDENT_PAD_HEADS").map(|v| v != "0").unwrap_or(true));
    if on && (65..80).contains(&hd) { 80 } else { hd }
}

#[cfg(feature = "flash-attn")]
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
    fo::attention::flash_attention_3d_scaled(q, k, v, scale)
}

#[cfg(not(feature = "flash-attn"))]
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, _scale: f32) -> Result<Tensor> {
    fo::attention::scaled_dot_product_attention_3d(q, k, v)
}

fn epilogue_level() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var("CRANE_STUDENT_EPILOGUE").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

impl PageStudent {
    pub fn load(dir: &str, dev: &Device) -> Result<Self> {
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/config.json"))?)
            .map_err(|e| candle_core::Error::Msg(format!("config.json: {e}")))?;
        let n = |k: &str| cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| candle_core::Error::Msg(format!("config.json: missing {k}")));
        let t = candle_core::safetensors::load(format!("{dir}/model.safetensors"), &Device::Cpu)?;
        let get = |k: &str| t.get(k).cloned().ok_or_else(|| candle_core::Error::Msg(format!("missing tensor {k}")));
        let half = |k: &str| get(k)?.to_dtype(DType::BF16)?.to_device(dev)?.contiguous();
        let lin = |k: &str| -> Result<(LtWeight, Tensor)> { Ok((LtWeight::new(&half(&format!("{k}.weight"))?, false)?.searched(), half(&format!("{k}.bias"))?)) };
        let ln = |k: &str| -> Result<(Tensor, Tensor)> { Ok((half(&format!("{k}.weight"))?, half(&format!("{k}.bias"))?)) };
        // Heads whose size has no attention kernel of its own (72 here: the nearest is 96) are
        // widened with zero weights to the next multiple of 16, so q, k and v come out of the
        // GEMM already in the layout of a tighter kernel and `proj` reads it back. Zeros add
        // nothing to a dot product: same function, no extra pass.
        let block = |p: String, heads: usize| -> Result<Block> {
            let (mut qkv, mut proj) = (lin(&format!("{p}.qkv"))?, lin(&format!("{p}.proj"))?);
            let (out, dim) = proj.0.w.dims2()?;
            let (hd, hp) = (out / heads, padded_head(out / heads));
            if hp != hd {
                let z = |shape: &[usize]| Tensor::zeros(shape, DType::BF16, dev);
                let w = Tensor::cat(&[qkv.0.w.reshape((3 * heads, hd, dim))?, z(&[3 * heads, hp - hd, dim])?], 1)?.reshape((3 * heads * hp, dim))?;
                let b = Tensor::cat(&[qkv.1.reshape((3 * heads, hd))?, z(&[3 * heads, hp - hd])?], 1)?.flatten_all()?.contiguous()?;
                let pw = Tensor::cat(&[proj.0.w.reshape((out, heads, hd))?, z(&[out, heads, hp - hd])?], 2)?.reshape((out, heads * hp))?;
                qkv = (LtWeight::new(&w, false)?.searched(), b);
                proj = (LtWeight::new(&pw, false)?.searched(), proj.1);
            }
            Ok(Block {
                ln1: ln(&format!("{p}.norm1"))?, ln2: ln(&format!("{p}.norm2"))?, qkv,
                proj, fc1: lin(&format!("{p}.fc1"))?, fc2: lin(&format!("{p}.fc2"))?,
            })
        };
        fo::ensure_mempool_cached(dev);
        let dim = n("dim")?;
        let (heads, mix_heads) = (n("heads")?, n("mix_heads")?);
        let blocks = (0..n("depth")?).map(|i| block(format!("blocks.{i}"), heads)).collect::<Result<Vec<_>>>()?;
        let mix = (0..n("mix_depth")?).map(|i| block(format!("mix.{i}"), mix_heads)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dev: dev.clone(),
            blocks, mix,
            embed: LtWeight::new(&half("embed.weight")?, false)?.searched(),
            zero_bias: Tensor::zeros(dim, DType::BF16, dev)?,
            pos: get("pos")?.flatten_all()?.to_vec1::<f32>()?,
            pos_side: n("pos_side")?,
            pre: get("pre")?.to_dtype(DType::F32)?.to_device(dev)?,
            norm: ln("norm")?, merge: lin("merge")?, onorm: ln("onorm")?,
            out: (LtWeight::new(&half("out.weight")?, false)?.searched(), get("out.bias")?.to_dtype(DType::F32)?.to_device(dev)?),
            mean: get("mean")?.to_dtype(DType::F32)?.to_device(dev)?, std: get("std")?.to_dtype(DType::F32)?.to_device(dev)?,
            dim, heads: n("heads")?, mix_dim: n("mix_dim")?, mix_heads: n("mix_heads")?, patch: n("patch")?,
            max_pixels: n("max_pixels")?, min_pixels: n("min_pixels")?,
            grid: Mutex::new(HashMap::new()), uploader: Mutex::new(fo::Uploader::default()),
            orient: None,
        })
    }

    /// Turn sideways and upside-down pages upright before encoding them, when the detector is
    /// at least `min_confidence` sure (0..1). `None` (the default) encodes pages as they come.
    pub fn set_auto_orient(&mut self, min_confidence: Option<f32>) {
        self.orient = min_confidence.map(|c| (PageOrient::new(), c));
    }

    /// Target (height, width): multiples of 2*patch inside the pixel budget.
    pub fn target_size(&self, h: usize, w: usize) -> (usize, usize) {
        let f = 2 * self.patch;
        let (mut h, mut w) = (h, w);
        if h < f { w = w * f / h.max(1); h = f; }
        if w < f { h = h * f / w.max(1); w = f; }
        let (mut a, mut b) = ((h + f / 2) / f * f, (w + f / 2) / f * f);
        let p = a * b;
        if p > self.max_pixels {
            let s = (p as f64 / self.max_pixels as f64).sqrt();
            a = (((h as f64 / s / f as f64) as usize).max(1)) * f;
            b = (((w as f64 / s / f as f64) as usize).max(1)) * f;
        } else if p < self.min_pixels {
            let s = (self.min_pixels as f64 / p as f64).sqrt();
            a = (h as f64 * s / f as f64).ceil() as usize * f;
            b = (w as f64 * s / f as f64).ceil() as usize * f;
        }
        (a, b)
    }

    /// Decode and resize one image file (CPU).
    pub fn prepare(&self, path: &str) -> Result<Page> {
        self.prepare_bytes(&std::fs::read(path)?).map_err(|e| candle_core::Error::Msg(format!("{path}: {e}")))
    }

    /// Decode and resize one encoded image (CPU).
    pub fn prepare_bytes(&self, bytes: &[u8]) -> Result<Page> {
        let (mut raw, mut ih, mut iw) = match decode_jpeg(bytes) {
            Some(x) => x,
            None => {
                let img = image::load_from_memory(bytes).map_err(|e| candle_core::Error::Msg(format!("cannot decode image: {e}")))?.to_rgb8();
                let (ih, iw) = (img.height() as usize, img.width() as usize);
                (img.into_raw(), ih, iw)
            }
        };
        let mut turn = None;
        if let Some((net, min)) = &self.orient {
            let t = net.detect(&raw, ih, iw);
            if t.quarters != 0 && t.confidence >= *min {
                let mut turned = crate::utils::bufpool::take(0);
                (ih, iw) = turn_rgb(&raw, ih, iw, t.quarters, &mut turned);
                crate::utils::bufpool::give(std::mem::replace(&mut raw, turned));
                turn = Some(t);
            }
        }
        let (h, w) = self.target_size(ih, iw);
        // Same pixels as the Pillow resize the model was trained with.
        let rgb = if (h, w) == (ih, iw) {
            raw
        } else {
            let mut out = crate::utils::bufpool::take(0);
            crate::utils::resample::resize_bicubic_rgb_into(&raw, iw, ih, w, h, 1, &mut out);
            crate::utils::bufpool::give(raw);
            out
        };
        if let Ok(p) = std::env::var("CRANE_DUMP_RGB") {
            std::fs::write(p, &rgb)?;
        }
        Ok(Page { rgb, h, w, turn })
    }

    /// Position rows for a (gh, gw) patch grid in 2x2-window order, f32 on the device.
    fn positions(&self, gh: usize, gw: usize) -> Result<Tensor> {
        if let Some(p) = self.grid.lock().unwrap().get(&(gh, gw)) {
            return Ok(p.clone());
        }
        let (d, s, m) = (self.dim, self.pos_side, gh.max(gw));
        let step = if m > 1 { (s - 1) as f32 / (m - 1) as f32 } else { 0.0 };
        let mut v = vec![0f32; gh * gw * d];
        let at = |y: usize, x: usize| &self.pos[(y * s + x) * d..(y * s + x + 1) * d];
        for row in 0..gh * gw {
            let (win, inn) = (row / 4, row % 4);
            let (y, x) = (win / (gw / 2) * 2 + inn / 2, win % (gw / 2) * 2 + inn % 2);
            let (fy, fx) = (y as f32 * step, x as f32 * step);
            let (y0, x0) = ((fy.floor() as usize).min(s - 1), (fx.floor() as usize).min(s - 1));
            let (y1, x1) = ((y0 + 1).min(s - 1), (x0 + 1).min(s - 1));
            let (wy, wx) = (fy - y0 as f32, fx - x0 as f32);
            let (a, b, c, e) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            let o = &mut v[row * d..(row + 1) * d];
            for i in 0..d {
                o[i] = (a[i] * (1.0 - wx) + b[i] * wx) * (1.0 - wy) + (c[i] * (1.0 - wx) + e[i] * wx) * wy;
            }
        }
        let p = Tensor::from_vec(v, (gh * gw, d), &self.dev)?;
        let mut g = self.grid.lock().unwrap();
        if g.len() >= 64 { g.clear(); }
        g.insert((gh, gw), p.clone());
        Ok(p)
    }

    /// Pre-norm transformer blocks over an f32 residual `res` (updated in place); returns
    /// the pending (fc2 output, fc2 bias) that the next norm must add.
    fn run(&self, blocks: &[Block], res: &Tensor, heads: usize) -> Result<Option<(Tensor, Tensor)>> {
        let (n, d) = res.dims2()?;
        // `hp`: head size on the wire (see `padded_head`); the softmax scale stays the model's.
        let (hd, hp) = (d / heads, blocks.first().map_or(Ok(d / heads), |b| b.qkv.0.w.dim(0).map(|o| o / (3 * heads)))?);
        let scale = 1.0 / (hd as f32).sqrt();
        let hd = hp;
        let cos = Tensor::ones((n, hd / 2), DType::F32, &self.dev)?;
        let sin = Tensor::zeros((n, hd / 2), DType::F32, &self.dev)?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        // `CRANE_STUDENT_EPILOGUE`: 0 = bias and GELU in glue kernels. 1 (default) = qkv bias inside
        // the GEMM, so q/k/v are views of its output (no split pass; exact). 2 = also fc1 bias +
        // cuBLASLt GELU inside the GEMM: faster, but that GELU is the tanh approximation, not the
        // model's exact one.
        let ep = epilogue_level();
        for b in blocks {
            let x = fo::vis_add_ln(res, pending.as_ref().map(|(a, b)| (a, b)), &b.ln1.0, &b.ln1.1, 1e-6)?;
            let (q, k, v) = if ep >= 1 {
                let qkv = fo::lt::lt_linear_bias(&x, &b.qkv.0, &b.qkv.1, false)?.reshape((n, 3, heads, hd))?;
                let part = |i: usize| qkv.narrow(1, i, 1)?.squeeze(1);
                (part(0)?, part(1)?, part(2)?)
            } else {
                let qkv = lt_linear(&x, &b.qkv.0)?;
                fo::vis_qkv_rope(&qkv, &b.qkv.1, &cos, &sin, heads, hd)?
            };
            let a = fo::kprof(|| format!("attention d{d}"), &self.dev, || attention(&q, &k, &v, scale)?.contiguous())?.reshape((n, heads * hd))?;
            let a = lt_linear(&a, &b.proj.0)?;
            let x = fo::vis_add_ln(res, Some((&a, &b.proj.1)), &b.ln2.0, &b.ln2.1, 1e-6)?;
            let m = if ep >= 2 {
                fo::lt::lt_linear_bias(&x, &b.fc1.0, &b.fc1.1, true)?
            } else {
                let m = lt_linear(&x, &b.fc1.0)?;
                fo::vis_bias_gelu(&m, &b.fc1.1, false)?;
                m
            };
            pending = Some((lt_linear(&m, &b.fc2.0)?, b.fc2.1.clone()));
        }
        Ok(pending)
    }

    /// One page -> (cells, out) f32, L2-normalised, cells in raster order.
    pub fn encode(&self, page: &Page) -> Result<Tensor> {
        let (gh, gw) = (page.h / self.patch, page.w / self.patch);
        if page.h % (2 * self.patch) != 0 || page.w % (2 * self.patch) != 0 {
            candle_core::bail!("page size {}x{} is not a multiple of {}", page.h, page.w, 2 * self.patch);
        }
        let n = gh * gw;
        let img = self.uploader.lock().unwrap().upload_u8(&page.rgb, (page.h, page.w, 3), &self.dev)?;
        let px = fo::vis_patchify(&img, &self.mean, &self.std, self.patch, 2, 1)?;
        let h = lt_linear(&px, &self.embed)?;
        let x = fo::vis_embed_add(&h, &self.zero_bias, &self.positions(gh, gw)?)?;
        // Prefix tokens go last: attention does not care, and the patch rows keep offset 0.
        let res = Tensor::cat(&[&x, &self.pre], 0)?;
        let pending = self.run(&self.blocks, &res, self.heads)?;
        let x = fo::vis_add_ln(&res, pending.as_ref().map(|(a, b)| (a, b)), &self.norm.0, &self.norm.1, 1e-6)?;
        let x = x.narrow(0, 0, n)?.reshape((n / 4, 4 * self.dim))?;
        let m = lt_linear(&x, &self.merge.0)?;
        let res = fo::vis_embed_add(&m, &self.merge.1, &Tensor::zeros((n / 4, self.mix_dim), DType::F32, &self.dev)?)?;
        let pending = self.run(&self.mix, &res, self.mix_heads)?;
        let x = fo::vis_add_ln(&res, pending.as_ref().map(|(a, b)| (a, b)), &self.onorm.0, &self.onorm.1, 1e-5)?;
        let o = lt_linear(&x, &self.out.0)?.to_dtype(DType::F32)?.broadcast_add(&self.out.1)?;
        o.broadcast_div(&o.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-12)?)
    }

    /// Diagnostic: mean |cuBLASLt GELU epilogue - reference| on one fc1 call, for the exact (erf)
    /// and the tanh reference. Tells which formula the library uses.
    pub fn gelu_check(&self, page: &Page) -> Result<(f32, f32)> {
        let (gh, gw) = (page.h / self.patch, page.w / self.patch);
        let img = self.uploader.lock().unwrap().upload_u8(&page.rgb, (page.h, page.w, 3), &self.dev)?;
        let px = fo::vis_patchify(&img, &self.mean, &self.std, self.patch, 2, 1)?;
        let h = lt_linear(&px, &self.embed)?;
        let res = fo::vis_embed_add(&h, &self.zero_bias, &self.positions(gh, gw)?)?;
        let b = &self.blocks[0];
        let x = fo::vis_add_ln(&res, None, &b.ln2.0, &b.ln2.1, 1e-6)?;
        let ep = fo::lt::lt_linear_bias(&x, &b.fc1.0, &b.fc1.1, true)?.to_dtype(DType::F32)?;
        let diff = |tanh: bool| -> Result<f32> {
            let m = lt_linear(&x, &b.fc1.0)?;
            fo::vis_bias_gelu(&m, &b.fc1.1, tanh)?;
            // Mean over the negative tail, where the two formulas differ most and bf16 is fine-grained.
            let m = m.to_dtype(DType::F32)?;
            let tail = m.lt(-0.005f32)?.to_dtype(DType::F32)?;
            ((&m - &ep)?.abs()? * &tail)?.sum_all()?.to_scalar::<f32>().and_then(|s| Ok(s / tail.sum_all()?.to_scalar::<f32>()?.max(1.0)))
        };
        Ok((diff(false)?, diff(true)?))
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// Width of the output vectors.
    pub fn out_dims(&self) -> usize {
        self.out.1.elem_count()
    }
}
