//! Fused CUDA decoder for the Qwen3.5 hybrid stack (bf16 weights, CUDA only).
//!
//! One merged, auto-tuned GEMM per projection group plus one glue kernel between GEMMs.
//! The residual stream is f32. With `fp8` the GEMMs run in E4M3 with a scale per token row
//! and per weight output channel (halves the decoder weights in VRAM).

use super::model::TextConfig;
use crate::fused_ops::{launch_kernel as launch, lt::{lt_linear, LtWeight}};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;

enum Mixer {
    Gdn { proj: LtWeight, conv: Tensor, a_log: Tensor, dt: Tensor, norm: Tensor, out: LtWeight },
    Attn { proj: LtWeight, q_norm: Tensor, k_norm: Tensor, out: LtWeight },
}

struct Layer {
    ln1: Tensor,
    ln2: Tensor,
    mixer: Mixer,
    gate_up: LtWeight,
    down: LtWeight,
}

pub struct FastDecoder {
    layers: Vec<Layer>,
    norm: Tensor,
    fp8: bool,
    causal: bool,
    h: usize,
    inter: usize,
    nk: usize,
    nv: usize,
    nh: usize,
    nkv: usize,
    eps: f32,
}

/// A GEMM input: values plus, in FP8, one scale per row.
struct Act(Tensor, Option<Tensor>);

impl FastDecoder {
    pub fn supported(cfg: &TextConfig, dev: &Device, dtype: DType) -> bool {
        dev.is_cuda() && dtype == DType::BF16 && cfg!(feature = "flash-attn")
            && cfg.attn_output_gate && cfg.head_dim == 256 && cfg.rope_dim() == 64
            && cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128
            && cfg.linear_num_value_heads == 32 && cfg.linear_conv_kernel_dim == 4
            && cfg.hidden_size <= 4096 && cfg.intermediate_size <= 12288
            && cfg.num_attention_heads * cfg.head_dim <= 4096
    }

    /// `vb` is prefixed to the text stack.
    pub fn new(cfg: &TextConfig, vb: VarBuilder, fp8: bool) -> Result<Self> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        let (nk, nv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let vb = vb.pp(format!("layers.{l}"));
            let mixer = if cfg.is_full_attention(l) {
                let a = vb.pp("self_attn");
                let m = Tensor::cat(&[
                    a.get((nh * 512, h), "q_proj.weight")?,
                    a.get((nkv * 256, h), "k_proj.weight")?,
                    a.get((nkv * 256, h), "v_proj.weight")?,
                ], 0)?;
                Mixer::Attn {
                    proj: LtWeight::new(&m, fp8)?,
                    q_norm: a.get(256, "q_norm.weight")?,
                    k_norm: a.get(256, "k_norm.weight")?,
                    out: LtWeight::new(&a.get((h, nh * 256), "o_proj.weight")?, fp8)?,
                }
            } else {
                let g = vb.pp("linear_attn");
                let c = (2 * nk + nv) * 128;
                let m = Tensor::cat(&[
                    g.get((c, h), "in_proj_qkv.weight")?,
                    g.get((nv * 128, h), "in_proj_z.weight")?,
                    g.get((nv, h), "in_proj_b.weight")?,
                    g.get((nv, h), "in_proj_a.weight")?,
                ], 0)?;
                Mixer::Gdn {
                    proj: LtWeight::new(&m, fp8)?,
                    conv: g.get((c, 1, 4), "conv1d.weight")?.reshape((c, 4))?,
                    a_log: g.get(nv, "A_log")?,
                    dt: g.get(nv, "dt_bias")?,
                    norm: g.get(128, "norm.weight")?,
                    out: LtWeight::new(&g.get((h, nv * 128), "out_proj.weight")?, fp8)?,
                }
            };
            let m = vb.pp("mlp");
            let gu = Tensor::cat(&[m.get((i, h), "gate_proj.weight")?, m.get((i, h), "up_proj.weight")?], 0)?;
            layers.push(Layer {
                ln1: vb.get(h, "input_layernorm.weight")?,
                ln2: vb.get(h, "post_attention_layernorm.weight")?,
                mixer,
                gate_up: LtWeight::new(&gu, fp8)?,
                down: LtWeight::new(&m.get((h, i), "down_proj.weight")?, fp8)?,
            });
        }
        Ok(Self {
            layers, norm: vb.get(h, "norm.weight")?, fp8, causal: cfg.is_causal,
            h, inter: i, nk, nv, nh, nkv, eps: cfg.rms_norm_eps as f32,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn act(&self, t: usize, d: usize, dev: &Device, fp8: bool) -> Result<Act> {
        // SAFETY: fully written by the kernel it is created for.
        unsafe {
            Ok(Act(
                Tensor::empty((t, d), if fp8 { DType::F8E4M3 } else { DType::BF16 }, dev)?,
                if fp8 { Some(Tensor::empty(t, DType::F32, dev)?) } else { None },
            ))
        }
    }

    /// `res += h` (scaled GEMM output) then RMSNorm into the next GEMM input.
    fn norm(&self, res: &Tensor, h: Option<(&Tensor, &Act, &LtWeight)>, w: &Tensor, fp8: bool) -> Result<Act> {
        let t = res.dim(0)?;
        let o = self.act(t, self.h, res.device(), fp8)?;
        let (m, rs, cs, fl) = match h {
            None => (w, res, res, 0),
            Some((m, x, l)) => match (&x.1, &l.scale) {
                (Some(r), Some(c)) => (m, r, c, 3),
                _ => (m, res, res, 1),
            },
        };
        let os = o.1.as_ref().unwrap_or(res);
        launch(if fp8 { "dec_norm_fp8" } else { "dec_norm_bf16" }, t, 512,
            &[res, m, rs, cs, w, &o.0, os], &[self.h as i32, fl], &[self.eps], &[])?;
        Ok(o)
    }

    /// `x`: (T, H). `cos`/`sin`: (T, 32) f32. Returns the final-normed hidden (T, H) bf16.
    pub fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (t, h) = x.dims2()?;
        let dev = x.device().clone();
        let tp = t.div_ceil(16) * 16; // FP8 GEMMs need rows % 16 == 0
        let res = x.to_dtype(DType::F32)?.pad_with_zeros(0, 0, tp - t)?;
        // The kernels update the residual in place: it must not alias the input.
        let res = if tp == t { res.copy()? } else { res.contiguous()? };
        let (cos, sin) = (cos.to_dtype(DType::F32)?.contiguous()?, sin.to_dtype(DType::F32)?.contiguous()?);
        let (nk, nv, nh, nkv) = (self.nk, self.nv, self.nh, self.nkv);
        let f = |n: &str| format!("{n}_{}", if self.fp8 { "fp8" } else { "bf16" });
        let e = |s: (usize, usize), d: DType| unsafe { Tensor::empty(s, d, &dev) };
        // GDN scratch is layer-independent: allocate once per page.
        let dots = e((tp * nk, 8), DType::F32)?;
        let (q, k, kq, v, be, ge, core) = (
            e((tp * nk, 128), DType::F32)?, e((tp * nk, 128), DType::F32)?, e((tp, nk), DType::F32)?,
            e((tp * nv, 128), DType::BF16)?, e((tp, nv), DType::F32)?, e((tp, nv), DType::F32)?,
            e((tp * nv, 128), DType::F32)?,
        );
        let mut prev: Option<(Tensor, Act, &LtWeight)> = None;
        for l in &self.layers {
            let x = self.norm(&res, prev.as_ref().map(|(a, b, c)| (a, b, *c)), &l.ln1, self.fp8)?;
            let sc = |a: &Act, w: &LtWeight| (a.1.clone().unwrap_or_else(|| res.clone()), w.scale.clone().unwrap_or_else(|| res.clone()));
            let (m, a, w) = match &l.mixer {
                Mixer::Gdn { proj, conv, a_log, dt, norm, out } => {
                    let m = lt_linear(&x.0, proj)?;
                    let (rs, cs) = sc(&x, proj);
                    let hs = [nk as i32, nv as i32];
                    launch(&f("dec_gdn_prep"), tp * nk, 128, &[&m, &rs, &cs, conv, a_log, dt, &q, &k, &kq, &v, &be, &ge], &hs, &[], &[])?;
                    launch("gdn_dots", tp * nk, 128, &[&q, &k, &dots], &[nk as i32], &[], &[])?;
                    launch("gdn_scan4_f32", nv * 4, 160, &[&q, &k, &dots, &v, &be, &ge, &core], &[tp as i32, nk as i32, nv as i32], &[], &[])?;
                    let o = self.act(tp, nv * 128, &dev, self.fp8)?;
                    launch(&f("dec_gdn_gate"), tp, 512, &[&core, &m, &rs, &cs, norm, &o.0, o.1.as_ref().unwrap_or(&res)], &hs, &[self.eps], &[])?;
                    (lt_linear(&o.0, out)?, o, out)
                }
                Mixer::Attn { proj, q_norm, k_norm, out } => {
                    let m = lt_linear(&x.0, proj)?;
                    let (rs, cs) = sc(&x, proj);
                    let (aq, ak, av) = (e((t * nh, 256), DType::BF16)?, e((t * nkv, 256), DType::BF16)?, e((t * nkv, 256), DType::BF16)?);
                    launch(&f("dec_attn_prep"), t * (nh + nkv), 256, &[&m, &rs, &cs, q_norm, k_norm, &cos, &sin, &aq, &ak, &av], &[nh as i32, nkv as i32], &[self.eps], &[])?;
                    let (aq, ak, av) = (aq.reshape((1, t, nh, 256))?, ak.reshape((1, t, nkv, 256))?, av.reshape((1, t, nkv, 256))?);
                    let a = crate::fused_ops::kprof(|| "flash decoder".into(), &dev, || {
                        crate::fused_ops::attention::scaled_dot_product_attention_bshd(&aq, &ak, &av, self.causal)?.contiguous()
                    })?;
                    let o = self.act(tp, nh * 256, &dev, self.fp8)?;
                    launch(&f("dec_attn_gate"), tp, 512, &[&a, &m, &rs, &cs, &o.0, o.1.as_ref().unwrap_or(&res)], &[nh as i32, nkv as i32, t as i32], &[], &[])?;
                    (lt_linear(&o.0, out)?, o, out)
                }
            };
            let x = self.norm(&res, Some((&m, &a, w)), &l.ln2, self.fp8)?;
            let m = lt_linear(&x.0, &l.gate_up)?;
            let (rs, cs) = sc(&x, &l.gate_up);
            let o = self.act(tp, self.inter, &dev, self.fp8)?;
            launch(&f("dec_silu"), tp, 512, &[&m, &rs, &cs, &o.0, o.1.as_ref().unwrap_or(&res)], &[self.inter as i32], &[], &[])?;
            prev = Some((lt_linear(&o.0, &l.down)?, o, &l.down));
        }
        let y = self.norm(&res, prev.as_ref().map(|(a, b, c)| (a, b, *c)), &self.norm, false)?;
        debug_assert_eq!(h, self.h);
        y.0.narrow(0, 0, t)
    }
}
