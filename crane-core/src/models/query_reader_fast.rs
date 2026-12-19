//! CPU fast path for the query reader (x86-64 with AVX2 + FMA).
//!
//! Same model and weights as `query_reader`, written against raw f32 buffers. Activations
//! are kept feature-major, `a[feature][token]` with tokens padded to a multiple of 8, so
//! every kernel vectorises across the tokens of the (short) query:
//!  - a linear layer streams each weight row once and updates all tokens with FMAs;
//!  - norms, rotary, GeGLU and attention are element-wise or axpy loops over token lanes.
//! Linear layers and attention heads run on a private spinning pool (`utils::spin_pool`):
//! a query has ~110 parallel regions of ~0.2 ms, too short for sleeping workers.

use crate::utils::spin_pool::SpinPool;
use std::arch::x86_64::*;
use tokenizers::Tokenizer;

/// A read-only buffer aligned to 2 MB and (on Linux) advised to use huge pages: a query
/// walks every weight once, and with 4 KB pages that is ~100k TLB misses.
struct Buf<T> {
    ptr: *mut T,
    len: usize,
    layout: std::alloc::Layout,
}
unsafe impl<T: Sync> Sync for Buf<T> {}
unsafe impl<T: Send> Send for Buf<T> {}

impl<T: Copy> Buf<T> {
    fn new(src: &[T]) -> Self {
        const HUGE: usize = 2 << 20;
        let bytes = std::mem::size_of_val(src).max(1).div_ceil(HUGE) * HUGE;
        let layout = std::alloc::Layout::from_size_align(bytes, HUGE).expect("layout");
        // SAFETY: non-zero size; the copy stays inside the allocation.
        unsafe {
            let ptr = std::alloc::alloc(layout) as *mut T;
            if ptr.is_null() { std::alloc::handle_alloc_error(layout); }
            #[cfg(target_os = "linux")]
            if std::env::var("CRANE_READER_HUGE").map(|v| v != "0").unwrap_or(true) {
                libc::madvise(ptr as *mut libc::c_void, bytes, libc::MADV_HUGEPAGE);
            }
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
            Self { ptr, len: src.len(), layout }
        }
    }
}
impl<T> std::ops::Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `len` initialised elements, never mutated after `new`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl<T> Drop for Buf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { std::alloc::dealloc(self.ptr as *mut u8, self.layout) }
    }
}

/// A linear weight, [out][in] row-major. `Half` stores IEEE f16 (half the memory traffic;
/// widened exactly to f32 chunk by chunk, but the weights themselves are rounded).
enum Weight {
    Full(Buf<f32>),
    Half(Buf<u16>),
}

impl Weight {
    fn new(w: Vec<f32>, half: bool) -> Self {
        if half { Weight::Half(Buf::new(&w.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect::<Vec<_>>())) } else { Weight::Full(Buf::new(&w)) }
    }
    fn len(&self) -> usize {
        match self { Weight::Full(w) => w.len(), Weight::Half(w) => w.len() }
    }
}

struct Layer {
    attn_norm: Option<Vec<f32>>,
    qkv: Weight,
    attn_out: Weight,
    mlp_norm: Vec<f32>,
    mlp_in: Weight,
    mlp_out: Weight,
}

/// Nanoseconds spent in linear layers, attention and everything else (profiling aid).
pub static PROF: [std::sync::atomic::AtomicU64; 3] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

pub struct FastReader {
    tok: Tokenizer,
    emb: Vec<f32>,
    emb_norm: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    proj: Weight,
    /// Weight head (its bias shifts every logit equally, so the softmax ignores it).
    weight: Weight,
    /// cos/sin per position: [pos][hd/2]
    cos: Vec<f32>,
    sin: Vec<f32>,
    hidden: usize,
    heads: usize,
    inter: usize,
    dims: usize,
    global_every: usize,
    window: usize,
    eps: f32,
    special: Vec<u32>,
    pool: SpinPool,
    threads: usize,
    /// One query at a time (the pool runs one region at a time); buffers are reused.
    work: std::sync::Mutex<Work>,
}

#[derive(Default)]
struct Work {
    x: Vec<f32>,
    y: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    m: Vec<f32>,
    g: Vec<f32>,
    scratch: Vec<Vec<f32>>,
}

/// A raw pointer that tasks may share: every task writes a disjoint range.
#[derive(Clone, Copy)]
struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

const MAX_LEN: usize = 512;

fn err<E: std::fmt::Display>(e: E) -> candle_core::Error {
    candle_core::Error::Msg(e.to_string())
}

impl FastReader {
    pub fn supported() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
    }

    /// `dims`: output width. `threads`: 0 = `CRANE_READER_THREADS` or 8.
    pub fn load(dir: &str, dims: usize, threads: usize) -> candle_core::Result<Self> {
        use candle_core::{DType, Device};
        if !Self::supported() {
            candle_core::bail!("FastReader needs AVX2 + FMA");
        }
        let json = |p: &str| -> candle_core::Result<serde_json::Value> { serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{p}"))?).map_err(err) };
        let cfg = json("config.json")?;
        let n = |k: &str| cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| err(format!("config.json: missing {k}")));
        let theta = cfg["rope_parameters"]["full_attention"]["rope_theta"].as_f64().or(cfg["global_rope_theta"].as_f64()).unwrap_or(160000.0);
        let head = json("3_ColNanoVDRWeighting/config.json")?;
        let special = head["special_token_ids"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()).unwrap_or_default();
        let load = |p: &str| candle_core::safetensors::load(format!("{dir}/{p}"), &Device::Cpu);
        let (body, dense, wh) = (load("model.safetensors")?, load("1_Dense/model.safetensors")?, load("3_ColNanoVDRWeighting/model.safetensors")?);
        let vec = |m: &std::collections::HashMap<String, candle_core::Tensor>, k: &str| -> candle_core::Result<Vec<f32>> {
            m.get(k).ok_or_else(|| err(format!("missing tensor {k}")))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
        };
        let t = |k: &str| vec(&body, k);
        let (hidden, heads) = (n("hidden_size")?, n("num_attention_heads")?);
        let half = std::env::var("CRANE_READER_F16").map(|v| v == "1").unwrap_or(false);
        let layers = (0..n("num_hidden_layers")?).map(|i| {
            Ok(Layer {
                attn_norm: t(&format!("layers.{i}.attn_norm.weight")).ok(),
                qkv: Weight::new(t(&format!("layers.{i}.attn.Wqkv.weight"))?, half),
                attn_out: Weight::new(t(&format!("layers.{i}.attn.Wo.weight"))?, half),
                mlp_norm: t(&format!("layers.{i}.mlp_norm.weight"))?,
                mlp_in: Weight::new(t(&format!("layers.{i}.mlp.Wi.weight"))?, half),
                mlp_out: Weight::new(t(&format!("layers.{i}.mlp.Wo.weight"))?, half),
            })
        }).collect::<candle_core::Result<Vec<_>>>()?;
        let hd = hidden / heads;
        let inv: Vec<f32> = (0..hd).step_by(2).map(|i| 1f32 / theta.powf(i as f64 / hd as f64) as f32).collect();
        let ang: Vec<f32> = (0..MAX_LEN).flat_map(|p| inv.iter().map(move |f| p as f32 * f)).collect();
        let mut tok = Tokenizer::from_file(format!("{dir}/tokenizer.json")).map_err(err)?;
        tok.with_padding(None);
        let threads = if threads > 0 { threads } else { std::env::var("CRANE_READER_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8) };
        let mut proj = vec(&dense, "linear.weight")?;
        proj.truncate(dims * hidden);
        Ok(Self {
            tok,
            emb: t("embeddings.tok_embeddings.weight")?,
            emb_norm: t("embeddings.norm.weight")?,
            layers,
            final_norm: t("final_norm.weight")?,
            proj: Weight::new(proj, false),
            weight: Weight::new(vec(&wh, "weight_head.weight")?, false),
            cos: ang.iter().map(|a| a.cos()).collect(),
            sin: ang.iter().map(|a| a.sin()).collect(),
            hidden, heads,
            inter: n("intermediate_size")?,
            dims,
            global_every: n("global_attn_every_n_layers")?,
            window: n("local_attention")? / 2,
            eps: cfg["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            special,
            pool: SpinPool::new(threads),
            threads,
            work: std::sync::Mutex::new(Work::default()),
        })
    }

    pub fn tokenize(&self, text: &str) -> candle_core::Result<Vec<u32>> {
        let mut ids = self.tok.encode(text, true).map_err(err)?.get_ids().to_vec();
        ids.truncate(MAX_LEN);
        Ok(ids)
    }

    /// Row-major (tokens without specials) x dims, and the number of rows.
    pub fn encode(&self, text: &str) -> candle_core::Result<(Vec<f32>, usize)> {
        Ok(self.encode_ids(&self.tokenize(text)?))
    }

    pub fn encode_ids(&self, ids: &[u32]) -> (Vec<f32>, usize) {
        let mut work = self.work.lock().unwrap();
        self.pool.begin();
        // SAFETY: `load` checked AVX2 + FMA + F16C.
        let r = unsafe { self.forward(ids, &mut work) };
        self.pool.end();
        r
    }

    /// y[o][t] = sum_k w[o][k] * x[k][t]. `y` is resized, not cleared; `scratch`: one block per task.
    unsafe fn linear(&self, w: &Weight, x: &[f32], k: usize, w8: usize, y: &mut Vec<f32>, scratch: &mut Vec<Vec<f32>>) {
        let t0 = std::time::Instant::now();
        let out = w.len() / k;
        y.resize(out * w8, 0.0);
        const RC: usize = 36;
        let rows = out.div_ceil(self.threads).div_ceil(RC) * RC;
        let tasks = out.div_ceil(rows);
        scratch.resize_with(scratch.len().max(tasks), Vec::new);
        for sc in scratch.iter_mut().take(tasks) { if sc.len() < RC * k { sc.resize(RC * k, 0.0); } }
        let sp: Vec<Ptr> = scratch.iter_mut().map(|v| Ptr(v.as_mut_ptr())).collect();
        // Cache blocking: a slice of `x` (KB features) stays in L1 while a few weight rows
        // are swept over it; partial sums live in `y`. The weight rows are first copied
        // (or widened) into a scratch block: one sequential read from RAM, then L2 hits.
        let kb = (16384 / (4 * w8)).clamp(16, 256);
        let (yp, sp) = (Ptr(y.as_mut_ptr()), &sp);
        self.pool.run(tasks, &|ti| {
            let yp = yp;
            let (t0, t1) = (ti * rows, ((ti + 1) * rows).min(out));
            // SAFETY: rows t0..t1 of `y` and scratch block `ti` belong to this task only.
            let yt = std::slice::from_raw_parts_mut(yp.0.add(t0 * w8), (t1 - t0) * w8);
            let scratch = std::slice::from_raw_parts_mut(sp[ti].0, RC * k);
            for (ci, yc) in yt.chunks_mut(RC * w8).enumerate() {
                let r0 = t0 + ci * RC;
                let nr = yc.len() / w8;
                match w {
                    Weight::Full(w) => scratch[..nr * k].copy_from_slice(&w[r0 * k..(r0 + nr) * k]),
                    Weight::Half(w) => widen_f16(&w[r0 * k..(r0 + nr) * k], &mut scratch[..nr * k]),
                }
                let wc = &scratch[..nr * k];
                for k0 in (0..k).step_by(kb) {
                    let k1 = (k0 + kb).min(k);
                    // Two groups of 8 tokens against six weight rows: 12 accumulators, the two
                    // x vectors in registers, weights broadcast from memory (fastest shape on Zen 3).
                    let mut c = 0;
                    while c < w8 {
                        let (wp, xp, yp) = (wc.as_ptr(), x.as_ptr().add(c), yc.as_mut_ptr().add(c));
                        if w8 - c >= 16 {
                            rows_kernel::<6, 2>(wp, nr, k, k0, k1, xp, w8, yp);
                            c += 16;
                        } else {
                            rows_kernel::<12, 1>(wp, nr, k, k0, k1, xp, w8, yp);
                            c += 8;
                        }
                    }
                }
            }
        });
        PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward(&self, ids: &[u32], wk: &mut Work) -> (Vec<f32>, usize) {
        let tt = std::time::Instant::now();
        let (n, h) = (ids.len(), self.hidden);
        let w8 = n.div_ceil(8) * 8;
        let (nh, hd) = (self.heads, h / self.heads);
        let half = hd / 2;
        let Work { x, y, qkv, att, o, m, g, scratch } = wk;
        // Embeddings, feature-major (padding lanes are zero and stay zero).
        y.clear();
        y.resize(h * w8, 0.0);
        for (t, &id) in ids.iter().enumerate() {
            let e = &self.emb[id as usize * h..(id as usize + 1) * h];
            for f in 0..h { *y.get_unchecked_mut(f * w8 + t) = e[f]; }
        }
        layer_norm(y, &self.emb_norm, w8, self.eps, x);
        // Rotary tables for this length: [half][w8].
        let (mut cos, mut sin) = (vec![0f32; half * w8], vec![0f32; half * w8]);
        for t in 0..n { for j in 0..half { cos[j * w8 + t] = self.cos[t * half + j]; sin[j * w8 + t] = self.sin[t * half + j]; } }
        let scale = (hd as f32).powf(-0.5);
        for (li, l) in self.layers.iter().enumerate() {
            match &l.attn_norm {
                Some(w) => { layer_norm(x, w, w8, self.eps, y); self.linear(&l.qkv, y, h, w8, qkv, scratch); }
                None => self.linear(&l.qkv, x, h, w8, qkv, scratch),
            }
            // Rotary on q and k rows: (a, b) -> (a cos - b sin, b cos + a sin).
            for part in 0..2 {
                for hh in 0..nh {
                    for j in 0..half {
                        let a = (part * h + hh * hd + j) * w8;
                        let b = a + half * w8;
                        for t in 0..w8 {
                            let (xa, xb, c, s) = (*qkv.get_unchecked(a + t), *qkv.get_unchecked(b + t), *cos.get_unchecked(j * w8 + t), *sin.get_unchecked(j * w8 + t));
                            *qkv.get_unchecked_mut(a + t) = xa * c - xb * s;
                            *qkv.get_unchecked_mut(b + t) = xb * c + xa * s;
                        }
                    }
                }
            }
            let local = li % self.global_every != 0 && n > self.window + 1;
            let ta = std::time::Instant::now();
            att.resize(h * w8, 0.0);
            let (qk, window, ap) = (&*qkv, self.window, Ptr(att.as_mut_ptr()));
            self.pool.run(nh, &|hh| {
                let ap = ap;
                // SAFETY: head `hh` owns rows hh*hd..(hh+1)*hd of `att`.
                let o = std::slice::from_raw_parts_mut(ap.0.add(hh * hd * w8), hd * w8);
                attention_head(&qk[hh * hd * w8..], &qk[(h + hh * hd) * w8..], &qk[(2 * h + hh * hd) * w8..], o, n, w8, hd, scale, if local { window } else { usize::MAX });
            });
            PROF[1].fetch_add(ta.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.linear(&l.attn_out, att, h, w8, o, scratch);
            add_assign(x, o);
            layer_norm(x, &l.mlp_norm, w8, self.eps, y);
            self.linear(&l.mlp_in, y, h, w8, m, scratch);
            g.resize(self.inter * w8, 0.0);
            let (gp, mm, per) = (Ptr(g.as_mut_ptr()), &*m, (self.inter.div_ceil(self.threads)) * w8);
            let total = self.inter * w8;
            self.pool.run(total.div_ceil(per), &|i| {
                let gp = gp;
                let (a, b) = (i * per, ((i + 1) * per).min(total));
                // SAFETY: elements a..b of `g` belong to this task only.
                geglu(&mm[a..b], &mm[total + a..total + b], std::slice::from_raw_parts_mut(gp.0.add(a), b - a));
            });
            self.linear(&l.mlp_out, g, self.inter, w8, o, scratch);
            add_assign(x, o);
        }
        layer_norm(x, &self.final_norm, w8, self.eps, y);
        self.linear(&self.proj, y, h, w8, o, scratch);
        self.linear(&self.weight, y, h, w8, m, scratch);
        let (p, wl) = (&*o, &*m);
        let keep: Vec<usize> = (0..n).filter(|&t| !self.special.contains(&ids[t])).collect();
        let mx = keep.iter().map(|&t| wl[t]).fold(f32::NEG_INFINITY, f32::max);
        let ws: Vec<f32> = keep.iter().map(|&t| (wl[t] - mx).exp()).collect();
        let sum: f32 = ws.iter().sum();
        let mut out = vec![0f32; keep.len() * self.dims];
        for (r, (&t, &wt)) in keep.iter().zip(&ws).enumerate() {
            let row = &mut out[r * self.dims..(r + 1) * self.dims];
            let mut sq = 0f32;
            for (d, v) in row.iter_mut().enumerate() { *v = p[d * w8 + t]; sq += *v * *v; }
            let f = wt / sum / sq.sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v *= f);
        }
        PROF[2].fetch_add(tt.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        (out, keep.len())
    }
}

/// R weight rows at a time against G groups of 8 tokens, features k0..k1:
/// y[o][lanes] += sum_k w[o][k] * x[k][lanes].
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_kernel<const R: usize, const G: usize>(w: *const f32, nrows: usize, k: usize, k0: usize, k1: usize, x: *const f32, stride: usize, y: *mut f32) {
    let mut r0 = 0;
    while r0 + R <= nrows {
        let mut s = [[_mm256_setzero_ps(); G]; R];
        if k0 != 0 { for r in 0..R { for g in 0..G { s[r][g] = _mm256_loadu_ps(y.add((r0 + r) * stride + 8 * g)); } } }
        for kk in k0..k1 {
            let xk = x.add(kk * stride);
            for r in 0..R {
                let b = _mm256_broadcast_ss(&*w.add((r0 + r) * k + kk));
                for g in 0..G { s[r][g] = _mm256_fmadd_ps(_mm256_loadu_ps(xk.add(8 * g)), b, s[r][g]); }
            }
        }
        for r in 0..R { for g in 0..G { _mm256_storeu_ps(y.add((r0 + r) * stride + 8 * g), s[r][g]); } }
        r0 += R;
    }
    while r0 < nrows {
        let mut s = [_mm256_setzero_ps(); G];
        if k0 != 0 { for g in 0..G { s[g] = _mm256_loadu_ps(y.add(r0 * stride + 8 * g)); } }
        for kk in k0..k1 {
            let b = _mm256_broadcast_ss(&*w.add(r0 * k + kk));
            for g in 0..G { s[g] = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(kk * stride + 8 * g)), b, s[g]); }
        }
        for g in 0..G { _mm256_storeu_ps(y.add(r0 * stride + 8 * g), s[g]); }
        r0 += 1;
    }
}

/// IEEE f16 bits -> f32 (exact).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen_f16(src: &[u16], dst: &mut [f32]) {
    let n = src.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i)));
    }
    for i in n..src.len() { dst[i] = half::f16::from_bits(src[i]).to_f32(); }
}

/// LayerNorm without bias over the feature axis of a feature-major buffer, into `y`.
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm(x: &[f32], w: &[f32], w8: usize, eps: f32, y: &mut Vec<f32>) {
    let f = x.len() / w8;
    let (mut mean, mut var) = ([0f32; MAX_LEN], [0f32; MAX_LEN]);
    let (mean, var) = (&mut mean[..w8], &mut var[..w8]);
    for r in x.chunks_exact(w8) { for t in 0..w8 { *mean.get_unchecked_mut(t) += *r.get_unchecked(t); } }
    mean.iter_mut().for_each(|m| *m /= f as f32);
    for r in x.chunks_exact(w8) { for t in 0..w8 { let c = *r.get_unchecked(t) - *mean.get_unchecked(t); *var.get_unchecked_mut(t) += c * c; } }
    var.iter_mut().for_each(|v| *v = 1.0 / (*v / f as f32 + eps).sqrt());
    y.resize(x.len(), 0.0);
    for ((r, o), &wf) in x.chunks_exact(w8).zip(y.chunks_exact_mut(w8)).zip(w) {
        for t in 0..w8 { *o.get_unchecked_mut(t) = (*r.get_unchecked(t) - *mean.get_unchecked(t)) * *var.get_unchecked(t) * wf; }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn add_assign(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) { *a += *b; }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps(x: __m256) -> __m256 {
    let s = |v: f32| _mm256_set1_ps(v);
    let x = _mm256_min_ps(_mm256_max_ps(x, s(-87.336_54)), s(88.376_26));
    let fx = _mm256_round_ps(_mm256_mul_ps(x, s(std::f32::consts::LOG2_E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let x = _mm256_fnmadd_ps(fx, s(0.693_359_375), x);
    let x = _mm256_fnmadd_ps(fx, s(-2.121_944_4e-4), x);
    let z = _mm256_mul_ps(x, x);
    let mut y = s(1.987_569_15e-4);
    y = _mm256_fmadd_ps(y, x, s(1.398_199_950_7e-3));
    y = _mm256_fmadd_ps(y, x, s(8.333_451_907_3e-3));
    y = _mm256_fmadd_ps(y, x, s(4.166_579_589_4e-2));
    y = _mm256_fmadd_ps(y, x, s(1.666_666_545_9e-1));
    y = _mm256_fmadd_ps(y, x, s(5.000_000_120_1e-1));
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z, x), s(1.0));
    let p = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(y, _mm256_castsi256_ps(p))
}

/// out = gelu(a) * b with the exact (erf) GELU; erfc from Abramowitz-Stegun 7.1.26.
#[target_feature(enable = "avx2,fma")]
unsafe fn geglu(a: &[f32], b: &[f32], out: &mut [f32]) {
    let s = |v: f32| _mm256_set1_ps(v);
    let sign = _mm256_set1_ps(-0.0);
    for i in (0..a.len()).step_by(8) {
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let u = _mm256_mul_ps(x, s(std::f32::consts::FRAC_1_SQRT_2));
        let au = _mm256_andnot_ps(sign, u);
        let t = _mm256_div_ps(s(1.0), _mm256_fmadd_ps(au, s(0.327_591_1), s(1.0)));
        let mut p = s(1.061_405_429);
        p = _mm256_fmadd_ps(p, t, s(-1.453_152_027));
        p = _mm256_fmadd_ps(p, t, s(1.421_413_741));
        p = _mm256_fmadd_ps(p, t, s(-0.284_496_736));
        p = _mm256_fmadd_ps(p, t, s(0.254_829_592));
        // erfc(|u|)
        let e = _mm256_mul_ps(_mm256_mul_ps(p, t), exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(au, au))));
        // 1 + erf(u) = erfc(-u): e for u < 0, 2 - e otherwise.
        let one_plus = _mm256_blendv_ps(_mm256_sub_ps(s(2.0), e), e, u);
        let g = _mm256_mul_ps(_mm256_mul_ps(s(0.5), x), one_plus);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(g, _mm256_loadu_ps(b.as_ptr().add(i))));
    }
}

/// One attention head. q, k, v: [hd][w8] feature-major (already rotated); o: [hd][w8].
/// `window`: keys further than this from the query are masked (usize::MAX = none).
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_head(q: &[f32], k: &[f32], v: &[f32], o: &mut [f32], n: usize, w8: usize, hd: usize, scale: f32, window: usize) {
    // pt[t2][t1] = softmax_t2(scale * q_t1 . k_t2), stored transposed.
    let mut pt = vec![0f32; n * w8];
    let mut s = vec![0f32; w8];
    for t1 in 0..n {
        s.iter_mut().for_each(|x| *x = 0.0);
        for j in 0..hd {
            let qv = _mm256_set1_ps(*q.get_unchecked(j * w8 + t1) * scale);
            for t in (0..w8).step_by(8) {
                let a = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k.as_ptr().add(j * w8 + t)), _mm256_loadu_ps(s.as_ptr().add(t)));
                _mm256_storeu_ps(s.as_mut_ptr().add(t), a);
            }
        }
        let ok = |t2: usize| t2 < n && t1.abs_diff(t2) <= window;
        let mx = (0..n).filter(|&t| ok(t)).map(|t| s[t]).fold(f32::NEG_INFINITY, f32::max);
        let mv = _mm256_set1_ps(mx);
        for t in (0..w8).step_by(8) {
            _mm256_storeu_ps(s.as_mut_ptr().add(t), exp_ps(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(t)), mv)));
        }
        let mut sum = 0f32;
        for t in 0..w8 { if ok(t) { sum += s[t]; } else { s[t] = 0.0; } }
        let inv = 1.0 / sum;
        for t2 in 0..n { *pt.get_unchecked_mut(t2 * w8 + t1) = s[t2] * inv; }
    }
    // o[j][t1] = sum_t2 v[j][t2] * pt[t2][t1]
    for j in 0..hd {
        let or = o.as_mut_ptr().add(j * w8);
        for t in (0..w8).step_by(8) { _mm256_storeu_ps(or.add(t), _mm256_setzero_ps()); }
        for t2 in 0..n {
            let vv = _mm256_set1_ps(*v.get_unchecked(j * w8 + t2));
            for t in (0..w8).step_by(8) {
                _mm256_storeu_ps(or.add(t), _mm256_fmadd_ps(vv, _mm256_loadu_ps(pt.as_ptr().add(t2 * w8 + t)), _mm256_loadu_ps(or.add(t))));
            }
        }
    }
}
