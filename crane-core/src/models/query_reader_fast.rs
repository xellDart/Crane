//! CPU fast path for the query reader (x86-64 with AVX2 + FMA).
//!
//! Same model and weights as `query_reader`, written against raw f32 buffers. Two layouts
//! make it fast:
//!  - activations go in groups of 16 tokens, `a[group][feature][16]` (padding lanes are
//!    zero), so every kernel vectorises across tokens and reads memory in order;
//!  - weights are packed once in panels of 6 rows, `w[panel][column][6]`: the 6 x 16 kernel
//!    streams a panel from RAM for the first group and from cache for the others.
//! Linear layers and attention heads run on a private spinning pool (`utils::spin_pool`):
//! a query has ~110 parallel regions of ~0.1 ms, too short for sleeping workers.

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

/// Tokens per activation group and rows per weight panel.
const LANES: usize = 16;
const ROWS: usize = 6;

/// A linear weight [out][in] packed as [panel][in][ROWS]; missing rows are zero. `half`
/// stores IEEE f16 (half the memory; widened exactly to f32, but the weights are rounded).
struct Weight {
    full: Option<Buf<f32>>,
    half: Option<Buf<u16>>,
    inputs: usize,
    panels: usize,
}

impl Weight {
    fn new(w: Vec<f32>, inputs: usize, half: bool) -> Self {
        let out = w.len() / inputs;
        let panels = out.div_ceil(ROWS);
        let mut packed = vec![0f32; panels * inputs * ROWS];
        for (r, row) in w.chunks_exact(inputs).enumerate() {
            let panel = &mut packed[r / ROWS * inputs * ROWS..];
            for (k, &v) in row.iter().enumerate() { panel[k * ROWS + r % ROWS] = v; }
        }
        let (full, half) = if half {
            (None, Some(Buf::new(&packed.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect::<Vec<_>>())))
        } else {
            (Some(Buf::new(&packed)), None)
        };
        Self { full, half, inputs, panels }
    }
    /// Rows per group in the output of `linear` (padded to whole panels).
    fn rows(&self) -> usize {
        self.panels * ROWS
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
    /// cos/sin per position: [group][hd/2][LANES]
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
    heads: Vec<Vec<f32>>,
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
        let inter = n("intermediate_size")?;
        let layers = (0..n("num_hidden_layers")?).map(|i| {
            Ok(Layer {
                attn_norm: t(&format!("layers.{i}.attn_norm.weight")).ok(),
                qkv: Weight::new(t(&format!("layers.{i}.attn.Wqkv.weight"))?, hidden, half),
                attn_out: Weight::new(t(&format!("layers.{i}.attn.Wo.weight"))?, hidden, half),
                mlp_norm: t(&format!("layers.{i}.mlp_norm.weight"))?,
                mlp_in: Weight::new(t(&format!("layers.{i}.mlp.Wi.weight"))?, hidden, half),
                mlp_out: Weight::new(t(&format!("layers.{i}.mlp.Wo.weight"))?, inter, half),
            })
        }).collect::<candle_core::Result<Vec<_>>>()?;
        let hd = hidden / heads;
        let inv: Vec<f32> = (0..hd).step_by(2).map(|i| 1f32 / theta.powf(i as f64 / hd as f64) as f32).collect();
        let (mut cos, mut sin) = (vec![0f32; MAX_LEN * hd / 2], vec![0f32; MAX_LEN * hd / 2]);
        for t in 0..MAX_LEN {
            for (j, f) in inv.iter().enumerate() {
                let at = (t / LANES * inv.len() + j) * LANES + t % LANES;
                (sin[at], cos[at]) = (t as f32 * f).sin_cos();
            }
        }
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
            proj: Weight::new(proj, hidden, false),
            weight: Weight::new(vec(&wh, "weight_head.weight")?, hidden, false),
            cos,
            sin,
            hidden, heads,
            inter,
            dims,
            global_every: n("global_attn_every_n_layers")?,
            window: n("local_attention")? / 2,
            eps: cfg["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            special,
            pool: SpinPool::new(threads),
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

    /// y[g][o][lane] = sum_k w[o][k] * x[g][k][lane]; `y` gets `w.rows()` rows per group.
    unsafe fn linear(&self, w: &Weight, x: &[f32], groups: usize, y: &mut Vec<f32>, scratch: &mut Vec<Vec<f32>>) {
        const BATCH: usize = 4; // panels per task
        let t0 = std::time::Instant::now();
        let (k, rows, size) = (w.inputs, w.rows(), w.inputs * ROWS);
        assert!(x.len() >= groups * k * LANES);
        y.resize(groups * rows * LANES, 0.0);
        let tasks = w.panels.div_ceil(BATCH);
        if w.half.is_some() {
            scratch.resize_with(scratch.len().max(tasks), Vec::new);
            for s in scratch.iter_mut().take(tasks) { if s.len() < size { s.resize(size, 0.0); } }
        }
        let sp: Vec<Ptr> = scratch.iter_mut().map(|v| Ptr(v.as_mut_ptr())).collect();
        let (yp, sp) = (Ptr(y.as_mut_ptr()), &sp);
        self.pool.run(tasks, &|t| {
            let yp = yp;
            for p in t * BATCH..((t + 1) * BATCH).min(w.panels) {
                // SAFETY: panel `p` owns its rows of `y`, task `t` its scratch block.
                let wp = match (&w.full, &w.half) {
                    (Some(f), _) => f[p * size..(p + 1) * size].as_ptr(),
                    (_, Some(h)) => {
                        let s = std::slice::from_raw_parts_mut(sp[t].0, size);
                        widen_f16(&h[p * size..(p + 1) * size], s);
                        s.as_ptr()
                    }
                    _ => unreachable!(),
                };
                for g in 0..groups {
                    gemm(wp, x.as_ptr().add(g * k * LANES), yp.0.add((g * rows + p * ROWS) * LANES), k);
                }
            }
        });
        PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward(&self, ids: &[u32], wk: &mut Work) -> (Vec<f32>, usize) {
        let tt = std::time::Instant::now();
        let (n, h) = (ids.len(), self.hidden);
        let groups = n.div_ceil(LANES);
        let (nh, hd) = (self.heads, h / self.heads);
        let Work { x, y, qkv, att, o, m, g, scratch, heads } = wk;
        heads.resize_with(nh, Vec::new);
        // Embeddings (padding lanes are zero and stay out of every result).
        y.clear();
        y.resize(groups * h * LANES, 0.0);
        for (t, &id) in ids.iter().enumerate() {
            let e = &self.emb[id as usize * h..(id as usize + 1) * h];
            let base = t / LANES * h * LANES + t % LANES;
            for (f, v) in e.iter().enumerate() { y[base + f * LANES] = *v; }
        }
        layer_norm(y, &self.emb_norm, self.eps, x);
        for (li, l) in self.layers.iter().enumerate() {
            match &l.attn_norm {
                Some(w) => { layer_norm(x, w, self.eps, y); self.linear(&l.qkv, y, groups, qkv, scratch); }
                None => self.linear(&l.qkv, x, groups, qkv, scratch),
            }
            let window = if li % self.global_every != 0 { self.window } else { usize::MAX };
            let ta = std::time::Instant::now();
            att.resize(groups * h * LANES, 0.0);
            let (qp, ap, hp) = (Ptr(qkv.as_mut_ptr()), Ptr(att.as_mut_ptr()), Ptr(heads.as_mut_ptr() as *mut f32));
            self.pool.run(nh, &|hh| {
                let (qp, ap, hp) = (qp, ap, hp);
                // SAFETY: head `hh` owns its features of `qkv` and `att` and its scratch block.
                self.attention(hh, qp.0, ap.0, &mut *(hp.0 as *mut Vec<f32>).add(hh), n, groups, hd, window);
            });
            PROF[1].fetch_add(ta.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.linear(&l.attn_out, att, groups, o, scratch);
            add_assign(x, o);
            layer_norm(x, &l.mlp_norm, self.eps, y);
            self.linear(&l.mlp_in, y, groups, m, scratch);
            const PARTS: usize = 4;
            g.resize(groups * self.inter * LANES, 0.0);
            let (gp, mm, inter) = (Ptr(g.as_mut_ptr()), &*m, self.inter);
            self.pool.run(groups * PARTS, &|t| {
                let gp = gp;
                let (gr, a, b) = (t / PARTS, t % PARTS * inter / PARTS, (t % PARTS + 1) * inter / PARTS);
                let (at, len) = (2 * gr * inter, (b - a) * LANES);
                // SAFETY: rows a..b of group `gr` belong to this task only.
                geglu(&mm[(at + a) * LANES..][..len], &mm[(at + inter + a) * LANES..][..len], std::slice::from_raw_parts_mut(gp.0.add((gr * inter + a) * LANES), len));
            });
            self.linear(&l.mlp_out, g, groups, o, scratch);
            add_assign(x, o);
        }
        layer_norm(x, &self.final_norm, self.eps, y);
        self.linear(&self.proj, y, groups, o, scratch);
        self.linear(&self.weight, y, groups, m, scratch);
        let logit = |t: usize| m[t / LANES * ROWS * LANES + t % LANES];
        let keep: Vec<usize> = (0..n).filter(|&t| !self.special.contains(&ids[t])).collect();
        let mx = keep.iter().map(|&t| logit(t)).fold(f32::NEG_INFINITY, f32::max);
        let ws: Vec<f32> = keep.iter().map(|&t| (logit(t) - mx).exp()).collect();
        let sum: f32 = ws.iter().sum();
        let mut out = vec![0f32; keep.len() * self.dims];
        for (r, (&t, &wt)) in keep.iter().zip(&ws).enumerate() {
            let row = &mut out[r * self.dims..(r + 1) * self.dims];
            let at = t / LANES * self.proj.rows();
            let mut sq = 0f32;
            for (d, v) in row.iter_mut().enumerate() { *v = o[(at + d) * LANES + t % LANES]; sq += *v * *v; }
            let f = wt / sum / sq.sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v *= f);
        }
        PROF[2].fetch_add(tt.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        (out, keep.len())
    }

    /// One attention head: att[g][head*hd+j][t1] = sum_t2 v[j][t2] * softmax_t2(q_t1 . k_t2).
    /// `window`: keys further than this from the query are masked (usize::MAX = none).
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention(&self, head: usize, qkv: *mut f32, att: *mut f32, buf: &mut Vec<f32>, n: usize, groups: usize, hd: usize, window: usize) {
        let (h, half) = (self.hidden, hd / 2);
        // This head's features in part 0 (q), 1 (k) or 2 (v) of group `g`.
        let at = |g: usize, part: usize| qkv.add((g * 3 * h + part * h + head * hd) * LANES);
        for g in 0..groups {
            let (c, s) = (&self.cos[g * half * LANES..][..half * LANES], &self.sin[g * half * LANES..][..half * LANES]);
            for part in 0..2 { rotate(at(g, part), at(g, part).add(half * LANES), c, s); }
        }
        let (kp, vp) = (n.div_ceil(ROWS), hd.div_ceil(ROWS));
        let sizes = [kp * hd * ROWS, vp * n * ROWS, kp * ROWS * LANES, vp * ROWS * LANES];
        buf.clear();
        buf.resize(sizes.iter().sum(), 0.0);
        let (keys, rest) = buf.split_at_mut(sizes[0]);
        let (vals, rest) = rest.split_at_mut(sizes[1]);
        let (p, out) = rest.split_at_mut(sizes[2]);
        // Keys and values packed as weight panels.
        let scale = (hd as f32).powf(-0.5);
        for t in 0..n {
            let (k, v) = (at(t / LANES, 1).add(t % LANES), at(t / LANES, 2).add(t % LANES));
            let kd = &mut keys[t / ROWS * hd * ROWS..][..hd * ROWS];
            for j in 0..hd {
                kd[j * ROWS + t % ROWS] = *k.add(j * LANES) * scale;
                vals[(j / ROWS * n + t) * ROWS + j % ROWS] = *v.add(j * LANES);
            }
        }
        for g in 0..groups {
            for i in 0..kp { gemm(keys.as_ptr().add(i * hd * ROWS), at(g, 0), p.as_mut_ptr().add(i * ROWS * LANES), hd); }
            if n - 1 > window {
                for t2 in 0..n {
                    for l in 0..LANES {
                        // Lanes past the text keep the last tokens in reach so that no lane is empty.
                        if (g * LANES + l).min(n - 1).abs_diff(t2) > window { p[t2 * LANES + l] = f32::NEG_INFINITY; }
                    }
                }
            }
            softmax_cols(&mut p[..n * LANES]);
            for i in 0..vp { gemm(vals.as_ptr().add(i * n * ROWS), p.as_ptr(), out.as_mut_ptr().add(i * ROWS * LANES), n); }
            std::ptr::copy_nonoverlapping(out.as_ptr(), att.add((g * h + head * hd) * LANES), hd * LANES);
        }
    }
}

/// y[r][lane] = sum_k w[k][r] * x[k][lane], for ROWS rows and LANES lanes.
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm(mut w: *const f32, mut x: *const f32, y: *mut f32, k: usize) {
    let mut s = [[_mm256_setzero_ps(); 2]; ROWS];
    for _ in 0..k {
        let (a, b) = (_mm256_loadu_ps(x), _mm256_loadu_ps(x.add(8)));
        for (r, s) in s.iter_mut().enumerate() {
            let v = _mm256_broadcast_ss(&*w.add(r));
            s[0] = _mm256_fmadd_ps(a, v, s[0]);
            s[1] = _mm256_fmadd_ps(b, v, s[1]);
        }
        w = w.add(ROWS);
        x = x.add(LANES);
    }
    for (r, s) in s.iter().enumerate() {
        _mm256_storeu_ps(y.add(r * LANES), s[0]);
        _mm256_storeu_ps(y.add(r * LANES + 8), s[1]);
    }
}

/// (a, b) = (a cos - b sin, b cos + a sin).
#[target_feature(enable = "avx2,fma")]
unsafe fn rotate(a: *mut f32, b: *mut f32, c: &[f32], s: &[f32]) {
    for i in (0..c.len()).step_by(8) {
        let (va, vb) = (_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
        let (vc, vs) = (_mm256_loadu_ps(c.as_ptr().add(i)), _mm256_loadu_ps(s.as_ptr().add(i)));
        _mm256_storeu_ps(a.add(i), _mm256_fmsub_ps(va, vc, _mm256_mul_ps(vb, vs)));
        _mm256_storeu_ps(b.add(i), _mm256_fmadd_ps(vb, vc, _mm256_mul_ps(va, vs)));
    }
}

/// Softmax over the rows of p[rows][LANES], each lane on its own.
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_cols(p: &mut [f32]) {
    for half in [0, 8] {
        let at = |r: usize| r * LANES + half;
        let rows = p.len() / LANES;
        let q = p.as_mut_ptr();
        let mut mx = _mm256_set1_ps(f32::NEG_INFINITY);
        for r in 0..rows { mx = _mm256_max_ps(mx, _mm256_loadu_ps(q.add(at(r)))); }
        let mut sum = _mm256_setzero_ps();
        for r in 0..rows {
            let e = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(q.add(at(r))), mx));
            sum = _mm256_add_ps(sum, e);
            _mm256_storeu_ps(q.add(at(r)), e);
        }
        let inv = _mm256_div_ps(_mm256_set1_ps(1.0), sum);
        for r in 0..rows { _mm256_storeu_ps(q.add(at(r)), _mm256_mul_ps(_mm256_loadu_ps(q.add(at(r))), inv)); }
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

/// LayerNorm without bias over the features of every group, into `y`.
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm(x: &[f32], w: &[f32], eps: f32, y: &mut Vec<f32>) {
    y.resize(x.len(), 0.0);
    let inv = _mm256_set1_ps(1.0 / w.len() as f32);
    for (xg, yg) in x.chunks_exact(w.len() * LANES).zip(y.chunks_exact_mut(w.len() * LANES)) {
        for half in [0, 8] {
            let get = |f: usize| _mm256_loadu_ps(xg.as_ptr().add(f * LANES + half));
            let (mut mean, mut var) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for f in 0..w.len() { mean = _mm256_add_ps(mean, get(f)); }
            mean = _mm256_mul_ps(mean, inv);
            for f in 0..w.len() { let c = _mm256_sub_ps(get(f), mean); var = _mm256_fmadd_ps(c, c, var); }
            let r = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(_mm256_fmadd_ps(var, inv, _mm256_set1_ps(eps))));
            for (f, wf) in w.iter().enumerate() {
                let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(get(f), mean), r), _mm256_set1_ps(*wf));
                _mm256_storeu_ps(yg.as_mut_ptr().add(f * LANES + half), v);
            }
        }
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
