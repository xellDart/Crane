//! Which way up is a scanned page? A small convolutional network (148 k weights, embedded in
//! the binary) that runs on one CPU thread and answers with the quarter turns that put the
//! page upright.
//!
//! Input: the page in gray, longest side 1024, any aspect ratio. The network votes at every
//! position and a learned weight decides how much each position counts, so blank areas do not
//! vote. Batch norms are folded into the convolutions; activations are stored
//! height x width x channel.

use half::f16;
use std::sync::Mutex;

const LONG_SIDE: usize = 1024;
static WEIGHTS: &[u8] = include_bytes!("../../assets/page_orient.weights");

/// (inputs, outputs, stride) of the depthwise + pointwise blocks.
const BLOCKS: [(usize, usize, usize); 7] =
    [(32, 64, 2), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 192, 2), (192, 192, 1), (192, 192, 1)];
const LAST: usize = 192;

struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
}

pub struct PageOrient {
    stem: Conv,
    second: Conv,
    blocks: Vec<(Conv, Conv)>,
    class: Conv,
    vote: Conv,
}

/// Quarter turns, counter-clockwise, that put the page upright, and how sure the network is (0..1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    pub quarters: u8,
    pub confidence: f32,
}

/// Gray and resized to `nh` x `nw`.
fn shrink(rgb: &[u8], h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
    #[inline(always)]
    fn run<const FMA: bool>(rgb: &[u8], h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
        let mut gray = zeros(h * w);
        for (g, p) in gray.iter_mut().zip(rgb.chunks_exact(3)) {
            *g = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        }
        let out = resize_triangle::<FMA>(&gray, h, w, nh, nw);
        give(gray);
        out
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn avx2(rgb: &[u8], h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
            run::<true>(rgb, h, w, nh, nw)
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the CPU has both features.
            return unsafe { avx2(rgb, h, w, nh, nw) };
        }
    }
    run::<false>(rgb, h, w, nh, nw)
}

/// Buffers of a few MB are kept and reused: handing them back to the system on every page makes
/// the decoding threads wait for each other on page faults.
static POOL: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

/// `n` zeros.
fn zeros(n: usize) -> Vec<f32> {
    let mut v = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default();
    v.clear();
    v.resize(n, 0.0);
    v
}

fn give(v: Vec<f32>) {
    let mut p = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if p.len() < 64 {
        p.push(v);
    }
}

struct Map {
    v: Vec<f32>,
    h: usize,
    w: usize,
    c: usize,
}

impl Drop for Map {
    fn drop(&mut self) {
        give(std::mem::take(&mut self.v));
    }
}

impl Map {
    /// The same map with a border of one zero cell on every side.
    fn padded(&self) -> Vec<f32> {
        let (row, c) = ((self.w + 2) * self.c, self.c);
        let mut p = zeros(row * (self.h + 2));
        for y in 0..self.h {
            let at = (y + 1) * row + c;
            p[at..at + self.w * c].copy_from_slice(&self.v[y * self.w * c..(y + 1) * self.w * c]);
        }
        p
    }
}

impl Default for PageOrient {
    fn default() -> Self {
        Self::new()
    }
}

impl PageOrient {
    pub fn new() -> Self {
        let mut at = 0;
        let mut conv = |w: usize, b: usize| {
            let mut take = |n: usize| -> Vec<f32> {
                let s = &WEIGHTS[at..at + 2 * n];
                at += 2 * n;
                s.chunks_exact(2).map(|x| f16::from_le_bytes([x[0], x[1]]).to_f32()).collect()
            };
            Conv { w: take(w), b: take(b) }
        };
        let stem = conv(16 * 24, 24);
        let second = conv(9 * 24 * 32, 32);
        let blocks = BLOCKS.iter().map(|&(i, o, _)| (conv(9 * i, i), conv(i * o, o))).collect();
        let class = conv(LAST * 4, 4);
        let vote = conv(LAST, 1);
        assert_eq!(at, WEIGHTS.len(), "page_orient.weights does not match the network");
        Self { stem, second, blocks, class, vote }
    }

    /// `rgb`: `h` x `w` x 3 bytes.
    pub fn detect(&self, rgb: &[u8], h: usize, w: usize) -> Turn {
        assert_eq!(rgb.len(), h * w * 3);
        let s = LONG_SIDE as f64 / h.max(w) as f64;
        let side = |n: usize| ((n as f64 * s).round_ties_even() as usize).max(64);
        let (nh, nw) = (side(h), side(w));
        let g = shrink(rgb, h, w, nh, nw);
        let p = self.forward(&g, nh, nw);
        give(g);
        let k = (0..4).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0);
        Turn { quarters: k as u8, confidence: p[k] }
    }

    /// Probabilities of 0, 1, 2 and 3 quarter turns.
    fn forward(&self, gray: &[f32], h: usize, w: usize) -> [f32; 4] {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the CPU has both features.
            return unsafe { self.forward_avx2(gray, h, w) };
        }
        self.run::<false>(gray, h, w)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2(&self, gray: &[f32], h: usize, w: usize) -> [f32; 4] {
        self.run::<true>(gray, h, w)
    }

    // Everything below is inlined into its caller, so `forward_avx2` compiles it for AVX2.
    #[inline(always)]
    fn run<const FMA: bool>(&self, gray: &[f32], h: usize, w: usize) -> [f32; 4] {
        // 4x4 cells of ink (1 = black).
        let (sh, sw) = (h / 4, w / 4);
        let mut cells = Map { v: zeros(sh * sw * 16), h: sh, w: sw, c: 16 };
        for (y, line) in gray.chunks_exact(w).take(sh * 4).enumerate() {
            let out = &mut cells.v[y / 4 * sw * 16..(y / 4 + 1) * sw * 16];
            for (cell, px) in out.chunks_exact_mut(16).zip(line.chunks_exact(4)) {
                for (c, p) in cell[y % 4 * 4..y % 4 * 4 + 4].iter_mut().zip(px) {
                    *c = 1.0 - p / 255.0;
                }
            }
        }
        let mut m = point::<24, FMA>(&cells, &self.stem, 24);
        m = conv3::<FMA>(&m, &self.second);
        for ((dw, pw), &(_, o, s)) in self.blocks.iter().zip(&BLOCKS) {
            m = point::<32, FMA>(&depth3::<FMA>(&m, dw, s), pw, o);
        }
        let n = m.h * m.w;
        let mut votes = vec![[0f32; 4]; n];
        let mut weight = vec![0f32; n];
        for (i, x) in m.v.chunks_exact(LAST).enumerate() {
            let mut a = [self.class.b[0], self.class.b[1], self.class.b[2], self.class.b[3]];
            let mut v = self.vote.b[0];
            for (j, &x) in x.iter().enumerate() {
                for (k, a) in a.iter_mut().enumerate() {
                    *a = mla::<FMA>(x, self.class.w[j * 4 + k], *a);
                }
                v = mla::<FMA>(x, self.vote.w[j], v);
            }
            votes[i] = a;
            weight[i] = v;
        }
        softmax(&mut weight);
        let mut p = [0f32; 4];
        for (a, w) in votes.iter().zip(&weight) {
            for k in 0..4 {
                p[k] += a[k] * w;
            }
        }
        softmax(&mut p);
        p
    }
}

fn softmax(v: &mut [f32]) {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    v.iter_mut().for_each(|x| *x = (*x - m).exp());
    let s: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= s);
}

#[inline(always)]
fn mla<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Two positions at once: acc[p] += x[p] · w, `w` holding `B` outputs per input. Twice the
/// accumulators of one position, which is what keeps both multiply units of the CPU busy.
#[inline(always)]
fn dot2<const B: usize, const FMA: bool>(x: [&[f32]; 2], w: &[f32], acc: &mut [[f32; B]; 2]) {
    let [mut a, mut b] = *acc;
    for ((&x, &y), w) in x[0].iter().zip(x[1]).zip(w.chunks_exact(B)) {
        let w: &[f32; B] = w.try_into().unwrap();
        for k in 0..B {
            a[k] = mla::<FMA>(x, w[k], a[k]);
        }
        for k in 0..B {
            b[k] = mla::<FMA>(y, w[k], b[k]);
        }
    }
    *acc = [a, b];
}

/// 1x1 convolution and ReLU, outputs in blocks of `B`.
#[inline(always)]
fn point<const B: usize, const FMA: bool>(m: &Map, c: &Conv, o: usize) -> Map {
    let n = m.h * m.w;
    let mut v = zeros(n * o);
    for i in (0..n).step_by(2) {
        let j = (i + 1).min(n - 1); // an odd last position is computed twice
        let x = [&m.v[i * m.c..(i + 1) * m.c], &m.v[j * m.c..(j + 1) * m.c]];
        for (q, (w, b)) in c.w.chunks_exact(m.c * B).zip(c.b.chunks_exact(B)).enumerate() {
            let b: [f32; B] = b.try_into().unwrap();
            let mut a = [b, b];
            dot2::<B, FMA>(x, w, &mut a);
            for (at, a) in [i, j].into_iter().zip(a) {
                for (o, a) in v[at * o + q * B..at * o + (q + 1) * B].iter_mut().zip(a) {
                    *o = a.max(0.0);
                }
            }
        }
    }
    Map { v, h: m.h, w: m.w, c: o }
}

/// 3x3 convolution to 32 channels and ReLU.
#[inline(always)]
fn conv3<const FMA: bool>(m: &Map, c: &Conv) -> Map {
    const O: usize = 32;
    let (p, row, run) = (m.padded(), (m.w + 2) * m.c, 3 * m.c);
    let b: [f32; O] = c.b[..].try_into().unwrap();
    let mut v = zeros(m.h * m.w * O);
    for (y, line) in v.chunks_exact_mut(m.w * O).enumerate() {
        for x in (0..m.w).step_by(2) {
            let x = [x, (x + 1).min(m.w - 1)];
            let mut a = [b, b];
            for r in 0..3 {
                let at = x.map(|x| (y + r) * row + x * m.c);
                dot2::<O, FMA>([&p[at[0]..at[0] + run], &p[at[1]..at[1] + run]], &c.w[r * run * O..(r + 1) * run * O], &mut a);
            }
            for (x, a) in x.into_iter().zip(a) {
                for (o, a) in line[x * O..(x + 1) * O].iter_mut().zip(a) {
                    *o = a.max(0.0);
                }
            }
        }
    }
    give(p);
    Map { v, h: m.h, w: m.w, c: O }
}

/// 3x3 convolution of each channel on its own; no activation.
#[inline(always)]
fn depth3<const FMA: bool>(m: &Map, c: &Conv, stride: usize) -> Map {
    let (n, row, p) = (m.c, (m.w + 2) * m.c, m.padded());
    let (h, w) = ((m.h - 1) / stride + 1, (m.w - 1) / stride + 1);
    let mut v = zeros(h * w * n);
    for (i, out) in v.chunks_exact_mut(n).enumerate() {
        let (y, x) = (i / w * stride, i % w * stride);
        out.copy_from_slice(&c.b);
        for r in 0..3 {
            for q in 0..3 {
                let at = (y + r) * row + (x + q) * n;
                let k = (r * 3 + q) * n;
                for ((o, &x), &w) in out.iter_mut().zip(&p[at..at + n]).zip(&c.w[k..k + n]) {
                    *o = mla::<FMA>(x, w, *o);
                }
            }
        }
    }
    give(p);
    Map { v, h, w, c: n }
}

/// Triangle-filter resize of one channel, widened when shrinking (Pillow's BILINEAR).
#[inline(always)]
fn resize_triangle<const FMA: bool>(src: &[f32], h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
    let taps = |n: usize, m: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = n as f64 / m as f64;
        let sup = scale.max(1.0);
        (0..m)
            .map(|i| {
                let c = (i as f64 + 0.5) * scale;
                let (a, b) = (((c - sup + 0.5).max(0.0)) as usize, ((c + sup + 0.5) as usize).min(n));
                let k: Vec<f64> = (a..b).map(|j| (1.0 - ((j as f64 + 0.5 - c) / sup).abs()).max(0.0)).collect();
                let s: f64 = k.iter().sum();
                (a, k.iter().map(|x| (x / s) as f32).collect())
            })
            .collect()
    };
    // Rows first: that pass works on whole rows and leaves fewer of them for the other one.
    let (tx, ty) = (taps(w, nw), taps(h, nh));
    let mut mid = vec![0f32; w];
    let mut out = zeros(nh * nw);
    for (d, (a, k)) in out.chunks_exact_mut(nw).zip(&ty) {
        mid.fill(0.0);
        for (j, &k) in k.iter().enumerate() {
            for (m, &s) in mid.iter_mut().zip(&src[(a + j) * w..(a + j + 1) * w]) {
                *m = mla::<FMA>(s, k, *m);
            }
        }
        for (d, (a, k)) in d.iter_mut().zip(&tx) {
            let mut v = 0f32;
            for (&x, &k) in mid[*a..*a + k.len()].iter().zip(k) {
                v = mla::<FMA>(x, k, v);
            }
            *d = v;
        }
    }
    out
}

/// Turn an `h` x `w` RGB image counter-clockwise by quarter turns; returns the new (h, w).
pub fn turn_rgb(src: &[u8], h: usize, w: usize, quarters: u8, out: &mut Vec<u8>) -> (usize, usize) {
    out.clear();
    out.resize(h * w * 3, 0);
    let (nh, nw) = if quarters % 2 == 1 { (w, h) } else { (h, w) };
    const T: usize = 32; // tiles, so that sideways turns stay in cache
    for ty in (0..nh).step_by(T) {
        for tx in (0..nw).step_by(T) {
            for y in ty..(ty + T).min(nh) {
                for x in tx..(tx + T).min(nw) {
                    let (sy, sx) = match quarters % 4 {
                        0 => (y, x),
                        1 => (x, w - 1 - y),
                        2 => (h - 1 - y, w - 1 - x),
                        _ => (h - 1 - x, y),
                    };
                    let (s, d) = ((sy * w + sx) * 3, (y * nw + x) * 3);
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
        }
    }
    (nh, nw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_turns_are_counter_clockwise_and_add_up() {
        // 2 x 3 image, pixels a..f.
        let img: Vec<u8> = (0..6u8).flat_map(|p| [p, p, p]).collect();
        let ids = |v: &[u8]| v.iter().step_by(3).copied().collect::<Vec<_>>();
        let mut one = Vec::new();
        assert_eq!(turn_rgb(&img, 2, 3, 1, &mut one), (3, 2));
        assert_eq!(ids(&one), [2, 5, 1, 4, 0, 3]); // the right edge goes to the top
        let (mut two, mut twice) = (Vec::new(), Vec::new());
        turn_rgb(&img, 2, 3, 2, &mut two);
        turn_rgb(&one, 3, 2, 1, &mut twice);
        assert_eq!(two, twice);
        let mut back = Vec::new();
        assert_eq!(turn_rgb(&one, 3, 2, 3, &mut back), (2, 3));
        assert_eq!(back, img);
    }

    #[test]
    fn blank_and_tiny_pages_give_an_answer() {
        let n = PageOrient::new();
        for (h, w) in [(1200, 900), (40, 30), (1, 1), (3000, 20)] {
            let t = n.detect(&vec![255u8; h * w * 3], h, w);
            assert!(t.quarters < 4 && t.confidence.is_finite(), "{h}x{w}: {t:?}");
        }
    }

    #[test]
    fn both_code_paths_agree() {
        let n = PageOrient::new();
        let (h, w) = (256, 192);
        let g: Vec<f32> = (0..h * w).map(|i| if (i / w) % 12 < 5 && (i * 7919) % 11 < 6 { 20.0 } else { 250.0 }).collect();
        for (a, b) in n.forward(&g, h, w).iter().zip(n.run::<false>(&g, h, w)) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }
}
