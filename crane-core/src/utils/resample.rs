//! Bicubic resize of 8-bit RGB images that reproduces Pillow's `Image.resize(.., BICUBIC)`
//! bit for bit: same filter (a = -0.5), same support scaling when shrinking, the same
//! 22-bit fixed-point coefficients, and the same two passes (horizontal, then vertical)
//! with an 8-bit intermediate. A model trained on Pillow-resized pages then sees the same
//! pixels at inference. With AVX2 both passes are vectorised with the same 32-bit integer
//! arithmetic, so the bytes do not change (`CRANE_RESIZE_SCALAR=1` forces the plain path).

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Per output position: first input index and tap count; fixed-point taps, `ks` per position
/// (one more than the widest window, so a pair of taps can always be read).
fn coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let ks = ksize + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ks];
    let mut k = vec![0f64; ksize];
    let ss = 1.0 / filterscale;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate().take(xmax) {
            *kx = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *kx;
        }
        for (x, kx) in k.iter().enumerate().take(xmax) {
            let v = if ww != 0.0 { kx / ww } else { *kx };
            let f = v * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ks + x] = if v < 0.0 { (f - 0.5) as i32 } else { (f + 0.5) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (bounds, kk, ks)
}

const HALF: i32 = 1 << (PRECISION_BITS - 1);

#[inline(always)]
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

fn use_simd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::env::var("CRANE_RESIZE_SCALAR").map(|v| v != "1").unwrap_or(true)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// One output pixel of the horizontal pass.
#[inline(always)]
fn hpixel(row: &[u8], xmin: usize, k: &[i32], px: &mut [u8]) {
    let (mut s0, mut s1, mut s2) = (HALF, HALF, HALF);
    for (p, &c) in row[xmin * 3..(xmin + k.len()) * 3].chunks_exact(3).zip(k) {
        s0 += p[0] as i32 * c;
        s1 += p[1] as i32 * c;
        s2 += p[2] as i32 * c;
    }
    px[0] = clip8(s0); px[1] = clip8(s1); px[2] = clip8(s2);
}

/// Output rows `y0..` of the horizontal pass into `out` (whole rows of `ow * 3`).
fn hpass(src: &[u8], w: usize, ow: usize, bounds: &[(usize, usize)], kk: &[i32], ks: usize, y0: usize, out: &mut [u8], simd: bool) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: only set when AVX2 was detected.
        unsafe { avx::hpass(src, w, ow, bounds, kk, ks, y0, out) };
        return;
    }
    let _ = simd;
    for (y, orow) in out.chunks_exact_mut(ow * 3).enumerate() {
        let row = &src[(y0 + y) * w * 3..(y0 + y + 1) * w * 3];
        for (xx, px) in orow.chunks_exact_mut(3).enumerate() {
            let (xmin, n) = bounds[xx];
            hpixel(row, xmin, &kk[xx * ks..xx * ks + n], px);
        }
    }
}

/// Output rows `y0..` of the vertical pass into `out` (whole rows of `stride`).
fn vpass(tmp: &[u8], stride: usize, bounds: &[(usize, usize)], kk: &[i32], ks: usize, y0: usize, out: &mut [u8], simd: bool) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: only set when AVX2 was detected.
        unsafe { avx::vpass(tmp, stride, bounds, kk, ks, y0, out) };
        return;
    }
    let _ = simd;
    let mut acc = vec![0i32; stride];
    for (y, orow) in out.chunks_exact_mut(stride).enumerate() {
        let (ymin, n) = bounds[y0 + y];
        acc.iter_mut().for_each(|a| *a = HALF);
        for (t, &c) in kk[(y0 + y) * ks..(y0 + y) * ks + n].iter().enumerate() {
            let row = &tmp[(ymin + t) * stride..(ymin + t + 1) * stride];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a += p as i32 * c;
            }
        }
        for (o, &a) in orow.iter_mut().zip(&acc) {
            *o = clip8(a);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use std::arch::x86_64::*;

    /// Two output pixels per step, two taps per multiply-add. A 22-bit tap `c` is split as
    /// `c = hi * 256 + lo` (both fit 16 bits), so `sum(p * c) = (sum(p * hi) << 8) + sum(p * lo)`
    /// in 32-bit arithmetic: the same integers as the plain loop.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn hpass(src: &[u8], w: usize, ow: usize, bounds: &[(usize, usize)], kk: &[i32], ks: usize, y0: usize, out: &mut [u8]) {
        let rows = out.len() / (ow * 3);
        let scalar_px = |y: usize, xx: usize, out: &mut [u8]| {
            let row = &src[(y0 + y) * w * 3..(y0 + y + 1) * w * 3];
            let (xmin, n) = bounds[xx];
            let o = (y * ow + xx) * 3;
            hpixel(row, xmin, &kk[xx * ks..xx * ks + n], &mut out[o..o + 3]);
        };
        // Per pair of output pixels: tap pairs to run, bytes needed from the row start, source
        // offsets, and the split taps laid out as [c0 c1 c0 c1 c0 c1 0 0] per pixel.
        let (pairs, tp) = (ow / 2, ks / 2);
        let mut steps = vec![(0usize, 0usize, 0usize, 0usize); pairs];
        let mut tab = vec![0i16; pairs * tp * 32];
        let mut fits = true;
        for j in 0..pairs {
            let ((xa, na), (xb, nb)) = (bounds[2 * j], bounds[2 * j + 1]);
            let np = na.max(nb).div_ceil(2).max(1);
            steps[j] = (np, (xa.max(xb) + 2 * np) * 3 + 2, xa * 3, xb * 3);
            for t in 0..np {
                let e = &mut tab[(j * tp + t) * 32..(j * tp + t + 1) * 32];
                for (half, xx) in [2 * j, 2 * j + 1].into_iter().enumerate() {
                    for i in 0..2 {
                        let c = kk[xx * ks + 2 * t + i];
                        fits &= (c >> 8) == ((c >> 8) as i16) as i32;
                        for ch in 0..3 {
                            e[half * 8 + ch * 2 + i] = (c >> 8) as i16;
                            e[16 + half * 8 + ch * 2 + i] = (c & 255) as i16;
                        }
                    }
                }
            }
        }
        if !fits {
            for y in 0..rows {
                for xx in 0..ow { scalar_px(y, xx, out); }
            }
            return;
        }
        // [r0 g0 b0 r1 g1 b1 . .] -> 16-bit [r0 r1 g0 g1 b0 b1 0 0]
        let shuf = _mm256_setr_epi8(0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1, 0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1);
        let half = _mm256_setr_epi32(HALF, HALF, HALF, 0, HALF, HALF, HALF, 0);
        for y in 0..rows {
            let row0 = (y0 + y) * w * 3;
            for (j, &(np, need, oa, ob)) in steps.iter().enumerate() {
                let o = (y * ow + 2 * j) * 3;
                if row0 + need > src.len() || o + 8 > out.len() {
                    scalar_px(y, 2 * j, out);
                    scalar_px(y, 2 * j + 1, out);
                    continue;
                }
                let (pa, pb) = (src.as_ptr().add(row0 + oa), src.as_ptr().add(row0 + ob));
                let tb = tab.as_ptr().add(j * tp * 32) as *const __m256i;
                let (mut hi, mut lo) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                for t in 0..np {
                    let px = _mm256_set_m128i(_mm_loadl_epi64(pb.add(t * 6) as *const __m128i), _mm_loadl_epi64(pa.add(t * 6) as *const __m128i));
                    let px = _mm256_shuffle_epi8(px, shuf);
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(px, _mm256_loadu_si256(tb.add(2 * t))));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(px, _mm256_loadu_si256(tb.add(2 * t + 1))));
                }
                let s = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(hi, 8), lo), half);
                let s = _mm256_srai_epi32(s, PRECISION_BITS as i32);
                let s = _mm256_packs_epi32(s, s);
                let s = _mm256_packus_epi16(s, s);
                let a = _mm_cvtsi128_si32(_mm256_castsi256_si128(s)) as u32 as u64;
                let b = _mm_cvtsi128_si32(_mm256_extracti128_si256(s, 1)) as u32 as u64;
                // Six pixel bytes and two zeros that belong to the next pair, written right after.
                (out.as_mut_ptr().add(o) as *mut u64).write_unaligned(a | (b << 24));
            }
            if ow % 2 == 1 {
                scalar_px(y, ow - 1, out);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn vpass(tmp: &[u8], stride: usize, bounds: &[(usize, usize)], kk: &[i32], ks: usize, y0: usize, out: &mut [u8]) {
        let half = _mm256_set1_epi32(HALF);
        let rows = out.len() / stride;
        let mut cs = [_mm256_setzero_si256(); 64];
        for y in 0..rows {
            let (ymin, n) = bounds[y0 + y];
            let k = &kk[(y0 + y) * ks..(y0 + y) * ks + n];
            assert!((ymin + n) * stride <= tmp.len());
            let orow = &mut out[y * stride..(y + 1) * stride];
            let vec_ok = n <= cs.len();
            for (c, &v) in cs.iter_mut().zip(k) { *c = _mm256_set1_epi32(v); }
            let base = tmp.as_ptr().add(ymin * stride);
            let mut x = 0usize;
            if vec_ok {
                // 16 samples per step, every tap accumulated in registers.
                while x + 16 <= stride {
                    let (mut a0, mut a1) = (half, half);
                    for (t, c) in cs.iter().enumerate().take(n) {
                        let p = base.add(t * stride + x);
                        a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)), *c));
                        a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(8) as *const __m128i)), *c));
                    }
                    let a0 = _mm256_srai_epi32(a0, PRECISION_BITS as i32);
                    let a1 = _mm256_srai_epi32(a1, PRECISION_BITS as i32);
                    // packs works per 128-bit half: restore the order afterwards.
                    let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(a0, a1), 0b11011000);
                    let p = _mm256_packus_epi16(p, p);
                    let p = _mm256_permute4x64_epi64(p, 0b11011000);
                    _mm_storeu_si128(orow.as_mut_ptr().add(x) as *mut __m128i, _mm256_castsi256_si128(p));
                    x += 16;
                }
            }
            for x in x..stride {
                let mut a = HALF;
                for (t, &c) in k.iter().enumerate() {
                    a += *base.add(t * stride + x) as i32 * c;
                }
                orow[x] = clip8(a);
            }
        }
    }
}

/// `src`: h*w*3 RGB; `out` becomes oh*ow*3. `threads` > 1 splits the rows among that many threads.
pub fn resize_bicubic_rgb_into(src: &[u8], w: usize, h: usize, ow: usize, oh: usize, threads: usize, out: &mut Vec<u8>) {
    assert_eq!(src.len(), w * h * 3);
    let simd = use_simd();
    let fit = |v: &mut Vec<u8>, n: usize| {
        v.truncate(n);
        v.resize(n, 0);
    };
    let split = |total_rows: usize, row_len: usize, out: &mut [u8], f: &(dyn Fn(usize, &mut [u8]) + Sync)| {
        let t = threads.clamp(1, total_rows.max(1));
        if t == 1 {
            f(0, out);
        } else {
            let per = total_rows.div_ceil(t);
            std::thread::scope(|sc| {
                for (i, part) in out.chunks_mut(per * row_len).enumerate() {
                    sc.spawn(move || f(i * per, part));
                }
            });
        }
    };
    let horizontal = |src: &[u8], out: &mut [u8]| {
        let (bounds, kk, ks) = coeffs(w, ow);
        split(h, ow * 3, out, &|y0, part| hpass(src, w, ow, &bounds, &kk, ks, y0, part, simd));
    };
    let vertical = |tmp: &[u8], out: &mut [u8]| {
        let (bounds, kk, ks) = coeffs(h, oh);
        split(oh, ow * 3, out, &|y0, part| vpass(tmp, ow * 3, &bounds, &kk, ks, y0, part, simd));
    };
    // Horizontal first, then vertical; a pass whose size does not change is skipped (as Pillow does).
    fit(out, oh * ow * 3);
    match (ow == w, oh == h) {
        (true, true) => out.copy_from_slice(src),
        (false, true) => horizontal(src, out),
        (true, false) => vertical(src, out),
        (false, false) => {
            let mut tmp = super::bufpool::take(h * ow * 3);
            horizontal(src, &mut tmp);
            vertical(&tmp, out);
            super::bufpool::give(tmp);
        }
    }
}

/// Single-threaded resize into a new buffer.
pub fn resize_bicubic_rgb(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let mut out = Vec::new();
    resize_bicubic_rgb_into(src, w, h, ow, oh, 1, &mut out);
    out
}
