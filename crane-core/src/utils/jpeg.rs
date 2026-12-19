//! JPEG decoder (8-bit Huffman: baseline, extended sequential and progressive) whose output
//! is bit-identical to libjpeg-turbo with its default settings, which is what Pillow uses:
//! the accurate integer IDCT (`jidctint`), "fancy" triangle chroma upsampling and the
//! fixed-point YCbCr -> RGB tables. A model trained on Pillow-decoded pages then sees
//! exactly the same pixels at inference, with no C dependency. With AVX2 the IDCT, the
//! upsampling and the colour conversion are vectorised; the results do not change.
//!
//! Unsupported streams (arithmetic coding, lossless, 12-bit, 4 components, fractional
//! sampling ratios) return `Ok(None)` so the caller can fall back to a generic decoder.

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub struct Image {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

type Res<T> = std::result::Result<T, String>;

/// Nanoseconds per stage (scans, progressive IDCT, upsample + colour), for benchmarks.
pub static PROF: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
fn prof(i: usize, t: std::time::Instant) -> std::time::Instant {
    PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    std::time::Instant::now()
}

/// AVX2 paths on, unless `CRANE_JPEG_SCALAR=1` (both give the same bytes).
fn use_simd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::env::var("CRANE_JPEG_SCALAR").map(|v| v != "1").unwrap_or(true)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

struct Huff {
    /// 9-bit lookahead: (code length, symbol); length 0 = longer code.
    fast: [(u8, u8); 512],
    /// 9-bit lookahead for AC codes whose value bits also fit: value << 8 | run << 4 | total bits.
    fast_ac: [i16; 512],
    maxcode: [i32; 18],
    valoff: [i32; 17],
    vals: Vec<u8>,
}

impl Huff {
    fn new(counts: &[u8; 16], vals: &[u8]) -> Res<Self> {
        let mut h = Huff { fast: [(0, 0); 512], fast_ac: [0; 512], maxcode: [-1; 18], valoff: [0; 17], vals: vals.to_vec() };
        let (mut code, mut p) = (0i32, 0usize);
        for l in 1..=16usize {
            let n = counts[l - 1] as usize;
            if n > 0 {
                h.valoff[l] = p as i32 - code;
                for i in 0..n {
                    if l <= 9 {
                        let first = ((code as usize + i) << (9 - l)) & 511;
                        for f in first..first + (1 << (9 - l)) {
                            h.fast[f] = (l as u8, *vals.get(p + i).ok_or("bad DHT")?);
                        }
                    }
                }
                p += n;
                code += n as i32;
                h.maxcode[l] = code - 1;
            }
            if code > (1 << l) { return Err("bad Huffman code lengths".into()); }
            code <<= 1;
        }
        h.maxcode[17] = i32::MAX;
        if p > vals.len() { return Err("bad DHT".into()); }
        for i in 0..512usize {
            let (len, rs) = h.fast[i];
            let (len, run, mag) = (len as usize, (rs >> 4) as i32, (rs & 15) as usize);
            if len != 0 && mag != 0 && len + mag <= 9 {
                let mut k = (((i << len) & 511) >> (9 - mag)) as i32;
                if k < (1 << (mag - 1)) { k += (-1i32 << mag) + 1; }
                if (-128..=127).contains(&k) { h.fast_ac[i] = (k * 256 + run * 16 + (len + mag) as i32) as i16; }
            }
        }
        Ok(h)
    }
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
    marker: bool,
}

impl<'a> Bits<'a> {
    /// After this at least 32 bits are available (zeros once the entropy data ends).
    #[inline(always)]
    fn refill(&mut self) {
        if self.n < 32 {
            if !self.marker {
                if let Some(c) = self.d.get(self.pos..self.pos + 4) {
                    let w = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                    let x = !w;
                    // No 0xFF among the four bytes: take them in one go.
                    if x.wrapping_sub(0x0101_0101) & w & 0x8080_8080 == 0 {
                        self.buf = (self.buf << 32) | w as u64;
                        self.n += 32;
                        self.pos += 4;
                        return;
                    }
                }
            }
            self.fill_slow();
        }
    }
    #[cold]
    fn fill_slow(&mut self) {
        while self.n <= 48 {
            let mut b = 0u8;
            if !self.marker {
                match self.d.get(self.pos) {
                    Some(&0xFF) => match self.d.get(self.pos + 1) {
                        Some(&0) => { b = 0xFF; self.pos += 2; }
                        // A marker (or the end): the entropy data is over, feed zeros.
                        _ => self.marker = true,
                    },
                    Some(&x) => { b = x; self.pos += 1; }
                    None => self.marker = true,
                }
            }
            self.buf = (self.buf << 8) | b as u64;
            self.n += 8;
        }
    }
    #[inline(always)]
    fn get(&mut self, k: u32) -> i32 {
        if k == 0 { return 0; }
        if self.n < k { self.fill_slow(); }
        self.n -= k;
        ((self.buf >> self.n) & ((1u64 << k) - 1)) as i32
    }
    /// Needs 16 bits available.
    #[inline(always)]
    fn symbol(&mut self, h: &Huff) -> Res<u8> {
        if self.n < 16 { self.fill_slow(); }
        let look = ((self.buf >> (self.n - 9)) & 511) as usize;
        let (l, s) = h.fast[look];
        if l != 0 {
            self.n -= l as u32;
            return Ok(s);
        }
        self.symbol_long(h)
    }
    #[inline(never)]
    fn symbol_long(&mut self, h: &Huff) -> Res<u8> {
        let mut l = 10usize;
        let mut code = ((self.buf >> (self.n - 10)) & 1023) as i32;
        while l <= 16 && code > h.maxcode[l] {
            l += 1;
            code = ((self.buf >> (self.n - l as u32)) & ((1u64 << l) - 1)) as i32;
        }
        if l > 16 { return Err("bad Huffman code".into()); }
        self.n -= l as u32;
        h.vals.get((code + h.valoff[l]) as usize).copied().ok_or_else(|| "bad Huffman code".to_string())
    }
    /// Byte-align and consume an RSTn marker.
    fn restart(&mut self) {
        // Bytes already taken into the buffer but not used belong before the marker.
        self.n = 0;
        self.buf = 0;
        self.marker = false;
        while self.pos + 1 < self.d.len() && !(self.d[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.d[self.pos + 1])) {
            // Stop at any other real marker: the scan is over.
            if self.d[self.pos] == 0xFF && self.d[self.pos + 1] != 0 && self.d[self.pos + 1] != 0xFF { return; }
            self.pos += 1;
        }
        if self.pos + 1 < self.d.len() { self.pos += 2; }
    }
}

#[inline(always)]
fn extend(r: i32, s: u32) -> i32 {
    if r < (1 << (s - 1)) { r - (1 << s) + 1 } else { r }
}

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// blocks in the padded plane
    bw: usize,
    bh: usize,
    /// blocks that really cover the component (non-interleaved scans)
    wb: usize,
    hb: usize,
    /// samples that belong to the image
    dw: usize,
    dh: usize,
    /// coefficients, kept only for progressive files
    coef: Vec<i16>,
    /// decoded samples, `bw * 8` per row
    plane: Vec<u8>,
    /// quantization table, latched at the component's first scan (as libjpeg does)
    q: Option<[i32; 64]>,
    td: usize,
    ta: usize,
}

const C0_298: i32 = 2446;
const C0_390: i32 = 3196;
const C0_541: i32 = 4433;
const C0_765: i32 = 6270;
const C0_899: i32 = 7373;
const C1_175: i32 = 9633;
const C1_501: i32 = 12299;
const C1_847: i32 = 15137;
const C1_961: i32 = 16069;
const C2_053: i32 = 16819;
const C2_562: i32 = 20995;
const C3_072: i32 = 25172;

#[inline(always)]
fn idct_1d(i: [i32; 8]) -> ([i32; 4], [i32; 4]) {
    // Even part.
    let z1 = (i[2] + i[6]) * C0_541;
    let t2 = z1 - i[6] * C1_847;
    let t3 = z1 + i[2] * C0_765;
    let t0 = (i[0] + i[4]) << 13;
    let t1 = (i[0] - i[4]) << 13;
    let (t10, t13, t11, t12) = (t0 + t3, t0 - t3, t1 + t2, t1 - t2);
    // Odd part.
    let (mut o0, mut o1, mut o2, mut o3) = (i[7], i[5], i[3], i[1]);
    let (z1, z2, z3, z4) = (o0 + o3, o1 + o2, o0 + o2, o1 + o3);
    let z5 = (z3 + z4) * C1_175;
    o0 *= C0_298;
    o1 *= C2_053;
    o2 *= C3_072;
    o3 *= C1_501;
    let (z1, z2) = (-z1 * C0_899, -z2 * C2_562);
    let (z3, z4) = (-z3 * C1_961 + z5, -z4 * C0_390 + z5);
    o0 += z1 + z3;
    o1 += z2 + z4;
    o2 += z2 + z3;
    o3 += z1 + z4;
    ([t10, t11, t12, t13], [o3, o2, o1, o0])
}

#[inline(always)]
fn clamp8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// libjpeg's `jpeg_idct_islow`: dequantize, two fixed-point passes, +128, clamp.
fn idct_scalar(coef: &[i16; 64], q: &[i32; 64], out: &mut [u8], stride: usize) {
    let mut ws = [0i32; 64];
    for c in 0..8 {
        let col = |r: usize| coef[r * 8 + c] as i32 * q[r * 8 + c];
        let (e, o) = idct_1d([col(0), col(1), col(2), col(3), col(4), col(5), col(6), col(7)]);
        for k in 0..4 {
            ws[k * 8 + c] = (e[k] + o[k] + (1 << 10)) >> 11;
            ws[(7 - k) * 8 + c] = (e[k] - o[k] + (1 << 10)) >> 11;
        }
    }
    for r in 0..8 {
        let w = &ws[r * 8..r * 8 + 8];
        let (e, o) = idct_1d([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        let row = &mut out[r * stride..r * stride + 8];
        for k in 0..4 {
            row[k] = clamp8(((e[k] + o[k] + (1 << 17)) >> 18) + 128);
            row[7 - k] = clamp8(((e[k] - o[k] + (1 << 17)) >> 18) + 128);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use std::arch::x86_64::*;

    macro_rules! mul { ($a:expr, $c:expr) => { _mm256_mullo_epi32($a, _mm256_set1_epi32($c)) }; }

    /// One 1-D pass on eight lanes at once; same integer formula as `idct_1d`.
    #[inline(always)]
    unsafe fn pass(i: [__m256i; 8], shift: i32) -> [__m256i; 8] {
        let (add, sub) = (_mm256_add_epi32, _mm256_sub_epi32);
        let z1 = mul!(add(i[2], i[6]), C0_541);
        let t2 = sub(z1, mul!(i[6], C1_847));
        let t3 = add(z1, mul!(i[2], C0_765));
        let t0 = _mm256_slli_epi32(add(i[0], i[4]), 13);
        let t1 = _mm256_slli_epi32(sub(i[0], i[4]), 13);
        let e = [add(t0, t3), add(t1, t2), sub(t1, t2), sub(t0, t3)];
        let (o0, o1, o2, o3) = (i[7], i[5], i[3], i[1]);
        let (z1, z2, z3, z4) = (add(o0, o3), add(o1, o2), add(o0, o2), add(o1, o3));
        let z5 = mul!(add(z3, z4), C1_175);
        let (o0, o1, o2, o3) = (mul!(o0, C0_298), mul!(o1, C2_053), mul!(o2, C3_072), mul!(o3, C1_501));
        let (z1, z2) = (mul!(z1, -C0_899), mul!(z2, -C2_562));
        let (z3, z4) = (add(mul!(z3, -C1_961), z5), add(mul!(z4, -C0_390), z5));
        let o = [add(o3, add(z1, z4)), add(o2, add(z2, z3)), add(o1, add(z2, z4)), add(o0, add(z1, z3))];
        let round = _mm256_set1_epi32(1 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift);
        let mut r = [_mm256_setzero_si256(); 8];
        for k in 0..4 {
            r[k] = _mm256_sra_epi32(add(add(e[k], o[k]), round), sh);
            r[7 - k] = _mm256_sra_epi32(add(sub(e[k], o[k]), round), sh);
        }
        r
    }

    #[inline(always)]
    unsafe fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);
        [
            _mm256_permute2x128_si256(u0, u4, 0x20), _mm256_permute2x128_si256(u1, u5, 0x20),
            _mm256_permute2x128_si256(u2, u6, 0x20), _mm256_permute2x128_si256(u3, u7, 0x20),
            _mm256_permute2x128_si256(u0, u4, 0x31), _mm256_permute2x128_si256(u1, u5, 0x31),
            _mm256_permute2x128_si256(u2, u6, 0x31), _mm256_permute2x128_si256(u3, u7, 0x31),
        ]
    }

    /// `out` must hold `7 * stride + 8` bytes.
    #[target_feature(enable = "avx2")]
    pub unsafe fn idct(coef: &[i16; 64], q: &[i32; 64], out: &mut [u8], stride: usize) {
        assert!(out.len() >= 7 * stride + 8);
        let mut v = [_mm256_setzero_si256(); 8];
        for (r, x) in v.iter_mut().enumerate() {
            let c = _mm256_cvtepi16_epi32(_mm_loadu_si128(coef.as_ptr().add(r * 8) as *const __m128i));
            *x = _mm256_mullo_epi32(c, _mm256_loadu_si256(q.as_ptr().add(r * 8) as *const __m256i));
        }
        // Columns (lanes = columns), then rows (lanes = rows), then back to row vectors.
        let v = transpose(pass(transpose(pass(v, 11)), 18));
        let c128 = _mm256_set1_epi32(128);
        for (r, x) in v.iter().enumerate() {
            let x = _mm256_add_epi32(*x, c128);
            let p = _mm256_packs_epi32(x, x);
            let p = _mm256_packus_epi16(p, p);
            let b = _mm_unpacklo_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            _mm_storel_epi64(out.as_mut_ptr().add(r * stride) as *mut __m128i, b);
        }
    }

    /// YCbCr -> RGB for as many pixels as fit in whole vectors; returns how many were done.
    #[inline(always)]
    pub unsafe fn ycc_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize {
        let w = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
        let (k_rr, k_bb, k_gb, k_gr) = (_mm256_set1_epi32(91881), _mm256_set1_epi32(116130), _mm256_set1_epi32(-22554), _mm256_set1_epi32(-46802));
        let (half, c128, zero) = (_mm256_set1_epi32(32768), _mm256_set1_epi32(128), _mm256_setzero_si256());
        let shuf = _mm256_setr_epi8(0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1, 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1);
        let mut x = 0usize;
        // Each step stores 28 bytes for 24 valid ones: keep two pixels for the scalar tail.
        while x + 10 <= w {
            let yy = _mm256_cvtepu8_epi32(_mm_loadl_epi64(y.as_ptr().add(x) as *const __m128i));
            let b = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(cb.as_ptr().add(x) as *const __m128i)), c128);
            let r = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(cr.as_ptr().add(x) as *const __m128i)), c128);
            let rr = _mm256_add_epi32(yy, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(r, k_rr), half), 16));
            let bb = _mm256_add_epi32(yy, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(b, k_bb), half), 16));
            let gg = _mm256_add_epi32(yy, _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(b, k_gb), _mm256_mullo_epi32(r, k_gr)), half), 16));
            let px = _mm256_packus_epi16(_mm256_packs_epi32(rr, gg), _mm256_packs_epi32(bb, zero));
            let px = _mm256_shuffle_epi8(px, shuf);
            _mm_storeu_si128(out.as_mut_ptr().add(3 * x) as *mut __m128i, _mm256_castsi256_si128(px));
            _mm_storeu_si128(out.as_mut_ptr().add(3 * x + 12) as *mut __m128i, _mm256_extracti128_si256(px, 1));
            x += 8;
        }
        x
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn emit(comps: &[Comp], ycc: bool, width: usize, height: usize, rgb: &mut [u8]) {
        emit_impl(comps, ycc, width, height, rgb, true)
    }
}

fn idct_block(coef: &[i16; 64], dc_only: bool, q: &[i32; 64], out: &mut [u8], stride: usize, simd: bool) {
    if dc_only {
        let v = clamp8(((((coef[0] as i32 * q[0]) << 2) + 16) >> 5) + 128);
        for r in 0..8 { out[r * stride..r * stride + 8].fill(v); }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` is only set when AVX2 was detected.
        unsafe { avx::idct(coef, q, out, stride) };
        return;
    }
    let _ = simd;
    idct_scalar(coef, q, out, stride)
}

/// Decode to 8-bit RGB. `Ok(None)`: a JPEG this decoder does not cover.
pub fn decode_rgb(d: &[u8]) -> Res<Option<Image>> {
    let mut rgb = Vec::new();
    Ok(decode_rgb_into(d, &mut rgb)?.map(|(width, height)| Image { rgb, width, height }))
}

/// `decode_rgb` into a caller-supplied buffer (resized to width * height * 3); returns
/// (width, height).
pub fn decode_rgb_into(d: &[u8], rgb: &mut Vec<u8>) -> Res<Option<(usize, usize)>> {
    let mut comps: Vec<Comp> = Vec::new();
    let r = decode_inner(d, rgb, &mut comps);
    for c in comps {
        super::bufpool::give(c.plane);
    }
    r
}

fn decode_inner(d: &[u8], rgb: &mut Vec<u8>, comps: &mut Vec<Comp>) -> Res<Option<(usize, usize)>> {
    if d.len() < 4 || d[0] != 0xFF || d[1] != 0xD8 { return Err("not a JPEG".into()); }
    let simd = use_simd();
    let mut pos = 2usize;
    let mut qt: [Option<[i32; 64]>; 4] = [None; 4];
    let (mut dc, mut ac): ([Option<Huff>; 4], [Option<Huff>; 4]) = (Default::default(), Default::default());
    let (mut width, mut height, mut progressive, mut restart) = (0usize, 0usize, false, 0usize);
    let (mut maxh, mut maxv) = (1usize, 1usize);
    let (mut jfif, mut adobe): (bool, Option<u8>) = (false, None);
    let mut seen_scan = false;
    let be = |p: usize| -> Res<usize> { Ok(((*d.get(p).ok_or("truncated")? as usize) << 8) | *d.get(p + 1).ok_or("truncated")? as usize) };
    loop {
        // Next marker.
        while pos < d.len() && d[pos] != 0xFF { pos += 1; }
        while pos < d.len() && d[pos] == 0xFF { pos += 1; }
        let Some(&m) = d.get(pos) else { break };
        pos += 1;
        match m {
            0xD9 => break,
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            _ => {}
        }
        let len = be(pos)?;
        if len < 2 || pos + len > d.len() { return Err("truncated segment".into()); }
        let seg = &d[pos + 2..pos + len];
        pos += len;
        match m {
            0xC0..=0xC2 => {
                if !comps.is_empty() { return Err("two frames".into()); }
                if seg.len() < 6 || seg[0] != 8 { return Ok(None); }
                progressive = m == 0xC2;
                height = ((seg[1] as usize) << 8) | seg[2] as usize;
                width = ((seg[3] as usize) << 8) | seg[4] as usize;
                let n = seg[5] as usize;
                if (n != 1 && n != 3) || seg.len() < 6 + 3 * n || width == 0 || height == 0 { return Ok(None); }
                for i in 0..n {
                    let s = &seg[6 + 3 * i..];
                    let (h, v) = ((s[1] >> 4) as usize, (s[1] & 15) as usize);
                    if h == 0 || v == 0 || h > 4 || v > 4 || s[2] > 3 { return Err("bad component".into()); }
                    comps.push(Comp { id: s[0], h, v, tq: s[2] as usize, bw: 0, bh: 0, wb: 0, hb: 0, dw: 0, dh: 0, coef: Vec::new(), plane: Vec::new(), q: None, td: 0, ta: 0 });
                }
                maxh = comps.iter().map(|c| c.h).max().unwrap();
                maxv = comps.iter().map(|c| c.v).max().unwrap();
                let (mw, mh) = (width.div_ceil(8 * maxh), height.div_ceil(8 * maxv));
                for c in comps.iter_mut() {
                    // Upsampling handles integral expansion only (libjpeg refuses the rest).
                    if maxh % c.h != 0 || maxv % c.v != 0 { return Ok(None); }
                    c.bw = mw * c.h;
                    c.bh = mh * c.v;
                    c.dw = (width * c.h).div_ceil(maxh);
                    c.dh = (height * c.v).div_ceil(maxv);
                    c.wb = c.dw.div_ceil(8);
                    c.hb = c.dh.div_ceil(8);
                    if progressive { c.coef = vec![0i16; c.bw * c.bh * 64]; }
                    c.plane = super::bufpool::take_zeroed(c.bw * c.bh * 64);
                }
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | 0xCC => return Ok(None),
            0xC4 => {
                let mut s = seg;
                while s.len() >= 17 {
                    let (tc, th) = (s[0] >> 4, (s[0] & 15) as usize);
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&s[1..17]);
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    if th > 3 || tc > 1 || s.len() < 17 + n || n > 256 { return Err("bad DHT".into()); }
                    let h = Huff::new(&counts, &s[17..17 + n])?;
                    if tc == 0 { dc[th] = Some(h) } else { ac[th] = Some(h) }
                    s = &s[17 + n..];
                }
            }
            0xDB => {
                let mut s = seg;
                while !s.is_empty() {
                    let (pq, tq) = (s[0] >> 4, (s[0] & 15) as usize);
                    let n = if pq == 0 { 64 } else { 128 };
                    if tq > 3 || pq > 1 || s.len() < 1 + n { return Err("bad DQT".into()); }
                    let mut t = [0i32; 64];
                    for k in 0..64 {
                        t[ZIGZAG[k]] = if pq == 0 { s[1 + k] as i32 } else { ((s[1 + 2 * k] as i32) << 8) | s[2 + 2 * k] as i32 };
                    }
                    qt[tq] = Some(t);
                    s = &s[1 + n..];
                }
            }
            0xDD => {
                if seg.len() < 2 { return Err("bad DRI".into()); }
                restart = ((seg[0] as usize) << 8) | seg[1] as usize;
            }
            0xE0 => jfif |= seg.len() >= 5 && &seg[..5] == b"JFIF\0",
            0xEE => {
                if seg.len() >= 12 && &seg[..5] == b"Adobe" { adobe = Some(seg[11]); }
            }
            0xDA => {
                if comps.is_empty() { return Err("scan before frame".into()); }
                let ns = *seg.first().ok_or("bad SOS")? as usize;
                if ns == 0 || ns > comps.len() || seg.len() < 1 + 2 * ns + 3 { return Err("bad SOS".into()); }
                let mut order = Vec::with_capacity(ns);
                for i in 0..ns {
                    let (cs, t) = (seg[1 + 2 * i], seg[2 + 2 * i]);
                    let ci = comps.iter().position(|c| c.id == cs).ok_or("bad scan component")?;
                    comps[ci].td = (t >> 4) as usize;
                    comps[ci].ta = (t & 15) as usize;
                    if comps[ci].td > 3 || comps[ci].ta > 3 { return Err("bad table id".into()); }
                    if comps[ci].q.is_none() { comps[ci].q = Some(qt[comps[ci].tq].ok_or("missing quantization table")?); }
                    order.push(ci);
                }
                let (ss, se, ah, al) = (seg[1 + 2 * ns] as usize, seg[2 + 2 * ns] as usize, (seg[3 + 2 * ns] >> 4) as u32, (seg[3 + 2 * ns] & 15) as u32);
                if progressive && (ss > se || se > 63 || al > 13 || (ss == 0 && se != 0) || (ss > 0 && ns != 1)) {
                    return Err("bad progressive scan".into());
                }
                let t = std::time::Instant::now();
                let mut b = Bits { d, pos, buf: 0, n: 0, marker: false };
                scan(comps, &order, &dc, &ac, &mut b, progressive, restart, ss, se, ah, al, maxh, maxv, width, height, simd)?;
                pos = b.pos;
                seen_scan = true;
                prof(0, t);
            }
            _ => {}
        }
    }
    if comps.is_empty() || !seen_scan { return Err("no image data".into()); }

    if progressive {
        // All scans are in: IDCT every block.
        let t = std::time::Instant::now();
        for c in comps.iter_mut() {
            let q = c.q.ok_or("missing quantization table")?;
            let stride = c.bw * 8;
            for by in 0..c.bh {
                for bx in 0..c.bw {
                    let k = (by * c.bw + bx) * 64;
                    let blk: &[i16; 64] = c.coef[k..k + 64].try_into().unwrap();
                    let dc_only = blk[1..].iter().all(|&x| x == 0);
                    idct_block(blk, dc_only, &q, &mut c.plane[by * 8 * stride + bx * 8..], stride, simd);
                }
            }
        }
        prof(1, t);
    }

    let t = std::time::Instant::now();
    let n = width * height * 3;
    rgb.truncate(n);
    rgb.resize(n, 0);
    // Colour space, as libjpeg guesses it.
    let ycc = comps.len() == 3 && {
        let ids = [comps[0].id, comps[1].id, comps[2].id];
        if jfif { true } else if let Some(t) = adobe { t != 0 } else { ids != [b'R', b'G', b'B'] }
    };
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` is only set when AVX2 was detected.
        unsafe { avx::emit(comps, ycc, width, height, rgb) };
        prof(2, t);
        return Ok(Some((width, height)));
    }
    emit_impl(comps, ycc, width, height, rgb, false);
    prof(2, t);
    Ok(Some((width, height)))
}

/// One full-resolution row of a component into `o` (libjpeg "fancy" upsampling where it applies).
#[inline(always)]
fn up_row(c: &Comp, hx: usize, vx: usize, y: usize, sum: &mut [u16], o: &mut [u8]) {
    let stride = c.bw * 8;
    let (dw, dh) = (c.dw, c.dh);
    let row = |y: usize| &c.plane[y * stride..y * stride + dw];
    let (yi, v) = (y / vx, y % vx);
    if hx == 2 && vx == 2 && dw > 2 {
        // The nearer row counts 3, the farther one 1; rows outside repeat the edge.
        let other = if v == 0 { yi.saturating_sub(1) } else { (yi + 1).min(dh - 1) };
        let sum = &mut sum[..dw];
        for ((s, &a), &b) in sum.iter_mut().zip(row(yi)).zip(row(other)) { *s = 3 * a as u16 + b as u16; }
        let o = &mut o[..2 * dw];
        o[0] = ((sum[0] * 4 + 8) >> 4) as u8;
        o[1] = ((sum[0] * 3 + sum[1] + 7) >> 4) as u8;
        for (o, w) in o[2..2 * dw - 2].chunks_exact_mut(2).zip(sum.windows(3)) {
            o[0] = ((w[1] * 3 + w[0] + 8) >> 4) as u8;
            o[1] = ((w[1] * 3 + w[2] + 7) >> 4) as u8;
        }
        o[2 * dw - 2] = ((sum[dw - 1] * 3 + sum[dw - 2] + 8) >> 4) as u8;
        o[2 * dw - 1] = ((sum[dw - 1] * 4 + 7) >> 4) as u8;
    } else if hx == 2 && vx == 1 && dw > 2 {
        let (i, o) = (row(yi), &mut o[..2 * dw]);
        o[0] = i[0];
        o[1] = ((3 * i[0] as u16 + i[1] as u16 + 2) >> 2) as u8;
        for (o, w) in o[2..2 * dw - 2].chunks_exact_mut(2).zip(i.windows(3)) {
            o[0] = ((3 * w[1] as u16 + w[0] as u16 + 1) >> 2) as u8;
            o[1] = ((3 * w[1] as u16 + w[2] as u16 + 2) >> 2) as u8;
        }
        o[2 * dw - 2] = ((3 * i[dw - 1] as u16 + i[dw - 2] as u16 + 1) >> 2) as u8;
        o[2 * dw - 1] = i[dw - 1];
    } else if hx == 1 && vx == 2 {
        let (other, bias) = if v == 0 { (yi.saturating_sub(1), 1) } else { ((yi + 1).min(dh - 1), 2) };
        for ((o, &a), &b) in o[..dw].iter_mut().zip(row(yi)).zip(row(other)) { *o = ((3 * a as u16 + b as u16 + bias) >> 2) as u8; }
    } else {
        // Plain replication (libjpeg's int_upsample, and h2v1 / h2v2 for very narrow components).
        let i = row(yi);
        for (o, &s) in o[..dw * hx].chunks_exact_mut(hx).zip(i) { o.fill(s); }
    }
}

/// Upsample and colour-convert row by row, so the working set stays in cache.
#[inline(always)]
fn emit_impl(comps: &[Comp], ycc: bool, width: usize, height: usize, rgb: &mut [u8], simd: bool) {
    let _ = simd;
    if comps.len() == 1 {
        let stride = comps[0].bw * 8;
        for (y, out) in rgb.chunks_exact_mut(width * 3).enumerate() {
            for (o, &v) in out.chunks_exact_mut(3).zip(&comps[0].plane[y * stride..y * stride + width]) {
                o[0] = v; o[1] = v; o[2] = v;
            }
        }
        return;
    }
    let maxh = comps.iter().map(|c| c.h).max().unwrap();
    let maxv = comps.iter().map(|c| c.v).max().unwrap();
    let cap = comps.iter().map(|c| c.dw * (maxh / c.h)).max().unwrap().max(width) + 32;
    let mut bufs = [vec![0u8; cap], vec![0u8; cap], vec![0u8; cap]];
    let mut sum = vec![0u16; cap];
    for (y, out) in rgb.chunks_exact_mut(width * 3).enumerate().take(height) {
        for (c, buf) in comps.iter().zip(bufs.iter_mut()) {
            let (hx, vx) = (maxh / c.h, maxv / c.v);
            if hx == 1 && vx == 1 {
                let stride = c.bw * 8;
                buf[..width].copy_from_slice(&c.plane[y * stride..y * stride + width]);
            } else {
                up_row(c, hx, vx, y, &mut sum, buf);
            }
        }
        let (a, b, c) = (&bufs[0][..width], &bufs[1][..width], &bufs[2][..width]);
        if ycc {
            let mut x = 0usize;
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: `simd` is only set when AVX2 was detected; the slices bound every access.
                x = unsafe { avx::ycc_row(a, b, c, out) };
            }
            for x in x..width {
                let (yy, cb, cr) = (a[x] as i32, b[x] as i32 - 128, c[x] as i32 - 128);
                out[3 * x] = clamp8(yy + ((91881 * cr + 32768) >> 16));
                out[3 * x + 1] = clamp8(yy + ((-22554 * cb - 46802 * cr + 32768) >> 16));
                out[3 * x + 2] = clamp8(yy + ((116130 * cb + 32768) >> 16));
            }
        } else {
            for x in 0..width { out[3 * x] = a[x]; out[3 * x + 1] = b[x]; out[3 * x + 2] = c[x]; }
        }
    }
}

/// Baseline block: DC difference, then run/size coded AC. Returns whether any AC is non-zero.
#[inline(always)]
fn block_sequential(b: &mut Bits, hd: &Huff, ha: &Huff, pred: &mut i32, blk: &mut [i16; 64]) -> Res<bool> {
    b.refill();
    let s = b.symbol(hd)? as u32;
    if s > 16 { return Err("bad DC size".into()); }
    let diff = if s == 0 { 0 } else { extend(b.get(s), s) };
    *pred = pred.wrapping_add(diff);
    blk[0] = *pred as i16;
    let (mut k, mut any) = (1usize, false);
    while k < 64 {
        b.refill();
        let f = ha.fast_ac[((b.buf >> (b.n - 9)) & 511) as usize] as i32;
        if f != 0 {
            // Code and value bits together in one lookup.
            k += ((f >> 4) & 15) as usize;
            if k > 63 { return Err("bad AC run".into()); }
            b.n -= (f & 15) as u32;
            blk[ZIGZAG[k]] = (f >> 8) as i16;
            any = true;
        } else {
            let rs = b.symbol(ha)?;
            let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
            if s != 0 {
                k += r;
                if k > 63 { return Err("bad AC run".into()); }
                blk[ZIGZAG[k]] = extend(b.get(s), s) as i16;
                any = true;
            } else {
                if r != 15 { break; }
                k += 15;
            }
        }
        k += 1;
    }
    Ok(any)
}

#[allow(clippy::too_many_arguments)]
fn scan(
    comps: &mut [Comp], order: &[usize], dc: &[Option<Huff>; 4], ac: &[Option<Huff>; 4], b: &mut Bits, progressive: bool,
    restart: usize, ss: usize, se: usize, ah: u32, al: u32, maxh: usize, maxv: usize, width: usize, height: usize, simd: bool,
) -> Res<()> {
    let inter = order.len() > 1;
    // MCU grid: interleaved scans use the frame's MCUs, single-component scans one block per MCU.
    let (mw, mh) = if inter { (width.div_ceil(8 * maxh), height.div_ceil(8 * maxv)) } else { (comps[order[0]].wb, comps[order[0]].hb) };
    let mut pred = [0i32; 4];
    let mut eobrun = 0u32;
    let mut left = restart;
    let need_dc = !progressive || ss == 0;
    let need_ac = !progressive || ss > 0;
    for &ci in order {
        if need_dc && (!progressive || ah == 0) && dc[comps[ci].td].is_none() { return Err("missing DC table".into()); }
        if need_ac && ac[comps[ci].ta].is_none() { return Err("missing AC table".into()); }
    }
    for my in 0..mh {
        for mx in 0..mw {
            if restart != 0 {
                if left == 0 {
                    b.restart();
                    pred = [0; 4];
                    eobrun = 0;
                    left = restart;
                }
                left -= 1;
            }
            for (oi, &ci) in order.iter().enumerate() {
                let c = &mut comps[ci];
                let (bh, bv) = if inter { (c.h, c.v) } else { (1, 1) };
                for v in 0..bv {
                    for h in 0..bh {
                        let (bx, by) = if inter { (mx * c.h + h, my * c.v + v) } else { (mx, my) };
                        if !progressive {
                            let (hd, ha) = (dc[c.td].as_ref().unwrap(), ac[c.ta].as_ref().unwrap());
                            let mut blk = [0i16; 64];
                            let any = block_sequential(b, hd, ha, &mut pred[oi], &mut blk)?;
                            let stride = c.bw * 8;
                            let q = c.q.as_ref().unwrap();
                            idct_block(&blk, !any, q, &mut c.plane[by * 8 * stride + bx * 8..], stride, simd);
                            continue;
                        }
                        let k = (by * c.bw + bx) * 64;
                        let blk = &mut c.coef[k..k + 64];
                        b.refill();
                        if ss == 0 {
                            if ah == 0 {
                                let s = b.symbol(dc[c.td].as_ref().unwrap())? as u32;
                                if s > 16 { return Err("bad DC size".into()); }
                                let diff = if s == 0 { 0 } else { extend(b.get(s), s) };
                                pred[oi] = pred[oi].wrapping_add(diff);
                                blk[0] = (pred[oi] << al) as i16;
                            } else if b.get(1) != 0 {
                                blk[0] |= (1i32 << al) as i16;
                            }
                        } else if ah == 0 {
                            // AC first pass.
                            if eobrun > 0 {
                                eobrun -= 1;
                            } else {
                                let ha = ac[c.ta].as_ref().unwrap();
                                let mut k = ss;
                                while k <= se {
                                    b.refill();
                                    let rs = b.symbol(ha)?;
                                    let (r, s) = ((rs >> 4) as u32, (rs & 15) as u32);
                                    if s != 0 {
                                        k += r as usize;
                                        let v = extend(b.get(s), s);
                                        if k > 63 { return Err("bad AC run".into()); }
                                        blk[ZIGZAG[k]] = (v << al) as i16;
                                    } else if r == 15 {
                                        k += 15;
                                    } else {
                                        eobrun = 1 << r;
                                        if r != 0 { eobrun += b.get(r) as u32; }
                                        eobrun -= 1;
                                        break;
                                    }
                                    k += 1;
                                }
                            }
                        } else {
                            // AC refinement.
                            let (p1, m1) = (1i32 << al, -1i32 << al);
                            let ha = ac[c.ta].as_ref().unwrap();
                            let mut k = ss;
                            let refine = |b: &mut Bits, x: &mut i16| {
                                b.refill();
                                if b.get(1) != 0 && (*x as i32 & p1) == 0 {
                                    *x = (*x as i32 + if *x >= 0 { p1 } else { m1 }) as i16;
                                }
                            };
                            if eobrun == 0 {
                                while k <= se {
                                    b.refill();
                                    let rs = b.symbol(ha)?;
                                    let (mut r, s) = ((rs >> 4) as i32, (rs & 15) as i32);
                                    let mut val = 0i32;
                                    if s != 0 {
                                        val = if b.get(1) != 0 { p1 } else { m1 };
                                    } else if r != 15 {
                                        eobrun = 1 << r;
                                        if r != 0 { eobrun += b.get(r as u32) as u32; }
                                        break;
                                    }
                                    while k <= se {
                                        let x = &mut blk[ZIGZAG[k]];
                                        if *x != 0 {
                                            refine(b, x);
                                        } else {
                                            r -= 1;
                                            if r < 0 { break; }
                                        }
                                        k += 1;
                                    }
                                    if val != 0 {
                                        if k > 63 { return Err("bad AC refinement".into()); }
                                        blk[ZIGZAG[k]] = val as i16;
                                    }
                                    k += 1;
                                }
                            }
                            if eobrun > 0 {
                                while k <= se {
                                    let x = &mut blk[ZIGZAG[k]];
                                    if *x != 0 { refine(b, x); }
                                    k += 1;
                                }
                                eobrun -= 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The system libjpeg(-turbo) through a small C shim: the reference this module is checked against.
#[cfg(feature = "libjpeg")]
pub fn decode_rgb_system(bytes: &[u8]) -> Res<Option<Image>> {
    extern "C" {
        fn crane_jpeg_rgb(buf: *const u8, n: std::ffi::c_ulong, out: *mut *mut u8, w: *mut i32, h: *mut i32) -> i32;
        fn crane_jpeg_free(p: *mut u8);
    }
    let (mut out, mut w, mut h) = (std::ptr::null_mut(), 0i32, 0i32);
    // SAFETY: the shim only reads `bytes` and returns a malloc'd w*h*3 buffer on success.
    unsafe {
        match crane_jpeg_rgb(bytes.as_ptr(), bytes.len() as std::ffi::c_ulong, &mut out, &mut w, &mut h) {
            0 => {
                let rgb = std::slice::from_raw_parts(out, w as usize * h as usize * 3).to_vec();
                crane_jpeg_free(out);
                Ok(Some(Image { rgb, width: w as usize, height: h as usize }))
            }
            2 => Ok(None),
            _ => Err("libjpeg: decode failed".into()),
        }
    }
}
