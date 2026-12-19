//! Late-interaction scoring on the CPU: `sum_i max_j <q_i, p_j>`.
//!
//! The query is packed once into blocks of 8*G tokens, so the kernel vectorises across
//! query tokens: each page vector updates all token scores of a block with FMAs and the
//! max is taken lane-wise (no horizontal sums). A block stays in L1 while the page
//! streams by. Pages can stay in bf16 (half the memory traffic of f32; widening is a shift).

/// A page element that widens to f32 exactly.
pub trait Elem: Copy + Sync {
    fn f32(self) -> f32;
}
impl Elem for f32 {
    #[inline(always)]
    fn f32(self) -> f32 { self }
}
/// bf16 stored as raw bits.
impl Elem for u16 {
    #[inline(always)]
    fn f32(self) -> f32 { f32::from_bits((self as u32) << 16) }
}

/// A query ready for scoring.
pub struct Packed {
    /// (groups of 8 tokens, d rows of 8*groups values; missing tokens are zero)
    blocks: Vec<(usize, Vec<f32>)>,
    n: usize,
    d: usize,
    rows: usize,
}

impl Packed {
    /// `q`: n*d row-major.
    pub fn new(q: &[f32], d: usize) -> Self {
        // Six page rows per pass, two groups of 8 tokens per block: 12 accumulators plus the
        // two query vectors fit the 16 registers (fastest of the shapes tried on Zen 3).
        let (rows, maxg) = (6, 2);
        let n = q.len() / d;
        let groups = n.div_ceil(8);
        let nb = groups.div_ceil(maxg);
        let (mut blocks, mut tok) = (Vec::with_capacity(nb), 0usize);
        for b in 0..nb {
            let g = (groups - tok / 8).div_ceil(nb - b);
            let w = 8 * g;
            let mut p = vec![0f32; d * w];
            for i in 0..w.min(n - tok) {
                for (k, &x) in q[(tok + i) * d..(tok + i + 1) * d].iter().enumerate() {
                    p[k * w + i] = x;
                }
            }
            blocks.push((g, p));
            tok += w;
        }
        Self { blocks, n, d, rows }
    }

    /// MaxSim against one page (`p`: np*d row-major).
    pub fn score<E: Elem>(&self, p: &[E]) -> f32 {
        let mut best = [f32::NEG_INFINITY; 16];
        let (mut total, mut left) = (0f32, self.n);
        #[cfg(target_arch = "x86_64")]
        let simd = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let simd = false;
        for (g, q) in &self.blocks {
            let w = 8 * g;
            best[..w].iter_mut().for_each(|b| *b = f32::NEG_INFINITY);
            if simd {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: features checked; `p` holds whole rows of `d`, `q` is d*w, `best` has w slots.
                unsafe {
                    debug_assert_eq!(self.rows, 6);
                    if *g == 2 { kern::<E, 6, 2>(q, p, self.d, &mut best) } else { kern::<E, 6, 1>(q, p, self.d, &mut best) }
                }
            } else {
                let mut acc = [0f32; 16];
                for row in p.chunks_exact(self.d) {
                    acc[..w].iter_mut().for_each(|a| *a = 0.0);
                    for (k, x) in row.iter().enumerate() {
                        let x = x.f32();
                        for (a, q) in acc[..w].iter_mut().zip(&q[k * w..(k + 1) * w]) { *a += q * x; }
                    }
                    for (b, a) in best[..w].iter_mut().zip(&acc[..w]) { if a > b { *b = *a; } }
                }
            }
            let take = w.min(left);
            total += best[..take].iter().sum::<f32>();
            left -= take;
        }
        total
    }

    /// Scores against many pages, in parallel.
    pub fn score_many<E: Elem>(&self, pages: &[&[E]]) -> Vec<f32> {
        use rayon::prelude::*;
        pages.par_iter().map(|p| self.score(p)).collect()
    }
}

/// One block of G groups of 8 query tokens against every page row, R rows per pass.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kern<E: Elem, const R: usize, const G: usize>(q: &[f32], p: &[E], d: usize, best: &mut [f32]) {
    use std::arch::x86_64::*;
    let w = 8 * G;
    let qp = q.as_ptr();
    let mut bv = [_mm256_set1_ps(f32::NEG_INFINITY); G];
    let mut rows = p.chunks_exact(R * d);
    // Rows are widened into an L1 buffer first: broadcasting from memory keeps the
    // FP ports free for the FMAs (a bf16 -> register -> broadcast chain does not).
    let mut buf = vec![0f32; R * d];
    let bp = buf.as_mut_ptr();
    for pp in &mut rows {
        for (i, x) in pp.iter().enumerate() { *bp.add(i) = x.f32(); }
        let mut s = [[_mm256_setzero_ps(); G]; R];
        for k in 0..d {
            let qk = qp.add(k * w);
            for r in 0..R {
                let x = _mm256_broadcast_ss(&*bp.add(r * d + k));
                for g in 0..G {
                    s[r][g] = _mm256_fmadd_ps(_mm256_loadu_ps(qk.add(8 * g)), x, s[r][g]);
                }
            }
        }
        for r in 0..R { for g in 0..G { bv[g] = _mm256_max_ps(bv[g], s[r][g]); } }
    }
    for row in rows.remainder().chunks_exact(d) {
        let mut s = [_mm256_setzero_ps(); G];
        for k in 0..d {
            let x = _mm256_set1_ps((*row.as_ptr().add(k)).f32());
            for g in 0..G { s[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(k * w + 8 * g)), x, s[g]); }
        }
        for g in 0..G { bv[g] = _mm256_max_ps(bv[g], s[g]); }
    }
    for g in 0..G { _mm256_storeu_ps(best.as_mut_ptr().add(8 * g), bv[g]); }
}

/// `q`: nq*d, `p`: np*d (row-major). Returns the MaxSim score.
pub fn maxsim<E: Elem>(q: &[f32], p: &[E], d: usize) -> f32 {
    Packed::new(q, d).score(p)
}
