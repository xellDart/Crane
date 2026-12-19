//! search_bench <pages.bin> <queries.bin> [scores.bin] : MaxSim on the CPU.
//! pages: u32 n, u32 d, n*d bf16 per page. queries: u32 n, u32 d, n*d f32 per query.
use crane_core::utils::maxsim::Packed;
use std::io::Write;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let read = |p: &str, half: bool| -> anyhow::Result<(Vec<Vec<f32>>, usize)> {
        let b = std::fs::read(p)?;
        let (mut o, mut v, mut dim) = (0usize, Vec::new(), 0usize);
        while o < b.len() {
            let n = u32::from_le_bytes(b[o..o + 4].try_into()?) as usize;
            let d = u32::from_le_bytes(b[o + 4..o + 8].try_into()?) as usize;
            o += 8; dim = d;
            let x: Vec<f32> = if half {
                b[o..o + 2 * n * d].chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
            } else {
                b[o..o + 4 * n * d].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            };
            o += if half { 2 } else { 4 } * n * d;
            v.push(x);
        }
        Ok((v, dim))
    };
    let (pages, d) = read(&a[1], true)?;
    let (qs, _) = read(&a[2], false)?;
    let refs: Vec<&[f32]> = pages.iter().map(|p| p.as_slice()).collect();
    // The same pages as raw bf16 (how an index is stored).
    let raw: Vec<Vec<u16>> = pages.iter().map(|p| p.iter().map(|x| (x.to_bits() >> 16) as u16).collect()).collect();
    let rawr: Vec<&[u16]> = raw.iter().map(|p| p.as_slice()).collect();
    let cells = pages.iter().map(|p| p.len() / d).sum::<usize>() as f64 / pages.len() as f64;
    let qv = qs.iter().map(|q| q.len() / d).sum::<usize>() as f64 / qs.len() as f64;
    let per = |t: std::time::Instant| 1e6 * t.elapsed().as_secs_f64() / (qs.len() * pages.len()) as f64;
    let t = std::time::Instant::now();
    let mut all: Vec<Vec<f32>> = Vec::new();
    for q in &qs { let k = Packed::new(q, d); all.push(raw.iter().map(|p| k.score(p)).collect()); }
    let one = per(t);
    let t = std::time::Instant::now();
    for q in &qs { let k = Packed::new(q, d); std::hint::black_box(refs.iter().map(|p| k.score(p)).sum::<f32>()); }
    let one32 = per(t);
    let t = std::time::Instant::now();
    for q in &qs { std::hint::black_box(Packed::new(q, d).score_many(&rawr)); }
    let many = per(t);
    println!("BENCH pages {} ({cells:.0} vectors) | queries {} ({qv:.1} vectors) | 1 thread: bf16 pages {one:.1} us/page, f32 pages {one32:.1} | {} threads: {many:.1} us/page = {:.2} ms per 100 pages",
        pages.len(), qs.len(), rayon::current_num_threads(), many / 10.0);
    if let Some(p) = a.get(3) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
        for r in &all { for x in r { f.write_all(&x.to_le_bytes())?; } }
    }
    Ok(())
}
