//! page_bench <model> <reps> <out.bin|-> <img>... : pages-only encode timing (warm) + raw f32 dump.
use crane_core::models::col_embedder::ColEmbedder;
use std::io::Write;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut m = ColEmbedder::from_local(&a[1], false, true)?;
    if let Some(d) = std::env::var("CRANE_DIMS").ok().and_then(|v| v.parse().ok()) { m.set_dims(d); }
    let reps: usize = a[2].parse()?;
    let imgs: Vec<Vec<u8>> = a[4..].iter().map(std::fs::read).collect::<Result<_, _>>()?;
    let refs: Vec<&[u8]> = imgs.iter().map(|v| v.as_slice()).collect();
    m.encode_images_from_bytes(&refs[..refs.len().min(3)])?;
    m.device().synchronize()?;
    let mut best = f64::MAX;
    let mut out = vec![];
    for _ in 0..reps {
        let t = std::time::Instant::now();
        out = m.encode_images_from_bytes(&refs)?;
        m.device().synchronize()?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    let toks: usize = out.iter().map(|e| e.dim(0).unwrap()).sum();
    println!("BENCH {} pags, {:.0} tok/pag, {:.1} ms/pag (mejor de {reps})", refs.len(), toks as f64 / refs.len() as f64, best * 1e3 / refs.len() as f64);
    if a[3] != "-" {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3])?);
        for e in &out {
            let (n, d) = e.dims2()?;
            f.write_all(&(n as u32).to_le_bytes())?; f.write_all(&(d as u32).to_le_bytes())?;
            for x in e.to_dtype(candle_core::DType::F32)?.flatten_all()?.to_vec1::<f32>()? { f.write_all(&x.to_le_bytes())?; }
        }
    }
    Ok(())
}
