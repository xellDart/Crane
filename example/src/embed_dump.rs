//! embed_dump <model> <list.txt> <out.bin> : per image (or per text line with DUMP_QUERIES=1), u32 n, u32 d, then n*d bf16 (image tokens + prompt).
use crane_core::models::col_embedder::ColEmbedder;
use std::io::Write;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut m = ColEmbedder::from_local(&a[1], false, true)?;
    if let Some(d) = std::env::var("CRANE_DIMS").ok().and_then(|v| v.parse().ok()) { m.set_dims(d); }
    let list: Vec<String> = std::fs::read_to_string(&a[2])?.lines().map(String::from).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3])?);
    let t = std::time::Instant::now();
    for (i, c) in list.chunks(32).enumerate() {
        let out = if std::env::var("DUMP_QUERIES").is_ok() { m.encode_queries(&c.iter().map(|x| x.as_str()).collect::<Vec<_>>())? } else { m.encode_images(c)? };
        for e in out {
            let (n, d) = e.dims2()?;
            let v = e.to_dtype(candle_core::DType::BF16)?.flatten_all()?.to_vec1::<half::bf16>()?;
            anyhow::ensure!(v.iter().all(|x| x.is_finite()), "non-finite embedding in chunk {i}");
            f.write_all(&(n as u32).to_le_bytes())?; f.write_all(&(d as u32).to_le_bytes())?;
            for x in v { f.write_all(&x.to_le_bytes())?; }
        }
        if i % 20 == 0 { println!("{} / {} {:.0}s", (i + 1) * 32, list.len(), t.elapsed().as_secs_f64()); }
    }
    f.flush()?; println!("FIN {} {:.0}s", list.len(), t.elapsed().as_secs_f64());
    Ok(())
}
