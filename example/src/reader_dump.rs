//! reader_dump <model_dir> <questions.txt> <out.bin|-> [cpu|cuda|fast] : per line u32 n, u32 d, then n*d f32.
//! Prints the median and p95 time per question (tokenizer included).
use crane_core::models::query_reader::QueryReader;
use std::io::Write;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.get(4).map(|s| s == "cuda").unwrap_or(false) { candle_core::Device::new_cuda(0)? } else { candle_core::Device::Cpu };
    let dims: usize = std::env::var("CRANE_DIMS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let fast = if a.get(4).map(|s| s == "fast").unwrap_or(false) { Some(crane_core::models::query_reader_fast::FastReader::load(&a[1], dims, 0)?) } else { None };
    let m = QueryReader::load(&a[1], dims, &dev)?;
    let enc = |q: &str| -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(match &fast { Some(f) => { let (v, _) = f.encode(q)?; v.chunks(dims).map(|c| c.to_vec()).collect() } None => m.encode(q)?.to_vec2::<f32>()? })
    };
    let qs: Vec<String> = std::fs::read_to_string(&a[2])?.lines().map(String::from).collect();
    let mut f: Option<std::io::BufWriter<std::fs::File>> = if a[3] == "-" { None } else { Some(std::io::BufWriter::new(std::fs::File::create(&a[3])?)) };
    for q in qs.iter().take(5) { enc(q)?; }
    let (mut ms, mut toks) = (Vec::with_capacity(qs.len()), 0usize);
    for q in &qs {
        let t = std::time::Instant::now();
        let v = enc(q)?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        toks += v.len();
        if let Some(f) = f.as_mut() {
            f.write_all(&(v.len() as u32).to_le_bytes())?; f.write_all(&(dims as u32).to_le_bytes())?;
            for r in &v { for x in r { f.write_all(&x.to_le_bytes())?; } }
        }
    }
    if let Some(mut f) = f { f.flush()?; }
    if fast.is_some() {
        let p: Vec<f64> = crane_core::models::query_reader_fast::PROF.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / (qs.len() + 5) as f64).collect();
        println!("PROF per question: linear {:.2} ms | attention {:.2} ms | rest {:.2} ms", p[0], p[1], p[2] - p[0] - p[1]);
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("BENCH questions {} | vectors/question {:.1} | median {:.2} ms | p95 {:.2} ms | mean {:.2} ms",
        qs.len(), toks as f64 / qs.len() as f64, ms[ms.len() / 2], ms[ms.len() * 95 / 100], ms.iter().sum::<f64>() / ms.len() as f64);
    Ok(())
}
