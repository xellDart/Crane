//! student_dump <model_dir> <list.txt> <out.bin|-> : per image u32 n, u32 d, then n*d bf16.
//! AUTO_ORIENT=0.9 turns pages upright first when the detector is that sure.
//! Decoding runs ahead on a worker thread; prints wall and GPU-side time per page.
use crane_core::models::page_student::{Page, PageStudent};
use std::io::Write;
use std::sync::{mpsc, Arc};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dev = candle_core::Device::new_cuda(0)?;
    let mut m = PageStudent::load(&a[1], &dev)?;
    m.set_auto_orient(std::env::var("AUTO_ORIENT").ok().and_then(|v| v.parse().ok()));
    let m = Arc::new(m);
    let list: Vec<String> = std::fs::read_to_string(&a[2])?.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    if std::env::var("GELU_CHECK").is_ok() {
        let (e, t) = m.gelu_check(&m.prepare(&list[0])?)?;
        println!("GELU epilogue: mean abs diff on the negative tail vs erf {e:.7} | vs tanh {t:.7}");
        return Ok(());
    }
    let threads: usize = std::env::var("DECODE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let (tx, rx) = mpsc::sync_channel::<anyhow::Result<Vec<Page>>>(2);
    let (m2, l2) = (m.clone(), list.clone());
    std::thread::spawn(move || {
        for c in l2.chunks(48) {
            let mut out: Vec<Option<anyhow::Result<Page>>> = (0..c.len()).map(|_| None).collect();
            std::thread::scope(|s| {
                for (ci, slot) in c.chunks(c.len().div_ceil(threads).max(1)).zip(out.chunks_mut(c.len().div_ceil(threads).max(1))) {
                    let m = &m2;
                    s.spawn(move || for (p, o) in ci.iter().zip(slot.iter_mut()) { *o = Some(m.prepare(p).map_err(anyhow::Error::from)); });
                }
            });
            if tx.send(out.into_iter().map(|o| o.unwrap()).collect()).is_err() { return; }
        }
    });
    let mut f: Option<std::io::BufWriter<std::fs::File>> = if a[3] == "-" { None } else { Some(std::io::BufWriter::new(std::fs::File::create(&a[3])?)) };
    // Warm-up: tunes the GEMMs for the first page shape before timing.
    let (t0, mut gpu, mut n, mut cells) = (std::time::Instant::now(), 0f64, 0usize, 0usize);
    for chunk in rx {
        for p in chunk? {
            let t = std::time::Instant::now();
            let e = m.encode(&p)?;
            let (r, d) = e.dims2()?;
            let v = e.to_dtype(candle_core::DType::BF16)?.flatten_all()?.to_vec1::<half::bf16>()?; // also waits for the GPU
            gpu += t.elapsed().as_secs_f64();
            anyhow::ensure!(v.iter().all(|x| x.is_finite()), "non-finite vector at page {n}");
            if let Some(f) = f.as_mut() {
                f.write_all(&(r as u32).to_le_bytes())?; f.write_all(&(d as u32).to_le_bytes())?;
                for x in v { f.write_all(&x.to_le_bytes())?; }
            }
            n += 1; cells += r;
            if n % 500 == 0 { println!("{n} / {} {:.0}s", list.len(), t0.elapsed().as_secs_f64()); }
        }
    }
    if let Some(mut f) = f { f.flush()?; }
    crane_core::fused_ops::kprof_report();
    let w = t0.elapsed().as_secs_f64();
    println!("BENCH pages {n} | gpu {:.1} ms/page | wall {:.1} ms/page ({:.1} pages/s) | cells/page {:.0}", 1e3 * gpu / n as f64, 1e3 * w / n as f64, n as f64 / w, cells as f64 / n as f64);
    Ok(())
}
