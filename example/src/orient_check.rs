//! orient_check <list.txt> [turn] : per image, the quarter turns that put it upright and the
//! confidence, one line each; the time per page goes to stderr. `turn` turns the image that many
//! quarters first. CPU only, one thread per core up to THREADS (8).
use crane_core::utils::page_orient::{turn_rgb, PageOrient};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let list: Vec<String> = std::fs::read_to_string(&a[1])?.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    let first: u8 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(0);
    let threads: usize = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let (net, next, us) = (PageOrient::new(), AtomicUsize::new(0), AtomicU64::new(0));
    let out = std::sync::Mutex::new(vec![String::new(); list.len()]);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(p) = list.get(i) else { break };
                let line = match image::open(p) {
                    Ok(img) => {
                        let img = img.to_rgb8();
                        let (mut h, mut w) = (img.height() as usize, img.width() as usize);
                        let mut rgb = img.into_raw();
                        if first != 0 {
                            let mut t = Vec::new();
                            (h, w) = turn_rgb(&rgb, h, w, first, &mut t);
                            rgb = t;
                        }
                        let t0 = std::time::Instant::now();
                        let t = net.detect(&rgb, h, w);
                        us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                        format!("{} {:.4} {p}", t.quarters, t.confidence)
                    }
                    Err(e) => format!("error {e} {p}"),
                };
                out.lock().unwrap()[i] = line;
            });
        }
    });
    for l in out.into_inner().unwrap() { println!("{l}"); }
    eprintln!("{} pages, {:.1} ms per page", list.len(), us.into_inner() as f64 / 1e3 / list.len().max(1) as f64);
    Ok(())
}
