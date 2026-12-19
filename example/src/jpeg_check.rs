//! jpeg_check <list.txt> : compare the Rust JPEG decoder with the system libjpeg, file by file.
use crane_core::utils::jpeg::{decode_rgb, decode_rgb_system};
static SPLIT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
fn main() -> anyhow::Result<()> {
    // jpeg_check resize <jobs.txt>: each line "in.rgb w h ow oh out.rgb" (raw RGB bytes), for
    // comparing the resize with Pillow.
    if std::env::args().nth(1).as_deref() == Some("resize") {
        for l in std::fs::read_to_string(std::env::args().nth(2).unwrap())?.lines() {
            let f: Vec<&str> = l.split_whitespace().collect();
            let n: Vec<usize> = f[1..5].iter().map(|x| x.parse().unwrap()).collect();
            let threads = if n[3] % 2 == 0 { 1 } else { 3 };
            let mut out = Vec::new();
            crane_core::utils::resample::resize_bicubic_rgb_into(&std::fs::read(f[0])?, n[0], n[1], n[2], n[3], threads, &mut out);
            std::fs::write(f[5], out)?;
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("skipped") {
        for f in std::fs::read_to_string(std::env::args().nth(2).unwrap())?.lines() {
            if let Ok(None) = decode_rgb(&std::fs::read(f)?) { println!("SKIPPED {f}"); }
        }
        return Ok(());
    }
    let list: Vec<String> = std::fs::read_to_string(std::env::args().nth(1).unwrap())?.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    let (mut same, mut diff, mut skipped, mut failed) = (0usize, 0usize, 0usize, 0usize);
    let (mut t_rust, mut t_sys, mut px) = (0f64, 0f64, 0usize);
    for f in &list {
        let b = std::fs::read(f)?;
        let t = std::time::Instant::now();
        let a = decode_rgb(&b);
        t_rust += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let s = decode_rgb_system(&b);
        t_sys += t.elapsed().as_secs_f64();
        match (a, s) {
            (Ok(Some(a)), Ok(Some(s))) => {
                px += a.width * a.height;
                if a.width == s.width && a.height == s.height && a.rgb == s.rgb { same += 1 } else {
                    diff += 1;
                    let n = a.rgb.iter().zip(&s.rgb).filter(|(x, y)| x != y).count();
                    let m = a.rgb.iter().zip(&s.rgb).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
                    if diff <= 10 { println!("DIFF {f}: {}x{} vs {}x{} | {n} bytes differ, max {m}", a.width, a.height, s.width, s.height); }
                }
            }
            (Ok(None), _) => skipped += 1,
            (Err(e), s) => { failed += 1; if failed <= 10 { println!("FAIL {f}: {e} (system ok: {})", matches!(s, Ok(Some(_)))); } }
            (Ok(Some(_)), _) => { failed += 1; if failed <= 10 { println!("FAIL {f}: system decoder failed, Rust did not"); } }
        }
    }
    println!("CHECK files {} | identical {same} | different {diff} | left to the generic decoder {skipped} | failed {failed} | Rust {:.1} ms/file ({:.0} MP/s) | system {:.1} ms/file",
        list.len(), 1e3 * t_rust / list.len() as f64, px as f64 / 1e6 / t_rust, 1e3 * t_sys / list.len() as f64);
    let n = list.len() as f64;
    let p: Vec<f64> = crane_core::utils::jpeg::PROF.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / n).collect();
    println!("STAGES ms/file: scans {:.2} | progressive idct {:.2} | upsample + colour {:.2}", p[0], p[1], p[2]);
    // Whole preparation as the page model does it: decode + resize to about 1.36 MP (sides
    // multiple of 32), with recycled buffers.
    use crane_core::utils::{bufpool, jpeg::decode_rgb_into, resample::resize_bicubic_rgb_into};
    let files: Vec<Vec<u8>> = list.iter().take(400).map(std::fs::read).collect::<Result<_, _>>()?;
    for threads in [1usize, 12] {
        let (mut t_dec, mut t_rs) = (0f64, 0f64);
        let t_all = std::time::Instant::now();
        let per = files.len().div_ceil(threads);
        let parts: Vec<(f64, f64)> = std::thread::scope(|sc| {
            let hs: Vec<_> = files.chunks(per).map(|part| sc.spawn(move || {
                let (mut td, mut tr) = (0f64, 0f64);
                for b in part {
                    let t = std::time::Instant::now();
                    let mut raw = bufpool::take(0);
                    let Ok(Some((w, h))) = decode_rgb_into(b, &mut raw) else { continue };
                    td += t.elapsed().as_secs_f64();
                    let s = (1.36e6 / (w * h) as f64).sqrt();
                    let (ow, oh) = (((w as f64 * s / 32.0).round() as usize * 32).max(32), ((h as f64 * s / 32.0).round() as usize * 32).max(32));
                    let t = std::time::Instant::now();
                    let mut out = bufpool::take(0);
                    resize_bicubic_rgb_into(&raw, w, h, ow, oh, 1, &mut out);
                    tr += t.elapsed().as_secs_f64();
                    if std::env::var("SPLIT").is_ok() {
                        let t = std::time::Instant::now();
                        resize_bicubic_rgb_into(&raw, w, h, ow, h, 1, &mut out);
                        SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        let t = std::time::Instant::now();
                        resize_bicubic_rgb_into(&raw, w, h, w, oh, 1, &mut out);
                        SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    std::hint::black_box(&out);
                    bufpool::give(raw);
                    bufpool::give(out);
                }
                (td, tr)
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (a, b) in parts { t_dec += a; t_rs += b; }
        let n = files.len() as f64;
        println!("PREPARE threads {threads}: decode {:.2} ms | resize {:.2} ms | per page of one core {:.2} ms | wall {:.2} ms/page ({:.0} pages/s)",
            1e3 * t_dec / n, 1e3 * t_rs / n, 1e3 * (t_dec + t_rs) / n, 1e3 * t_all.elapsed().as_secs_f64() / n, n / t_all.elapsed().as_secs_f64());
        if std::env::var("SPLIT").is_ok() {
            println!("  resize alone: horizontal {:.2} ms | vertical {:.2} ms", SPLIT[0].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / n, SPLIT[1].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / n);
        }
    }
    Ok(())
}
