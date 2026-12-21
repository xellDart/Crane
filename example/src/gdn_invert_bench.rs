//! Isolated A/B benchmark + parity check for the chunked delta-rule
//! intra-chunk inverse: forward substitution (current) vs repeated squaring
//! (candidate). Uses synthetic (G,C,C) tensors at the real problem shape —
//! no model load, so it can run alongside the live service without VRAM
//! contention.
//!
//! Usage: gdn_invert_bench [C] [G1,G2,...]

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use crane_core::fused_ops::{chunk_delta_invert, chunk_delta_invert_sq};
use std::time::Instant;

fn make_strictly_lower(g: usize, c: usize, dev: &Device) -> Result<Tensor> {
    // Random-ish but bounded values, similar magnitude to real decay-scaled
    // k_beta @ k^T entries (roughly O(1)), masked strictly lower.
    let raw = Tensor::rand(-0.3f32, 0.3f32, (g, c, c), dev)?;
    let mut mask = vec![0f32; c * c];
    for i in 0..c {
        for j in 0..i {
            mask[i * c + j] = 1.0;
        }
    }
    let mask = Tensor::from_vec(mask, (c, c), dev)?.unsqueeze(0)?.broadcast_as((g, c, c))?;
    Ok((raw * mask)?.contiguous()?)
}

fn bench(f: impl Fn() -> Result<Tensor>, dev: &Device, warmup: usize, iters: usize) -> Result<(f64, Tensor)> {
    let mut last = None;
    for _ in 0..warmup {
        last = Some(f()?);
    }
    dev.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..iters {
        last = Some(f()?);
    }
    dev.synchronize()?;
    let elapsed = t0.elapsed().as_secs_f64() / iters as f64;
    Ok((elapsed, last.unwrap()))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let c: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let gs: Vec<usize> = args
        .get(2)
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![128, 512, 1024, 2048]);

    let dev = Device::new_cuda(0)?;
    println!("C={c}  device=cuda:0\n");
    println!("{:>6} | {:>12} | {:>12} | {:>8} | {:>10}", "G", "subst(ms)", "square(ms)", "speedup", "max|diff|");
    println!("{}", "-".repeat(60));

    for g in gs {
        let a = make_strictly_lower(g, c, &dev)?;
        let (t_subst, out_subst) = bench(|| Ok(chunk_delta_invert(&a, g, c)?), &dev, 5, 50)?;
        let (t_sq, out_sq) = bench(|| Ok(chunk_delta_invert_sq(&a, g, c)?), &dev, 5, 50)?;

        let diff = (out_subst.to_dtype(DType::F32)? - out_sq.to_dtype(DType::F32)?)?.abs()?;
        let max_diff: f32 = diff.flatten_all()?.max(0)?.to_scalar()?;

        println!(
            "{:>6} | {:>10.4} | {:>10.4} | {:>7.2}x | {:>10.2e}",
            g,
            t_subst * 1000.0,
            t_sq * 1000.0,
            t_subst / t_sq,
            max_diff
        );
    }

    Ok(())
}
