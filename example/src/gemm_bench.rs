//! gemm_bench : steady-state time of the page student's GEMM shapes through the tuned cuBLASLt
//! path, and the cost of the first call at a row count not seen before.
use candle_core::{DType, Device, Tensor};
use crane_core::fused_ops::lt::{lt_linear, LtWeight};
fn main() -> anyhow::Result<()> {
    let dev = Device::new_cuda(0)?;
    let rnd = |r: usize, c: usize| -> anyhow::Result<Tensor> { Ok(Tensor::randn(0f32, 1f32, (r, c), &dev)?.to_dtype(DType::BF16)?) };
    let shapes = [("embed", 5320usize, 768usize, 1152usize), ("qkv", 5330, 1152, 3840), ("proj", 5330, 1280, 1152), ("fc1", 5330, 1152, 4304), ("fc2", 5330, 4304, 1152), ("merge", 1330, 4608, 768)];
    for (name, t, inp, out) in shapes {
        let w = LtWeight::new(&rnd(out, inp)?, false)?;
        let x = rnd(t, inp)?;
        for _ in 0..5 { lt_linear(&x, &w)?; }
        dev.synchronize()?;
        let mut best = f64::MAX;
        for _ in 0..7 {
            let s = std::time::Instant::now();
            for _ in 0..50 { lt_linear(&x, &w)?; }
            dev.synchronize()?;
            best = best.min(s.elapsed().as_secs_f64() / 50.0);
        }
        // First call at row counts not seen before (same bucket, then new buckets).
        let mut first = Vec::new();
        for dt in [2usize, 34, 130, 700] {
            let x2 = rnd(t + dt, inp)?;
            dev.synchronize()?;
            let s = std::time::Instant::now();
            lt_linear(&x2, &w)?;
            dev.synchronize()?;
            first.push(format!("{:.2}", s.elapsed().as_secs_f64() * 1e3));
        }
        let gf = 2.0 * t as f64 * inp as f64 * out as f64 / 1e12;
        println!("{name:6} {t}x{inp}->{out}: {:.3} ms steady ({:.0} TFLOP/s) | first call at a new row count, ms: {}", best * 1e3, gf / best, first.join(" "));
    }
    Ok(())
}
