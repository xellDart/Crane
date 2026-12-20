//! attn_bench <tokens> : time non-causal flash attention for several (heads, head_dim) splits.
use candle_core::{DType, Device, Tensor};
use crane_core::fused_ops::attention::scaled_dot_product_attention_3d as attn;
fn main() -> anyhow::Result<()> {
    let n: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(5330);
    let dev = Device::new_cuda(0)?;
    for (h, d) in [(16usize, 72usize), (18, 64), (12, 96), (16, 64), (16, 80), (16, 96), (16, 72)] {
        let mk = || Tensor::randn(0f32, 1f32, (n, h, d), &dev)?.to_dtype(DType::BF16);
        let (q, k, v) = (mk()?, mk()?, mk()?);
        for _ in 0..3 { attn(&q, &k, &v)?; }
        dev.synchronize()?;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..27 { attn(&q, &k, &v)?; }
            dev.synchronize()?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("heads {h:2} x dim {d:2} (total {:4}): {:.2} ms per 27 layers | {:.3} ms per layer", h * d, best * 1e3, best * 1e3 / 27.0);
    }
    Ok(())
}
