# Vendored candle-flash-attn

This directory is `candle-flash-attn` 0.11.0 as published on crates.io
(https://github.com/huggingface/candle, licensed MIT OR Apache-2.0: `LICENSE-MIT`,
`LICENSE-APACHE`). Its `kernels/` come from FlashAttention
(https://github.com/Dao-AILab/flash-attention, BSD 3-Clause: `kernels/LICENSE`).

It is vendored only to add one kernel; everything else is byte for byte the published crate
(its tests and lock file are left out).

## Changes made here

FlashAttention ships kernels for head sizes 32, 64, 96, 128, ... A model with 72-wide heads
runs on the 96 one and pays for 96. Crane's page student zero-pads its heads to 80 inside the
weights, and this copy adds a kernel for exactly that size:

- `kernels/kernel_traits.h`: the forward kernel traits accept head sizes that are a multiple
  of 16 (a 16-wide shared-memory atom). Multiples of 32 get the same values as before.
- `kernels/flash_fwd_launch_template.h`: `run_mha_fwd_hdim80`.
- `kernels/flash_fwd_hdim80_bf16_sm80.cu`: new file, the bf16 non-causal instance.
- `kernels/flash_api.cu`: head size exactly 80 with bf16, non-causal, fixed-length inputs goes
  to the new kernel. Every other call takes the upstream path unchanged.
- `build.rs`: the new file in the kernel list.
- `Cargo.toml`: rewritten by hand (same dependencies, `publish = false`).

Measured on an RTX 4090 (5,330 tokens, 16 heads, 27 layers): 16.4 ms at head size 80 on the
new kernel against 18.7 ms on the 96 one, with bit-identical output.
