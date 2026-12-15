//! Auto-tuned cuBLASLt GEMM (bf16 and FP8/E4M3).
//!
//! cuBLAS' default algorithm choice is up to 1.7x slower than the best candidate at
//! our shapes (measured on a 4090), so the first call per (dtype, out, in, row bucket)
//! times the heuristic candidates on the live buffers and keeps the fastest. Other row
//! counts in the bucket reuse that algorithm. `CRANE_LT_TUNE=0` keeps cuBLAS' choice.

use candle_core::cuda_backend::cudarc::cublaslt::{result, sys};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::{DType, Device, Result, Storage, Tensor};
use std::collections::HashMap;
use std::ffi::c_void;

const ROW_BUCKET: usize = 128;
const MAX_CANDIDATES: usize = 16;

/// A `[out, in]` weight ready for `lt_linear`: bf16, or E4M3 plus per-row scales.
pub struct LtWeight {
    pub w: Tensor,
    pub scale: Option<Tensor>,
}

impl LtWeight {
    pub fn new(w: &Tensor, fp8: bool) -> Result<Self> {
        let w = w.contiguous()?;
        if !fp8 {
            return Ok(Self { w, scale: None });
        }
        let (out, inp) = w.dims2()?;
        // SAFETY: fully written by the quantization kernel.
        let (q, s) = unsafe {
            (Tensor::empty((out, inp), DType::F8E4M3, w.device())?, Tensor::empty(out, DType::F32, w.device())?)
        };
        super::launch_kernel("quant_rows_e4m3", out, 256, &[&w, &q, &s], &[inp as i32], &[], &[])?;
        // The bf16 source may be freed right after load.
        w.device().synchronize()?;
        Ok(Self { w: q, scale: Some(s) })
    }
}

type Key = (bool, usize, usize, usize);

struct Plan {
    desc: sys::cublasLtMatmulDesc_t,
    a: sys::cublasLtMatrixLayout_t,
    b: sys::cublasLtMatrixLayout_t,
    d: sys::cublasLtMatrixLayout_t,
    algo: sys::cublasLtMatmulAlgo_t,
}

struct Ctx {
    handle: sys::cublasLtHandle_t,
    ws: CudaSlice<u8>,
    ws_bytes: usize,
    plans: HashMap<Key, Plan>,
    tuned: HashMap<Key, sys::cublasLtMatmulAlgo_t>,
}

thread_local! {
    static CTX: std::cell::RefCell<Option<Ctx>> = const { std::cell::RefCell::new(None) };
}

fn e<E: std::fmt::Debug>(x: E) -> candle_core::Error {
    candle_core::Error::Msg(format!("cublasLt: {x:?}"))
}

fn ptr(t: &Tensor, stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>) -> Result<u64> {
    let (g, l) = t.storage_and_layout();
    let off = (l.start_offset() * t.dtype().size_in_bytes()) as u64;
    match &*g {
        Storage::Cuda(c) => match &c.slice {
            CudaStorageSlice::BF16(s) => Ok(s.device_ptr(stream).0 + off),
            CudaStorageSlice::F8E4M3(s) => Ok(s.device_ptr(stream).0 + off),
            _ => candle_core::bail!("lt_linear: unexpected dtype"),
        },
        _ => candle_core::bail!("lt_linear: CUDA only"),
    }
}

/// `x[t,in] @ w[out,in]^T -> [t,out]` bf16. For FP8 the result is unscaled and `t % 16 == 0`.
pub fn lt_linear(x: &Tensor, w: &LtWeight) -> Result<Tensor> {
    super::kprof(|| format!("gemm {:?}", w.w.dims()), x.device(), || lt_linear_inner(x, w))
}

fn lt_linear_inner(x: &Tensor, w: &LtWeight) -> Result<Tensor> {
    let (t, inp) = x.dims2()?;
    let (out, w_in) = w.w.dims2()?;
    let fp8 = w.scale.is_some();
    if inp != w_in || x.dtype() != w.w.dtype() || !x.is_contiguous() {
        candle_core::bail!("lt_linear: bad input {:?} {:?} vs weight {:?}", x.shape(), x.dtype(), w.w.shape());
    }
    let dev = match x.device() {
        Device::Cuda(d) => d.clone(),
        _ => candle_core::bail!("lt_linear: CUDA only"),
    };
    let stream = dev.cuda_stream();
    // SAFETY: fully written by the GEMM (beta = 0).
    let y = unsafe { Tensor::empty((t, out), DType::BF16, x.device())? };
    let (px, pw, py) = (ptr(x, &stream)?, ptr(&w.w, &stream)?, ptr(&y, &stream)?);
    CTX.with(|c| -> Result<()> {
        let mut c = c.borrow_mut();
        if c.is_none() {
            let ws_bytes = std::env::var("CRANE_LT_WS_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64) << 20;
            *c = Some(Ctx {
                handle: result::create_handle().map_err(e)?,
                ws: stream.alloc_zeros::<u8>(ws_bytes).map_err(e)?,
                ws_bytes,
                plans: HashMap::new(),
                tuned: HashMap::new(),
            });
        }
        let c = c.as_mut().unwrap();
        let (pws, _g) = c.ws.device_ptr(&stream);
        let (handle, ws_bytes) = (c.handle, c.ws_bytes);
        let cus = stream.cu_stream();
        let exec = |p: &Plan, algo: &sys::cublasLtMatmulAlgo_t| unsafe {
            let (al, be) = (1f32, 0f32);
            result::matmul(
                handle, p.desc, &al as *const f32 as *const c_void, &be as *const f32 as *const c_void,
                pw as *const c_void, p.a, px as *const c_void, p.b, py as *const c_void, p.d, py as *mut c_void, p.d,
                algo, pws as *mut c_void, ws_bytes, cus as *mut _,
            )
        };
        let key = (fp8, t, out, inp);
        if !c.plans.contains_key(&key) {
            let bucket = (fp8, t.div_ceil(ROW_BUCKET), out, inp);
            let (mut plan, cands) = unsafe { make_plan(handle, ws_bytes, fp8, t, out, inp)? };
            let reuse = c.tuned.get(&bucket).copied().filter(|a| exec(&plan, a).is_ok());
            plan.algo = match reuse {
                Some(a) => a,
                None => {
                    let tune = std::env::var("CRANE_LT_TUNE").map(|v| v != "0").unwrap_or(true);
                    let mut best = (f64::MAX, cands[0]);
                    for a in cands.iter().take(if tune { MAX_CANDIDATES } else { 0 }) {
                        if exec(&plan, a).is_err() { continue; }
                        stream.synchronize().map_err(e)?;
                        for _ in 0..2 {
                            let s = std::time::Instant::now();
                            for _ in 0..3 { exec(&plan, a).map_err(e)?; }
                            stream.synchronize().map_err(e)?;
                            let d = s.elapsed().as_secs_f64();
                            if d < best.0 { best = (d, *a); }
                        }
                    }
                    c.tuned.insert(bucket, best.1);
                    best.1
                }
            };
            c.plans.insert(key, plan);
        }
        let p = &c.plans[&key];
        exec(p, &p.algo).map_err(e)
    })?;
    Ok(y)
}

unsafe fn make_plan(
    h: sys::cublasLtHandle_t, ws: usize, fp8: bool, t: usize, out: usize, inp: usize,
) -> Result<(Plan, Vec<sys::cublasLtMatmulAlgo_t>)> {
    use sys::cublasLtMatmulDescAttributes_t as A;
    let (dt, bf) = (
        if fp8 { sys::cudaDataType_t::CUDA_R_8F_E4M3 } else { sys::cudaDataType_t::CUDA_R_16BF },
        sys::cudaDataType_t::CUDA_R_16BF,
    );
    let a = result::create_matrix_layout(dt, inp as u64, out as u64, inp as i64).map_err(e)?;
    let b = result::create_matrix_layout(dt, inp as u64, t as u64, inp as i64).map_err(e)?;
    let d = result::create_matrix_layout(bf, out as u64, t as u64, out as i64).map_err(e)?;
    let desc = result::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, sys::cudaDataType_t::CUDA_R_32F).map_err(e)?;
    let set = |attr, p: *const c_void, n| result::set_matmul_desc_attribute(desc, attr, p, n).map_err(e);
    let (ta, tb) = (1i32, 0i32);
    set(A::CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const i32 as *const c_void, 4)?;
    set(A::CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const i32 as *const c_void, 4)?;
    if fp8 {
        let fast: i8 = std::env::var("CRANE_FP8_FASTACC").map(|v| v != "0").unwrap_or(true) as i8;
        set(A::CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast as *const i8 as *const c_void, 1)?;
    }
    let pref = result::create_matmul_pref().map_err(e)?;
    result::set_matmul_pref_attribute(
        pref, sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ws as *const usize as *const c_void, std::mem::size_of::<usize>(),
    ).map_err(e)?;
    let mut res: Vec<std::mem::MaybeUninit<sys::cublasLtMatmulHeuristicResult_t>> =
        (0..MAX_CANDIDATES).map(|_| std::mem::MaybeUninit::zeroed()).collect();
    let mut n = 0i32;
    let st = sys::cublasLtMatmulAlgoGetHeuristic(h, desc, a, b, d, d, pref, MAX_CANDIDATES as i32, res.as_mut_ptr() as *mut _, &mut n);
    result::destroy_matmul_pref(pref).ok();
    if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || n == 0 {
        candle_core::bail!("cublasLt: no algorithm for t={t} out={out} in={inp} fp8={fp8} ({st:?})");
    }
    let cands: Vec<_> = res[..n as usize].iter().map(|r| r.assume_init_ref().algo).collect();
    Ok((Plan { desc, a, b, d, algo: cands[0] }, cands))
}
