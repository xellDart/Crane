//! Auto-tuned cuBLASLt GEMM (bf16 and FP8/E4M3).
//!
//! cuBLAS' default algorithm choice is up to 1.7x slower than the best candidate at
//! our shapes (measured on a 4090), so the first call per (dtype, out, in, row bucket)
//! times the heuristic candidates on the live buffers and keeps the fastest. Other row
//! counts in the bucket reuse that algorithm. `CRANE_LT_TUNE=0` keeps cuBLAS' choice.
//!
//! Different algorithms round differently, so the choice must not flip between runs:
//! among candidates within 2 % of the fastest, the first in cuBLAS' own order wins, and
//! with `CRANE_LT_CACHE=<file>` the choices are saved and reused (same vectors on every
//! run with that GPU and cuBLAS version, and no tuning pause at start).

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

/// (fp8, rows, out, in, epilogue: 0 none, 1 bias, 2 bias + GELU)
type Key = (bool, usize, usize, usize, u8);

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

/// Saved tuner choices (`CRANE_LT_CACHE`): bucket key -> the algorithm descriptor, which
/// cuBLAS documents as plain data that can be stored and reused with the same library version.
type Saved = (String, std::sync::Mutex<HashMap<Key, [u64; 8]>>);

fn cache() -> Option<&'static Saved> {
    static C: std::sync::OnceLock<Option<Saved>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let path = std::env::var("CRANE_LT_CACHE").ok().filter(|p| !p.is_empty())?;
        let mut m = HashMap::new();
        for l in std::fs::read_to_string(&path).unwrap_or_default().lines() {
            let f: Vec<u64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if f.len() == 13 {
                let mut d = [0u64; 8];
                d.copy_from_slice(&f[5..]);
                m.insert((f[0] != 0, f[1] as usize, f[2] as usize, f[3] as usize, f[4] as u8), d);
            }
        }
        Some((path, std::sync::Mutex::new(m)))
    })
    .as_ref()
}

fn cache_get(k: &Key) -> Option<sys::cublasLtMatmulAlgo_t> {
    cache()?.1.lock().unwrap().get(k).map(|d| sys::cublasLtMatmulAlgo_t { data: *d })
}

fn cache_put(k: &Key, a: &sys::cublasLtMatmulAlgo_t) {
    use std::io::Write;
    let Some((path, m)) = cache() else { return };
    if m.lock().unwrap().insert(*k, a.data) != Some(a.data) {
        // One short line per choice, appended: a failed write only costs a re-tune next time.
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let d: Vec<String> = a.data.iter().map(|x| x.to_string()).collect();
            let _ = writeln!(f, "{} {} {} {} {} {}", k.0 as u8, k.1, k.2, k.3, k.4, d.join(" "));
        }
    }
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
    super::kprof(|| format!("gemm {:?}", w.w.dims()), x.device(), || lt_linear_inner(x, w, None))
}

/// bf16 `x @ w^T + bias`, optionally followed by cuBLASLt's GELU, inside the GEMM (epilogue).
/// `bias`: `[out]` bf16.
pub fn lt_linear_bias(x: &Tensor, w: &LtWeight, bias: &Tensor, gelu: bool) -> Result<Tensor> {
    if w.scale.is_some() || bias.dtype() != DType::BF16 || bias.elem_count() != w.w.dim(0)? {
        candle_core::bail!("lt_linear_bias: bf16 weight and [out] bf16 bias expected");
    }
    super::kprof(|| format!("gemm+bias {:?}", w.w.dims()), x.device(), || lt_linear_inner(x, w, Some((bias, gelu))))
}

fn lt_linear_inner(x: &Tensor, w: &LtWeight, ep: Option<(&Tensor, bool)>) -> Result<Tensor> {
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
    let pb = match ep { Some((b, _)) => Some(ptr(b, &stream)?), None => None };
    let epk: u8 = match ep { None => 0, Some((_, false)) => 1, Some((_, true)) => 2 };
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
            if let Some(pb) = pb {
                // The bias lives in the descriptor: point it at this layer's vector.
                result::set_matmul_desc_attribute(
                    p.desc, sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &pb as *const u64 as *const c_void, 8,
                )?;
            }
            result::matmul(
                handle, p.desc, &al as *const f32 as *const c_void, &be as *const f32 as *const c_void,
                pw as *const c_void, p.a, px as *const c_void, p.b, py as *const c_void, p.d, py as *mut c_void, p.d,
                algo, pws as *mut c_void, ws_bytes, cus as *mut _,
            )
        };
        let key = (fp8, t, out, inp, epk);
        if !c.plans.contains_key(&key) {
            let bucket = (fp8, t.div_ceil(ROW_BUCKET), out, inp, epk);
            let (mut plan, cands) = unsafe { make_plan(handle, ws_bytes, fp8, t, out, inp, epk)? };
            let reuse = c.tuned.get(&bucket).copied().filter(|a| exec(&plan, a).is_ok());
            plan.algo = match reuse {
                Some(a) => a,
                None => {
                    let tune = std::env::var("CRANE_LT_TUNE").map(|v| v != "0").unwrap_or(true);
                    let cached = cache_get(&bucket).filter(|a| exec(&plan, a).is_ok());
                    let pick = match cached {
                        Some(a) => a,
                        None => {
                            // Fastest time of each candidate that runs.
                            let mut times: Vec<(usize, f64)> = Vec::new();
                            for (i, a) in cands.iter().enumerate().take(if tune { MAX_CANDIDATES } else { 0 }) {
                                if exec(&plan, a).is_err() { continue; }
                                stream.synchronize().map_err(e)?;
                                let mut t = f64::MAX;
                                for _ in 0..3 {
                                    let s = std::time::Instant::now();
                                    for _ in 0..3 { exec(&plan, a).map_err(e)?; }
                                    stream.synchronize().map_err(e)?;
                                    t = t.min(s.elapsed().as_secs_f64());
                                }
                                times.push((i, t));
                            }
                            let best = times.iter().map(|x| x.1).fold(f64::MAX, f64::min);
                            // Near-ties go to the earliest candidate, so the choice is stable.
                            let i = times.iter().find(|x| x.1 <= best * 1.02).map(|x| x.0).unwrap_or(0);
                            if tune { cache_put(&bucket, &cands[i]); }
                            cands[i]
                        }
                    };
                    c.tuned.insert(bucket, pick);
                    pick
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
    h: sys::cublasLtHandle_t, ws: usize, fp8: bool, t: usize, out: usize, inp: usize, ep: u8,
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
    if ep != 0 {
        let kind = if ep == 2 { sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS } else { sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS } as u32;
        set(A::CUBLASLT_MATMUL_DESC_EPILOGUE, &kind as *const u32 as *const c_void, 4)?;
        let bt = sys::cudaDataType_t::CUDA_R_16BF as u32;
        set(A::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt as *const u32 as *const c_void, 4)?;
    }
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
