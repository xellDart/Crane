//! Auto-tuned cuBLASLt GEMM (bf16 and FP8/E4M3).
//!
//! cuBLAS' default algorithm choice is up to 1.7x slower than the best candidate at
//! our shapes (measured on a 4090), so the first call per (dtype, out, in, row bucket)
//! times the heuristic's candidates on the live buffers and keeps the fastest. Other row
//! counts in the bucket reuse that algorithm.
//!
//! The heuristic's short list often misses the fastest configuration (up to 1.5x on GEMMs
//! with a wide input). For weights marked `search` the first call per shape times every
//! configuration cuBLASLt accepts, and each row bucket then picks among the ones that came
//! out near the best. It is per weight because a different algorithm rounds differently: a
//! model opts in once its results were checked with it. `CRANE_LT_TUNE` forces one mode for
//! every weight: 2 = search, 1 = heuristic's candidates, 0 = cuBLAS' own choice.
//!
//! Near-ties are decided by a stopwatch, so the choices are saved and reused: by default in
//! one file per GPU model and cuBLAS version under the user's cache directory
//! (`CRANE_LT_CACHE=<file>` to name it, `=0` to disable). With the file, the same pages give
//! the same vectors on every run and there is no tuning pause at start. Among candidates
//! within 2 % of the fastest, the heuristic's come first, in cuBLAS' own order.

use candle_core::cuda_backend::cudarc::cublaslt::{result, sys};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::{DType, Device, Result, Storage, Tensor};
use std::collections::HashMap;
use std::ffi::c_void;

const ROW_BUCKET: usize = 128;
const MAX_CANDIDATES: usize = 16;
/// Prefix of the cache-file lines that hold a choice made by the exhaustive search. Lines
/// without it are choices among the heuristic's candidates (the format of earlier versions).
const SEARCH_TAG: &str = "s ";

/// A `[out, in]` weight ready for `lt_linear`: bf16, or E4M3 plus per-row scales.
pub struct LtWeight {
    pub w: Tensor,
    pub scale: Option<Tensor>,
    /// Tune this weight's GEMMs over every configuration cuBLASLt accepts, not only its
    /// heuristic's candidates. A model opts in once its results were checked that way.
    pub search: bool,
}

impl LtWeight {
    pub fn new(w: &Tensor, fp8: bool) -> Result<Self> {
        let w = w.contiguous()?;
        if !fp8 {
            return Ok(Self { w, scale: None, search: false });
        }
        let (out, inp) = w.dims2()?;
        // SAFETY: fully written by the quantization kernel.
        let (q, s) = unsafe {
            (Tensor::empty((out, inp), DType::F8E4M3, w.device())?, Tensor::empty(out, DType::F32, w.device())?)
        };
        super::launch_kernel("quant_rows_e4m3", out, 256, &[&w, &q, &s], &[inp as i32], &[], &[])?;
        // The bf16 source may be freed right after load.
        w.device().synchronize()?;
        Ok(Self { w: q, scale: Some(s), search: false })
    }

    /// Opts this weight into the exhaustive tuner (see `search`).
    pub fn searched(mut self) -> Self {
        self.search = true;
        self
    }
}

/// (fp8, rows, out, in, epilogue: 0 none, 1 bias, 2 bias + GELU, exhaustive search)
type Key = (bool, usize, usize, usize, u8, bool);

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
    /// Per GEMM shape (rows = 0 in the key): the short list the exhaustive search left,
    /// in cuBLAS' enumeration order. Other row buckets of that shape only time these.
    family: HashMap<Key, Vec<sys::cublasLtMatmulAlgo_t>>,
}

/// Saved tuner choices: bucket key -> the algorithm descriptor, which cuBLAS documents as
/// plain data that can be stored and reused with the same library version.
type Saved = (String, std::sync::Mutex<HashMap<Key, [u64; 8]>>);

/// Where the choices are saved. `CRANE_LT_CACHE=<file>` names the file, `0` or `off` disables
/// saving, and by default it is one file per GPU model and cuBLAS version under the user's
/// cache directory, so restarts reproduce the same vectors without any configuration.
fn cache_path(gpu: &str) -> Option<String> {
    match std::env::var("CRANE_LT_CACHE") {
        Ok(p) if p == "0" || p.eq_ignore_ascii_case("off") => None,
        Ok(p) if !p.is_empty() => Some(p),
        _ => {
            let base = std::env::var("XDG_CACHE_HOME").ok().filter(|d| !d.is_empty())
                .or_else(|| std::env::var("HOME").ok().filter(|d| !d.is_empty()).map(|h| format!("{h}/.cache")))?;
            let gpu: String = gpu.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
            let ver = unsafe { sys::cublasLtGetVersion() };
            Some(format!("{base}/crane/lt_{gpu}_cublas{ver}.cache"))
        }
    }
}

fn cache(gpu: &dyn Fn() -> String) -> Option<&'static Saved> {
    static C: std::sync::OnceLock<Option<Saved>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let path = cache_path(&gpu())?;
        let mut m = HashMap::new();
        for l in std::fs::read_to_string(&path).unwrap_or_default().lines() {
            let (search, l) = match l.strip_prefix(SEARCH_TAG) { Some(r) => (true, r), None => (false, l) };
            let f: Vec<u64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if f.len() == 13 {
                let mut d = [0u64; 8];
                d.copy_from_slice(&f[5..]);
                m.insert((f[0] != 0, f[1] as usize, f[2] as usize, f[3] as usize, f[4] as u8, search), d);
            }
        }
        Some((path, std::sync::Mutex::new(m)))
    })
    .as_ref()
}

fn cache_get(k: &Key, gpu: &dyn Fn() -> String) -> Option<sys::cublasLtMatmulAlgo_t> {
    cache(gpu)?.1.lock().unwrap().get(k).map(|d| sys::cublasLtMatmulAlgo_t { data: *d })
}

fn cache_put(k: &Key, a: &sys::cublasLtMatmulAlgo_t, gpu: &dyn Fn() -> String) {
    use std::io::Write;
    let Some((path, m)) = cache(gpu) else { return };
    if m.lock().unwrap().insert(*k, a.data) != Some(a.data) {
        // One short line per choice, appended: a failed write only costs a re-tune next time.
        if let Some(dir) = std::path::Path::new(path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let d: Vec<String> = a.data.iter().map(|x| x.to_string()).collect();
            let _ = writeln!(f, "{}{} {} {} {} {} {}", if k.5 { SEARCH_TAG } else { "" }, k.0 as u8, k.1, k.2, k.3, k.4, d.join(" "));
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
                family: HashMap::new(),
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
        let gpu = || stream.context().name().unwrap_or_default();
        let mode = tune_mode(w.search);
        let key = (fp8, t, out, inp, epk, mode >= 2);
        // Set when the result is already in `y` (the check run used the final algorithm).
        let mut done = false;
        if !c.plans.contains_key(&key) {
            let bucket = (fp8, t.div_ceil(ROW_BUCKET), out, inp, epk, mode >= 2);
            let mut plan = unsafe { make_plan(fp8, t, out, inp, epk)? };
            // A choice already made for this bucket (this run, or saved) needs no search at all.
            let known = c.tuned.get(&bucket).copied().or_else(|| cache_get(&bucket, &gpu)).filter(|a| exec(&plan, a).is_ok());
            plan.algo = match known {
                Some(a) => {
                    done = true;
                    c.tuned.insert(bucket, a);
                    a
                }
                None => {
                    let heur = unsafe { heuristic(handle, &plan, ws_bytes)? };
                    let pick = if mode == 0 {
                        heur[0]
                    } else {
                        // Seconds per call: fastest of `reps` timed groups of `n`. None: does not run.
                        let time = |a: &sys::cublasLtMatmulAlgo_t, reps: usize, n: usize| -> Result<Option<f64>> {
                            if exec(&plan, a).is_err() { return Ok(None); }
                            stream.synchronize().map_err(e)?;
                            let mut t = f64::MAX;
                            for _ in 0..reps {
                                let s = std::time::Instant::now();
                                for _ in 0..n { exec(&plan, a).map_err(e)?; }
                                stream.synchronize().map_err(e)?;
                                t = t.min(s.elapsed().as_secs_f64() / n as f64);
                            }
                            Ok(Some(t))
                        };
                        let fam = (fp8, 0, out, inp, epk, true);
                        let search = mode >= 2 && !c.family.contains_key(&fam);
                        // The heuristic's candidates go first: with the near-tie rule below, a
                        // configuration from outside its list is only taken for a real gain.
                        let mut pool: Vec<sys::cublasLtMatmulAlgo_t> = heur.iter().take(MAX_CANDIDATES).copied().collect();
                        let n_heur = pool.len();
                        let extra = match c.family.get(&fam) {
                            _ if mode < 2 => Vec::new(),
                            Some(f) => f.clone(),
                            None => unsafe { enumerate(handle, &plan, ws_bytes, fp8) },
                        };
                        for a in &extra {
                            if !pool.iter().any(|b| b.data == a.data) { pool.push(*a); }
                        }
                        if search {
                            // The full list is long: one quick pass, then keep what is near its best.
                            let mut quick = Vec::with_capacity(pool.len());
                            for a in &pool { quick.push(time(a, 2, 2)?); }
                            let best = quick.iter().flatten().fold(f64::MAX, |m, x| m.min(*x));
                            let mut keep: Vec<(usize, f64)> = quick.iter().enumerate().filter_map(|(i, t)| t.filter(|t| *t <= best * 1.15).map(|t| (i, t))).collect();
                            if keep.len() > MAX_CANDIDATES {
                                keep.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                                keep.truncate(MAX_CANDIDATES);
                                keep.sort_by_key(|x| x.0);
                            }
                            // What survives from outside the heuristic's list is the shape's short list.
                            c.family.insert(fam, keep.iter().filter(|x| x.0 >= n_heur).map(|x| pool[x.0]).collect());
                            let short: Vec<usize> = (0..n_heur).chain(keep.iter().map(|x| x.0).filter(|i| *i >= n_heur)).collect();
                            pool = short.iter().map(|i| pool[*i]).collect();
                        }
                        let mut times: Vec<(usize, f64)> = Vec::new();
                        for (i, a) in pool.iter().enumerate() {
                            if let Some(t) = time(a, 3, 3)? { times.push((i, t)); }
                        }
                        let best = times.iter().map(|x| x.1).fold(f64::MAX, f64::min);
                        // Near-ties go to the earliest candidate, so the choice is stable.
                        let pick = times.iter().find(|x| x.1 <= best * 1.02).map(|x| pool[x.0]).unwrap_or(heur[0]);
                        cache_put(&bucket, &pick, &gpu);
                        pick
                    };
                    c.tuned.insert(bucket, pick);
                    pick
                }
            };
            c.plans.insert(key, plan);
        }
        if done {
            return Ok(());
        }
        let p = &c.plans[&key];
        exec(p, &p.algo).map_err(e)
    })?;
    Ok(y)
}

/// How a GEMM is tuned. 0 = cuBLASLt's default algorithm, 1 = time its heuristic's
/// candidates, 2 = also search every configuration it offers. `CRANE_LT_TUNE` sets it for
/// every weight; otherwise weights marked `search` get 2 and the rest 1.
fn tune_mode(search: bool) -> u8 {
    static M: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    M.get_or_init(|| std::env::var("CRANE_LT_TUNE").ok().and_then(|v| v.parse::<u8>().ok()).map(|v| v.min(2)))
        .unwrap_or(if search { 2 } else { 1 })
}

/// Layouts and descriptor for one (rows, shape). Cheap; the algorithm is filled in by the caller.
unsafe fn make_plan(fp8: bool, t: usize, out: usize, inp: usize, ep: u8) -> Result<Plan> {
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
    Ok(Plan { desc, a, b, d, algo: std::mem::zeroed() })
}

/// cuBLASLt's own candidates for a plan, best guess first.
unsafe fn heuristic(h: sys::cublasLtHandle_t, p: &Plan, ws: usize) -> Result<Vec<sys::cublasLtMatmulAlgo_t>> {
    let pref = result::create_matmul_pref().map_err(e)?;
    result::set_matmul_pref_attribute(
        pref, sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ws as *const usize as *const c_void, std::mem::size_of::<usize>(),
    ).map_err(e)?;
    let mut res: Vec<std::mem::MaybeUninit<sys::cublasLtMatmulHeuristicResult_t>> =
        (0..MAX_CANDIDATES).map(|_| std::mem::MaybeUninit::zeroed()).collect();
    let mut n = 0i32;
    let st = sys::cublasLtMatmulAlgoGetHeuristic(h, p.desc, p.a, p.b, p.d, p.d, pref, MAX_CANDIDATES as i32, res.as_mut_ptr() as *mut _, &mut n);
    result::destroy_matmul_pref(pref).ok();
    if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || n == 0 {
        candle_core::bail!("cublasLt: no algorithm for this GEMM ({st:?})");
    }
    Ok(res[..n as usize].iter().map(|r| r.assume_init_ref().algo).collect())
}

/// Every configuration (algorithm id x tile x stages x custom option x swizzling) that
/// cuBLASLt accepts for a plan within the workspace, in a fixed order. The heuristic
/// only proposes a handful of these, and often not the fastest.
unsafe fn enumerate(h: sys::cublasLtHandle_t, p: &Plan, ws: usize, fp8: bool) -> Vec<sys::cublasLtMatmulAlgo_t> {
    use sys::cublasLtMatmulAlgoCapAttributes_t as Cap;
    use sys::cublasLtMatmulAlgoConfigAttributes_t as Cfg;
    let (ct, st, bf) = (sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, sys::cudaDataType_t::CUDA_R_32F, sys::cudaDataType_t::CUDA_R_16BF);
    let dt = if fp8 { sys::cudaDataType_t::CUDA_R_8F_E4M3 } else { bf };
    let ok = sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    let mut ids = [0i32; 128];
    let mut n = 0i32;
    if sys::cublasLtMatmulAlgoGetIds(h, ct, st, dt, dt, bf, bf, ids.len() as i32, ids.as_mut_ptr(), &mut n) != ok {
        return Vec::new();
    }
    let mut all = Vec::new();
    for &id in &ids[..n.max(0) as usize] {
        let mut algo: sys::cublasLtMatmulAlgo_t = std::mem::zeroed();
        if sys::cublasLtMatmulAlgoInit(h, ct, st, dt, dt, bf, bf, id, &mut algo) != ok { continue; }
        let list = |k: Cap| -> Vec<u32> {
            let mut n = 0usize;
            sys::cublasLtMatmulAlgoCapGetAttribute(&algo, k, std::ptr::null_mut(), 0, &mut n);
            let mut v = vec![0u32; (n / 4).max(1)];
            sys::cublasLtMatmulAlgoCapGetAttribute(&algo, k, v.as_mut_ptr() as *mut c_void, v.len() * 4, &mut n);
            v.truncate(n / 4);
            if v.is_empty() { v.push(0); }
            v
        };
        let one = |k: Cap| -> u32 {
            let (mut v, mut n) = (0u32, 0usize);
            sys::cublasLtMatmulAlgoCapGetAttribute(&algo, k, &mut v as *mut u32 as *mut c_void, 4, &mut n);
            v
        };
        let (tiles, stages) = (list(Cap::CUBLASLT_ALGO_CAP_TILE_IDS), list(Cap::CUBLASLT_ALGO_CAP_STAGES_IDS));
        let (custom, swizzle) = (one(Cap::CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX), one(Cap::CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT).min(1));
        for &tile in &tiles { for &stage in &stages { for c in 0..=custom { for s in 0..=swizzle {
            let mut a = algo;
            for (k, v) in [(Cfg::CUBLASLT_ALGO_CONFIG_TILE_ID, tile), (Cfg::CUBLASLT_ALGO_CONFIG_STAGES_ID, stage), (Cfg::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, c), (Cfg::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, s)] {
                sys::cublasLtMatmulAlgoConfigSetAttribute(&mut a, k, &v as *const u32 as *const c_void, 4);
            }
            let mut res: sys::cublasLtMatmulHeuristicResult_t = std::mem::zeroed();
            if sys::cublasLtMatmulAlgoCheck(h, p.desc, p.a, p.b, p.d, p.d, &a, &mut res) == ok && res.state == ok && res.workspaceSize <= ws {
                all.push(a);
            }
        }}}}
    }
    all
}
