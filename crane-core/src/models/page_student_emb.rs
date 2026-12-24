//! The page student and its query reader behind the surface `ColEmbedder` exposes, so a
//! service that holds a `ColEmbedder` can serve this pair without knowing about it.
//!
//! Model folder:
//!   config.json          `"model_type": "page_student"` plus the page model's settings
//!   model.safetensors    page model
//!   reader/              query reader (sentence-transformers layout, see `query_reader`)
//!
//! Pages need the GPU; queries run on the same device. Page and query vectors share one
//! fixed width (`out` in config.json), so `set_dims` has nothing to change.

use super::page_student::{Page, PageStudent};
use super::query_reader::QueryReader;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct PageStudentEmb {
    pub device: Device,
    student: PageStudent,
    reader: QueryReader,
    dims: usize,
    threads: usize,
}

impl PageStudentEmb {
    pub fn from_local(path: impl AsRef<Path>, cpu: bool, _bf16: bool) -> Result<Self> {
        if cpu {
            anyhow::bail!("page_student encodes pages on the GPU only (MODEL_DEVICE=cpu is not supported)");
        }
        let base = path.as_ref();
        let dir = base.to_str().ok_or_else(|| anyhow::anyhow!("model path is not valid UTF-8"))?;
        let reader_dir = base.join("reader");
        if !reader_dir.join("config.json").exists() {
            anyhow::bail!("page_student: query reader not found at {}", reader_dir.display());
        }
        let device = Device::new_cuda(0)?;
        println!("Loading page student from {dir}...");
        let student = PageStudent::load(dir, &device)?;
        let dims = student.out_dims();
        println!("Loading query reader (dim={dims})...");
        let reader = QueryReader::load(reader_dir.to_str().unwrap_or_default(), dims, &device)?;
        let threads = std::env::var("CRANE_STUDENT_DECODE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8))
            .max(1);
        println!("Page student ready: dim={dims}, decode threads={threads}");
        Ok(Self { device, student, reader, dims, threads })
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// The width is fixed by the weights; a different request is reported and ignored.
    pub fn set_dims(&mut self, dims: usize) {
        if dims != self.dims {
            println!("page_student: vectors are {}-d; requested {dims} ignored", self.dims);
        }
    }

    /// See `PageStudent::set_auto_orient`.
    pub fn set_auto_orient(&mut self, min_confidence: Option<f32>) {
        self.student.set_auto_orient(min_confidence);
    }

    pub fn encode_images<P: AsRef<Path> + Sync>(&mut self, image_paths: &[P]) -> Result<Vec<Tensor>> {
        self.encode_with(image_paths.len(), |i| {
            let p = image_paths[i].as_ref();
            self.student.prepare(p.to_str().ok_or_else(|| candle_core::Error::Msg(format!("bad path {}", p.display())))?)
        })
    }

    pub fn encode_images_from_bytes(&mut self, images: &[&[u8]]) -> Result<Vec<Tensor>> {
        self.encode_with(images.len(), |i| self.student.prepare_bytes(images[i]))
    }

    /// Decoding and resizing run ahead on worker threads while the GPU encodes; results
    /// come back in input order. Pages are encoded one at a time, so a page's vectors do
    /// not depend on what it is batched with.
    fn encode_with(&self, n: usize, prepare: impl Fn(usize) -> candle_core::Result<Page> + Sync) -> Result<Vec<Tensor>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let workers = self.threads.min(n);
        let next = AtomicUsize::new(0);
        let mut out: Vec<Option<Tensor>> = (0..n).map(|_| None).collect();
        // A small buffer: enough to keep the GPU fed without holding many decoded pages.
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, candle_core::Result<Page>)>(workers);
        std::thread::scope(|s| -> Result<()> {
            for _ in 0..workers {
                let (tx, next, prepare) = (tx.clone(), &next, &prepare);
                s.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n || tx.send((i, prepare(i))).is_err() {
                        break;
                    }
                });
            }
            drop(tx);
            // On error `rx` is dropped by the early return, which stops the workers.
            for (i, page) in rx {
                let page = page.map_err(|e| anyhow::anyhow!("image {i}: {e}"))?;
                if let Some(t) = page.turn {
                    println!("page_student: page turned {} degrees to read it upright (confidence {:.2})", 90 * t.quarters as u32, t.confidence);
                }
                out[i] = Some(self.student.encode(&page)?);
            }
            Ok(())
        })?;
        out.into_iter().map(|t| t.ok_or_else(|| anyhow::anyhow!("page was not encoded"))).collect()
    }

    /// One `(tokens, dims)` tensor per query. A query with no scoring tokens (empty text)
    /// yields a single zero vector, so it scores 0 against every page instead of failing.
    pub fn encode_queries(&mut self, queries: &[&str]) -> Result<Vec<Tensor>> {
        queries
            .iter()
            .map(|q| {
                let v = self.reader.encode(q)?;
                Ok(if v.dim(0)? == 0 { Tensor::zeros((1, self.dims), DType::F32, &self.device)? } else { v })
            })
            .collect()
    }
}
