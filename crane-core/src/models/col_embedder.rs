//! Load-time dispatch between the ColBERT-style embedders by the model's
//! `config.json` `model_type`:
//!   - `ops_colqwen3` (or anything unknown/absent) → `ColQwen3Emb` (unchanged)
//!   - `argus_colqwen35`                            → `ArgusColqwen35Emb`
//!   - `qwen3_5` (ColQwen3_5, e.g. Vultron)         → `ColQwen3_5Emb`
//!   - `page_student` (CUDA builds only)            → `PageStudentEmb`
//!
//! All variants expose an identical public surface, so callers hold a single
//! `ColEmbedder` and never branch. The ops path delegates verbatim — no
//! behavioral change for existing deployments.

use anyhow::Result;
use candle_core::{Device, Tensor};
use serde::Deserialize;
use std::path::Path;

use super::argus_colqwen35::ArgusColqwen35Emb;
use super::colqwen3_5::ColQwen3_5Emb;
use super::colqwen3_emb::ColQwen3Emb;
#[cfg(feature = "cuda")]
use super::page_student_emb::PageStudentEmb;

#[derive(Deserialize)]
struct ModelTypeProbe {
    #[serde(default)]
    model_type: String,
}

pub enum ColEmbedder {
    Ops(ColQwen3Emb),
    Argus(ArgusColqwen35Emb),
    ColQwen3_5(ColQwen3_5Emb),
    #[cfg(feature = "cuda")]
    Student(PageStudentEmb),
}

impl ColEmbedder {
    /// Read `config.json` `model_type` and construct the matching embedder.
    pub fn from_local(path: impl AsRef<Path>, cpu: bool, bf16: bool) -> Result<Self> {
        let base = path.as_ref();
        let probe: ModelTypeProbe =
            serde_json::from_str(&std::fs::read_to_string(base.join("config.json"))?)?;
        match probe.model_type.as_str() {
            "argus_colqwen35" => Ok(Self::Argus(ArgusColqwen35Emb::from_local(base, cpu, bf16)?)),
            "qwen3_5" => Ok(Self::ColQwen3_5(ColQwen3_5Emb::from_local(base, cpu, bf16)?)),
            #[cfg(feature = "cuda")]
            "page_student" => Ok(Self::Student(PageStudentEmb::from_local(base, cpu, bf16)?)),
            #[cfg(not(feature = "cuda"))]
            "page_student" => anyhow::bail!("page_student needs a build with the `cuda` feature"),
            // ops_colqwen3 and any legacy/unknown value keep the original path.
            _ => Ok(Self::Ops(ColQwen3Emb::from_local(base, cpu, bf16)?)),
        }
    }

    pub fn model_kind(&self) -> &'static str {
        match self {
            Self::Ops(_) => "ops_colqwen3",
            Self::Argus(_) => "argus_colqwen35",
            Self::ColQwen3_5(_) => "qwen3_5",
            #[cfg(feature = "cuda")]
            Self::Student(_) => "page_student",
        }
    }

    pub fn device(&self) -> &Device {
        match self {
            Self::Ops(m) => &m.device,
            Self::Argus(m) => &m.device,
            Self::ColQwen3_5(m) => &m.device,
            #[cfg(feature = "cuda")]
            Self::Student(m) => &m.device,
        }
    }

    pub fn set_dims(&mut self, dims: usize) {
        match self {
            Self::Ops(m) => m.set_dims(dims),
            Self::Argus(m) => m.set_dims(dims),
            Self::ColQwen3_5(m) => m.set_dims(dims),
            #[cfg(feature = "cuda")]
            Self::Student(m) => m.set_dims(dims),
        }
    }

    /// Turn sideways and upside-down pages upright before encoding them, when the detector is at
    /// least `min_confidence` sure; `None` turns it off (the default). Only the page student
    /// supports it: returns whether the setting was applied.
    pub fn set_auto_orient(&mut self, min_confidence: Option<f32>) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Student(m) => {
                m.set_auto_orient(min_confidence);
                true
            }
            _ => min_confidence.is_none(),
        }
    }

    pub fn encode_images<P: AsRef<Path> + Sync>(&mut self, image_paths: &[P]) -> Result<Vec<Tensor>> {
        match self {
            Self::Ops(m) => m.encode_images(image_paths),
            Self::Argus(m) => m.encode_images(image_paths),
            Self::ColQwen3_5(m) => m.encode_images(image_paths),
            #[cfg(feature = "cuda")]
            Self::Student(m) => m.encode_images(image_paths),
        }
    }

    pub fn encode_images_from_bytes(&mut self, images: &[&[u8]]) -> Result<Vec<Tensor>> {
        match self {
            Self::Ops(m) => m.encode_images_from_bytes(images),
            Self::Argus(m) => m.encode_images_from_bytes(images),
            Self::ColQwen3_5(m) => m.encode_images_from_bytes(images),
            #[cfg(feature = "cuda")]
            Self::Student(m) => m.encode_images_from_bytes(images),
        }
    }

    pub fn encode_queries(&mut self, queries: &[&str]) -> Result<Vec<Tensor>> {
        match self {
            Self::Ops(m) => m.encode_queries(queries),
            Self::Argus(m) => m.encode_queries(queries),
            Self::ColQwen3_5(m) => m.encode_queries(queries),
            #[cfg(feature = "cuda")]
            Self::Student(m) => m.encode_queries(queries),
        }
    }

    // Scoring is stateless and identical across both models (plain MaxSim over
    // L2-normalized multi-vectors); delegate to one implementation.
    pub fn stack_passages(ps: &[Tensor]) -> Result<Tensor> {
        ColQwen3Emb::stack_passages(ps)
    }

    pub fn score(qs: &[Tensor], ps: &[Tensor], batch_size: usize) -> Result<Tensor> {
        ColQwen3Emb::score(qs, ps, batch_size)
    }

    pub fn score_stacked(qs: &[Tensor], ps_t: &Tensor, batch_size: usize) -> Result<Tensor> {
        ColQwen3Emb::score_stacked(qs, ps_t, batch_size)
    }
}
