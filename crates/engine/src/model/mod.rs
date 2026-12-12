//! The Llama model (vendored from candle-transformers) and how to load it from disk.

pub mod llama;

use candle_core::{DType, Device};
use candle_nn::VarBuilder;

use crate::{EngineError, ModelFiles, source::check_architecture};

/// Loads `config.json` and `model.safetensors` into a ready-to-run model on `device`.
pub fn load_llama(
    files: &ModelFiles,
    device: &Device,
    dtype: DType,
) -> Result<(llama::Llama, llama::Config), EngineError> {
    let config_json = std::fs::read_to_string(&files.config)?;
    check_architecture(&config_json)?;
    let config = serde_json::from_str::<llama::LlamaConfig>(&config_json)?.into_config();
    let vb = mmap_weights(&files.weights, device, dtype)?;
    let model = llama::Llama::load(vb, &config)?;
    Ok((model, config))
}

/// The one `unsafe` block of the workspace.
#[allow(
    unsafe_code,
    reason = "memory-mapping safetensors is how candle loads weights"
)]
fn mmap_weights(
    path: &std::path::Path,
    device: &Device,
    dtype: DType,
) -> Result<VarBuilder<'static>, EngineError> {
    // SAFETY: memory-mapping is sound as long as the file is not modified while mapped. neurotop
    // never rewrites a file it may have mapped: local model directories are only read, and Hub
    // resolution serves files from the cache, downloading only files that are absent (see
    // `source::resolve_hub`). Another program rewriting the file meanwhile (e.g. Python's
    // `huggingface_hub`) is the residual risk candle's own examples accept as well.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
    Ok(vb)
}
