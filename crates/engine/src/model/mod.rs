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
    // SAFETY: memory-mapping is sound as long as the file is not modified while mapped. The
    // weights live in the Hugging Face cache or a user-provided model directory, which neurotop
    // never writes to; this is the same contract candle's own examples rely on.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
    Ok(vb)
}
