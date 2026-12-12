//! Error type of the engine.

use std::path::PathBuf;

use crate::device::DeviceKind;

/// Everything that can go wrong while loading a model or generating text.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// `--model` is neither an existing path nor a `owner/name` Hub id.
    #[error(
        "`{0}` is neither a local model directory nor a Hugging Face model id like `owner/name`"
    )]
    InvalidModelId(String),
    /// `--model` points at a file; a model is a directory.
    #[error("`{}` is a file; pass the model directory that contains it", .0.display())]
    NotADirectory(PathBuf),
    /// A local model directory lacks a required file.
    #[error("`{file}` not found in model directory `{}`", dir.display())]
    MissingFile {
        /// The model directory.
        dir: PathBuf,
        /// The missing file name.
        file: &'static str,
    },
    /// The weights are split across several safetensors files.
    #[error(
        "sharded checkpoints are not supported yet (found `{}`); use a model with a single `model.safetensors`",
        .0.display()
    )]
    ShardedUnsupported(PathBuf),
    /// The model is not a Llama-family model.
    #[error("unsupported architecture `{0}`: neurotop currently supports Llama-family models only")]
    UnsupportedArchitecture(String),
    /// Downloading from the Hugging Face Hub failed.
    #[error(
        "could not download `{file}` from the Hugging Face Hub for `{model}` (check the model id \
         and your connection; gated or private models need `HF_TOKEN`; for a local model, \
         check that the directory exists): {reason}"
    )]
    Hub {
        /// The Hub model id.
        model: String,
        /// The file being downloaded.
        file: &'static str,
        /// The underlying error, as text (keeps hf-hub out of our public API).
        reason: String,
    },
    /// The requested device cannot be used.
    #[error("cannot use device `{device}`: {reason}")]
    DeviceUnavailable {
        /// The requested device.
        device: DeviceKind,
        /// Why it is unavailable.
        reason: String,
    },
    /// The prompt produced no tokens.
    #[error("the prompt is empty")]
    EmptyPrompt,
    /// Prompt plus requested tokens exceed the model's context window.
    #[error(
        "prompt and generation need {needed} positions but the model supports at most {max}; \
         generate fewer tokens or shorten the prompt"
    )]
    ContextTooLong {
        /// Positions needed (prompt tokens + max new tokens).
        needed: usize,
        /// The model's `max_position_embeddings`.
        max: usize,
    },
    /// Probed activations are missing or inconsistent with the model.
    #[error("probe error: {0}")]
    Probe(String),
    /// The tokenizer failed to load, encode or decode.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// A tensor operation failed.
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    /// Reading a file failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A JSON file (e.g. `config.json`) is malformed.
    #[error("invalid model config: {0}")]
    Config(#[from] serde_json::Error),
}
