//! The messages between the UI and the inference thread. Plain data, so the TUI never depends on
//! the engine: the binary translates engine calls into these.

use neurotop_trace::{TokenFrame, TraceMeta};

/// Name of the inference thread. A panic there is logged instead of restoring the terminal
/// under the running UI.
pub const WORKER_THREAD: &str = "neurotop-engine";

/// What the inference thread reports to the UI.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveEvent {
    /// The model is loading.
    Loading(LoadStatus),
    /// The model is ready to generate.
    Loaded {
        /// Model id (Hub id or directory name).
        model: String,
        /// Device it runs on, e.g. `cpu`.
        device: String,
    },
    /// Generation started; frames follow.
    Started(Box<TraceMeta>),
    /// One generated token and what the model did to produce it.
    Frame(Box<TokenFrame>),
    /// Generation ended normally; `stop` says why (e.g. "end of text").
    Finished {
        /// Human-readable stop reason.
        stop: String,
    },
    /// Loading or generation failed.
    Failed {
        /// The error, ready to show.
        message: String,
    },
}

/// Progress of a model load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadStatus {
    /// Locating the model files.
    Resolving,
    /// Downloading `file`: `done` of `total` bytes.
    Downloading {
        /// File being downloaded.
        file: String,
        /// Bytes received so far.
        done: u64,
        /// Size of the file in bytes.
        total: u64,
    },
    /// Mapping the weights.
    LoadingWeights,
}

/// What the UI asks of the inference thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveCommand {
    /// Start generating from this prompt (once the model is loaded).
    Generate {
        /// The user's prompt.
        prompt: String,
    },
    /// Generate continuously.
    Run,
    /// Stop before the next token until `Run` or `Step`.
    Pause,
    /// Generate exactly one more token, then stay paused.
    Step,
    /// End generation and the thread.
    Stop,
}
