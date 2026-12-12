//! Inference engine for neurotop.
//!
//! Loads a Llama-family model with candle, runs generation with optional probes on every layer,
//! and reduces the captured activations into compact, serialisable frames.

#![warn(clippy::print_stdout, clippy::print_stderr)]

pub mod device;
pub mod error;
pub mod frame;
pub mod generate;
pub mod model;
pub mod probe;
pub mod reduce;
pub mod sampling;
pub mod source;
pub mod text;

pub use device::{DeviceKind, select_device};
pub use error::EngineError;
pub use source::{LoadProgress, ModelFiles, resolve};

#[cfg(feature = "test-util")]
pub mod testing;
