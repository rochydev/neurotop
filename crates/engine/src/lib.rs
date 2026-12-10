//! Inference engine for neurotop.
//!
//! Loads a Llama-family model with candle, runs generation with optional probes on every layer,
//! and reduces the captured activations into compact, serialisable frames.

#![warn(clippy::print_stdout, clippy::print_stderr)]
