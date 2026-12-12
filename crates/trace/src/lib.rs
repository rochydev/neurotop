//! Data model and file format for neurotop traces.
//!
//! A trace is a recorded generation session: metadata plus one [`TokenFrame`] per generated
//! token. This crate is deliberately free of heavy dependencies so the TUI can depend on it alone.
//!
//! On disk a trace is `MAGIC` (8 bytes), the format version (`u16`, little endian) and a
//! [postcard](https://docs.rs/postcard) payload. The version is checked before the payload is
//! decoded, so files from a newer neurotop fail with a clear error instead of garbage.

#![warn(clippy::print_stdout, clippy::print_stderr)]

mod error;
mod file;
mod frame;
#[cfg(feature = "test-util")]
mod sample;

pub use error::TraceError;
pub use file::{FORMAT_VERSION, MAGIC};
pub use frame::{
    AttnTarget, BucketReduce, Candidate, HeadFrame, LayerFrame, ModelInfo, Neuron, ReductionInfo,
    Sampling, Timing, TokenFrame, TokenText, Trace, TraceMeta,
};
#[cfg(feature = "test-util")]
pub use sample::sample_trace;
