//! Data model and file format for neurotop traces.
//!
//! A trace is a recorded generation session: metadata plus one [`TokenFrame`] per generated
//! token. This crate is deliberately free of heavy dependencies so the TUI can depend on it alone.
//!
//! On disk a trace is `MAGIC` (8 bytes), the format version (`u16`, little endian) and a
//! [postcard](https://docs.rs/postcard) payload. The version is checked before the payload is
//! decoded, so files from a newer neurotop fail with a clear error instead of garbage.
//!
//! # Versioning policy
//!
//! postcard is not self-describing: adding, removing, reordering or retyping *any* field of any
//! type in this crate changes the binary layout. Every such change must bump [`FORMAT_VERSION`],
//! keep the previous types (e.g. in a `v1` module) so older files can still be read and
//! migrated, and add a committed fixture for the new version next to `tests/fixtures/v1.ntrace`.
//!
//! # Positions and text
//!
//! Positions count tokens in the whole sequence: the prompt tokens (`TraceMeta::prompt_tokens`)
//! occupy `0..prompt_len` and frame `i` generates the token at `prompt_len + i`. Token texts are
//! *streamed* texts: concatenated in order they reproduce the decoded sequence (special tokens
//! verbatim in the prompt); a character split across tokens appears whole on its last token and
//! the earlier ones are `""`. Candidate texts show what a token would add after the previous
//! token; a candidate that is only part of a character shows as `U+FFFD`.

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
