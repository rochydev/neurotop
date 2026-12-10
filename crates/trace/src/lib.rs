//! Data model and file format for neurotop traces.
//!
//! A trace is a recorded generation session: metadata plus one `TokenFrame` per generated token.
//! This crate is deliberately free of heavy dependencies so the TUI can depend on it alone.

#![warn(clippy::print_stdout, clippy::print_stderr)]
