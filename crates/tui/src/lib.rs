//! Terminal UI for neurotop.
//!
//! Renders trace frames (live or replayed) with ratatui. It depends only on `neurotop-trace`,
//! so the whole interface can be developed and tested against recorded traces without a model.

#![warn(clippy::print_stdout, clippy::print_stderr)]

pub mod session;
pub mod text;

pub use session::{HeatGrid, Session, crystallization_layer};
pub use text::{display_token, fit_width};
pub mod draw;
pub mod theme;
