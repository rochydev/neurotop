//! Terminal UI for neurotop.
//!
//! Renders trace frames (live or replayed) with ratatui. It depends only on `neurotop-trace`,
//! so the whole interface can be developed and tested against recorded traces without a model.

#![warn(clippy::print_stdout, clippy::print_stderr)]

pub mod session;
pub mod text;

pub use session::{
    HeatGrid, MAX_BUCKETS, MAX_LAYERS, MAX_LIST, PromptPiece, Session, crystallization_layer,
};
pub use text::{display_token, fit_width};
pub mod action;
pub mod anim;
pub mod app;
pub mod color;
pub mod draw;
pub mod live;
pub mod playback;
pub mod prompt;
pub mod theme;

pub use action::{Action, action_for};
pub use app::{App, Focus, Mode, Overlay, View, next_view};
pub use playback::{ReplayOptions, frame_delay};
pub mod view;

pub use view::{view, view_live};
mod error;
pub mod runner;
pub mod shell;

pub use error::TuiError;
pub use runner::{run_live, run_replay};
pub use shell::{LiveApp, LiveOptions, LiveOutcome};
