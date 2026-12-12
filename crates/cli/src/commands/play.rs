//! `neurotop replay` and `neurotop demo`: recorded traces in the TUI.

use anyhow::{Context, Result};
use neurotop_trace::{Trace, TraceError};
use neurotop_tui::{ReplayOptions, color::ColorMode, run_replay};

use crate::args::ReplayArgs;

/// The demo plays at a quarter of the recorded pace (about 5 tokens/s), slow enough to follow.
pub const DEMO_SPEED: f32 = 0.25;

/// The trace bundled into the binary, so `neurotop demo` needs no model and no network.
const DEMO: &[u8] = include_bytes!("../../assets/demo.ntrace");

/// Decodes the bundled demo trace.
pub(crate) fn demo_trace() -> Result<Trace, TraceError> {
    Trace::read_from(DEMO)
}

/// Plays a recorded trace file.
pub fn replay(args: &ReplayArgs, color: ColorMode) -> Result<()> {
    let trace = Trace::load(&args.file)
        .with_context(|| format!("cannot read trace `{}`", args.file.display()))?;
    run_replay(
        trace,
        ReplayOptions {
            speed: args.speed,
            color,
        },
    )?;
    Ok(())
}

/// Plays the bundled demo trace.
pub fn demo(color: ColorMode) -> Result<()> {
    let trace = demo_trace().context("the bundled demo trace is damaged")?;
    run_replay(
        trace,
        ReplayOptions {
            speed: DEMO_SPEED,
            color,
        },
    )?;
    Ok(())
}
