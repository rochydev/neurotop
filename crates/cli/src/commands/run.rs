//! `neurotop run`: load a model and generate text.

use std::io::{ErrorKind, Write};
use std::ops::ControlFlow;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use neurotop_engine::generate::{Engine, GenerateRequest};
use neurotop_engine::sampling::SamplingParams;

use crate::args::RunArgs;

/// Runs `neurotop run`. Until the terminal UI lands (M4) the text is streamed to stdout and
/// progress/summary lines go to stderr, so stdout can be piped.
pub fn execute(args: RunArgs) -> Result<()> {
    let Some(prompt) = args.prompt else {
        bail!(
            "`--prompt` is required for now: typing the prompt interactively arrives with the \
             terminal UI (milestone M4)"
        );
    };
    if args.record.is_some() {
        bail!("`--record` is not implemented yet (planned for milestone M2)");
    }
    let seed = args.seed.unwrap_or_else(seed_from_clock);

    let device = neurotop_engine::DeviceKind::from(args.device);
    eprintln!("Loading {} on {device}…", args.model);
    let engine = Engine::load(&args.model, device)
        .with_context(|| format!("could not load model `{}`", args.model))?;
    let request = GenerateRequest {
        prompt,
        raw: args.raw,
        sampling: SamplingParams {
            temperature: args.temp,
            top_p: args.top_p,
            seed,
        },
        max_tokens: args.max_tokens,
    };

    let mut stdout = std::io::stdout().lock();
    let mut write_error = None;
    let summary = engine.generate(&request, |token| {
        match stdout
            .write_all(token.text.as_bytes())
            .and_then(|()| stdout.flush())
        {
            Ok(()) => ControlFlow::Continue(()),
            Err(err) => {
                write_error = Some(err);
                ControlFlow::Break(())
            }
        }
    });
    let summary = summary.inspect_err(|_| {
        // Keep the error message off the line of partially generated text.
        let _ = writeln!(stdout);
    })?;
    match write_error {
        // `neurotop run … | head` closing the pipe early is not an error.
        Some(err) if err.kind() == ErrorKind::BrokenPipe => return Ok(()),
        Some(err) => return Err(err).context("could not write to stdout"),
        None => writeln!(stdout)?,
    }

    let seconds = summary.elapsed.as_secs_f64();
    let tokens_per_second = if seconds > 0.0 {
        summary.tokens as f64 / seconds
    } else {
        0.0
    };
    eprintln!(
        "{} tokens in {seconds:.2}s ({tokens_per_second:.1} tok/s) · seed {seed} · stopped: {}",
        summary.tokens, summary.stop
    );
    tracing::info!(
        model = engine.model_id(),
        tokens = summary.tokens,
        seconds,
        seed,
        stop = %summary.stop,
        "generation finished"
    );
    Ok(())
}

/// A seed for runs where the user did not pick one; it is printed so the run can be repeated.
fn seed_from_clock() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}
