//! `neurotop run`: load a model and generate text.

use std::io::{ErrorKind, Write};
use std::ops::ControlFlow;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use neurotop_engine::frame::ReduceConfig;
use neurotop_engine::generate::{Engine, GenerateRequest};
use neurotop_engine::sampling::SamplingParams;
use neurotop_trace::Trace;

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
    if let Some(path) = &args.record {
        // Fail before loading the model and generating, not after.
        if path.is_dir() {
            bail!("cannot record to `{}`: it is a directory", path.display());
        }
        let dir = path.parent().filter(|dir| !dir.as_os_str().is_empty());
        if let Some(dir) = dir.filter(|dir| !dir.is_dir()) {
            bail!(
                "cannot record to `{}`: directory `{}` does not exist",
                path.display(),
                dir.display()
            );
        }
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
        probes: probes_for(args.record.is_some(), args.no_logit_lens),
    };
    // Metadata is taken now so the trace is stamped with the start of the recording.
    let meta = match args.record {
        Some(_) => Some(engine.trace_meta(&request, engine.prompt_tokens(&request)?)),
        None => None,
    };
    let mut frames = Vec::new();

    let mut stdout = std::io::stdout().lock();
    let mut write_error = None;
    let summary = engine.generate(&request, |token| {
        frames.extend(token.frame);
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
    let pipe_closed = match write_error {
        // `neurotop run … | head` closing the pipe early is not an error.
        Some(err) if err.kind() == ErrorKind::BrokenPipe => true,
        Some(err) => return Err(err).context("could not write to stdout"),
        None => {
            writeln!(stdout)?;
            false
        }
    };

    if let (Some(path), Some(meta)) = (&args.record, meta) {
        let trace = Trace { meta, frames };
        trace
            .save(path)
            .with_context(|| format!("could not save trace `{}`", path.display()))?;
        eprintln!(
            "Recorded {} frames to {}",
            trace.frames.len(),
            path.display()
        );
    }
    if pipe_closed {
        return Ok(());
    }

    let seconds = summary.elapsed.as_secs_f64();
    let decode_rate = summary
        .decode_tokens_per_sec()
        .map_or_else(String::new, |tps| format!(" ({tps:.1} tok/s)"));
    eprintln!(
        "{} tokens in {seconds:.2}s{decode_rate} · prompt {} tokens in {:.0} ms · seed {seed} · stopped: {}",
        summary.tokens,
        summary.prompt_tokens,
        summary.prefill.as_secs_f64() * 1000.0,
        summary.stop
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

/// Probing settings: frames are only built when they are recorded.
fn probes_for(record: bool, no_logit_lens: bool) -> Option<ReduceConfig> {
    record.then(|| ReduceConfig {
        logit_lens: !no_logit_lens,
        ..ReduceConfig::default()
    })
}

/// A seed for runs where the user did not pick one; it is printed so the run can be repeated.
fn seed_from_clock() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_only_when_recording() {
        assert_eq!(probes_for(false, false), None);
        assert_eq!(probes_for(false, true), None);
        let cfg = probes_for(true, false).unwrap();
        assert!(cfg.logit_lens);
        assert_eq!(cfg.mlp_buckets, ReduceConfig::default().mlp_buckets);
        assert!(!probes_for(true, true).unwrap().logit_lens);
    }
}
