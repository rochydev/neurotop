//! `neurotop run`: load a model and generate text.

use std::io::{ErrorKind, IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use neurotop_engine::frame::ReduceConfig;
use neurotop_engine::generate::{Engine, GenerateRequest};
use neurotop_engine::sampling::SamplingParams;
use neurotop_trace::Trace;
use neurotop_tui::color::ColorMode;
use neurotop_tui::{LiveOptions, LiveOutcome};

use crate::args::RunArgs;
use crate::worker::{self, WorkerSettings};

/// Runs `neurotop run`: the terminal UI, or plain text on stdout with `--plain` or when stdout
/// is not a terminal (so it can be piped).
pub fn execute(args: RunArgs, color: ColorMode) -> Result<()> {
    check_record_path(args.record.as_deref())?;
    if args.plain || !std::io::stdout().is_terminal() {
        for warning in plain_warnings(&args) {
            eprintln!("warning: {warning}");
        }
        let Some(prompt) = args.prompt.clone() else {
            bail!("`--prompt` is required with `--plain` or when stdout is not a terminal");
        };
        return plain(&args, prompt);
    }
    live(args, color)
}

/// Flags that do nothing in plain mode.
fn plain_warnings(args: &RunArgs) -> Vec<&'static str> {
    let mut warnings = Vec::new();
    if args.step {
        warnings.push("--step has no effect with --plain");
    }
    warnings
}

/// Fails before loading the model and generating, not after, if the recording cannot be saved.
fn check_record_path(record: Option<&Path>) -> Result<()> {
    if let Some(path) = record {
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
    Ok(())
}

/// The terminal UI: the model loads on the inference thread while the prompt is typed.
fn live(args: RunArgs, color: ColorMode) -> Result<()> {
    let device = neurotop_engine::DeviceKind::from(args.device);
    let seed = args.seed.unwrap_or_else(seed_from_clock);
    let (commands, events) = worker::spawn(WorkerSettings {
        model: args.model.clone(),
        device,
        raw: args.raw,
        sampling: SamplingParams {
            temperature: args.temp,
            top_p: args.top_p,
            seed,
        },
        max_tokens: args.max_tokens,
        logit_lens: !args.no_logit_lens,
    })
    .context("could not start the inference thread")?;
    let options = LiveOptions {
        prompt: args.prompt,
        step: args.step,
        recording: args.record.is_some(),
        model: args.model,
        device: device.to_string(),
        color,
    };
    let outcome = neurotop_tui::run_live(options, commands, events)?;
    // The terminal is restored by now: these lines land on the normal screen.
    finish_live(outcome, args.record.as_deref(), |path, trace| {
        trace
            .save(path)
            .with_context(|| format!("could not save trace `{}`", path.display()))
    })?;
    tracing::info!(seed, "live session ended");
    Ok(())
}

/// Ends a live session: saves what was generated when recording (even after a failure), then
/// reports every failure — terminal, generation and saving — none hiding another.
fn finish_live(
    outcome: LiveOutcome,
    record: Option<&Path>,
    save: impl FnOnce(&Path, &Trace) -> Result<()>,
) -> Result<()> {
    let mut failures: Vec<String> = outcome
        .terminal_error
        .into_iter()
        .chain(outcome.error)
        .collect();
    let trace = outcome.trace.filter(|trace| !trace.frames.is_empty());
    if let (Some(path), Some(trace)) = (record, trace) {
        match save(path, &trace) {
            Ok(()) => eprintln!(
                "Recorded {} frames to {}",
                trace.frames.len(),
                path.display()
            ),
            Err(error) => failures.push(format!("{error:#}")),
        }
    }
    match failures.as_slice() {
        [] => Ok(()),
        [one] => bail!("{one}"),
        many => bail!("{}", many.join("\nalso: ")),
    }
}

/// M1's plain mode: text streamed to stdout, progress and summary lines to stderr.
fn plain(args: &RunArgs, prompt: String) -> Result<()> {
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

    fn outcome(frames: usize, error: Option<&str>, terminal: Option<&str>) -> LiveOutcome {
        let mut trace = neurotop_trace::sample_trace(frames, 2);
        trace.frames.truncate(frames);
        LiveOutcome {
            trace: Some(trace),
            error: error.map(str::to_owned),
            terminal_error: terminal.map(str::to_owned),
        }
    }

    #[test]
    fn frames_are_saved_when_the_ui_fails() {
        let mut saved = None;
        let result = finish_live(
            outcome(3, None, Some("terminal error: gone")),
            Some(Path::new("t.ntrace")),
            |_, trace| {
                saved = Some(trace.frames.len());
                Ok(())
            },
        );
        assert_eq!(saved, Some(3));
        let message = format!("{:#}", result.unwrap_err());
        assert!(message.contains("terminal error: gone"), "{message}");
    }

    #[test]
    fn a_save_failure_does_not_hide_the_ui_error() {
        let result = finish_live(
            outcome(
                2,
                Some("generation failed: boom"),
                Some("terminal error: gone"),
            ),
            Some(Path::new("t.ntrace")),
            |_, _| anyhow::bail!("disk full"),
        );
        let message = format!("{:#}", result.unwrap_err());
        for part in [
            "terminal error: gone",
            "generation failed: boom",
            "disk full",
        ] {
            assert!(message.contains(part), "{part} missing from: {message}");
        }
    }

    #[test]
    fn a_clean_session_with_nothing_to_record_succeeds() {
        let result = finish_live(
            outcome(0, None, None),
            Some(Path::new("t.ntrace")),
            |_, _| panic!("nothing to save"),
        );
        assert!(result.is_ok());
        assert!(finish_live(outcome(2, None, None), None, |_, _| panic!("not recording")).is_ok());
    }

    #[test]
    fn step_with_plain_warns() {
        let args = |extra: &[&str]| {
            let mut all = vec!["neurotop", "run", "--prompt", "x"];
            all.extend_from_slice(extra);
            match <crate::args::Cli as clap::Parser>::parse_from(all).command {
                crate::args::Command::Run(args) => args,
                _ => unreachable!(),
            }
        };
        assert_eq!(
            plain_warnings(&args(&["--plain", "--step"])),
            ["--step has no effect with --plain"]
        );
        assert_eq!(plain_warnings(&args(&["--plain"])), [] as [&str; 0]);
    }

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
