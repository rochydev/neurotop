//! `neurotop` command-line entry point.

mod args;
mod commands;
mod logging;
mod worker;

use anyhow::Result;
use clap::Parser;

use neurotop_tui::color::{ColorMode, detect_color_mode};

use crate::args::{Cli, ColorChoice, Command};

fn main() -> Result<()> {
    let cli = Cli::parse();
    let _log_guard = logging::try_init(cli.log_file.as_deref());
    tracing::info!(version = env!("CARGO_PKG_VERSION"), "neurotop starting");
    let color = resolve_color(cli.color);
    tracing::info!(?color, "colour mode");
    let result = dispatch(cli.command, color);
    if let Err(err) = &result {
        tracing::error!("{err:#}");
    }
    result
}

/// The colour mode `--color` asks for, detecting it from the environment for `auto`.
fn resolve_color(choice: ColorChoice) -> ColorMode {
    match choice {
        ColorChoice::Auto => detect_color_mode(|key| std::env::var(key).ok(), cfg!(windows)),
        ColorChoice::TrueColor => ColorMode::TrueColor,
        ColorChoice::Ansi256 => ColorMode::Ansi256,
    }
}

/// Runs one subcommand to completion.
fn dispatch(command: Command, color: ColorMode) -> Result<()> {
    match command {
        Command::Run(args) => commands::run::execute(args, color),
        Command::Export(args) => commands::export::execute(&args),
        Command::Bench(args) => commands::bench::execute(&args),
        Command::Replay(args) => commands::play::replay(&args, color),
        Command::Demo => commands::play::demo(color),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(args: &[&str]) -> Command {
        Cli::try_parse_from(std::iter::once("neurotop").chain(args.iter().copied()))
            .unwrap()
            .command
    }

    /// Runs a subcommand in truecolor, as `dispatch` does once the mode is resolved.
    fn dispatch(command: Command) -> Result<()> {
        super::dispatch(command, ColorMode::TrueColor)
    }

    #[test]
    fn replay_of_a_missing_file_names_the_file() {
        let err = dispatch(command(&["replay", "no-such-trace.ntrace"])).unwrap_err();
        assert!(
            format!("{err:#}").contains("no-such-trace.ntrace"),
            "{err:#}"
        );
    }

    #[test]
    fn demo_trace_is_valid() {
        let trace = commands::play::demo_trace().unwrap();
        assert_eq!(trace.frames.len(), 64);
        assert!(trace.meta.reduction.logit_lens);
    }

    #[test]
    fn run_without_prompt_outside_a_terminal_explains_plain_mode() {
        // cargo test captures stdout, so `run` falls back to plain mode.
        let err = dispatch(command(&["run"])).unwrap_err().to_string();
        assert!(err.contains("--prompt") && err.contains("--plain"), "{err}");
    }

    #[test]
    fn run_rejects_a_record_path_in_a_missing_directory_before_loading() {
        let err = dispatch(command(&[
            "run",
            "--model",
            "not-a-real/model",
            "--prompt",
            "hi",
            "--record",
            "no/such/dir/a.ntrace",
        ]))
        .unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("no/such/dir"), "{message}");
    }

    #[test]
    fn export_dispatches_to_the_export_command() {
        let err =
            dispatch(command(&["export", "missing.ntrace", "--json", "out.json"])).unwrap_err();
        assert!(format!("{err:#}").contains("missing.ntrace"), "{err:#}");
    }
}
