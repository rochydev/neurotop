//! `neurotop` command-line entry point.

mod args;
mod commands;
mod logging;

use anyhow::Result;
use clap::Parser;

use crate::args::{Cli, Command};

fn main() -> Result<()> {
    let cli = Cli::parse();
    let _log_guard = logging::try_init(cli.log_file.as_deref());
    tracing::info!(version = env!("CARGO_PKG_VERSION"), "neurotop starting");
    let result = dispatch(cli.command);
    if let Err(err) = &result {
        tracing::error!("{err:#}");
    }
    result
}

/// Runs one subcommand to completion.
fn dispatch(command: Command) -> Result<()> {
    let (name, milestone) = match command {
        Command::Run(args) => return commands::run::execute(args),
        Command::Export(args) => return commands::export::execute(&args),
        Command::Bench(_) => ("bench", "M2"),
        Command::Replay(_) => ("replay", "M3"),
        Command::Demo => ("demo", "M3"),
    };
    anyhow::bail!("`neurotop {name}` is not implemented yet (planned for milestone {milestone})")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(args: &[&str]) -> Command {
        Cli::try_parse_from(std::iter::once("neurotop").chain(args.iter().copied()))
            .unwrap()
            .command
    }

    #[test]
    fn unimplemented_commands_name_their_milestone() {
        for (args, expected) in [
            (&["bench"][..], "milestone M2"),
            (&["replay", "a.ntrace"][..], "milestone M3"),
            (&["demo"][..], "milestone M3"),
        ] {
            let err = dispatch(command(args)).unwrap_err().to_string();
            assert!(err.contains(expected), "{args:?}: {err}");
        }
    }

    #[test]
    fn run_without_prompt_explains_that_interactive_input_comes_later() {
        let err = dispatch(command(&["run"])).unwrap_err().to_string();
        assert!(err.contains("--prompt"), "{err}");
        assert!(err.contains("M4"), "{err}");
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
