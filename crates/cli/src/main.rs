//! `neurotop` command-line entry point.

mod args;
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
#[expect(
    clippy::needless_pass_by_value,
    reason = "the real subcommands (M1+) move their arguments out of `command`"
)]
fn dispatch(command: Command) -> Result<()> {
    let (name, milestone) = match command {
        Command::Run(_) => ("run", "M1"),
        Command::Export(_) => ("export", "M2"),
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
            (
                &["run"][..],
                "`neurotop run` is not implemented yet (planned for milestone M1)",
            ),
            (
                &["export", "a.ntrace", "--json", "a.json"][..],
                "milestone M2",
            ),
            (&["bench"][..], "milestone M2"),
            (&["replay", "a.ntrace"][..], "milestone M3"),
            (&["demo"][..], "milestone M3"),
        ] {
            let err = dispatch(command(args)).unwrap_err().to_string();
            assert!(err.contains(expected), "{args:?}: {err}");
        }
    }
}
