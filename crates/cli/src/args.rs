//! Command-line interface definition.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Model used when `--model` is not given.
pub const DEFAULT_MODEL: &str = "HuggingFaceTB/SmolLM2-360M-Instruct";

/// htop for the neurons of an LLM: watch a local language model think, token by token.
#[derive(Debug, Parser)]
// `bin_name`: usage lines say `neurotop`, not the path it was started from (`neurotop.exe`).
#[command(name = "neurotop", bin_name = "neurotop", version, about, long_about = None)]
pub struct Cli {
    /// What to do.
    #[command(subcommand)]
    pub command: Command,

    /// Where to write logs [default: a per-user log directory]. Verbosity comes from `RUST_LOG`.
    #[arg(long, global = true, value_name = "PATH")]
    pub log_file: Option<PathBuf>,

    /// Colours: 24-bit, the 256-colour palette, or detected from the terminal.
    #[arg(long, global = true, value_enum, default_value_t = ColorChoice::Auto)]
    pub color: ColorChoice,
}

/// The `--color` choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorChoice {
    /// Detect from the environment (`COLORTERM`, `TERM`, the terminal program).
    Auto,
    /// 24-bit colour.
    #[value(name = "truecolor")]
    TrueColor,
    /// The xterm 256-colour palette.
    #[value(name = "256")]
    Ansi256,
}

/// The `neurotop` subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Load a model and watch it generate text.
    Run(RunArgs),
    /// Play back a recorded `.ntrace` file.
    Replay(ReplayArgs),
    /// Play the bundled demo trace (no model download needed).
    Demo,
    /// Convert a `.ntrace` file to JSON.
    Export(ExportArgs),
    /// Measure generation speed with and without probes and logit lens.
    Bench(BenchArgs),
}

/// Arguments of `neurotop run`.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent command-line flags, not a state machine"
)]
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Hugging Face model id (`owner/name`) or path to a local model directory.
    #[arg(long, default_value = DEFAULT_MODEL)]
    pub model: String,

    /// Prompt to complete. Without it, neurotop asks for one interactively.
    #[arg(long)]
    pub prompt: Option<String>,

    /// Sampling temperature; 0 means greedy decoding.
    #[arg(long, default_value_t = 0.7, value_parser = parse_temperature, allow_hyphen_values = true)]
    pub temp: f32,

    /// Nucleus sampling: keep the smallest set of tokens whose probability adds up to this.
    #[arg(long, default_value_t = 0.9, value_parser = parse_top_p, allow_hyphen_values = true)]
    pub top_p: f32,

    /// Random seed, for reproducible sampling.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 128, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_tokens: u32,

    /// Record the session to this `.ntrace` file.
    #[arg(long, value_name = "FILE")]
    pub record: Option<PathBuf>,

    /// Skip the logit lens (faster; the logit-lens panel stays empty).
    #[arg(long)]
    pub no_logit_lens: bool,

    /// Device to run the model on.
    #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
    pub device: DeviceArg,

    /// Send the prompt as-is instead of wrapping it in the model's chat template.
    #[arg(long)]
    pub raw: bool,

    /// Print the generated text to stdout instead of opening the terminal UI (automatic when
    /// stdout is not a terminal).
    #[arg(long)]
    pub plain: bool,

    /// Start paused: each `n` generates one token, `space` runs on (terminal UI only).
    #[arg(long)]
    pub step: bool,
}

/// Compute device selectable from the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DeviceArg {
    /// Run on the CPU (always available).
    Cpu,
    /// Run on an NVIDIA GPU (requires building with `--features cuda`).
    Cuda,
    /// Run on an Apple GPU (requires building with `--features metal`).
    Metal,
}

impl From<DeviceArg> for neurotop_engine::DeviceKind {
    fn from(device: DeviceArg) -> Self {
        match device {
            DeviceArg::Cpu => Self::Cpu,
            DeviceArg::Cuda => Self::Cuda,
            DeviceArg::Metal => Self::Metal,
        }
    }
}

/// Arguments of `neurotop replay`.
#[derive(Debug, Args)]
pub struct ReplayArgs {
    /// Trace file to play back.
    pub file: PathBuf,

    /// Playback speed multiplier.
    #[arg(long, default_value_t = 1.0, value_parser = parse_speed, allow_hyphen_values = true)]
    pub speed: f32,
}

/// Arguments of `neurotop export`.
#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Trace file to convert.
    pub file: PathBuf,

    /// Output JSON file.
    #[arg(long, value_name = "FILE")]
    pub json: PathBuf,
}

/// Arguments of `neurotop bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Hugging Face model id (`owner/name`) or path to a local model directory.
    #[arg(long, default_value = DEFAULT_MODEL)]
    pub model: String,

    /// Number of tokens to generate per measured run.
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..))]
    pub tokens: u32,

    /// Device to run the model on.
    #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
    pub device: DeviceArg,
}

fn parse_number(value: &str) -> Result<f32, String> {
    value
        .parse()
        .map_err(|_| format!("`{value}` is not a number"))
}

fn parse_temperature(value: &str) -> Result<f32, String> {
    let temp = parse_number(value)?;
    if temp < 0.0 {
        Err("temperature must be 0 (greedy) or positive".to_owned())
    } else if temp.is_finite() {
        Ok(temp)
    } else {
        Err(format!("`{value}` is not a finite number"))
    }
}

fn parse_top_p(value: &str) -> Result<f32, String> {
    let top_p = parse_number(value)?;
    // NaN fails both comparisons.
    if top_p > 0.0 && top_p <= 1.0 {
        Ok(top_p)
    } else {
        Err("top-p must be greater than 0 and at most 1".to_owned())
    }
}

fn parse_speed(value: &str) -> Result<f32, String> {
    let speed = parse_number(value)?;
    // The same range the replay keys (+ and -) move within.
    let (slowest, fastest) = neurotop_tui::playback::SPEED_RANGE;
    if (slowest..=fastest).contains(&speed) {
        Ok(speed)
    } else {
        Err(format!(
            "speed must be between {slowest} (1/16) and {fastest}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("neurotop").chain(args.iter().copied()))
    }

    fn run_args(args: &[&str]) -> RunArgs {
        match parse(args).expect("valid arguments").command {
            Command::Run(run) => run,
            other => panic!("expected `run`, got {other:?}"),
        }
    }

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn color_mode_is_global_and_defaults_to_auto() {
        assert_eq!(parse(&["demo"]).unwrap().color, ColorChoice::Auto);
        assert_eq!(
            parse(&["--color", "256", "demo"]).unwrap().color,
            ColorChoice::Ansi256
        );
        assert_eq!(
            parse(&["demo", "--color", "truecolor"]).unwrap().color,
            ColorChoice::TrueColor
        );
    }

    #[test]
    fn unknown_color_mode_lists_the_choices() {
        let err = parse(&["--color", "rainbow", "demo"])
            .unwrap_err()
            .to_string();
        for choice in ["auto", "truecolor", "256"] {
            assert!(err.contains(choice), "{err}");
        }
    }

    #[test]
    fn run_defaults() {
        let run = run_args(&["run"]);
        assert_eq!(run.model, "HuggingFaceTB/SmolLM2-360M-Instruct");
        assert!(run.prompt.is_none());
        assert!((run.temp - 0.7).abs() < f32::EPSILON);
        assert!((run.top_p - 0.9).abs() < f32::EPSILON);
        assert!(run.seed.is_none());
        assert_eq!(run.max_tokens, 128);
        assert!(run.record.is_none());
        assert!(!run.no_logit_lens);
        assert_eq!(run.device, DeviceArg::Cpu);
        assert!(!run.raw);
        assert!(!run.plain);
    }

    #[test]
    fn run_parses_every_flag() {
        let run = run_args(&[
            "run",
            "--model",
            "./models/smol",
            "--prompt",
            "hello",
            "--temp",
            "1.2",
            "--top-p",
            "0.5",
            "--seed",
            "42",
            "--max-tokens",
            "16",
            "--record",
            "out.ntrace",
            "--no-logit-lens",
            "--device",
            "cuda",
            "--raw",
            "--plain",
        ]);
        assert_eq!(run.model, "./models/smol");
        assert_eq!(run.prompt.as_deref(), Some("hello"));
        assert!((run.temp - 1.2).abs() < f32::EPSILON);
        assert!((run.top_p - 0.5).abs() < f32::EPSILON);
        assert_eq!(run.seed, Some(42));
        assert_eq!(run.max_tokens, 16);
        assert_eq!(
            run.record.as_deref(),
            Some(std::path::Path::new("out.ntrace"))
        );
        assert!(run.no_logit_lens);
        assert_eq!(run.device, DeviceArg::Cuda);
        assert!(run.raw);
        assert!(run.plain);
    }

    #[test]
    fn rejects_negative_temp() {
        assert!(parse(&["run", "--temp", "-0.1"]).is_err());
    }

    #[test]
    fn negative_values_get_a_range_explanation() {
        let err = parse(&["run", "--temp", "-1"]).unwrap_err().to_string();
        assert!(
            err.contains("temperature must be 0 (greedy) or positive"),
            "{err}"
        );
        let err = parse(&["run", "--top-p", "-0.5"]).unwrap_err().to_string();
        assert!(err.contains("top-p must be greater than 0"), "{err}");
        let err = parse(&["replay", "a.ntrace", "--speed", "-2"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("speed must be between"), "{err}");
    }

    /// Splits a shell command line into words, honouring double quotes (enough for the README).
    fn shell_words(line: &str) -> Vec<String> {
        let mut words = Vec::new();
        let mut word = String::new();
        let mut quoted = false;
        let mut started = false;
        for c in line.chars() {
            match c {
                '"' => {
                    quoted = !quoted;
                    started = true;
                }
                c if c.is_whitespace() && !quoted => {
                    if started {
                        words.push(std::mem::take(&mut word));
                        started = false;
                    }
                }
                c => {
                    word.push(c);
                    started = true;
                }
            }
        }
        if started {
            words.push(word);
        }
        words
    }

    #[test]
    fn readme_commands_parse() {
        let dir = env!("CARGO_MANIFEST_DIR");
        // In the repository, and inside the packaged crate (cargo copies the README there).
        let readme = std::fs::read_to_string(format!("{dir}/../../README.md"))
            .or_else(|_| std::fs::read_to_string(format!("{dir}/README.md")))
            .expect("README.md");
        let mut in_sh = false;
        let mut checked = 0;
        for line in readme.lines() {
            if line.starts_with("```") {
                in_sh = line == "```sh";
                continue;
            }
            let line = line.trim();
            if in_sh && line.starts_with("neurotop ") {
                let words = shell_words(line);
                if let Err(err) = Cli::try_parse_from(&words) {
                    panic!("README command does not parse: {line}\n{err}");
                }
                checked += 1;
            }
        }
        assert!(
            checked >= 8,
            "only {checked} neurotop commands in the README"
        );
    }

    #[test]
    fn usage_names_the_binary_without_extension() {
        let mut cmd = Cli::command();
        let usage = cmd.render_usage().to_string();
        assert!(usage.contains("Usage: neurotop "), "{usage}");
        assert!(!usage.contains(".exe"), "{usage}");
        let err = Cli::try_parse_from(["C:\\bin\\neurotop.exe", "nope"]).unwrap_err();
        assert!(!err.to_string().contains(".exe"), "{err}");
    }

    #[test]
    fn speed_out_of_range_is_an_error() {
        for value in ["0.01", "100", "17"] {
            let err = parse(&["replay", "a.ntrace", "--speed", value])
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("0.0625") && err.contains("16"),
                "{value}: {err}"
            );
        }
        for value in ["0.0625", "1", "16"] {
            assert!(
                parse(&["replay", "a.ntrace", "--speed", value]).is_ok(),
                "{value}"
            );
        }
    }

    #[test]
    fn negative_temperature_reports_the_range() {
        for value in ["-inf", "-1", "-0.5"] {
            let err = parse(&["run", "--temp", value]).unwrap_err().to_string();
            assert!(
                err.contains("temperature must be 0 (greedy) or positive"),
                "{value}: {err}"
            );
        }
        let err = parse(&["run", "--top-p", "-inf"]).unwrap_err().to_string();
        assert!(err.contains("top-p must be greater than 0"), "{err}");
    }

    #[test]
    fn rejects_non_finite_temp() {
        for value in ["NaN", "inf"] {
            assert!(
                parse(&["run", "--temp", value]).is_err(),
                "accepted --temp {value}"
            );
        }
    }

    #[test]
    fn accepts_temp_zero() {
        assert!(parse(&["run", "--temp", "0"]).is_ok());
    }

    #[test]
    fn rejects_top_p_out_of_range() {
        for value in ["0", "1.5", "-1", "NaN"] {
            assert!(
                parse(&["run", "--top-p", value]).is_err(),
                "accepted --top-p {value}"
            );
        }
    }

    #[test]
    fn accepts_top_p_one() {
        assert!(parse(&["run", "--top-p", "1"]).is_ok());
    }

    #[test]
    fn rejects_zero_max_tokens() {
        assert!(parse(&["run", "--max-tokens", "0"]).is_err());
    }

    #[test]
    fn replay_defaults_to_normal_speed() {
        let Command::Replay(replay) = parse(&["replay", "a.ntrace"]).unwrap().command else {
            panic!("expected `replay`");
        };
        assert_eq!(replay.file, PathBuf::from("a.ntrace"));
        assert!((replay.speed - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn replay_rejects_non_positive_speed() {
        for value in ["0", "-2"] {
            assert!(parse(&["replay", "a.ntrace", "--speed", value]).is_err());
        }
    }

    #[test]
    fn export_requires_json() {
        assert!(parse(&["export", "a.ntrace"]).is_err());
        let Command::Export(export) = parse(&["export", "a.ntrace", "--json", "a.json"])
            .unwrap()
            .command
        else {
            panic!("expected `export`");
        };
        assert_eq!(export.json, PathBuf::from("a.json"));
    }

    #[test]
    fn demo_takes_no_arguments() {
        assert!(matches!(parse(&["demo"]).unwrap().command, Command::Demo));
    }

    #[test]
    fn device_arg_maps_to_engine_device() {
        use neurotop_engine::DeviceKind;
        assert_eq!(DeviceKind::from(DeviceArg::Cpu), DeviceKind::Cpu);
        assert_eq!(DeviceKind::from(DeviceArg::Cuda), DeviceKind::Cuda);
        assert_eq!(DeviceKind::from(DeviceArg::Metal), DeviceKind::Metal);
    }

    #[test]
    fn bench_defaults() {
        let Command::Bench(bench) = parse(&["bench"]).unwrap().command else {
            panic!("expected `bench`");
        };
        assert_eq!(bench.model, "HuggingFaceTB/SmolLM2-360M-Instruct");
        assert_eq!(bench.tokens, 64);
        assert_eq!(bench.device, DeviceArg::Cpu);
    }

    #[test]
    fn log_file_is_global_and_optional() {
        let cli = parse(&["demo", "--log-file", "x.log"]).unwrap();
        assert_eq!(cli.log_file, Some(PathBuf::from("x.log")));
        assert!(parse(&["demo"]).unwrap().log_file.is_none());
    }

    #[test]
    fn help_does_not_embed_machine_specific_paths() {
        let help = Cli::command().render_long_help().to_string();
        let temp = std::env::temp_dir();
        assert!(!help.contains(temp.to_string_lossy().as_ref()), "{help}");
        for var in ["HOME", "USERPROFILE"] {
            if let Some(home) = std::env::var_os(var) {
                assert!(!help.contains(home.to_string_lossy().as_ref()), "{help}");
            }
        }
    }
}
