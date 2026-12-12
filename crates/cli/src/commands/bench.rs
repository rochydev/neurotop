//! `neurotop bench`: measure the cost of probes and of the logit lens.

use std::ops::ControlFlow;

use anyhow::{Context, Result};
use neurotop_engine::frame::ReduceConfig;
use neurotop_engine::generate::{Engine, GenerateRequest};
use neurotop_engine::sampling::SamplingParams;

use crate::args::BenchArgs;

/// Continued as plain text (no chat template) so the model keeps writing.
const PROMPT: &str = "Once upon a time, in a small village by the sea, there lived";
/// Measured runs per mode; the table reports the median.
const RUNS: usize = 3;

/// One benchmarked configuration.
struct Mode {
    name: &'static str,
    probes: Option<ReduceConfig>,
}

/// Medians of one mode's runs.
struct Measurement {
    tokens: usize,
    tokens_per_sec: f64,
    forward_ms: Option<f64>,
    reduce_ms: Option<f64>,
}

/// Runs `neurotop bench`: the same greedy generation without probes, with probes, and with
/// probes plus the logit lens, reporting decode speed and the overhead of each.
pub fn execute(args: &BenchArgs) -> Result<()> {
    let device = neurotop_engine::DeviceKind::from(args.device);
    eprintln!("Loading {} on {device}…", args.model);
    let engine = Engine::load(&args.model, device)
        .with_context(|| format!("could not load model `{}`", args.model))?;
    let modes = [
        Mode {
            name: "no probes",
            probes: None,
        },
        Mode {
            name: "probes",
            probes: Some(ReduceConfig {
                logit_lens: false,
                ..ReduceConfig::default()
            }),
        },
        Mode {
            name: "probes + logit lens",
            probes: Some(ReduceConfig::default()),
        },
    ];

    eprintln!("Warming up…");
    measure(&engine, None, 8)?;
    // Rounds interleave the modes, so slow drift (thermals, turbo) affects them all alike.
    let mut runs: Vec<Vec<Measurement>> = modes.iter().map(|_| Vec::with_capacity(RUNS)).collect();
    for round in 1..=RUNS {
        eprintln!("Round {round}/{RUNS} ({} tokens per mode)…", args.tokens);
        for (mode, mode_runs) in modes.iter().zip(&mut runs) {
            mode_runs.push(measure(&engine, mode.probes, args.tokens)?);
        }
    }
    let results: Vec<Measurement> = runs.iter().map(|r| summarize(r)).collect();

    println!(
        "model: {} · device: {device} · {} tokens per run, median of {RUNS} runs",
        engine.model_id(),
        args.tokens
    );
    println!();
    println!(
        "| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |"
    );
    println!(
        "|---------------------|-------:|------:|-------------------:|------------------:|---------:|"
    );
    let base = results[0].tokens_per_sec;
    for (mode, m) in modes.iter().zip(&results) {
        let ms = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |v| format!("{v:.1}"));
        println!(
            "| {:<19} | {:>6} | {:>5.1} | {:>18} | {:>17} | {:>7.1}% |",
            mode.name,
            m.tokens,
            m.tokens_per_sec,
            ms(m.forward_ms),
            ms(m.reduce_ms),
            overhead_pct(base, m.tokens_per_sec)
        );
    }
    Ok(())
}

/// One greedy generation of up to `tokens` tokens.
fn measure(engine: &Engine, probes: Option<ReduceConfig>, tokens: u32) -> Result<Measurement> {
    let request = GenerateRequest {
        prompt: PROMPT.to_owned(),
        raw: true,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
        },
        max_tokens: tokens,
        probes,
    };
    let (mut forward, mut reduce) = (Vec::new(), Vec::new());
    let mut prompt_pass = true;
    let summary = engine.generate(&request, |token| {
        if let Some(frame) = token.frame {
            // The first frame also processed the whole prompt; it is not a decoding step.
            if !std::mem::replace(&mut prompt_pass, false) {
                forward.push(f64::from(frame.timing.forward_ms));
                reduce.push(f64::from(frame.timing.reduce_ms));
            }
        }
        ControlFlow::Continue(())
    })?;
    Ok(Measurement {
        tokens: summary.tokens,
        tokens_per_sec: summary.decode_tokens_per_sec().unwrap_or(f64::NAN),
        forward_ms: mean(&forward),
        reduce_ms: mean(&reduce),
    })
}

/// Median of every column over the runs of one mode.
fn summarize(runs: &[Measurement]) -> Measurement {
    let column = |get: fn(&Measurement) -> Option<f64>| {
        let mut values: Vec<f64> = runs.iter().filter_map(get).collect();
        (!values.is_empty()).then(|| median(&mut values))
    };
    Measurement {
        tokens: runs.iter().map(|m| m.tokens).min().unwrap_or(0),
        tokens_per_sec: column(|m| Some(m.tokens_per_sec)).unwrap_or(f64::NAN),
        forward_ms: column(|m| m.forward_ms),
        reduce_ms: column(|m| m.reduce_ms),
    }
}

/// Extra time per token of a mode running at `tps` compared with `base_tps`, in percent.
fn overhead_pct(base_tps: f64, tps: f64) -> f64 {
    (base_tps / tps - 1.0) * 100.0
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// Median; NaN for an empty slice.
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => values[n / 2],
        n => f64::midpoint(values[n / 2 - 1], values[n / 2]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overhead_is_the_extra_time_per_token() {
        assert_eq!(overhead_pct(20.0, 10.0), 100.0);
        assert_eq!(overhead_pct(20.0, 20.0), 0.0);
        assert!((overhead_pct(20.0, 16.0) - 25.0).abs() < 1e-9);
    }

    #[test]
    fn median_of_odd_and_even_runs() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        assert!(median(&mut []).is_nan());
    }
}
