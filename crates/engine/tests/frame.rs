//! Reducing recorded activations of the tiny model into a `TokenFrame`.

#![allow(clippy::unwrap_used, reason = "tests")]

mod common;

use candle_core::{DType, Device, Tensor};
use common::{PROMPT, VOCAB, input, tiny_pair};
use neurotop_engine::frame::{ReduceConfig, Step, build_frame, lens_rows};
use neurotop_engine::model::llama::Cache;
use neurotop_engine::probe::Recorder;
use neurotop_engine::reduce::l2_distance;
use neurotop_engine::sampling::softmax;
use neurotop_trace::{Timing, TokenFrame};

const LAYERS: usize = 3;
const HEADS: usize = 4;

struct Run {
    frame: TokenFrame,
    logits: Vec<f32>,
    recorder: Recorder,
}

fn run(cfg: &ReduceConfig) -> Run {
    let pair = tiny_pair(false);
    let mut cache = Cache::new(true, DType::F32, &pair.cfg, &Device::Cpu).unwrap();
    let mut recorder = Recorder::new(LAYERS);
    let logits: Vec<f32> = pair
        .ours
        .forward_probed(&input(&PROMPT), 0, &mut cache, &mut recorder)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec1()
        .unwrap();
    let chosen = 42;
    // The lens is computed apart from the logits above, so tests can compare the two.
    let rows = cfg
        .logit_lens
        .then(|| lens_rows(&recorder, &pair.ours).unwrap().1);
    let step = Step {
        lens: rows.as_ref(),
        logits: &logits,
        chosen,
        chosen_text: "<42>".to_owned(),
        position: PROMPT.len(),
        timing: Timing {
            forward_ms: 3.0,
            reduce_ms: 0.0,
            tokens_per_sec: 10.0,
        },
    };
    let frame = build_frame(&recorder, &pair.ours, step, &|id| format!("<{id}>"), cfg).unwrap();
    Run {
        frame,
        logits,
        recorder,
    }
}

fn with_lens() -> ReduceConfig {
    ReduceConfig {
        logit_lens: true,
        ..ReduceConfig::default()
    }
}

#[test]
fn frame_has_one_layer_per_block_and_expected_widths() {
    let frame = run(&with_lens()).frame;
    assert_eq!(frame.layers.len(), LAYERS);
    for layer in &frame.layers {
        assert_eq!(layer.mlp_buckets.len(), 64);
        assert_eq!(layer.heads.len(), HEADS);
        assert_eq!(layer.top_neurons.len(), 8);
        assert!(layer.mlp_buckets.iter().all(|b| b.is_finite() && *b >= 0.0));
    }
}

#[test]
fn frame_records_token_and_timing() {
    let frame = run(&with_lens()).frame;
    assert_eq!(frame.position, PROMPT.len() as u32);
    assert_eq!((frame.token.id, frame.token.text.as_str()), (42, "<42>"));
    assert_eq!(frame.timing.forward_ms, 3.0);
    assert_eq!(frame.timing.tokens_per_sec, 10.0);
    assert!(frame.timing.reduce_ms >= 0.0);
}

#[test]
fn frame_candidates_sorted_and_sum_le_one() {
    let frame = run(&with_lens()).frame;
    assert_eq!(frame.candidates.len(), 10);
    assert!(frame.candidates.windows(2).all(|w| w[0].prob >= w[1].prob));
    let total: f32 = frame.candidates.iter().map(|c| c.prob).sum();
    assert!(total <= 1.0 + 1e-5, "{total}");
    let first = &frame.candidates[0];
    assert_eq!(first.text, format!("<{}>", first.id));
}

#[test]
fn chosen_prob_and_entropy_match_softmax() {
    let Run { frame, logits, .. } = run(&with_lens());
    let probs = softmax(&logits);
    assert_eq!(frame.prob, probs[42]);
    let max_entropy = (VOCAB as f32).log2();
    assert!(frame.entropy_bits > 0.0 && frame.entropy_bits <= max_entropy);
}

#[test]
fn attention_targets_are_valid_positions_after_the_sink() {
    let frame = run(&with_lens()).frame;
    for layer in &frame.layers {
        for head in &layer.heads {
            assert_eq!(head.top.len(), 3);
            assert!(
                head.top
                    .iter()
                    .all(|t| t.position > 0 && (t.position as usize) < PROMPT.len())
            );
            // The sink plus the other targets never exceed the whole row.
            let shown: f32 = head.sink + head.top.iter().map(|t| t.weight).sum::<f32>();
            assert!(head.sink > 0.0 && shown <= 1.0 + 1e-5, "{head:?}");
            assert!(head.top.windows(2).all(|w| w[0].weight >= w[1].weight));
            let max_entropy = (PROMPT.len() as f32).log2();
            assert!(head.entropy_bits >= 0.0 && head.entropy_bits <= max_entropy + 1e-5);
        }
    }
}

#[test]
fn top_neurons_are_sorted_by_magnitude() {
    let frame = run(&with_lens()).frame;
    for layer in &frame.layers {
        let mags: Vec<f32> = layer.top_neurons.iter().map(|n| n.value.abs()).collect();
        assert!(mags.windows(2).all(|w| w[0] >= w[1]), "{mags:?}");
        assert!(layer.top_neurons.iter().all(|n| (n.index as usize) < 128));
    }
}

#[test]
fn lens_absent_when_disabled() {
    let cfg = ReduceConfig {
        logit_lens: false,
        ..ReduceConfig::default()
    };
    let frame = run(&cfg).frame;
    assert!(frame.layers.iter().all(|l| l.lens.is_none()));
}

#[test]
fn lens_last_layer_top1_is_argmax() {
    let Run { frame, logits, .. } = run(&with_lens());
    let last = frame.layers[LAYERS - 1].lens.as_ref().unwrap();
    assert_eq!(last.top.len(), 3);
    let argmax = common::argmax(
        &Tensor::new(logits.as_slice(), &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap(),
    );
    assert_eq!(last.top[0].id, argmax);
    assert!((last.top[0].prob - softmax(&logits)[argmax as usize]).abs() < 1e-5);
}

#[test]
fn lens_ranks_the_chosen_token_in_every_layer() {
    let Run { frame, logits, .. } = run(&with_lens());
    let probs = softmax(&logits);
    let p42 = probs[42];
    let expected_rank = 1 + probs
        .iter()
        .enumerate()
        .filter(|&(j, &p)| p.total_cmp(&p42).then(42.cmp(&j)).is_gt())
        .count();
    for layer in &frame.layers {
        let chosen = layer.lens.as_ref().unwrap().chosen.unwrap();
        assert!(
            chosen.rank >= 1 && (0.0..=1.0).contains(&chosen.prob),
            "{chosen:?}"
        );
    }
    let last = frame.layers[LAYERS - 1]
        .lens
        .as_ref()
        .unwrap()
        .chosen
        .unwrap();
    assert_eq!(last.rank as usize, expected_rank);
    assert!((last.prob - p42).abs() < 1e-5);
}

#[test]
fn forward_probed_is_hidden_then_head() {
    let pair = tiny_pair(false);
    let forward = |hidden_then_head: bool| {
        let mut cache = Cache::new(true, DType::F32, &pair.cfg, &Device::Cpu).unwrap();
        let mut recorder = Recorder::new(LAYERS);
        let x = input(&PROMPT);
        if hidden_then_head {
            let hidden = pair
                .ours
                .forward_hidden_probed(&x, 0, &mut cache, &mut recorder)
                .unwrap();
            assert_eq!(hidden.dims(), [1, 64]);
            pair.ours.head(&hidden).unwrap()
        } else {
            pair.ours
                .forward_probed(&x, 0, &mut cache, &mut recorder)
                .unwrap()
        }
    };
    let (a, b) = (forward(false), forward(true));
    assert_eq!(b.dims(), [1, VOCAB]);
    assert!(common::max_abs_diff(&a, &b) <= 1e-6);
}

#[test]
fn lens_rows_last_row_is_the_models_logits() {
    // One pair: `tiny_pair` draws new random weights on every call.
    let pair = tiny_pair(false);
    let mut cache = Cache::new(true, DType::F32, &pair.cfg, &Device::Cpu).unwrap();
    let mut recorder = Recorder::new(LAYERS);
    let logits: Vec<f32> = pair
        .ours
        .forward_probed(&input(&PROMPT), 0, &mut cache, &mut recorder)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec1()
        .unwrap();
    let (lens_logits, rows) = lens_rows(&recorder, &pair.ours).unwrap();
    assert_eq!(rows.n_layers(), LAYERS);
    assert!(rows.layer(LAYERS).is_none());
    let diff = logits
        .iter()
        .zip(&lens_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(diff <= 1e-4, "{diff}");
    let last = rows.layer(LAYERS - 1).unwrap();
    let expected = softmax(&logits);
    assert!(
        last.iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() <= 1e-5)
    );
}

#[test]
fn lens_rows_for_another_model_shape_are_an_error() {
    let Run { recorder, .. } = run(&with_lens());
    let pair = tiny_pair(false);
    let (_, rows) = lens_rows(&recorder, &pair.ours).unwrap();
    let mut short = Recorder::new(LAYERS);
    let mut cache = Cache::new(true, DType::F32, &pair.cfg, &Device::Cpu).unwrap();
    let logits: Vec<f32> = pair
        .ours
        .forward_probed(&input(&PROMPT), 0, &mut cache, &mut short)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec1()
        .unwrap();
    // A frame of a 3-layer model cannot take lens rows of the wrong layer count.
    let one_layer =
        neurotop_engine::frame::LensRows::from_rows(vec![rows.layer(0).unwrap().to_vec()]);
    let step = Step {
        logits: &logits,
        chosen: 1,
        chosen_text: String::new(),
        position: PROMPT.len(),
        timing: Timing {
            forward_ms: 0.0,
            reduce_ms: 0.0,
            tokens_per_sec: 0.0,
        },
        lens: Some(&one_layer),
    };
    let err = build_frame(&short, &pair.ours, step, &|_| String::new(), &with_lens()).unwrap_err();
    assert!(err.to_string().contains("lens"), "{err}");
}

#[test]
fn resid_norm_and_delta_match_manual_computation() {
    let Run {
        frame, recorder, ..
    } = run(&with_lens());
    for (i, layer) in frame.layers.iter().enumerate() {
        let x_in: Vec<f32> = recorder.layer_in[i].to_vec1().unwrap();
        let x_out: Vec<f32> = recorder.layer_out[i].to_vec1().unwrap();
        let norm = x_out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((layer.resid_norm - norm).abs() < 1e-4 * norm.max(1.0));
        assert!((layer.resid_delta - l2_distance(&x_in, &x_out)).abs() < 1e-5);
    }
}

#[test]
fn default_config_matches_the_plan_and_reports_itself() {
    let cfg = ReduceConfig::default();
    assert_eq!(
        (
            cfg.mlp_buckets,
            cfg.top_k,
            cfg.top_neurons,
            cfg.attn_top,
            cfg.lens_top,
            cfg.logit_lens
        ),
        (64, 10, 8, 3, 3, true)
    );
    let info = cfg.info();
    assert_eq!(
        (info.mlp_buckets, info.top_k, info.logit_lens),
        (64, 10, true)
    );
}

#[test]
fn incomplete_recorder_is_an_error() {
    let pair = tiny_pair(false);
    let recorder = Recorder::new(LAYERS);
    let logits = vec![0.0; VOCAB];
    let step = Step {
        logits: &logits,
        chosen: 0,
        chosen_text: String::new(),
        position: 0,
        timing: Timing {
            forward_ms: 0.0,
            reduce_ms: 0.0,
            tokens_per_sec: 0.0,
        },
        lens: None,
    };
    let result = build_frame(
        &recorder,
        &pair.ours,
        step,
        &|id| id.to_string(),
        &with_lens(),
    );
    assert!(result.is_err());
}
