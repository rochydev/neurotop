//! Probe hooks in the vendored Llama: they observe without changing the computation.

#![allow(clippy::unwrap_used, reason = "tests")]

mod common;

use candle_core::{D, DType, Device, Tensor};
use common::{PROMPT, input, tiny_pair};
use neurotop_engine::model::llama::Cache;
use neurotop_engine::probe::Recorder;

const LAYERS: usize = 3;
const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 128;
const HEADS: usize = 4;

fn cache(cfg: &neurotop_engine::model::llama::Config) -> Cache {
    Cache::new(true, DType::F32, cfg, &Device::Cpu).unwrap()
}

fn to_vec(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

#[test]
fn recorder_does_not_change_logits() {
    let pair = tiny_pair(false);
    let (mut plain_cache, mut probed_cache) = (cache(&pair.cfg), cache(&pair.cfg));
    let mut recorder = Recorder::new(LAYERS);
    let mut tokens = PROMPT.to_vec();
    let mut index_pos = 0;
    for step in 0..4 {
        let x = input(&tokens);
        let plain = pair.ours.forward(&x, index_pos, &mut plain_cache).unwrap();
        recorder.clear();
        let probed = pair
            .ours
            .forward_probed(&x, index_pos, &mut probed_cache, &mut recorder)
            .unwrap();
        assert_eq!(
            to_vec(&plain),
            to_vec(&probed),
            "step {step}: probes changed the logits"
        );
        index_pos += tokens.len();
        tokens = vec![common::argmax(&plain)];
    }
}

#[test]
fn recorder_captures_every_layer_with_expected_shapes() {
    let pair = tiny_pair(false);
    let mut recorder = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut recorder)
        .unwrap();
    for (name, tensors, dims) in [
        ("layer_in", &recorder.layer_in, vec![HIDDEN]),
        ("mlp", &recorder.mlp, vec![INTERMEDIATE]),
        ("attn", &recorder.attn, vec![HEADS, PROMPT.len()]),
        ("layer_out", &recorder.layer_out, vec![HIDDEN]),
    ] {
        assert_eq!(tensors.len(), LAYERS, "{name}");
        for t in tensors {
            assert_eq!(t.dims(), dims.as_slice(), "{name}");
        }
    }
}

#[test]
fn clear_empties_the_recorder() {
    let pair = tiny_pair(false);
    let mut recorder = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut recorder)
        .unwrap();
    recorder.clear();
    assert!(recorder.layer_in.is_empty() && recorder.mlp.is_empty());
    assert!(recorder.attn.is_empty() && recorder.layer_out.is_empty());
}

#[test]
fn recording_twice_without_clear_is_an_error() {
    let pair = tiny_pair(false);
    let mut recorder = Recorder::new(LAYERS);
    let mut cache = cache(&pair.cfg);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache, &mut recorder)
        .unwrap();
    let again = pair
        .ours
        .forward_probed(&input(&[7]), PROMPT.len(), &mut cache, &mut recorder);
    assert!(
        again.is_err(),
        "a stale recorder must not silently mix two tokens"
    );
}

#[test]
fn attention_rows_are_distributions() {
    let pair = tiny_pair(false);
    let mut recorder = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut recorder)
        .unwrap();
    for attn in &recorder.attn {
        assert_eq!(attn.dtype(), DType::F32);
        assert!(to_vec(attn).iter().all(|&w| w >= 0.0));
        for sum in to_vec(&attn.sum(D::Minus1).unwrap()) {
            assert!((sum - 1.0).abs() < 1e-5, "row sums to {sum}");
        }
    }
}

#[test]
fn attention_kv_len_grows_with_cache() {
    let pair = tiny_pair(false);
    let mut cache = cache(&pair.cfg);
    let mut recorder = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache, &mut recorder)
        .unwrap();
    recorder.clear();
    pair.ours
        .forward_probed(&input(&[7]), PROMPT.len(), &mut cache, &mut recorder)
        .unwrap();
    for attn in &recorder.attn {
        assert_eq!(attn.dims(), [HEADS, PROMPT.len() + 1]);
    }
}

#[test]
fn residual_chains_between_layers() {
    let pair = tiny_pair(false);
    let mut recorder = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut recorder)
        .unwrap();
    for i in 0..LAYERS - 1 {
        assert_eq!(
            to_vec(&recorder.layer_out[i]),
            to_vec(&recorder.layer_in[i + 1]),
            "layer {i}"
        );
    }
}

#[test]
fn logit_lens_last_layer_equals_logits() {
    for tied in [false, true] {
        let pair = tiny_pair(tied);
        let mut recorder = Recorder::new(LAYERS);
        let logits = pair
            .ours
            .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut recorder)
            .unwrap();
        let resids = Tensor::stack(&recorder.layer_out, 0).unwrap();
        let lens = pair.ours.logit_lens(&resids).unwrap();
        assert_eq!(lens.dims(), [LAYERS, common::VOCAB]);
        assert_eq!(lens.dtype(), DType::F32);
        let last = lens.get(LAYERS - 1).unwrap().unsqueeze(0).unwrap();
        let diff = common::max_abs_diff(&last, &logits);
        assert!(diff < 1e-5, "tied={tied}: lens vs logits differ by {diff}");
    }
}

#[test]
fn prefill_records_the_same_last_position_as_incremental_steps() {
    let pair = tiny_pair(false);
    let mut prefill = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut prefill)
        .unwrap();

    let mut step_cache = cache(&pair.cfg);
    let mut step = Recorder::new(LAYERS);
    for (pos, &token) in PROMPT.iter().enumerate() {
        step.clear();
        pair.ours
            .forward_probed(&input(&[token]), pos, &mut step_cache, &mut step)
            .unwrap();
    }
    for (name, a, b) in [
        ("layer_in", &prefill.layer_in, &step.layer_in),
        ("mlp", &prefill.mlp, &step.mlp),
        ("attn", &prefill.attn, &step.attn),
        ("layer_out", &prefill.layer_out, &step.layer_out),
    ] {
        for layer in 0..LAYERS {
            // Prefill and single-token steps use differently shaped matmuls, so float rounding
            // differs by ~1e-5 (random weights vary per run); recording a wrong row differs by ~1.
            let diff = common::max_abs_diff(&a[layer], &b[layer]);
            assert!(diff < 1e-4, "{name}[{layer}] differs by {diff}");
        }
    }
}

#[test]
fn recorded_tensors_own_compact_storage() {
    // A view of the last position would keep the whole `(seq, …)` buffer of every layer alive
    // until the next `clear`: for long prompts that is gigabytes of attention matrices.
    let pair = tiny_pair(false);
    let mut recorder = Recorder::new(LAYERS);
    pair.ours
        .forward_probed(&input(&PROMPT), 0, &mut cache(&pair.cfg), &mut recorder)
        .unwrap();
    for (name, tensors) in [
        ("layer_in", &recorder.layer_in),
        ("mlp", &recorder.mlp),
        ("attn", &recorder.attn),
        ("layer_out", &recorder.layer_out),
    ] {
        for t in tensors {
            assert_eq!(
                t.layout().start_offset(),
                0,
                "{name} is a view into a larger buffer"
            );
            assert!(t.is_contiguous(), "{name}");
        }
    }
}
