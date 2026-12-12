//! The most important tests of the project: neurotop's vendored Llama must produce the same
//! logits as the unmodified candle-transformers implementation.

#![allow(
    clippy::unwrap_used,
    reason = "integration tests: panicking is the right way to fail"
)]

mod common;

use candle_core::{DType, Device};
use candle_transformers::models::llama as upstream;
use common::{PROMPT, VOCAB, argmax, input, max_abs_diff, tiny_pair};
use neurotop_engine::model::llama as ours;

/// Tiny model: identical operations on identical weights, so differences must be ~0.
const TINY_TOLERANCE: f32 = 1e-5;

fn assert_prefill_matches(tied: bool) {
    let pair = tiny_pair(tied);
    let device = Device::Cpu;
    let mut our_cache = ours::Cache::new(true, DType::F32, &pair.cfg, &device).unwrap();
    let mut their_cache =
        upstream::Cache::new(true, DType::F32, &pair.upstream_cfg, &device).unwrap();

    let our_logits = pair
        .ours
        .forward(&input(&PROMPT), 0, &mut our_cache)
        .unwrap();
    let their_logits = pair
        .upstream
        .forward(&input(&PROMPT), 0, &mut their_cache)
        .unwrap();

    assert_eq!(our_logits.dims(), &[1, VOCAB]);
    let diff = max_abs_diff(&our_logits, &their_logits);
    assert!(diff < TINY_TOLERANCE, "max |ours - upstream| = {diff}");
}

#[test]
fn tiny_model_prefill_matches_upstream_untied() {
    assert_prefill_matches(false);
}

#[test]
fn tiny_model_prefill_matches_upstream_tied() {
    assert_prefill_matches(true);
}

/// Llama 3's `RoPE` scaling (Llama-3.2 uses it): with head size 16 and theta 10 000 the
/// wavelengths span all three of its cases (kept, smoothed, divided by `factor`).
#[test]
fn llama3_rope_scaling_matches_upstream() {
    let mut cfg = common::tiny_config(false);
    cfg.rope_scaling = Some(ours::Llama3RopeConfig {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192,
        rope_type: ours::Llama3RopeType::Llama3,
    });
    let mut upstream_cfg = common::upstream_config(&cfg);
    upstream_cfg.rope_scaling = Some(upstream::Llama3RopeConfig {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192,
        rope_type: upstream::Llama3RopeType::Llama3,
    });
    let pair = common::tiny_pair_from(cfg, upstream_cfg);
    let device = Device::Cpu;
    let mut our_cache = ours::Cache::new(true, DType::F32, &pair.cfg, &device).unwrap();
    let mut their_cache =
        upstream::Cache::new(true, DType::F32, &pair.upstream_cfg, &device).unwrap();
    // A long prefill reaches positions where the scaled frequencies differ most.
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let ours = pair
        .ours
        .forward(&input(&prompt), 0, &mut our_cache)
        .unwrap();
    let theirs = pair
        .upstream
        .forward(&input(&prompt), 0, &mut their_cache)
        .unwrap();
    let diff = max_abs_diff(&ours, &theirs);
    assert!(diff <= 1e-4, "prefill: max |ours - upstream| = {diff}");
    for (step, token) in [5u32, 9, 77].into_iter().enumerate() {
        let index_pos = prompt.len() + step;
        let ours = pair
            .ours
            .forward(&input(&[token]), index_pos, &mut our_cache)
            .unwrap();
        let theirs = pair
            .upstream
            .forward(&input(&[token]), index_pos, &mut their_cache)
            .unwrap();
        let diff = max_abs_diff(&ours, &theirs);
        assert!(diff <= 1e-4, "step {step}: max |ours - upstream| = {diff}");
    }
}

#[test]
fn tiny_model_kv_cache_steps_match_upstream() {
    let pair = tiny_pair(false);
    let device = Device::Cpu;
    let mut our_cache = ours::Cache::new(true, DType::F32, &pair.cfg, &device).unwrap();
    let mut their_cache =
        upstream::Cache::new(true, DType::F32, &pair.upstream_cfg, &device).unwrap();
    pair.ours
        .forward(&input(&PROMPT), 0, &mut our_cache)
        .unwrap();
    pair.upstream
        .forward(&input(&PROMPT), 0, &mut their_cache)
        .unwrap();

    for (step, token) in [7u32, 42, 1, 96].into_iter().enumerate() {
        let index_pos = PROMPT.len() + step;
        let ours = pair
            .ours
            .forward(&input(&[token]), index_pos, &mut our_cache)
            .unwrap();
        let theirs = pair
            .upstream
            .forward(&input(&[token]), index_pos, &mut their_cache)
            .unwrap();
        let diff = max_abs_diff(&ours, &theirs);
        assert!(
            diff < TINY_TOLERANCE,
            "step {step}: max |ours - upstream| = {diff}"
        );
    }
}

/// Fixed, valid `SmolLM2` token ids. The tokenizer is not needed to compare logits.
const SMOL_PROMPT: [u32; 6] = [504, 3575, 282, 4649, 314, 216];

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct (~270 MB) from the Hugging Face Hub"]
fn smollm2_135m_logits_match_upstream() {
    let device = Device::Cpu;
    let files = neurotop_engine::resolve("HuggingFaceTB/SmolLM2-135M-Instruct").unwrap();
    let (model, cfg) = neurotop_engine::model::load_llama(&files, &device, DType::F32).unwrap();

    let config_json = std::fs::read_to_string(&files.config).unwrap();
    let upstream_cfg = serde_json::from_str::<upstream::LlamaConfig>(&config_json)
        .unwrap()
        .into_config(false);
    let upstream_model =
        upstream::Llama::load(mmap_weights(&files.weights), &upstream_cfg).unwrap();

    let mut our_cache = ours::Cache::new(true, DType::F32, &cfg, &device).unwrap();
    let mut their_cache = upstream::Cache::new(true, DType::F32, &upstream_cfg, &device).unwrap();
    let mut ours = model
        .forward(&input(&SMOL_PROMPT), 0, &mut our_cache)
        .unwrap();
    let mut theirs = upstream_model
        .forward(&input(&SMOL_PROMPT), 0, &mut their_cache)
        .unwrap();

    // Guard against a vacuous pass: identical but degenerate logits (e.g. all zeros from a
    // corrupted weights file) would also "match".
    let spread = logit_spread(&ours);
    assert!(spread > 1.0, "degenerate logits: max - min = {spread}");

    for step in 0..=4 {
        let diff = max_abs_diff(&ours, &theirs);
        assert!(diff < 1e-4, "step {step}: max |ours - upstream| = {diff}");
        if step == 4 {
            break;
        }
        let next = argmax(&ours);
        assert_eq!(next, argmax(&theirs), "step {step}: greedy tokens differ");
        let index_pos = SMOL_PROMPT.len() + step;
        ours = model
            .forward(&input(&[next]), index_pos, &mut our_cache)
            .unwrap();
        theirs = upstream_model
            .forward(&input(&[next]), index_pos, &mut their_cache)
            .unwrap();
    }
}

#[allow(
    unsafe_code,
    reason = "mmapping safetensors is how candle loads weights"
)]
fn mmap_weights(path: &std::path::Path) -> candle_nn::VarBuilder<'static> {
    // SAFETY: the file is in the read-only Hugging Face cache and not modified while mapped.
    unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &Device::Cpu) }
        .unwrap()
}

/// `max - min` of a `[1, vocab]` logits tensor.
fn logit_spread(logits: &candle_core::Tensor) -> f32 {
    let values = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    max - min
}
