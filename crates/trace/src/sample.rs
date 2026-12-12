//! Deterministic synthetic traces for tests (feature `test-util`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small synthetic sizes"
)]

use crate::{
    AttnTarget, BucketReduce, Candidate, FORMAT_VERSION, HeadFrame, LayerFrame, LayerLens,
    LensRank, ModelInfo, Neuron, ReductionInfo, Sampling, Timing, TokenFrame, TokenText, Trace,
    TraceMeta,
};

const WORDS: [&str; 8] = [
    " The", " capital", " of", " France", " is", " Paris", ".", " It",
];
const PROMPT_LEN: usize = 5;
const HEADS: usize = 4;
const BUCKETS: usize = 16;

/// A small, fully deterministic trace with `n_frames` frames of `n_layers` layers each.
///
/// Values follow simple formulas (no randomness, no clock), so the result is stable across runs
/// and platforms and can be compared with committed fixtures and UI snapshots.
#[must_use]
pub fn sample_trace(n_frames: usize, n_layers: usize) -> Trace {
    Trace {
        meta: meta(n_layers, (0..PROMPT_LEN).map(word).collect()),
        frames: (0..n_frames).map(|f| frame(f, n_layers)).collect(),
    }
}

fn word(i: usize) -> TokenText {
    TokenText {
        id: i as u32 + 100,
        text: WORDS[i % WORDS.len()].to_owned(),
    }
}

fn frame(f: usize, n_layers: usize) -> TokenFrame {
    let position = PROMPT_LEN + f;
    let token = word(position);
    let candidates: Vec<Candidate> = (0..5)
        .map(|c| Candidate {
            id: token.id + c as u32,
            text: word(position + c).text,
            prob: 0.4 / (c as f32 + 1.0) - 0.01 * (f % 3) as f32,
        })
        .collect();
    let layers = (0..n_layers)
        .map(|l| layer(f, l, n_layers, position, &candidates))
        .collect();
    TokenFrame {
        position: position as u32,
        prob: candidates[0].prob,
        token,
        entropy_bits: 1.0 + (f % 4) as f32 * 0.5,
        candidates,
        layers,
        timing: Timing {
            forward_ms: 40.0,
            reduce_ms: 2.0,
            tokens_per_sec: 23.8,
        },
    }
}

fn layer(
    f: usize,
    l: usize,
    n_layers: usize,
    position: usize,
    final_top: &[Candidate],
) -> LayerFrame {
    let depth = (l + 1) as f32 / n_layers as f32;
    // The last layer predicts the chosen token; earlier ones rank it far down, or (even layers)
    // do not know, like traces migrated from format v1.
    let lens = if l + 1 == n_layers {
        LayerLens {
            top: final_top.iter().take(3).cloned().collect(),
            chosen: final_top.first().map(|c| LensRank {
                rank: 1,
                prob: c.prob,
            }),
        }
    } else {
        LayerLens {
            top: (0..3)
                .map(|c| Candidate {
                    id: (l * 3 + c) as u32,
                    text: WORDS[(l + c) % WORDS.len()].to_owned(),
                    prob: 0.3 / (c as f32 + 1.0),
                })
                .collect(),
            chosen: (l % 2 == 1).then(|| LensRank {
                rank: 40 + l as u32,
                prob: 0.01 * depth,
            }),
        }
    };
    LayerFrame {
        resid_norm: 10.0 + 5.0 * depth + f as f32 * 0.25,
        resid_delta: 1.0 + depth,
        mlp_buckets: (0..BUCKETS)
            .map(|b| ((b * 7 + l * 3 + f * 5) % 11) as f32 / 10.0)
            .collect(),
        top_neurons: (0..3)
            .map(|n| Neuron {
                index: ((l * 37 + n * 11 + f) % 128) as u32,
                value: if n % 2 == 0 { 2.0 } else { -1.5 } / (n as f32 + 1.0),
            })
            .collect(),
        heads: (0..HEADS)
            .map(|h| {
                let (first, top): (Vec<AttnTarget>, Vec<AttnTarget>) = (0..3)
                    .map(|t| AttnTarget {
                        position: ((h + t + f) % (position + 1)) as u32,
                        weight: 0.6 / (t as f32 + 1.0),
                    })
                    .partition(|t| t.position == 0);
                HeadFrame {
                    entropy_bits: 0.5 + ((h + l) % 3) as f32 * 0.5,
                    sink: first.first().map_or(0.0, |t| t.weight),
                    top,
                }
            })
            .collect(),
        lens: Some(lens),
    }
}

fn meta(n_layers: usize, prompt_tokens: Vec<TokenText>) -> TraceMeta {
    TraceMeta {
        format_version: FORMAT_VERSION,
        neurotop_version: "0.0.0-sample".to_owned(),
        created_unix_ms: 1_765_000_000_000,
        model: ModelInfo {
            id: "sample/tiny-llama".to_owned(),
            n_layers: n_layers as u16,
            n_heads: HEADS as u16,
            n_kv_heads: 2,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 512,
            device: "cpu".to_owned(),
            dtype: "F32".to_owned(),
        },
        prompt: "The capital of France is".to_owned(),
        prompt_tokens,
        sampling: Sampling {
            temperature: 0.7,
            top_p: 0.9,
            seed: 42,
            max_tokens: 64,
        },
        reduction: ReductionInfo {
            mlp_buckets: BUCKETS as u16,
            bucket_reduce: BucketReduce::MaxAbs,
            top_k: 5,
            top_neurons: 3,
            attn_top: 3,
            lens_top: 3,
            logit_lens: true,
        },
    }
}
