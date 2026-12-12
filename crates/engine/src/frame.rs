//! Reducing one forward pass's recorded activations into a [`TokenFrame`].
//!
//! This runs on the inference thread: the UI only ever sees the small frame, never tensors.

use std::time::Instant;

use candle_core::{DType, Tensor};
use neurotop_trace::{
    AttnTarget, BucketReduce, Candidate, HeadFrame, LayerFrame, LayerLens, LensRank, Neuron,
    ReductionInfo, Timing, TokenFrame, TokenText,
};

use crate::EngineError;
use crate::model::llama::Llama;
use crate::probe::Recorder;
use crate::reduce::{
    attention_summary, bucketize, entropy_bits, l2_distance, l2_norm, rank_of, top_k, top_k_abs,
};
use crate::sampling::softmax;

/// How much of each forward pass is kept in a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceConfig {
    /// Buckets per MLP heatmap row.
    pub mlp_buckets: usize,
    /// How neurons are combined inside a bucket.
    pub bucket_reduce: BucketReduce,
    /// Next-token candidates kept.
    pub top_k: usize,
    /// Individual neurons kept per layer.
    pub top_neurons: usize,
    /// Attention targets kept per head.
    pub attn_top: usize,
    /// Logit-lens candidates kept per layer.
    pub lens_top: usize,
    /// Whether to compute the logit lens (one extra `(layers × hidden) · (hidden × vocab)`
    /// matmul per token).
    pub logit_lens: bool,
}

impl Default for ReduceConfig {
    fn default() -> Self {
        Self {
            mlp_buckets: 64,
            bucket_reduce: BucketReduce::MaxAbs,
            top_k: 10,
            top_neurons: 8,
            attn_top: 3,
            lens_top: 3,
            logit_lens: true,
        }
    }
}

impl ReduceConfig {
    /// The configuration as stored in a trace.
    #[must_use]
    pub fn info(&self) -> ReductionInfo {
        let narrow = |n: usize| u16::try_from(n).unwrap_or(u16::MAX);
        ReductionInfo {
            mlp_buckets: narrow(self.mlp_buckets),
            bucket_reduce: self.bucket_reduce,
            top_k: narrow(self.top_k),
            top_neurons: narrow(self.top_neurons),
            attn_top: narrow(self.attn_top),
            lens_top: narrow(self.lens_top),
            logit_lens: self.logit_lens,
        }
    }
}

/// The per-token inputs of [`build_frame`].
#[derive(Debug, Clone)]
pub struct Step<'a> {
    /// Raw next-token logits (temperature 1).
    pub logits: &'a [f32],
    /// The sampled token.
    pub chosen: u32,
    /// Text of the sampled token as streamed to the user.
    pub chosen_text: String,
    /// Position of the sampled token in the sequence.
    pub position: usize,
    /// Timings measured by the caller; `reduce_ms` is overwritten with this reduction's time.
    pub timing: Timing,
}

/// Builds the frame of one generated token from the activations `rec` recorded during the
/// forward pass that produced `step.logits`. `text_of` decodes a single token id.
pub fn build_frame(
    rec: &Recorder,
    model: &Llama,
    step: Step<'_>,
    text_of: &dyn Fn(u32) -> String,
    cfg: &ReduceConfig,
) -> Result<TokenFrame, EngineError> {
    let start = Instant::now();
    let n_layers = model.n_layers();
    for (name, recorded) in [
        ("layer inputs", rec.layer_in.len()),
        ("MLP activations", rec.mlp.len()),
        ("attention weights", rec.attn.len()),
        ("layer outputs", rec.layer_out.len()),
    ] {
        if recorded != n_layers {
            return Err(EngineError::Probe(format!(
                "recorded {recorded} {name} but the model has {n_layers} layers"
            )));
        }
    }

    let candidate = |(id, prob): (u32, f32)| Candidate {
        id,
        text: text_of(id),
        prob,
    };
    let probs = softmax(step.logits);
    let prob = probs.get(step.chosen as usize).copied().unwrap_or(0.0);
    let candidates = top_k(&probs, cfg.top_k)
        .into_iter()
        .map(candidate)
        .collect();

    let mut lens = if cfg.logit_lens {
        lens_rows(rec, model)?
            .iter()
            .map(|row| {
                Some(LayerLens {
                    top: top_k(row, cfg.lens_top)
                        .into_iter()
                        .map(candidate)
                        .collect(),
                    chosen: rank_of(row, step.chosen).map(|(rank, prob)| LensRank { rank, prob }),
                })
            })
            .collect()
    } else {
        vec![None; n_layers]
    };

    let mut layers = Vec::with_capacity(n_layers);
    for layer in 0..n_layers {
        let x_in = to_f32_vec(&rec.layer_in[layer])?;
        let x_out = to_f32_vec(&rec.layer_out[layer])?;
        let mlp = to_f32_vec(&rec.mlp[layer])?;
        let heads = rec.attn[layer]
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?
            .iter()
            .map(|row| {
                let (sink, top) = attention_summary(row, cfg.attn_top);
                HeadFrame {
                    entropy_bits: entropy_bits(row),
                    sink,
                    top: top
                        .into_iter()
                        .map(|(position, weight)| AttnTarget { position, weight })
                        .collect(),
                }
            })
            .collect();
        layers.push(LayerFrame {
            resid_norm: l2_norm(&x_out),
            resid_delta: l2_distance(&x_in, &x_out),
            mlp_buckets: bucketize(&mlp, cfg.mlp_buckets, cfg.bucket_reduce),
            top_neurons: top_k_abs(&mlp, cfg.top_neurons)
                .into_iter()
                .map(|(index, value)| Neuron { index, value })
                .collect(),
            heads,
            lens: lens[layer].take(),
        });
    }

    Ok(TokenFrame {
        position: u32::try_from(step.position).unwrap_or(u32::MAX),
        token: TokenText {
            id: step.chosen,
            text: step.chosen_text,
        },
        prob,
        entropy_bits: entropy_bits(&probs),
        candidates,
        layers,
        timing: Timing {
            reduce_ms: start.elapsed().as_secs_f32() * 1000.0,
            ..step.timing
        },
    })
}

/// Logit-lens probabilities of every layer: one batched lens matmul and softmax on the device,
/// then a single host copy of the `(layers, vocab)` probabilities.
fn lens_rows(rec: &Recorder, model: &Llama) -> Result<Vec<Vec<f32>>, EngineError> {
    let resids = Tensor::stack(&rec.layer_out, 0)?;
    let probs = candle_nn::ops::softmax_last_dim(&model.logit_lens(&resids)?)?;
    Ok(probs.to_vec2::<f32>()?)
}

fn to_f32_vec(t: &Tensor) -> Result<Vec<f32>, EngineError> {
    Ok(t.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}
