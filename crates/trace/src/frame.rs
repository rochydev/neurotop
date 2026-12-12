//! The trace data model: what neurotop records for every generated token.

use serde::{Deserialize, Serialize};

/// A recorded generation session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    /// Session-wide information.
    pub meta: TraceMeta,
    /// One frame per generated token, in order.
    pub frames: Vec<TokenFrame>,
}

/// Session-wide information about a trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceMeta {
    /// Format version the trace was written with.
    pub format_version: u16,
    /// Version of neurotop that recorded the trace.
    pub neurotop_version: String,
    /// When recording started, in milliseconds since the Unix epoch.
    pub created_unix_ms: u64,
    /// The model that generated the trace.
    pub model: ModelInfo,
    /// The user prompt, before any chat template.
    pub prompt: String,
    /// The tokens fed to the model (chat template included), in order.
    pub prompt_tokens: Vec<TokenText>,
    /// Sampling parameters.
    pub sampling: Sampling,
    /// How activations were reduced into frames.
    pub reduction: ReductionInfo,
}

/// The model's identity and shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Hub id or local directory name.
    pub id: String,
    /// Number of transformer blocks.
    pub n_layers: u16,
    /// Attention (query) heads per layer.
    pub n_heads: u16,
    /// Key/value heads per layer (grouped-query attention).
    pub n_kv_heads: u16,
    /// Width of the residual stream.
    pub hidden_size: u32,
    /// Neurons per MLP.
    pub intermediate_size: u32,
    /// Vocabulary size.
    pub vocab_size: u32,
    /// Device the model ran on (`cpu`, `cuda`, `metal`).
    pub device: String,
    /// Weight dtype (e.g. `F32`, `BF16`).
    pub dtype: String,
}

/// Sampling parameters of the session.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    /// Temperature; 0 means greedy.
    pub temperature: f32,
    /// Nucleus sampling threshold.
    pub top_p: f32,
    /// RNG seed.
    pub seed: u64,
    /// Maximum number of new tokens requested.
    pub max_tokens: u32,
}

/// How raw activations were reduced into frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReductionInfo {
    /// Buckets per MLP heatmap row.
    pub mlp_buckets: u16,
    /// How neurons are combined inside a bucket.
    pub bucket_reduce: BucketReduce,
    /// Next-token candidates kept per frame.
    pub top_k: u16,
    /// Individual neurons kept per layer.
    pub top_neurons: u16,
    /// Attention targets kept per head.
    pub attn_top: u16,
    /// Logit-lens candidates kept per layer.
    pub lens_top: u16,
    /// Whether the logit lens was computed.
    pub logit_lens: bool,
}

/// How the neurons inside one heatmap bucket are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BucketReduce {
    /// Largest absolute activation.
    MaxAbs,
    /// Mean absolute activation.
    MeanAbs,
}

/// A token id with its decoded text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenText {
    /// Token id.
    pub id: u32,
    /// Decoded text (special tokens included verbatim).
    pub text: String,
}

/// Everything recorded for one generated token.
///
/// The model state in [`TokenFrame::layers`] comes from the forward pass that *predicted* this
/// token: its query is the previous token (at `position - 1`), so every attention target is a
/// position `< position`. Map a target to text with `meta.prompt_tokens[p]` when
/// `p < prompt_len`, otherwise `frames[p - prompt_len].token`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenFrame {
    /// Position of the token in the full sequence (prompt tokens come first).
    pub position: u32,
    /// The chosen token.
    pub token: TokenText,
    /// Probability of the chosen token in the raw (temperature 1) distribution.
    pub prob: f32,
    /// Most likely next tokens, by descending probability.
    pub candidates: Vec<Candidate>,
    /// Entropy of the raw next-token distribution, in bits.
    pub entropy_bits: f32,
    /// One entry per transformer block, from the first to the last.
    pub layers: Vec<LayerFrame>,
    /// Timings of this step.
    pub timing: Timing,
}

/// A candidate token with its probability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Token id.
    pub id: u32,
    /// Decoded text.
    pub text: String,
    /// Probability.
    pub prob: f32,
}

/// What one transformer block did for the current token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerFrame {
    /// L2 norm of the residual stream after the block.
    pub resid_norm: f32,
    /// L2 norm of what the block added to the residual stream (`‖out − in‖`).
    pub resid_delta: f32,
    /// MLP activations (after SwiGLU, before `down_proj`) reduced into buckets.
    pub mlp_buckets: Vec<f32>,
    /// Strongest individual MLP neurons, by descending absolute value.
    pub top_neurons: Vec<Neuron>,
    /// One entry per attention head.
    pub heads: Vec<HeadFrame>,
    /// Logit lens: what this layer's residual stream would predict, if computed.
    pub lens: Option<LayerLens>,
}

/// The logit lens of one layer: the final norm and `lm_head` applied to its residual stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerLens {
    /// Most likely tokens, by descending probability.
    pub top: Vec<Candidate>,
    /// Where the finally chosen token stands in this layer's prediction. `None` when unknown:
    /// traces migrated from format v1 only know it when the token was among `top`.
    pub chosen: Option<LensRank>,
}

/// Rank and probability of a token in a distribution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LensRank {
    /// 1 for the most likely token; ties go to the lower token id.
    pub rank: u32,
    /// Probability of the token.
    pub prob: f32,
}

/// One MLP neuron's activation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Neuron {
    /// Neuron index within the MLP.
    pub index: u32,
    /// Signed activation.
    pub value: f32,
}

/// Where one attention head looked from the current token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadFrame {
    /// Entropy of the head's attention distribution, in bits (low = focused).
    pub entropy_bits: f32,
    /// Weight on position 0. Most heads park attention on the first token (an "attention
    /// sink"), so it is kept apart from the targets that say what the head is looking at.
    pub sink: f32,
    /// Most attended positions after the first, by descending weight.
    pub top: Vec<AttnTarget>,
}

/// An attended position and its weight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttnTarget {
    /// Sequence position attended to.
    pub position: u32,
    /// Attention weight (post-softmax).
    pub weight: f32,
}

/// Timings of one generation step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    /// Model forward pass, in milliseconds: until the next-token logits are on the host. With
    /// the logit lens on, that includes the lens, which computes those logits.
    pub forward_ms: f32,
    /// Reducing activations into this frame, in milliseconds.
    pub reduce_ms: f32,
    /// Decoding speed over the most recent steps (a rolling window), in tokens per second;
    /// `0.0` on the first frame, which also processed the whole prompt.
    pub tokens_per_sec: f32,
}
