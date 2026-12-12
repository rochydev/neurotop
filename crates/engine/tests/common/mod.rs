//! Shared helpers for engine integration tests: a tiny random-weight Llama loaded twice — once as
//! neurotop's vendored model and once as upstream candle-transformers — from the *same* `VarMap`,
//! so both see identical weights by construction.

#![allow(
    dead_code,
    reason = "each test binary uses a different subset of these helpers"
)]

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::llama as upstream;
use neurotop_engine::model::llama as ours;

/// Vocabulary size of the tiny model.
pub const VOCAB: usize = 97;
/// A short prompt of valid token ids.
pub const PROMPT: [u32; 5] = [3, 14, 15, 92, 65];

/// A tiny Llama with grouped-query attention (4 query heads, 2 KV heads).
pub fn tiny_config(tied: bool) -> ours::Config {
    ours::Config {
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: VOCAB,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        bos_token_id: None,
        eos_token_id: None,
        rope_scaling: None,
        max_position_embeddings: 64,
        tie_word_embeddings: tied,
    }
}

/// The same configuration expressed with upstream's type.
pub fn upstream_config(cfg: &ours::Config) -> upstream::Config {
    upstream::Config {
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        vocab_size: cfg.vocab_size,
        num_hidden_layers: cfg.num_hidden_layers,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        use_flash_attn: false,
        rms_norm_eps: cfg.rms_norm_eps,
        rope_theta: cfg.rope_theta,
        bos_token_id: None,
        eos_token_id: None,
        rope_scaling: None,
        max_position_embeddings: cfg.max_position_embeddings,
        tie_word_embeddings: cfg.tie_word_embeddings,
    }
}

/// Both models over one set of random weights.
pub struct TinyPair {
    pub ours: ours::Llama,
    pub upstream: upstream::Llama,
    pub cfg: ours::Config,
    pub upstream_cfg: upstream::Config,
    pub varmap: VarMap,
}

/// Builds both models from one `VarMap`. Norm weights are randomised around 1 so they are not
/// the all-ones default, which would hide bugs in how the norms are applied.
pub fn tiny_pair(tied: bool) -> TinyPair {
    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let cfg = tiny_config(tied);
    let ours = ours::Llama::load(vb.clone(), &cfg).unwrap();
    for (name, var) in varmap.data().lock().unwrap().iter() {
        if name.ends_with("norm.weight") {
            let noisy = (Tensor::randn(0f32, 0.1, var.shape(), &device).unwrap() + 1.0).unwrap();
            var.set(&noisy).unwrap();
        }
    }
    let upstream_cfg = upstream_config(&cfg);
    let upstream = upstream::Llama::load(vb, &upstream_cfg).unwrap();
    TinyPair {
        ours,
        upstream,
        cfg,
        upstream_cfg,
        varmap,
    }
}

/// `[1, n]` input tensor for a token sequence.
pub fn input(tokens: &[u32]) -> Tensor {
    Tensor::new(tokens, &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
}

/// Largest absolute element-wise difference between two tensors of the same shape.
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.shape(), b.shape());
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

/// Index of the largest logit in a `[1, vocab]` tensor.
pub fn argmax(logits: &Tensor) -> u32 {
    logits
        .squeeze(0)
        .unwrap()
        .argmax(0)
        .unwrap()
        .to_scalar::<u32>()
        .unwrap()
}

/// A word-level tokenizer over the tiny vocabulary: token `i` is the word `t{i}`.
pub fn tiny_tokenizer() -> neurotop_engine::text::TextTokenizer {
    let vocab: Vec<String> = (0..VOCAB).map(|i| format!("\"t{i}\": {i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},
            "post_processor":null,"decoder":null,
            "model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(",")
    );
    neurotop_engine::text::TextTokenizer::from_json(&json).unwrap()
}

/// An engine around the tiny random model and tokenizer: generation runs offline.
pub fn tiny_engine() -> neurotop_engine::generate::Engine {
    let pair = tiny_pair(false);
    neurotop_engine::generate::Engine::from_parts(
        "tiny/random-llama",
        pair.ours,
        pair.cfg,
        tiny_tokenizer(),
        Device::Cpu,
        DType::F32,
    )
}
