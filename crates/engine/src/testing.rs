//! Test helpers (feature `test-util`): a tiny random-weight Llama with a word-level tokenizer,
//! in memory or written to disk like a real model directory, so generation and loading can be
//! tested offline.

use std::path::Path;

use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};

use crate::EngineError;
use crate::generate::Engine;
use crate::model::llama::{Config, Llama, LlamaConfig};
use crate::text::TextTokenizer;

/// Vocabulary size of the tiny model; token `i` is the word `t{i}`.
pub const TINY_VOCAB: usize = 97;

/// `config.json` of the tiny model: 3 layers, 4 query heads over 2 KV heads, hidden size 64.
#[must_use]
pub fn tiny_config_json() -> String {
    serde_json::json!({
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": TINY_VOCAB,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10_000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": false
    })
    .to_string()
}

/// `tokenizer.json` of the tiny model: a word-level vocabulary `t0`…`t96` split on whitespace.
#[must_use]
pub fn tiny_tokenizer_json() -> String {
    let vocab: Vec<String> = (0..TINY_VOCAB).map(|i| format!("\"t{i}\": {i}")).collect();
    format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},
            "post_processor":null,"decoder":null,
            "model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(",")
    )
}

/// The tiny tokenizer.
pub fn tiny_tokenizer() -> Result<TextTokenizer, EngineError> {
    TextTokenizer::from_json(&tiny_tokenizer_json())
}

/// The tiny model's configuration, parsed exactly as a real `config.json` is.
pub fn tiny_config() -> Result<Config, EngineError> {
    Ok(serde_json::from_str::<LlamaConfig>(&tiny_config_json())?.into_config())
}

/// A tiny model with fresh random weights, and the `VarMap` holding them.
fn tiny_model() -> Result<(VarMap, Llama, Config), EngineError> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let config = tiny_config()?;
    let model = Llama::load(vb, &config)?;
    Ok((varmap, model, config))
}

/// Writes `config.json`, `tokenizer.json` and `model.safetensors` of a tiny random model into
/// `dir`, which then loads like any local model directory.
pub fn write_tiny_model(dir: &Path) -> Result<(), EngineError> {
    let (varmap, _, _) = tiny_model()?;
    std::fs::write(dir.join("config.json"), tiny_config_json())?;
    std::fs::write(dir.join("tokenizer.json"), tiny_tokenizer_json())?;
    varmap.save(dir.join("model.safetensors"))?;
    Ok(())
}

/// An engine around a tiny random model, built in memory.
pub fn tiny_engine() -> Result<Engine, EngineError> {
    let (_, model, config) = tiny_model()?;
    Ok(Engine::from_parts(
        "tiny/random-llama",
        model,
        config,
        tiny_tokenizer()?,
        Device::Cpu,
        DType::F32,
    ))
}
