//! The token-by-token generation loop.

use std::collections::HashSet;
use std::fmt;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use candle_core::{DType, Device, Tensor};

use crate::model::llama::{Cache, Config, Llama, LlamaEosToks};
use crate::sampling::{Sampler, SamplingParams};
use crate::text::{ChatTemplate, TextStream, TextTokenizer};
use crate::{DeviceKind, EngineError, model, resolve, select_device};

/// What to generate.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    /// The user prompt.
    pub prompt: String,
    /// Skip the chat template and continue the prompt as plain text.
    pub raw: bool,
    /// Sampling parameters.
    pub sampling: SamplingParams,
    /// Maximum number of new tokens.
    pub max_tokens: u32,
}

/// One generated token, handed to the caller as soon as it is sampled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedToken {
    /// Token id.
    pub id: u32,
    /// Newly completed text; empty while a multi-byte character is still incomplete.
    pub text: String,
    /// Position of this token in the full sequence (prompt tokens come first).
    pub position: usize,
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model produced an end-of-sequence or end-of-turn token.
    Eos,
    /// `max_tokens` were generated.
    MaxTokens,
    /// The caller asked to stop.
    Cancelled,
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Eos => "end of text",
            Self::MaxTokens => "token limit",
            Self::Cancelled => "cancelled",
        })
    }
}

/// Totals of a finished generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationSummary {
    /// Number of prompt tokens (after applying the chat template).
    pub prompt_tokens: usize,
    /// Number of generated tokens passed to the callback (stop tokens excluded).
    pub tokens: usize,
    /// Wall time from the first forward pass to the end.
    pub elapsed: Duration,
    /// Why generation stopped.
    pub stop: StopReason,
}

/// Fails if the prompt is empty or prompt plus `max_tokens` would not fit in `max_positions`.
pub fn check_context(
    prompt_tokens: usize,
    max_tokens: u32,
    max_positions: usize,
) -> Result<(), EngineError> {
    if prompt_tokens == 0 {
        return Err(EngineError::EmptyPrompt);
    }
    let needed = prompt_tokens + max_tokens as usize;
    if needed > max_positions {
        return Err(EngineError::ContextTooLong {
            needed,
            max: max_positions,
        });
    }
    Ok(())
}

/// A loaded model ready to generate.
#[derive(Debug)]
pub struct Engine {
    model: Llama,
    config: Config,
    tokenizer: TextTokenizer,
    template: ChatTemplate,
    device: Device,
    dtype: DType,
    model_id: String,
}

impl Engine {
    /// Resolves (downloading if needed) and loads `model` on `device`.
    pub fn load(model: &str, device: DeviceKind) -> Result<Self, EngineError> {
        // Device first: an unusable device should fail fast, before any download.
        let (device, dtype) = select_device(device)?;
        let files = resolve(model)?;
        let (llama, config) = model::load_llama(&files, &device, dtype)?;
        let tokenizer = TextTokenizer::from_file(&files.tokenizer)?;
        let template = ChatTemplate::detect(&tokenizer);
        tracing::info!(model = %files.id, ?dtype, ?template, "model loaded");
        Ok(Self {
            model: llama,
            config,
            tokenizer,
            template,
            device,
            dtype,
            model_id: files.id,
        })
    }

    /// The model id (Hub id or directory name).
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Generates up to `req.max_tokens` tokens, calling `on_token` for each one. Returning
    /// `ControlFlow::Break` from the callback stops generation early.
    pub fn generate(
        &self,
        req: &GenerateRequest,
        mut on_token: impl FnMut(GeneratedToken) -> ControlFlow<()>,
    ) -> Result<GenerationSummary, EngineError> {
        let template = if req.raw {
            ChatTemplate::Raw
        } else {
            self.template
        };
        let prompt = template.apply(&req.prompt);
        let prompt_ids = self
            .tokenizer
            .encode(&prompt, template == ChatTemplate::Raw)?;
        check_context(
            prompt_ids.len(),
            req.max_tokens,
            self.config.max_position_embeddings,
        )?;
        let stop_ids = stop_ids(self.config.eos_token_id.as_ref(), template, |token| {
            self.tokenizer.token_id(token)
        });
        tracing::debug!(prompt_tokens = prompt_ids.len(), ?req.sampling, "generation started");

        let mut cache = Cache::new(true, self.dtype, &self.config, &self.device)?;
        let mut sampler = Sampler::new(req.sampling);
        // `check_context` guarantees a non-empty prompt.
        let mut stream =
            TextStream::with_context(&self.tokenizer, &prompt_ids[prompt_ids.len() - 1..])?;
        let start = Instant::now();
        let mut input = prompt_ids.clone();
        let mut index_pos = 0;
        let mut generated = 0;
        let mut stop = StopReason::MaxTokens;

        for _ in 0..req.max_tokens {
            let x = Tensor::new(input.as_slice(), &self.device)?.unsqueeze(0)?;
            let logits = self
                .model
                .forward(&x, index_pos, &mut cache)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            index_pos += input.len();
            let id = sampler.sample(&logits);
            if stop_ids.contains(&id) {
                stop = StopReason::Eos;
                break;
            }
            let text = stream.push(&self.tokenizer, id)?;
            generated += 1;
            if on_token(GeneratedToken {
                id,
                text,
                position: index_pos,
            })
            .is_break()
            {
                stop = StopReason::Cancelled;
                break;
            }
            input = vec![id];
        }

        Ok(GenerationSummary {
            prompt_tokens: prompt_ids.len(),
            tokens: generated,
            elapsed: start.elapsed(),
            stop,
        })
    }
}

/// End-of-text tokens of the supported families (SmolLM2, TinyLlama, Llama 3). Base models emit
/// them between documents; the config's `eos_token_id` often names a different (chat) token.
const END_OF_TEXT_TOKENS: [&str; 3] = ["<|endoftext|>", "</s>", "<|end_of_text|>"];

/// Token ids that end generation: the config's EOS ids, the template's end-of-turn tokens and
/// any end-of-text token the vocabulary has.
fn stop_ids(
    config_eos: Option<&LlamaEosToks>,
    template: ChatTemplate,
    token_id: impl Fn(&str) -> Option<u32>,
) -> HashSet<u32> {
    let mut ids: HashSet<u32> = match config_eos {
        Some(LlamaEosToks::Single(id)) => HashSet::from([*id]),
        Some(LlamaEosToks::Multiple(ids)) => ids.iter().copied().collect(),
        None => HashSet::new(),
    };
    let named = template
        .extra_stop_tokens()
        .iter()
        .chain(&END_OF_TEXT_TOKENS);
    ids.extend(named.filter_map(|token| token_id(token)));
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(token: &str) -> Option<u32> {
        match token {
            "<|endoftext|>" => Some(0),
            "<|im_end|>" => Some(2),
            _ => None,
        }
    }

    #[test]
    fn raw_mode_stops_at_the_end_of_text_token() {
        let ids = stop_ids(Some(&LlamaEosToks::Single(2)), ChatTemplate::Raw, vocab);
        assert_eq!(ids, HashSet::from([0, 2]));
    }

    #[test]
    fn stop_ids_merge_config_template_and_end_of_text() {
        let ids = stop_ids(
            Some(&LlamaEosToks::Multiple(vec![7, 8])),
            ChatTemplate::ChatMl,
            vocab,
        );
        assert_eq!(ids, HashSet::from([0, 2, 7, 8]));
        assert_eq!(
            stop_ids(None, ChatTemplate::Llama3, |_| None),
            HashSet::new()
        );
    }
}
