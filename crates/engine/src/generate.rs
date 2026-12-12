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
        let stop_ids = self.stop_ids(template);
        tracing::debug!(prompt_tokens = prompt_ids.len(), ?req.sampling, "generation started");

        let mut cache = Cache::new(true, self.dtype, &self.config, &self.device)?;
        let mut sampler = Sampler::new(req.sampling);
        let mut stream = TextStream::default();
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

    /// EOS ids from `config.json` plus the template's end-of-turn tokens.
    fn stop_ids(&self, template: ChatTemplate) -> HashSet<u32> {
        let mut ids: HashSet<u32> = match &self.config.eos_token_id {
            Some(LlamaEosToks::Single(id)) => HashSet::from([*id]),
            Some(LlamaEosToks::Multiple(ids)) => ids.iter().copied().collect(),
            None => HashSet::new(),
        };
        ids.extend(
            template
                .extra_stop_tokens()
                .iter()
                .filter_map(|t| self.tokenizer.token_id(t)),
        );
        ids
    }
}
