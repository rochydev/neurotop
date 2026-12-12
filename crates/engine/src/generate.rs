//! The token-by-token generation loop.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use candle_core::{DType, Device, Tensor};
use neurotop_trace::{
    FORMAT_VERSION, ModelInfo, Sampling, Timing, TokenFrame, TokenText, TraceMeta,
};

use crate::frame::{LensRows, ReduceConfig, Step, build_frame, lens_rows};
use crate::model::llama::{Cache, Config, Llama, LlamaEosToks};
use crate::probe::Recorder;
use crate::sampling::{Sampler, SamplingParams};
use crate::source::{LoadProgress, ProgressSink, resolve_with_progress};
use crate::text::{ChatTemplate, TextStream, TextTokenizer};
use crate::{DeviceKind, EngineError, model, select_device};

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
    /// Probe the model and reduce every step into a [`TokenFrame`]; `None` runs the plain,
    /// zero-overhead forward pass.
    pub probes: Option<ReduceConfig>,
}

/// One generated token, handed to the caller as soon as it is sampled.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedToken {
    /// Token id.
    pub id: u32,
    /// Newly completed text; empty while a multi-byte character is still incomplete.
    pub text: String,
    /// Position of this token in the full sequence (prompt tokens come first).
    pub position: usize,
    /// What the model did to produce this token, when probes are on.
    pub frame: Option<TokenFrame>,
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
    /// Wall time of the first step, which processes the whole prompt.
    pub prefill: Duration,
    /// Why generation stopped.
    pub stop: StopReason,
}

impl GenerationSummary {
    /// Decoding speed after the prompt was processed, in tokens per second. `None` with fewer
    /// than two tokens, since the first token is produced by the prompt pass.
    #[must_use]
    pub fn decode_tokens_per_sec(&self) -> Option<f64> {
        let decoded = self.tokens.checked_sub(1).filter(|n| *n > 0)?;
        let seconds = self.elapsed.saturating_sub(self.prefill).as_secs_f64();
        (seconds > 0.0).then(|| decoded as f64 / seconds)
    }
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

/// Generation speed over the most recent decoding steps.
#[derive(Debug, Clone)]
struct RateMeter {
    window: VecDeque<Duration>,
    capacity: usize,
}

impl RateMeter {
    fn new(capacity: usize) -> Self {
        Self {
            window: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn push(&mut self, step: Duration) {
        if self.window.len() == self.capacity {
            self.window.pop_front();
        }
        self.window.push_back(step);
    }

    fn tokens_per_sec(&self) -> Option<f32> {
        let total: Duration = self.window.iter().sum();
        (!total.is_zero()).then(|| self.window.len() as f32 / total.as_secs_f32())
    }
}

/// A loaded model ready to generate. `Send + Sync`, so it can live on a dedicated inference
/// thread (checked at compile time below).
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
        Self::load_with_progress(model, device, |_| {})
    }

    /// [`Engine::load`], reporting what it is doing to `on_progress`: [`LoadProgress::Resolving`]
    /// once, [`LoadProgress::Downloading`] for each file fetched from the network, then
    /// [`LoadProgress::LoadingWeights`]. Called on the loading thread.
    pub fn load_with_progress(
        model: &str,
        device: DeviceKind,
        on_progress: impl Fn(LoadProgress) + Send + Sync + 'static,
    ) -> Result<Self, EngineError> {
        let progress: ProgressSink = Arc::new(on_progress);
        // Device first: an unusable device should fail fast, before any download.
        let (device, dtype) = select_device(device)?;
        progress(LoadProgress::Resolving);
        let files = resolve_with_progress(model, &progress)?;
        progress(LoadProgress::LoadingWeights);
        let (llama, config) = model::load_llama(&files, &device, dtype)?;
        let tokenizer = TextTokenizer::from_file(&files.tokenizer)?;
        let engine = Self::from_parts(files.id, llama, config, tokenizer, device, dtype);
        tracing::info!(model = %engine.model_id, ?dtype, template = ?engine.template, "model loaded");
        Ok(engine)
    }

    /// Builds an engine from an already loaded model and tokenizer (e.g. a tiny test model).
    /// The chat template is detected from the tokenizer.
    pub fn from_parts(
        model_id: impl Into<String>,
        model: Llama,
        config: Config,
        tokenizer: TextTokenizer,
        device: Device,
        dtype: DType,
    ) -> Self {
        let template = ChatTemplate::detect(&tokenizer);
        Self {
            model,
            config,
            tokenizer,
            template,
            device,
            dtype,
            model_id: model_id.into(),
        }
    }

    /// The model id (Hub id or directory name).
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// The tokens the model will see for `req`: the prompt with its chat template applied.
    ///
    /// # Errors
    /// The same prompt errors as [`Engine::generate`] (empty, or too long for the context),
    /// so a caller can report them before generation starts.
    pub fn prompt_tokens(&self, req: &GenerateRequest) -> Result<Vec<TokenText>, EngineError> {
        let (_, ids) = self.encode_prompt(req)?;
        check_context(
            ids.len(),
            req.max_tokens,
            self.config.max_position_embeddings,
        )?;
        let texts = self.tokenizer.stream_texts(&ids)?;
        Ok(ids
            .into_iter()
            .zip(texts)
            .map(|(id, text)| TokenText { id, text })
            .collect())
    }

    /// Metadata of a trace recorded with `req`.
    pub fn trace_meta(&self, req: &GenerateRequest, prompt_tokens: Vec<TokenText>) -> TraceMeta {
        let narrow16 = |n: usize| u16::try_from(n).unwrap_or(u16::MAX);
        let narrow32 = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let cfg = &self.config;
        TraceMeta {
            format_version: FORMAT_VERSION,
            neurotop_version: env!("CARGO_PKG_VERSION").to_owned(),
            created_unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| {
                    u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
                }),
            model: ModelInfo {
                id: self.model_id.clone(),
                n_layers: narrow16(cfg.num_hidden_layers),
                n_heads: narrow16(cfg.num_attention_heads),
                n_kv_heads: narrow16(cfg.num_key_value_heads),
                hidden_size: narrow32(cfg.hidden_size),
                intermediate_size: narrow32(cfg.intermediate_size),
                vocab_size: narrow32(cfg.vocab_size),
                device: device_name(&self.device).to_owned(),
                dtype: format!("{:?}", self.dtype),
            },
            prompt: req.prompt.clone(),
            prompt_tokens,
            sampling: Sampling {
                temperature: req.sampling.temperature,
                top_p: req.sampling.top_p,
                seed: req.sampling.seed,
                max_tokens: req.max_tokens,
            },
            reduction: req.probes.unwrap_or_default().info(),
        }
    }

    /// One forward pass: the next-token logits on the host, and the logit lens when the probes
    /// ask for it. Copying the logits to the host also waits for the device, so the time taken
    /// until this returns is the forward pass's real duration on GPUs too.
    fn forward_step(
        &self,
        x: &Tensor,
        index_pos: usize,
        cache: &mut Cache,
        recorder: &mut Recorder,
        probes: Option<&ReduceConfig>,
    ) -> Result<(Vec<f32>, Option<LensRows>), EngineError> {
        Ok(match probes {
            // The lens's last row is the model's own prediction: no separate head.
            Some(cfg) if cfg.logit_lens => {
                recorder.clear();
                self.model
                    .forward_hidden_probed(x, index_pos, cache, recorder)?;
                let (logits, rows) = lens_rows(recorder, &self.model)?;
                (logits, Some(rows))
            }
            Some(_) => {
                recorder.clear();
                let logits = self.model.forward_probed(x, index_pos, cache, recorder)?;
                (logits.squeeze(0)?.to_vec1::<f32>()?, None)
            }
            None => {
                let logits = self.model.forward(x, index_pos, cache)?;
                (logits.squeeze(0)?.to_vec1::<f32>()?, None)
            }
        })
    }

    /// Generates up to `req.max_tokens` tokens, calling `on_token` for each one. Returning
    /// `ControlFlow::Break` from the callback stops generation early.
    pub fn generate(
        &self,
        req: &GenerateRequest,
        mut on_token: impl FnMut(GeneratedToken) -> ControlFlow<()>,
    ) -> Result<GenerationSummary, EngineError> {
        let (template, prompt_ids) = self.encode_prompt(req)?;
        check_context(
            prompt_ids.len(),
            req.max_tokens,
            self.config.max_position_embeddings,
        )?;
        let stop_ids = stop_ids(self.config.eos_token_id.as_ref(), template, |token| {
            self.tokenizer.token_id(token)
        });
        tracing::debug!(prompt_tokens = prompt_ids.len(), ?req.sampling, probes = req.probes.is_some(), "generation started");

        let mut cache = Cache::new(true, self.dtype, &self.config, &self.device)?;
        let mut sampler = Sampler::new(req.sampling);
        // `check_context` guarantees a non-empty prompt.
        let mut stream =
            TextStream::with_context(&self.tokenizer, &prompt_ids[prompt_ids.len() - 1..])?;
        let mut recorder = Recorder::new(self.model.n_layers());
        let mut rate = RateMeter::new(16);
        let start = Instant::now();
        let mut prefill = Duration::ZERO;
        let mut input = prompt_ids.clone();
        let mut index_pos = 0;
        let mut generated = 0;
        let mut stop = StopReason::MaxTokens;

        for step in 0..req.max_tokens {
            let step_start = Instant::now();
            let x = Tensor::new(input.as_slice(), &self.device)?.unsqueeze(0)?;
            let (logits, lens) = self.forward_step(
                &x,
                index_pos,
                &mut cache,
                &mut recorder,
                req.probes.as_ref(),
            )?;
            let forward_ms = step_start.elapsed().as_secs_f32() * 1000.0;
            index_pos += input.len();
            let id = sampler.sample(&logits);
            if stop_ids.contains(&id) {
                stop = StopReason::Eos;
                break;
            }
            let text = stream.push(&self.tokenizer, id)?;
            let mut frame = req
                .probes
                .as_ref()
                .map(|cfg| {
                    // Candidates are shown as continuations of the last input token.
                    let prev = input.last().copied().unwrap_or(id);
                    let text_of = |candidate: u32| self.tokenizer.token_text_after(prev, candidate);
                    let inputs = Step {
                        logits: &logits,
                        chosen: id,
                        chosen_text: text.clone(),
                        position: index_pos,
                        timing: Timing {
                            forward_ms,
                            reduce_ms: 0.0,
                            tokens_per_sec: 0.0,
                        },
                        lens: lens.as_ref(),
                    };
                    build_frame(&recorder, &self.model, inputs, &text_of, cfg)
                })
                .transpose()?;
            let step_time = step_start.elapsed();
            if step == 0 {
                prefill = step_time;
            } else {
                rate.push(step_time);
            }
            if let Some(frame) = &mut frame {
                // Unknown (0) until a decoding step has been measured.
                frame.timing.tokens_per_sec = rate.tokens_per_sec().unwrap_or(0.0);
            }
            generated += 1;
            let token = GeneratedToken {
                id,
                text,
                position: index_pos,
                frame,
            };
            if on_token(token).is_break() {
                stop = StopReason::Cancelled;
                break;
            }
            input = vec![id];
        }

        Ok(GenerationSummary {
            prompt_tokens: prompt_ids.len(),
            tokens: generated,
            elapsed: start.elapsed(),
            prefill,
            stop,
        })
    }

    /// Applies the chat template (unless `req.raw`) and tokenizes the prompt.
    fn encode_prompt(
        &self,
        req: &GenerateRequest,
    ) -> Result<(ChatTemplate, Vec<u32>), EngineError> {
        let template = if req.raw {
            ChatTemplate::Raw
        } else {
            self.template
        };
        let ids = self
            .tokenizer
            .encode(&template.apply(&req.prompt), template == ChatTemplate::Raw)?;
        Ok((template, ids))
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
};

/// Short device name as shown to users and stored in traces.
fn device_name(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Cuda(_) => "cuda",
        Device::Metal(_) => "metal",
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

    #[test]
    fn rate_meter_averages_the_window() {
        let mut meter = RateMeter::new(4);
        assert_eq!(meter.tokens_per_sec(), None);
        for _ in 0..4 {
            meter.push(Duration::from_millis(100));
        }
        assert!((meter.tokens_per_sec().unwrap() - 10.0).abs() < 1e-4);
    }

    #[test]
    fn rate_meter_forgets_old_steps() {
        let mut meter = RateMeter::new(2);
        meter.push(Duration::from_secs(10));
        meter.push(Duration::from_millis(50));
        meter.push(Duration::from_millis(50));
        assert!((meter.tokens_per_sec().unwrap() - 20.0).abs() < 1e-3);
    }

    #[test]
    fn decode_rate_excludes_the_prompt_pass() {
        let summary = |tokens, elapsed_ms, prefill_ms| GenerationSummary {
            prompt_tokens: 3,
            tokens,
            elapsed: Duration::from_millis(elapsed_ms),
            prefill: Duration::from_millis(prefill_ms),
            stop: StopReason::MaxTokens,
        };
        // 1 s of prompt, then 10 tokens in 1 s.
        assert!((summary(11, 2000, 1000).decode_tokens_per_sec().unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(summary(1, 500, 500).decode_tokens_per_sec(), None);
        assert_eq!(summary(0, 0, 0).decode_tokens_per_sec(), None);
    }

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
