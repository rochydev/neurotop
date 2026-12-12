//! Generation loop: context checks (offline) and end-to-end runs on a real model (ignored).

#![allow(
    clippy::unwrap_used,
    reason = "integration tests: panicking is the right way to fail"
)]

use std::ops::ControlFlow;

use neurotop_engine::frame::ReduceConfig;
use neurotop_engine::generate::{
    Engine, GenerateRequest, GeneratedToken, StopReason, check_context,
};
use neurotop_engine::sampling::SamplingParams;
use neurotop_trace::Trace;

mod common;
use neurotop_engine::{DeviceKind, EngineError};

#[test]
fn context_check_rejects_overflow() {
    let err = check_context(8000, 500, 8192).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::ContextTooLong {
                needed: 8500,
                max: 8192
            }
        ),
        "{err:?}"
    );
}

#[test]
fn context_check_accepts_exact_fit() {
    check_context(8000, 192, 8192).unwrap();
}

#[test]
fn context_check_rejects_empty_prompt() {
    let err = check_context(0, 16, 8192).unwrap_err();
    assert!(matches!(err, EngineError::EmptyPrompt), "{err:?}");
}

#[cfg(not(feature = "cuda"))]
#[test]
fn load_checks_the_device_before_downloading_anything() {
    // A Hub id that does not exist: reaching the network would yield a Hub error instead.
    let err = Engine::load("neurotop-test/does-not-exist", DeviceKind::Cuda).unwrap_err();
    assert!(
        matches!(err, EngineError::DeviceUnavailable { .. }),
        "{err:?}"
    );
}

const SMOL_135M: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

fn request(
    prompt: &str,
    raw: bool,
    temperature: f32,
    seed: u64,
    max_tokens: u32,
) -> GenerateRequest {
    GenerateRequest {
        prompt: prompt.to_owned(),
        raw,
        sampling: SamplingParams {
            temperature,
            top_p: 0.9,
            seed,
        },
        max_tokens,
        probes: None,
    }
}

fn run(engine: &Engine, req: &GenerateRequest) -> (Vec<GeneratedToken>, StopReason) {
    let mut tokens = Vec::new();
    let summary = engine
        .generate(req, |token| {
            tokens.push(token);
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(summary.tokens, tokens.len());
    (tokens, summary.stop)
}

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
fn greedy_capital_of_france() {
    let engine = Engine::load(SMOL_135M, DeviceKind::Cpu).unwrap();
    let (tokens, _) = run(
        &engine,
        &request("The capital of France is", true, 0.0, 0, 8),
    );
    let text: String = tokens.iter().map(|t| t.text.as_str()).collect();
    assert!(
        text.contains("Paris"),
        "generated: {text:?} from {tokens:?}"
    );
}

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
fn same_seed_is_reproducible() {
    let engine = Engine::load(SMOL_135M, DeviceKind::Cpu).unwrap();
    let req = request("Once upon a time", true, 0.8, 7, 16);
    let ids = |tokens: Vec<GeneratedToken>| tokens.into_iter().map(|t| t.id).collect::<Vec<_>>();
    assert_eq!(ids(run(&engine, &req).0), ids(run(&engine, &req).0));
}

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
fn stops_at_eos_with_chat_template() {
    let engine = Engine::load(SMOL_135M, DeviceKind::Cpu).unwrap();
    let (tokens, stop) = run(
        &engine,
        &request("Say only the word: yes", false, 0.0, 0, 64),
    );
    assert_eq!(stop, StopReason::Eos, "generated {tokens:?}");
    assert!(tokens.iter().all(|t| !t.text.contains("<|im_end|>")));
}

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
fn positions_follow_the_prompt_and_callback_can_cancel() {
    let engine = Engine::load(SMOL_135M, DeviceKind::Cpu).unwrap();
    let req = request("The capital of France is", true, 0.0, 0, 32);
    let mut positions = Vec::new();
    let summary = engine
        .generate(&req, |token| {
            positions.push(token.position);
            if positions.len() == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(summary.stop, StopReason::Cancelled);
    let first = summary.prompt_tokens;
    assert_eq!(positions, [first, first + 1, first + 2]);
}

fn traced(mut req: GenerateRequest, logit_lens: bool) -> GenerateRequest {
    req.probes = Some(ReduceConfig {
        logit_lens,
        ..ReduceConfig::default()
    });
    req
}

#[test]
fn tiny_traced_generation_matches_untraced() {
    let engine = common::tiny_engine();
    let plain = request("t3 t14 t15", true, 0.0, 1, 6);
    let (untraced, _) = run(&engine, &plain);
    let (tokens, stop) = run(&engine, &traced(plain, true));
    assert_eq!(stop, StopReason::MaxTokens);
    let ids = |t: &[GeneratedToken]| t.iter().map(|t| t.id).collect::<Vec<_>>();
    assert_eq!(ids(&tokens), ids(&untraced));
    assert!(untraced.iter().all(|t| t.frame.is_none()));
    for (i, token) in tokens.iter().enumerate() {
        let frame = token.frame.as_ref().unwrap();
        assert_eq!(frame.position as usize, 3 + i);
        assert_eq!(frame.token.id, token.id);
        assert_eq!(frame.token.text, token.text);
        assert_eq!(frame.layers.len(), 3);
        assert!(
            frame
                .layers
                .iter()
                .all(|l| l.heads.len() == 4 && l.lens.is_some())
        );
        // Every head attends over the prompt plus all earlier generated tokens.
        let kv_len = 3 + i + 1;
        for head in &frame.layers[0].heads {
            assert!(head.top.iter().all(|t| (t.position as usize) < kv_len));
        }
        assert!(frame.timing.forward_ms > 0.0);
        // The first frame also processed the prompt: its decode speed is not known yet.
        assert_eq!(frame.timing.tokens_per_sec > 0.0, i > 0, "frame {i}");
    }
}

#[test]
fn last_lens_layer_is_the_models_distribution() {
    let engine = common::tiny_engine();
    // Greedy, so both runs pick the same tokens; the lens-off run's candidates come from the
    // model's own logits, not from the lens.
    let req = request("t3 t14 t15", true, 0.0, 5, 6);
    let (with_lens, _) = run(&engine, &traced(req.clone(), true));
    let (without_lens, _) = run(&engine, &traced(req, false));
    assert_eq!(with_lens.len(), without_lens.len());
    for (lensed, plain) in with_lens.into_iter().zip(without_lens) {
        let (lensed, plain) = (lensed.frame.unwrap(), plain.frame.unwrap());
        assert_eq!(lensed.token.id, plain.token.id);
        let last = lensed.layers.last().unwrap().lens.as_ref().unwrap();
        assert_eq!(last.top[0].id, plain.candidates[0].id);
        assert!((last.top[0].prob - plain.candidates[0].prob).abs() <= 1e-4);
        assert!((last.chosen.unwrap().prob - plain.prob).abs() <= 1e-4);
    }
}

#[test]
fn greedy_tokens_match_with_and_without_lens() {
    let engine = common::tiny_engine();
    let plain = request("t7 t8 t9", true, 0.0, 1, 12);
    let ids = |lens| {
        run(&engine, &traced(plain.clone(), lens))
            .0
            .iter()
            .map(|t| t.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(true), ids(false));
}

#[test]
fn chosen_rank_is_one_where_the_lens_top_is_the_token() {
    let engine = common::tiny_engine();
    let (tokens, _) = run(
        &engine,
        &traced(request("t3 t14 t15", true, 0.0, 1, 6), true),
    );
    for token in tokens {
        let frame = token.frame.unwrap();
        for lens in frame.layers.iter().map(|l| l.lens.as_ref().unwrap()) {
            let chosen = lens.chosen.unwrap();
            assert_eq!(
                lens.top[0].id == frame.token.id,
                chosen.rank == 1,
                "{lens:?}"
            );
        }
    }
}

#[test]
fn tiny_frames_follow_the_reduce_config() {
    let engine = common::tiny_engine();
    let (tokens, _) = run(&engine, &traced(request("t1 t2", true, 0.0, 1, 3), false));
    for token in tokens {
        assert!(token.frame.unwrap().layers.iter().all(|l| l.lens.is_none()));
    }
}

#[test]
fn over_long_prompt_fails_before_started() {
    let engine = common::tiny_engine();
    // The tiny model has 64 positions.
    let req = request("t3 t4", true, 0.0, 1, 63);
    assert!(matches!(
        engine.prompt_tokens(&req),
        Err(EngineError::ContextTooLong {
            needed: 65,
            max: 64
        })
    ));
    let empty = request("", true, 0.0, 1, 4);
    assert!(matches!(
        engine.prompt_tokens(&empty),
        Err(EngineError::EmptyPrompt)
    ));
    let mut called = false;
    let result = engine.generate(&req, |_| {
        called = true;
        ControlFlow::Continue(())
    });
    assert!(result.is_err() && !called);
}

#[test]
fn tiny_trace_meta_describes_model_prompt_and_settings() {
    let engine = common::tiny_engine();
    let req = traced(request("t3 t14 t15", true, 0.5, 9, 4), true);
    let prompt_tokens = engine.prompt_tokens(&req).unwrap();
    let texts: Vec<&str> = prompt_tokens.iter().map(|t| t.text.as_str()).collect();
    // Streamed like generated text: concatenated, the prompt tokens reproduce the prompt.
    assert_eq!(texts, ["t3", " t14", " t15"]);
    assert_eq!(texts.concat(), "t3 t14 t15");
    assert_eq!(prompt_tokens[1].id, 14);
    let meta = engine.trace_meta(&req, prompt_tokens);
    assert_eq!(meta.format_version, neurotop_trace::FORMAT_VERSION);
    assert_eq!(meta.prompt, "t3 t14 t15");
    assert_eq!(meta.model.id, "tiny/random-llama");
    assert_eq!(
        (
            meta.model.n_layers,
            meta.model.n_heads,
            meta.model.n_kv_heads
        ),
        (3, 4, 2)
    );
    assert_eq!((meta.model.hidden_size, meta.model.vocab_size), (64, 97));
    assert_eq!(
        (meta.model.device.as_str(), meta.model.dtype.as_str()),
        ("cpu", "F32")
    );
    assert_eq!(
        (
            meta.sampling.temperature,
            meta.sampling.seed,
            meta.sampling.max_tokens
        ),
        (0.5, 9, 4)
    );
    assert!(meta.reduction.logit_lens);
    assert!(meta.created_unix_ms > 0);
}

#[test]
fn tiny_summary_separates_prefill_from_decoding() {
    let engine = common::tiny_engine();
    let mut tokens = 0;
    let summary = engine
        .generate(&request("t3 t14 t15", true, 0.0, 1, 5), |_| {
            tokens += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!((summary.tokens, tokens), (5, 5));
    assert!(summary.prefill <= summary.elapsed);
    assert!(summary.decode_tokens_per_sec().unwrap() > 0.0);
}

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
fn traced_generation_matches_untraced() {
    let engine = Engine::load(SMOL_135M, DeviceKind::Cpu).unwrap();
    let plain = request("The capital of France is", true, 0.0, 1, 12);
    let (untraced, _) = run(&engine, &plain);
    let (tokens, _) = run(&engine, &traced(plain, true));
    let ids = |t: &[GeneratedToken]| t.iter().map(|t| t.id).collect::<Vec<_>>();
    assert_eq!(ids(&tokens), ids(&untraced));
}

#[test]
#[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
fn recorded_trace_reloads() {
    let engine = Engine::load(SMOL_135M, DeviceKind::Cpu).unwrap();
    let req = traced(request("The capital of France is", true, 0.0, 1, 8), true);
    let (tokens, _) = run(&engine, &req);
    let trace = Trace {
        meta: engine.trace_meta(&req, engine.prompt_tokens(&req).unwrap()),
        frames: tokens.into_iter().map(|t| t.frame.unwrap()).collect(),
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paris.ntrace");
    trace.save(&path).unwrap();
    let back = Trace::load(&path).unwrap();
    assert_eq!(back, trace);
    assert_eq!(back.frames.len(), 8);
    assert!(back.frames.iter().all(|f| f.layers.len() == 30));
    assert!(
        back.frames
            .iter()
            .all(|f| f.layers.iter().all(|l| l.heads.len() == 9))
    );
    assert_eq!(back.meta.model.n_layers, 30);
}
