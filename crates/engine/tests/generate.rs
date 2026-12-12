//! Generation loop: context checks (offline) and end-to-end runs on a real model (ignored).

#![allow(
    clippy::unwrap_used,
    reason = "integration tests: panicking is the right way to fail"
)]

use std::ops::ControlFlow;

use neurotop_engine::generate::{
    Engine, GenerateRequest, GeneratedToken, StopReason, check_context,
};
use neurotop_engine::sampling::SamplingParams;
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
