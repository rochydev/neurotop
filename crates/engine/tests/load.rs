//! Loading a model from disk with progress reporting (offline: the tiny model is written to a
//! temporary directory).

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};

use neurotop_engine::generate::{Engine, GenerateRequest, StopReason};
use neurotop_engine::sampling::SamplingParams;
use neurotop_engine::{DeviceKind, LoadProgress};

#[test]
fn local_load_reports_resolving_then_loading_weights() {
    let dir = tempfile::tempdir().unwrap();
    neurotop_engine::testing::write_tiny_model(dir.path()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let engine =
        Engine::load_with_progress(dir.path().to_str().unwrap(), DeviceKind::Cpu, move |p| {
            sink.lock().unwrap().push(p);
        })
        .unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        [LoadProgress::Resolving, LoadProgress::LoadingWeights]
    );

    let request = GenerateRequest {
        prompt: "t3 t14".to_owned(),
        raw: true,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 1,
        },
        max_tokens: 3,
        probes: None,
    };
    let mut count = 0;
    let summary = engine
        .generate(&request, |_| {
            count += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!((count, summary.stop), (3, StopReason::MaxTokens));
}
