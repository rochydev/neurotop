# neurotop-engine

The inference engine of [neurotop](https://github.com/RochyDev/neurotop), an "htop for the
neurons of an LLM".

It loads Llama-architecture models in safetensors (tested with SmolLM2-135M and -360M) from
the Hugging Face Hub or a local directory, and runs a copy of the candle-transformers Llama with probes:
per-layer residual stream, MLP activations, and attention weights. It reduces them on the
inference thread into `neurotop-trace` frames, logit lens included.

Probes cost nothing when off: the forward pass is generic over a `Probe` with a `const ENABLED`.
Tests check the vendored model against upstream candle-transformers.

Features: `cuda`, `metal`.

The vendored Llama comes from [candle](https://github.com/huggingface/candle)
(MIT OR Apache-2.0); see the file header in `src/model/llama.rs`.

License: MIT OR Apache-2.0.
