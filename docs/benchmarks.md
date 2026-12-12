# Benchmarks

`neurotop bench` generates the same greedy continuation three ways and reports the median of three
runs per mode:

- **no probes**: the plain forward pass (`NoProbe`, the hooks compile away);
- **probes**: per-layer residuals, MLP activations and attention are recorded and reduced into a
  `TokenFrame` (heatmap buckets, top neurons, attention summaries, top-k candidates);
- **probes + logit lens**: additionally projects every layer's residual stream through the final
  norm and `lm_head` (one `(layers × hidden) · (hidden × vocab)` matmul per token).

`tok/s` is the decoding rate after the prompt pass. `overhead` is the extra time per token relative
to *no probes*. Reproduce with:

```sh
cargo run --release -- bench --model HuggingFaceTB/SmolLM2-135M-Instruct
cargo run --release -- bench   # SmolLM2-360M-Instruct, the default model
```

## 2026-12-12 · AMD Ryzen 7 9800X3D (8 cores / 16 threads) · CPU · Windows 11 · F32

neurotop 0.1.0 (M2), candle 0.11.1, 64 tokens per run.

### SmolLM2-135M-Instruct (30 layers, hidden 576, vocab 49152)

| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |
|---------------------|-------:|------:|-------------------:|------------------:|---------:|
| no probes           |     64 |  75.3 |                  — |                 — |     0.0% |
| probes              |     64 |  68.3 |               13.8 |               0.8 |    10.3% |
| probes + logit lens |     64 |  37.8 |               14.7 |              11.6 |    99.2% |

### SmolLM2-360M-Instruct (32 layers, hidden 960, vocab 49152)

| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |
|---------------------|-------:|------:|-------------------:|------------------:|---------:|
| no probes           |     64 |  30.4 |                  — |                 — |     0.0% |
| probes              |     64 |  29.1 |               33.1 |               1.1 |     4.4% |
| probes + logit lens |     64 |  20.9 |               34.2 |              13.4 |    45.5% |

### Reading the numbers

- Probes without the lens stay within the 15 % budget set in the M0–M2 plan (4–10 %).
- The logit lens is the expensive part: ~12–13 ms per token, almost independent of model size,
  because it is dominated by the vocabulary (49152 entries × 30–32 layers): the projection, a
  softmax over every row, copying the `(layers, vocab)` probabilities to the host and a top-k per
  row. Even so the default 360M model stays at ~21 tok/s, far above the 5 tok/s floor and faster
  than a human can read. Optimising it (top-k on device, lens every k tokens or on a subset of
  layers) is planned for M5.
- No-probe runs are ~2–3 % noisy between invocations on this machine.
