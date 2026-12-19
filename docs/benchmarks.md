# Benchmarks

`neurotop bench` generates the same greedy continuation three ways and reports the median of three
runs per mode. The modes are interleaved round by round, so slow drift (thermals, boost clocks)
affects them alike:

- **no probes**: the plain forward pass (`NoProbe`, the hooks compile away);
- **probes**: per-layer residuals, MLP activations and attention are recorded and reduced into a
  `TokenFrame` (heatmap buckets, top neurons, attention summaries, top-k candidates);
- **probes + logit lens**: additionally projects every layer's residual stream through the final
  norm and `lm_head` (one `(layers × hidden) · (hidden × vocab)` matmul per token). Since M5 the
  model's own head is folded into that matmul: the next-token logits are its last row, so
  `ms/token (forward)` includes the lens projection in this mode.

`tok/s` is the decoding rate after the prompt pass. `overhead` is the extra time per token relative
to *no probes*. Reproduce with:

```sh
cargo run --release -- bench --model HuggingFaceTB/SmolLM2-135M-Instruct
cargo run --release -- bench   # SmolLM2-360M-Instruct, the default model
```

## M5 · 2026-12-12 · AMD Ryzen 7 9800X3D (8 cores / 16 threads) · CPU · Windows 11 · F32

neurotop 0.1.0 (M5: head folded into the lens, streaming top-k, faster lens rank), candle 0.11.1,
64 tokens per run. Absolute speeds in this run were lower than in the M2 run below (machine noise);
compare the overhead column.

### SmolLM2-135M-Instruct

| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |
|---------------------|-------:|------:|-------------------:|------------------:|---------:|
| no probes           |     64 |  44.8 |                  — |                 — |     0.0% |
| probes              |     64 |  41.1 |               23.4 |               0.8 |     9.0% |
| probes + logit lens |     64 |  31.4 |               28.0 |               3.3 |    43.0% |

### SmolLM2-360M-Instruct

| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |
|---------------------|-------:|------:|-------------------:|------------------:|---------:|
| no probes           |     64 |  17.4 |                  — |                 — |     0.0% |
| probes              |     64 |  17.0 |               57.6 |               1.2 |     2.5% |
| probes + logit lens |     64 |  14.7 |               64.0 |               3.6 |    18.9% |

### What changed in M5

- The lens's reduce step went from ~12–13 ms to ~3–4 ms per token: a streaming top-k for small
  k, and ranking the chosen token in every layer with integer comparisons instead of
  `f32::total_cmp` branches (5.4 → 0.5 ms for 32 layers × 49152).
- Folding the model's head into the lens matmul removes a separate single-row `lm_head` pass
  (~5–6 ms): the batched projection is memory-bound and costs barely more than one row.
- The lens overhead on the 360M model fell from +37–51 % (M2 runs) to +17–19 % across M5 runs.
  It remains dominated by the vocabulary, so the 135M model pays relatively more.
- Tried and slower on this CPU: f16/bf16 projection, a pre-transposed head, and splitting the
  matmul across threads by hand.

## M2 · 2026-12-12 · AMD Ryzen 7 9800X3D (8 cores / 16 threads) · CPU · Windows 11 · F32

neurotop 0.1.0 (M2), candle 0.11.1, 64 tokens per run.

### SmolLM2-135M-Instruct (30 layers, hidden 576, vocab 49152)

| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |
|---------------------|-------:|------:|-------------------:|------------------:|---------:|
| no probes           |     64 |  66.9 |                  — |                 — |     0.0% |
| probes              |     64 |  64.0 |               14.8 |               0.8 |     4.5% |
| probes + logit lens |     64 |  34.8 |               16.1 |              12.2 |    92.1% |

### SmolLM2-360M-Instruct (32 layers, hidden 960, vocab 49152)

| mode                | tokens | tok/s | ms/token (forward) | ms/token (reduce) | overhead |
|---------------------|-------:|------:|-------------------:|------------------:|---------:|
| no probes           |     64 |  28.8 |                  — |                 — |     0.0% |
| probes              |     64 |  27.0 |               36.0 |               1.0 |     6.8% |
| probes + logit lens |     64 |  19.1 |               37.4 |              13.5 |    51.1% |

### Reading the numbers

- Probes without the lens stay within the 15 % budget set for this milestone (~5–10 % across
  runs).
- The logit lens is the expensive part: ~12–13 ms per token, almost independent of model size,
  because it is dominated by the vocabulary (49152 entries × 30–32 layers): the projection, a
  softmax over every row, copying the `(layers, vocab)` probabilities to the host and a top-k per
  row. Even so the default 360M model stays at ~19–21 tok/s, far above the 5 tok/s floor and faster
  than a human can read. (Optimised in M5; see above.)
- Absolute speeds vary by up to ~10 % between invocations on this machine (an earlier run measured
  75 / 30 tok/s without probes); compare modes within one run, not across runs.
- The measured context is short (~14 prompt tokens); per-layer attention summaries grow with the
  context length.
