# neurotop

**htop for the neurons of an LLM.**

![neurotop playing its bundled demo: text streams in while the heatmap, logit lens and attention panels change with every token](docs/demo.gif)

neurotop runs a small language model on your machine and shows what happens inside it while it
writes: which layers and neurons fire, what each layer would predict if it stopped there, where
every attention head looks, and how torn the model is between its candidates. No Python, no GPU
needed, no notebook: one binary in your terminal.

## Install

```sh
cargo install neurotop
```

That builds a CPU binary (Rust 1.95 or newer). For a GPU build:

```sh
cargo install neurotop --features cuda    # NVIDIA, needs the CUDA toolkit
cargo install neurotop --features metal   # Apple silicon
```

RTX 50-series cards (Blackwell, `sm_120`) need CUDA 12.8 or newer. The CPU is fast enough for the
small models neurotop is made for: SmolLM2-360M generates tens of tokens per second.

The latest development version:

```sh
cargo install --git https://github.com/RochyDev/neurotop neurotop
```

Prebuilt binaries for Linux (x86_64), Windows (x86_64) and macOS (Apple silicon) are attached to
each [release](https://github.com/RochyDev/neurotop/releases).

## Try it

```sh
neurotop demo
```

plays a recorded session that ships inside the binary: no download, no model, no network. Press
`?` for the keys and a one-line explanation of every panel.

## Usage

```sh
neurotop run
neurotop run --prompt "The capital of France is" --raw --temp 0
neurotop run --model HuggingFaceTB/SmolLM2-135M-Instruct --step
neurotop run --prompt "Write a haiku about rust" --record haiku.ntrace
neurotop replay haiku.ntrace --speed 2
neurotop demo
neurotop export haiku.ntrace --json haiku.json
neurotop bench --model HuggingFaceTB/SmolLM2-135M-Instruct
```

- **`run`** loads a model and watches it generate.
  - The default model is `HuggingFaceTB/SmolLM2-360M-Instruct`. `--model` takes any Llama-architecture model in safetensors, as a Hugging Face Hub id or a local directory. Tested with SmolLM2-135M and -360M.
  - The first run downloads the model into the Hugging Face cache, with a progress bar.
  - Without `--prompt`, a prompt box opens while the model loads.
  - Instruct models get their chat template automatically; `--raw` sends the prompt as is.
  - Sampling: `--temp` (0 is greedy), `--top-p`, `--seed`, `--max-tokens`.
  - `--no-logit-lens` skips the most expensive probe.
  - `--plain` prints the text to stdout instead of opening the interface. So does piping the output.
- **Modes.**
  - **Live** generates continuously; `space` pauses.
  - **Step** (`--step`, or `n` at any time) generates one token per press of `n`: good for explaining.
  - **Replay** plays a recorded `.ntrace`; `+`/`-` change the speed.
- **`--record file.ntrace`** saves the session, even when you quit early.
- **`demo`** plays the bundled trace; **`export`** converts a trace to JSON; **`bench`** measures the cost of the probes.
- **Live mode with a real model.** SmolLM2-360M answering on the CPU, then travelling back
  through its answer and picking attention heads:

  ![neurotop run: a question typed into the prompt box, the model's answer streaming in token by token, then the panels following the selected token and attention head](docs/live.gif)

- **Logs** go to a file, never to the terminal: `%LOCALAPPDATA%\neurotop` on Windows, `~/Library/Logs/neurotop` on macOS, `~/.local/state/neurotop` on Linux, or `--log-file`. `RUST_LOG=debug` for more. neurotop's own log is emptied when it passes 10 MiB; a file named with `--log-file` is never truncated.

## Keys

| key | does |
|---|---|
| `space` | pause or resume |
| `n` | one more token, then stay paused (step mode) |
| `←` `→` (`h` `l`) | travel to the previous or next token: every panel shows that moment |
| `home` `end` (`g` `G`) | first token; back to the newest one, following new tokens |
| `↑` `↓` (`k` `j`) | select a layer |
| `tab` `shift+tab` | select an attention head and light up what it reads |
| `enter` | the selected layer's strongest individual neurons |
| `+` `-` | replay faster or slower |
| `c` | next colormap: viridis, magma, inferno |
| `v` | switch view: every panel, or one big panel at a time |
| `?` | help |
| `esc` | close a popup; with none open, deselect the head |
| `q` `ctrl+c` | quit |

## What you are looking at

A language model reads the text so far and outputs a probability for every possible next token.
It does so in layers: each one reads a vector per token (the **residual stream**, the model's
running "thought"), adds its own contribution and passes it on. The panels show that process for
the selected token.

- **Output**: the text, each token coloured by how sure the model was of it. Select any token
  with `←`/`→`, and every other panel shows that moment.
- **Next token**: the candidates the model weighed and their probabilities. **Entropy** sums up
  the doubt: 0 bits means certain, 1 bit is a coin flip between two options, more is a crowd.
- **Layers × neurons**: one row per layer. Each column is a group of neurons in the layer's
  feed-forward block (the **MLP**). Brighter means they fired harder. The thin column on the right
  shows how much the layer changed the residual stream. Press `enter` for the layer's strongest
  individual neurons.
- **Logit lens**: what the model would say if it stopped at that layer: the layer's residual
  stream goes through the final layer's output head. Early layers predict noise; somewhere the
  final answer appears and then firms up. ★ marks the first layer that already picks the token
  that was chosen, and the % column shows that token's probability at every layer: the
  prediction *crystallizing*.
- **Attention**: for the selected layer, where each head looks among the earlier tokens. Many
  heads put spare attention on the very first token (an **attention sink**), shown in grey so the
  real targets stand out. `tab` selects a head and lights up what it reads in the Output panel.
- **Timeline**: the entropy of every token in the session. Peaks are the moments of doubt; jump
  to them with `←`/`→`.

## Screenshots

| | |
|---|---|
| ![The full dashboard: output coloured by confidence, next-token candidates, the MLP heatmap, the logit lens with its crystallization column, attention heads and the entropy timeline](docs/screenshots/01-dashboard.png) | ![Attention head H01 selected: the tokens it reads light up in the text, and the logit lens marks the layer where the prediction crystallizes](docs/screenshots/02-attention-head.png) |
| **The dashboard**, mid-replay of the bundled demo. | **An attention head** (`tab`) lights up the tokens it reads. |
| ![The strongest individual neurons of layer 16, as a bar chart over the heatmap](docs/screenshots/03-top-neurons.png) | ![The help overlay listing every key and a plain-language line per panel](docs/screenshots/06-help.png) |
| **Top neurons** of the selected layer (`enter`). | **Help** (`?`): every key, and what each panel means. |
| ![The dashboard in the magma colormap](docs/screenshots/04-magma.png) | ![The dashboard converted to the 256-colour palette](docs/screenshots/10-256-colours.png) |
| **Colormaps** (`c`): viridis, magma, inferno. | **256 colours** for terminals without truecolor. |
| ![The compact view on a small terminal, showing the logit lens as one big panel](docs/screenshots/08-compact-lens.png) | ![The prompt box, with the model already loaded](docs/screenshots/11-prompt-box.png) |
| **Compact view** on small terminals; `v` switches the big panel. | **The prompt box** opens while the model loads. |

## Architecture

```
┌──────────────────────────────┐     TokenFrame       ┌─────────────────────────────┐
│ inference thread             │  (per token, a few   │ UI loop (~60 fps while      │
│  engine: vendored Llama with │──── KB, over an ────▶│  anything moves)            │
│  probes → reduce → frame     │     mpsc channel)    │  tui: App → Action →        │
│                              │◀── run/pause/step ───│       update → view         │
└──────────────────────────────┘                      └─────────────────────────────┘

crates/
  trace/   TokenFrame, Trace, the .ntrace format  (serde + postcard, no heavy dependencies)
  engine/  model loading, Llama with probes, sampling, reduction to TokenFrame  (candle)
  tui/     ratatui interface; depends on trace only, so it is developed and tested on traces
  cli/     the neurotop binary: arguments, logging, wiring
```

- The model is [candle-transformers](https://github.com/huggingface/candle)' Llama, vendored so
  that it can hand each layer's residual stream, MLP activations and attention weights to a
  probe. Without a probe the hooks compile away. A test checks that its logits match the
  upstream implementation.
- Tensors never reach the UI. The inference thread reduces each token to a `TokenFrame`:
  top-k candidates, entropy, per-layer heatmap buckets, top neurons, attention summaries and the
  logit lens.
- The UI redraws independently of the model's speed and eases the heatmap between frames.

## Traces

`.ntrace` files are a versioned binary format: an 8-byte magic, a format version, then the
[postcard](https://docs.rs/postcard)-encoded trace. Older versions keep loading (version 1 traces
are converted on load). A trace from a newer neurotop is refused with a clear message.
`neurotop export file.ntrace --json out.json` writes the same data as JSON.

## Colours

neurotop uses 24-bit colour when the terminal supports it. Detection looks at `COLORTERM`,
`WT_SESSION`, `TERM_PROGRAM` and `TERM`; Windows terminals always get 24-bit. Otherwise every
frame is converted to the xterm 256-colour palette, keeping the colormaps ordered from dark to
bright. Inside tmux or screen it is always 256, because the variables inherited from the outer
terminal do not say whether the multiplexer passes 24-bit colour through. Force a choice with
`--color truecolor` (for example in tmux with `Tc` set) or `--color 256`.

`NO_COLOR` is not honoured: in neurotop colour is the data (the heatmap and the confidence of
each token), not decoration.

## Performance

On a Ryzen 7 9800X3D, on the CPU, the interface shows SmolLM2-360M generating about 15–19 tokens
per second (17–29 without any probes) and SmolLM2-135M about 31–35. Recording the panels costs
2–10 %; the logit lens costs about 20 % more on the 360M model and about 40 % on the 135M one,
because it scales with the vocabulary, not the model. `--no-logit-lens` skips it. See
[docs/benchmarks.md](docs/benchmarks.md) for the numbers and `neurotop bench` to measure your
machine.

## Development

```sh
cargo test --workspace                       # fast and offline
cargo test --workspace --release -- --ignored  # downloads SmolLM2-135M; checks against upstream candle
cargo clippy --workspace --all-targets -- -D warnings
```

- The interface is tested with snapshot tests ([insta](https://insta.rs)) that render the demo
  trace at several terminal sizes. After an intended change, review them with
  `cargo insta review`, or run the tests with `INSTA_UPDATE=always` and read the diff.
- The GIFs are generated with [VHS](https://github.com/charmbracelet/vhs): `cargo build --release`,
  then `vhs docs/demo.tape` (the bundled demo, no model needed) and `vhs docs/live.tape` (needs
  SmolLM2-360M-Instruct downloaded).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

The Llama implementation in `crates/engine/src/model/llama.rs` is adapted from
[candle-transformers](https://github.com/huggingface/candle) (MIT OR Apache-2.0, © the candle
authors). The viridis, magma and inferno colormaps are sampled from
[matplotlib](https://matplotlib.org)'s, released under CC0.
