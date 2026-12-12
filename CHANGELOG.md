# Changelog

All notable changes to neurotop are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - unreleased

First release.

### Added

- `neurotop run`: load a Llama-architecture model (default SmolLM2-360M-Instruct) from the
  Hugging Face Hub or a local directory and watch it generate, live (`space` to pause) or one
  token at a time (`--step`, then `n`). Without `--prompt`, a prompt box opens while the model
  loads. `--plain` prints the text to stdout instead.
- Seven panels: Output coloured by confidence, Next-token candidates with entropy, a layers ×
  MLP-neurons heatmap, the logit lens with the layer where the prediction crystallizes,
  attention heads (with the first-token "sink" set apart), an entropy timeline, and a status
  bar.
- Travel through the session with ←/→, pick a layer with ↑/↓, a head with Tab, and open a
  layer's strongest neurons with Enter.
- `neurotop replay` and `neurotop demo` (a bundled trace: no model, no network).
- `--record` to `.ntrace` (a versioned binary format) and `neurotop export --json`.
- `neurotop bench`: tokens per second without probes, with probes, and with the logit lens.
- Three perceptual colormaps (`c`), a 256-colour fallback, a `?` help overlay, and a compact
  layout for small terminals.
- Optional `cuda` and `metal` features.
