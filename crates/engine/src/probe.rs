//! Probes: hooks that observe the model's internals during a forward pass.
//!
//! The vendored Llama calls a [`Probe`] at four points of every block. Each call site is guarded
//! by `if P::ENABLED`, a constant, so with [`NoProbe`] the compiler removes the calls and the
//! tensor slicing that feeds them: probing costs nothing when it is off.
//!
//! Every tensor handed to a probe belongs to the **last sequence position** of batch 0 (the
//! token being predicted) and is a *view* into the model's full `(seq, …)` activation buffer.
//! A probe that keeps tensors must copy them (as [`Recorder`] does): holding a view keeps the
//! whole buffer alive, which for a long prompt means every layer's `seq × kv_len` attention.

use candle_core::{Result, Tensor};

/// Receives intermediate activations from [`crate::model::llama::Llama::forward_probed`].
pub trait Probe {
    /// When false, the model skips every probe call and the tensor slicing that feeds it.
    const ENABLED: bool;

    /// Residual stream entering block `layer`, shape `(hidden,)`.
    fn layer_input(&mut self, layer: usize, resid: &Tensor) -> Result<()>;
    /// MLP activation `silu(gate) * up` of block `layer` (before `down_proj`), shape
    /// `(intermediate,)`.
    fn mlp_activation(&mut self, layer: usize, act: &Tensor) -> Result<()>;
    /// Post-softmax attention weights of block `layer`, shape `(n_heads, kv_len)`, `F32`.
    fn attention(&mut self, layer: usize, weights: &Tensor) -> Result<()>;
    /// Residual stream leaving block `layer`, shape `(hidden,)`.
    fn layer_output(&mut self, layer: usize, resid: &Tensor) -> Result<()>;
}

/// The probe that records nothing; the model compiles to the plain forward pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoProbe;

impl Probe for NoProbe {
    const ENABLED: bool = false;

    fn layer_input(&mut self, _: usize, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn mlp_activation(&mut self, _: usize, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn attention(&mut self, _: usize, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn layer_output(&mut self, _: usize, _: &Tensor) -> Result<()> {
        Ok(())
    }
}

/// Keeps every probed tensor of one forward pass, indexed by layer.
///
/// Tensors are copied into compact, device-side storage of exactly their own size (no host
/// transfer), so memory stays proportional to the number of layers, not to the prompt length.
///
/// Call [`Recorder::clear`] before each forward pass; recording a layer out of order (e.g. a
/// second pass without clearing) is an error rather than a silent mix of two tokens.
#[derive(Debug, Clone, Default)]
pub struct Recorder {
    /// Residual stream entering each block.
    pub layer_in: Vec<Tensor>,
    /// MLP activation of each block.
    pub mlp: Vec<Tensor>,
    /// Attention weights of each block.
    pub attn: Vec<Tensor>,
    /// Residual stream leaving each block.
    pub layer_out: Vec<Tensor>,
}

impl Recorder {
    /// An empty recorder for a model with `n_layers` blocks.
    #[must_use]
    pub fn new(n_layers: usize) -> Self {
        Self {
            layer_in: Vec::with_capacity(n_layers),
            mlp: Vec::with_capacity(n_layers),
            attn: Vec::with_capacity(n_layers),
            layer_out: Vec::with_capacity(n_layers),
        }
    }

    /// Forgets the previous forward pass, keeping the allocations.
    pub fn clear(&mut self) {
        self.layer_in.clear();
        self.mlp.clear();
        self.attn.clear();
        self.layer_out.clear();
    }
}

fn record(slot: &mut Vec<Tensor>, what: &str, layer: usize, tensor: &Tensor) -> Result<()> {
    if layer != slot.len() {
        return Err(candle_core::Error::Msg(format!(
            "recorder: got {what} of layer {layer} but expected layer {}; call `clear` before \
             each forward pass",
            slot.len()
        )));
    }
    // `force_contiguous` allocates exactly this view's elements; `clone` would share and `copy`
    // would duplicate the whole underlying buffer.
    slot.push(tensor.force_contiguous()?);
    Ok(())
}

impl Probe for Recorder {
    const ENABLED: bool = true;

    fn layer_input(&mut self, layer: usize, resid: &Tensor) -> Result<()> {
        record(&mut self.layer_in, "layer input", layer, resid)
    }
    fn mlp_activation(&mut self, layer: usize, act: &Tensor) -> Result<()> {
        record(&mut self.mlp, "MLP activation", layer, act)
    }
    fn attention(&mut self, layer: usize, weights: &Tensor) -> Result<()> {
        record(&mut self.attn, "attention", layer, weights)
    }
    fn layer_output(&mut self, layer: usize, resid: &Tensor) -> Result<()> {
        record(&mut self.layer_out, "layer output", layer, resid)
    }
}
