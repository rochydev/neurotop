//! Format v1, kept so files recorded before format v2 still load.
//!
//! v1 differs from v2 in two places: a layer's lens was a bare candidate list (no rank of the
//! chosen token), and a head's top targets could include position 0 (no separate sink).
//! [`migrate`] converts a v1 trace into the current types.

use serde::Deserialize;

use crate::{
    AttnTarget, Candidate, FORMAT_VERSION, HeadFrame, LayerFrame, LayerLens, LensRank, Neuron,
    Timing, TokenFrame, TokenText, Trace, TraceMeta,
};

/// A v1 trace, as postcard encoded it.
#[derive(Deserialize)]
pub(crate) struct TraceV1 {
    meta: TraceMeta,
    frames: Vec<TokenFrameV1>,
}

#[derive(Deserialize)]
struct TokenFrameV1 {
    position: u32,
    token: TokenText,
    prob: f32,
    candidates: Vec<Candidate>,
    entropy_bits: f32,
    layers: Vec<LayerFrameV1>,
    timing: Timing,
}

#[derive(Deserialize)]
struct LayerFrameV1 {
    resid_norm: f32,
    resid_delta: f32,
    mlp_buckets: Vec<f32>,
    top_neurons: Vec<Neuron>,
    heads: Vec<HeadFrameV1>,
    lens: Option<Vec<Candidate>>,
}

#[derive(Deserialize)]
struct HeadFrameV1 {
    entropy_bits: f32,
    top: Vec<AttnTarget>,
}

/// Converts a v1 trace to the current format.
///
/// - The chosen token's lens rank is known only when it was among the stored candidates.
/// - A head's sink is its stored weight on position 0, or 0 when position 0 was not stored.
pub(crate) fn migrate(old: TraceV1) -> Trace {
    let mut meta = old.meta;
    meta.format_version = FORMAT_VERSION;
    Trace {
        meta,
        frames: old.frames.into_iter().map(migrate_frame).collect(),
    }
}

fn migrate_frame(old: TokenFrameV1) -> TokenFrame {
    let chosen_id = old.token.id;
    TokenFrame {
        position: old.position,
        token: old.token,
        prob: old.prob,
        candidates: old.candidates,
        entropy_bits: old.entropy_bits,
        layers: old
            .layers
            .into_iter()
            .map(|layer| migrate_layer(layer, chosen_id))
            .collect(),
        timing: old.timing,
    }
}

fn migrate_layer(old: LayerFrameV1, chosen_id: u32) -> LayerFrame {
    LayerFrame {
        resid_norm: old.resid_norm,
        resid_delta: old.resid_delta,
        mlp_buckets: old.mlp_buckets,
        top_neurons: old.top_neurons,
        heads: old.heads.into_iter().map(migrate_head).collect(),
        lens: old.lens.map(|top| {
            let chosen = (1u32..)
                .zip(&top)
                .find(|(_, c)| c.id == chosen_id)
                .map(|(rank, c)| LensRank { rank, prob: c.prob });
            LayerLens { top, chosen }
        }),
    }
}

fn migrate_head(old: HeadFrameV1) -> HeadFrame {
    let (first, top): (Vec<AttnTarget>, Vec<AttnTarget>) =
        old.top.into_iter().partition(|t| t.position == 0);
    HeadFrame {
        entropy_bits: old.entropy_bits,
        sink: first.first().map_or(0.0, |t| t.weight),
        top,
    }
}
