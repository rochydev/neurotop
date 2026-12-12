//! A trace being played: which frames are visible yet, and lookups the panels need.

use neurotop_trace::{Timing, TokenFrame, Trace, TraceMeta};

/// Most layers a session keeps per frame. Real models have tens; the cap bounds the memory and
/// per-frame work a crafted trace can demand (an allocation failure aborts without restoring the
/// terminal).
pub const MAX_LAYERS: usize = 256;
/// Most MLP buckets kept per layer (traces record 128 by default).
pub const MAX_BUCKETS: usize = 1024;
/// Most entries kept in every other per-frame list: candidates, neurons, heads, lens, targets.
pub const MAX_LIST: usize = 256;

/// A trace whose frames become visible over time (replay now, live generation later).
///
/// All frames stay in memory so the user can travel back to any token of the session.
#[derive(Debug, Clone)]
pub struct Session {
    trace: Trace,
    revealed: usize,
    /// Per layer, the largest finite |MLP bucket| among the revealed frames.
    layer_max: Vec<f32>,
    /// The prompt as the Output panel shows it, computed once from the metadata.
    prompt_pieces: Vec<PromptPiece>,
}

/// A piece of the prompt as the Output panel shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptPiece {
    /// Sequence position of the prompt token this text belongs to; `None` for text that is
    /// not one token (the gap after a templated prompt, or a prompt that could not be matched).
    pub position: Option<u32>,
    /// The text.
    pub text: String,
}

/// MLP activations of one frame as a layers × buckets grid of values in `[0, 1]`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeatGrid {
    /// Number of layers.
    pub rows: usize,
    /// Buckets of the widest layer; shorter layers are padded with 0.
    pub cols: usize,
    /// Row-major values: |bucket| divided by [`Session::layer_scale`] of its layer.
    pub values: Vec<f32>,
}

impl Session {
    /// A session where no frame is visible yet.
    #[must_use]
    pub fn new(mut trace: Trace) -> Self {
        trace.frames.iter_mut().for_each(cap_shapes);
        let prompt_pieces = prompt_pieces(&trace.meta);
        Self {
            trace,
            revealed: 0,
            layer_max: Vec::new(),
            prompt_pieces,
        }
    }

    /// An empty session for a live generation: frames arrive with [`Session::push`].
    #[must_use]
    pub fn live(meta: TraceMeta) -> Self {
        Self::new(Trace {
            meta,
            frames: Vec::new(),
        })
    }

    /// Appends a newly generated frame (capped like every other) and shows it at once.
    pub fn push(&mut self, mut frame: TokenFrame) {
        cap_shapes(&mut frame);
        self.trace.frames.push(frame);
        self.reveal(self.total());
    }

    /// The trace played or recorded so far.
    #[must_use]
    pub fn into_trace(self) -> Trace {
        self.trace
    }

    /// A session where every frame is visible.
    #[must_use]
    pub fn fully_revealed(trace: Trace) -> Self {
        let mut session = Self::new(trace);
        session.reveal(session.total());
        session
    }

    /// Recording metadata.
    #[must_use]
    pub fn meta(&self) -> &TraceMeta {
        &self.trace.meta
    }

    /// Frames in the trace, visible or not.
    #[must_use]
    pub fn total(&self) -> usize {
        self.trace.frames.len()
    }

    /// Frames visible so far.
    #[must_use]
    pub fn revealed(&self) -> usize {
        self.revealed
    }

    /// Makes the first `count` frames visible (capped at [`Self::total`]; never hides frames).
    pub fn reveal(&mut self, count: usize) {
        let target = count.min(self.total());
        for frame in self
            .trace
            .frames
            .get(self.revealed..target)
            .unwrap_or_default()
        {
            for (layer, frame_layer) in frame.layers.iter().enumerate() {
                let peak = frame_layer
                    .mlp_buckets
                    .iter()
                    .map(|v| v.abs())
                    .filter(|v| v.is_finite())
                    .fold(0.0_f32, f32::max);
                if self.layer_max.len() <= layer {
                    self.layer_max.resize(layer + 1, 0.0);
                }
                self.layer_max[layer] = self.layer_max[layer].max(peak);
            }
        }
        self.revealed = self.revealed.max(target);
    }

    /// Recorded timing of the next frame to reveal, if any is left.
    #[must_use]
    pub fn next_timing(&self) -> Option<&Timing> {
        self.trace.frames.get(self.revealed).map(|f| &f.timing)
    }

    /// Frame `index` if it is visible.
    #[must_use]
    pub fn frame(&self, index: usize) -> Option<&TokenFrame> {
        self.trace.frames[..self.revealed].get(index)
    }

    /// Number of prompt tokens; frame `i` generated the token at position `prompt_len + i`.
    #[must_use]
    pub fn prompt_len(&self) -> usize {
        self.trace.meta.prompt_tokens.len()
    }

    /// Layers per frame: the most any frame has, or the model's count if frames have none.
    #[must_use]
    pub fn n_layers(&self) -> usize {
        let recorded = self.trace.frames.iter().map(|f| f.layers.len()).max();
        match recorded {
            Some(n) if n > 0 => n,
            _ => usize::from(self.trace.meta.model.n_layers).min(MAX_LAYERS),
        }
    }

    /// The prompt as the Output panel shows it, token by token so attention can be drawn on it.
    ///
    /// A raw prompt (its tokens spell `meta.prompt`) gives one piece per token. A chat-templated
    /// prompt gives only the tokens that overlap the user's text, cut to that text (the last
    /// place it appears whole tokens, else the last place at all), then an untagged blank line. When the user's text cannot be found in
    /// the tokens (e.g. a token decodes to part of a character), the prompt is one untagged
    /// piece followed by the blank line.
    #[must_use]
    pub fn prompt_pieces(&self) -> &[PromptPiece] {
        &self.prompt_pieces
    }

    /// Text of the token at `position` (prompt or visible generated token).
    #[must_use]
    pub fn token_text(&self, position: u32) -> Option<&str> {
        let position = usize::try_from(position).ok()?;
        match position.checked_sub(self.prompt_len()) {
            None => self
                .trace
                .meta
                .prompt_tokens
                .get(position)
                .map(|t| t.text.as_str()),
            Some(index) => self.frame(index).map(|f| f.token.text.as_str()),
        }
    }

    /// Divisor that maps a layer's MLP buckets to `[0, 1]`: its running maximum over the visible
    /// frames, so colours are comparable across tokens and stay put while playing. Never 0.
    #[must_use]
    pub fn layer_scale(&self, layer: usize) -> f32 {
        self.layer_max
            .get(layer)
            .copied()
            .unwrap_or(0.0)
            .max(f32::MIN_POSITIVE)
    }

    /// The normalised MLP grid of frame `index`; empty if that frame is not visible.
    #[must_use]
    pub fn heat_grid(&self, index: usize) -> HeatGrid {
        let Some(frame) = self.frame(index) else {
            return HeatGrid::default();
        };
        let rows = frame.layers.len();
        let cols = frame
            .layers
            .iter()
            .map(|l| l.mlp_buckets.len())
            .max()
            .unwrap_or(0);
        let mut values = vec![0.0; rows * cols];
        for (layer, frame_layer) in frame.layers.iter().enumerate() {
            let scale = self.layer_scale(layer);
            for (col, v) in frame_layer.mlp_buckets.iter().enumerate() {
                let normalised = v.abs() / scale;
                values[layer * cols + col] = if normalised.is_nan() {
                    0.0
                } else {
                    normalised.min(1.0)
                };
            }
        }
        HeatGrid { rows, cols, values }
    }
}

/// The first layer whose logit-lens top-1 prediction is the token finally chosen: where the
/// prediction "crystallises". `None` without a logit lens or if no layer predicts it first.
#[must_use]
pub fn crystallization_layer(frame: &TokenFrame) -> Option<usize> {
    frame.layers.iter().position(|layer| {
        layer
            .lens
            .as_ref()
            .and_then(|lens| lens.top.first())
            .is_some_and(|top| top.id == frame.token.id)
    })
}

/// Truncates every list of `frame` to the session caps.
fn cap_shapes(frame: &mut TokenFrame) {
    frame.candidates.truncate(MAX_LIST);
    frame.layers.truncate(MAX_LAYERS);
    for layer in &mut frame.layers {
        layer.mlp_buckets.truncate(MAX_BUCKETS);
        layer.top_neurons.truncate(MAX_LIST);
        layer.heads.truncate(MAX_LIST);
        for head in &mut layer.heads {
            head.top.truncate(MAX_LIST);
        }
        if let Some(lens) = &mut layer.lens {
            lens.top.truncate(MAX_LIST);
        }
    }
}

/// See [`Session::prompt_pieces`].
fn prompt_pieces(meta: &TraceMeta) -> Vec<PromptPiece> {
    let joined: String = meta.prompt_tokens.iter().map(|t| t.text.as_str()).collect();
    let positioned = |range: std::ops::Range<usize>| {
        let mut pieces = Vec::new();
        let mut start = 0;
        for (position, token) in (0u32..).zip(&meta.prompt_tokens) {
            let end = start + token.text.len();
            let (from, to) = (start.max(range.start), end.min(range.end));
            if from < to {
                pieces.push(PromptPiece {
                    position: Some(position),
                    text: joined[from..to].to_owned(),
                });
            }
            start = end;
        }
        pieces
    };
    if joined == meta.prompt {
        return positioned(0..joined.len());
    }
    let gap = PromptPiece {
        position: None,
        text: "\n\n".to_owned(),
    };
    // Token boundaries, as byte offsets into `joined`.
    let mut boundaries = vec![0];
    boundaries.extend(meta.prompt_tokens.iter().scan(0, |end, t| {
        *end += t.text.len();
        Some(*end)
    }));
    let whole = joined
        .rmatch_indices(meta.prompt.as_str())
        .map(|(at, _)| at)
        .find(|&at| {
            boundaries.binary_search(&at).is_ok()
                && boundaries.binary_search(&(at + meta.prompt.len())).is_ok()
        });
    match whole.or_else(|| joined.rfind(meta.prompt.as_str())) {
        Some(at) => {
            let mut pieces = positioned(at..at + meta.prompt.len());
            pieces.push(gap);
            pieces
        }
        None => vec![PromptPiece {
            position: None,
            text: format!("{}\n\n", meta.prompt),
        }],
    }
}

#[cfg(test)]
mod tests {
    use neurotop_trace::sample_trace;
    use neurotop_trace::{Candidate, LayerLens, TokenFrame, Trace};

    use super::*;

    fn with_prompt(tokens: &[&str], prompt: &str) -> Session {
        let mut trace = sample_trace(0, 3);
        trace.meta.prompt = prompt.to_owned();
        trace.meta.prompt_tokens = tokens
            .iter()
            .zip(0..)
            .map(|(text, id)| neurotop_trace::TokenText {
                id,
                text: (*text).to_owned(),
            })
            .collect();
        Session::new(trace)
    }

    fn piece(position: Option<u32>, text: &str) -> PromptPiece {
        PromptPiece {
            position,
            text: text.to_owned(),
        }
    }

    #[test]
    fn raw_prompt_gives_one_piece_per_token() {
        let s = with_prompt(&["The", " capital", " of"], "The capital of");
        assert_eq!(
            s.prompt_pieces(),
            [
                piece(Some(0), "The"),
                piece(Some(1), " capital"),
                piece(Some(2), " of")
            ]
        );
    }

    #[test]
    fn templated_prompt_shows_only_the_user_text_with_positions() {
        let tokens = [
            "<|im_start|>",
            "user",
            "\n",
            "Hi",
            " there",
            "<|im_end|>",
            "\n",
            "<|im_start|>",
            "assistant",
            "\n",
        ];
        assert_eq!(
            with_prompt(&tokens, "Hi there").prompt_pieces(),
            [
                piece(Some(3), "Hi"),
                piece(Some(4), " there"),
                piece(None, "\n\n")
            ]
        );
    }

    const CHATML: [&str; 11] = [
        "<|im_start|>",
        "user",
        "\n",
        "is",
        "<|im_end|>",
        "\n",
        "<|im_start|>",
        "assistant",
        "\n",
        "",
        "",
    ];

    #[test]
    fn short_prompt_matches_the_users_token_not_the_template() {
        // "is" also hides inside "assistant", after the user's text.
        assert_eq!(
            with_prompt(&CHATML, "is").prompt_pieces(),
            [piece(Some(3), "is"), piece(None, "\n\n")]
        );
        assert_eq!(
            with_prompt(&CHATML, "user").prompt_pieces(),
            [piece(Some(1), "user"), piece(None, "\n\n")]
        );
    }

    #[test]
    fn token_straddling_the_end_of_the_prompt_is_cut() {
        let s = with_prompt(&["<s>", "user", "\n", "Hi!\n", "</s>"], "Hi");
        assert_eq!(
            s.prompt_pieces(),
            [piece(Some(3), "Hi"), piece(None, "\n\n")]
        );
    }

    #[test]
    fn straddling_and_missing_prompts_degrade_gracefully() {
        let straddling = with_prompt(&["<s>", "user", "\nHi", "</s>"], "Hi");
        assert_eq!(
            straddling.prompt_pieces(),
            [piece(Some(2), "Hi"), piece(None, "\n\n")]
        );
        let missing = with_prompt(&["<s>", "H�", "</s>"], "Hé");
        assert_eq!(missing.prompt_pieces(), [piece(None, "Hé\n\n")]);
        assert_eq!(with_prompt(&[], "").prompt_pieces(), []);
    }

    #[test]
    fn oversized_shapes_are_capped_when_the_session_opens() {
        let mut trace = sample_trace(2, 3);
        let mut wide = trace.frames[0].layers[0].clone();
        wide.mlp_buckets = vec![1.0; MAX_BUCKETS + 500];
        wide.top_neurons = vec![wide.top_neurons[0]; MAX_LIST + 1];
        trace.frames[0].layers = vec![wide; MAX_LAYERS + 300];
        trace.frames[0].candidates = vec![trace.frames[0].candidates[0].clone(); MAX_LIST + 1];
        let s = Session::fully_revealed(trace);
        let grid = s.heat_grid(0);
        assert_eq!((grid.rows, grid.cols), (MAX_LAYERS, MAX_BUCKETS));
        assert_eq!(s.n_layers(), MAX_LAYERS);
        let frame = s.frame(0).unwrap();
        assert_eq!(frame.candidates.len(), MAX_LIST);
        assert_eq!(frame.layers[0].top_neurons.len(), MAX_LIST);

        let mut empty = sample_trace(0, 3);
        empty.meta.model.n_layers = u16::MAX;
        assert_eq!(Session::new(empty).n_layers(), MAX_LAYERS);
    }

    #[test]
    fn pushed_frames_are_capped_and_revealed() {
        let trace = sample_trace(1, 3);
        let mut s = Session::live(trace.meta.clone());
        assert_eq!((s.total(), s.revealed()), (0, 0));
        let mut frame = trace.frames[0].clone();
        frame.layers = vec![frame.layers[0].clone(); MAX_LAYERS + 300];
        s.push(frame);
        assert_eq!((s.total(), s.revealed(), s.n_layers()), (1, 1, MAX_LAYERS));
        assert!(s.frame(0).is_some());
    }

    #[test]
    fn into_trace_keeps_meta_and_frames() {
        let trace = sample_trace(2, 3);
        let mut s = Session::live(trace.meta.clone());
        for frame in trace.frames.clone() {
            s.push(frame);
        }
        assert_eq!(s.into_trace(), trace);
    }

    #[test]
    fn reveal_caps_at_total_and_hides_unrevealed_frames() {
        let mut s = Session::new(sample_trace(4, 2));
        assert_eq!((s.revealed(), s.total()), (0, 4));
        assert!(s.frame(0).is_none());
        s.reveal(10);
        assert_eq!(s.revealed(), 4);
        assert!(s.frame(3).is_some() && s.frame(4).is_none());
    }

    #[test]
    fn token_text_spans_prompt_and_generated_positions() {
        let s = Session::fully_revealed(sample_trace(3, 2));
        let p = u32::try_from(s.prompt_len()).unwrap();
        assert_eq!(
            s.token_text(0),
            Some(s.meta().prompt_tokens[0].text.as_str())
        );
        assert_eq!(
            s.token_text(p + 1),
            Some(s.frame(1).unwrap().token.text.as_str())
        );
        assert_eq!(s.token_text(p + 3), None);
    }

    #[test]
    fn unrevealed_positions_have_no_text() {
        let mut s = Session::new(sample_trace(3, 2));
        s.reveal(1);
        let p = u32::try_from(s.prompt_len()).unwrap();
        assert!(s.token_text(p).is_some());
        assert_eq!(s.token_text(p + 1), None);
    }

    #[test]
    fn layer_scale_is_a_positive_running_max() {
        let mut s = Session::new(sample_trace(4, 2));
        s.reveal(1);
        let first = s.layer_scale(0);
        s.reveal(4);
        assert!(first > 0.0 && s.layer_scale(0) >= first);
        assert!(s.layer_scale(99) > 0.0);
    }

    fn two_layer_trace(buckets: [&[f32]; 2]) -> Trace {
        let mut trace = sample_trace(1, 2);
        for (layer, values) in trace.frames[0].layers.iter_mut().zip(buckets) {
            layer.mlp_buckets = values.to_vec();
        }
        trace
    }

    #[test]
    fn heat_grid_is_normalised_and_padded() {
        let s = Session::fully_revealed(two_layer_trace([&[2.0, -4.0], &[1.0]]));
        let grid = s.heat_grid(0);
        assert_eq!((grid.rows, grid.cols), (2, 2));
        assert_eq!(grid.values, [0.5, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn heat_grid_maps_nan_to_zero_and_unrevealed_to_empty() {
        let s = Session::fully_revealed(two_layer_trace([&[f32::NAN, 2.0], &[1.0, 1.0]]));
        assert_eq!(s.heat_grid(0).values, [0.0, 1.0, 1.0, 1.0]);
        let hidden = Session::new(sample_trace(2, 2)).heat_grid(0);
        assert_eq!((hidden.rows, hidden.cols, hidden.values.len()), (0, 0, 0));
    }

    #[test]
    fn n_layers_falls_back_to_metadata() {
        assert_eq!(Session::new(sample_trace(0, 3)).n_layers(), 3);
        assert_eq!(Session::fully_revealed(sample_trace(2, 3)).n_layers(), 3);
    }

    fn with_lens_top1(ids: &[u32], chosen: u32) -> TokenFrame {
        let mut frame = sample_trace(1, ids.len()).frames.remove(0);
        frame.token.id = chosen;
        for (layer, &id) in frame.layers.iter_mut().zip(ids) {
            layer.lens = Some(LayerLens {
                top: vec![Candidate {
                    id,
                    text: String::new(),
                    prob: 0.5,
                }],
                chosen: None,
            });
        }
        frame
    }

    #[test]
    fn crystallization_is_first_layer_whose_top1_is_the_chosen_token() {
        assert_eq!(
            crystallization_layer(&with_lens_top1(&[5, 9, 7, 9], 9)),
            Some(1)
        );
        assert_eq!(
            crystallization_layer(&with_lens_top1(&[5, 9, 7, 9], 3)),
            None
        );
        let mut no_lens = with_lens_top1(&[9, 9], 9);
        for layer in &mut no_lens.layers {
            layer.lens = None;
        }
        assert_eq!(crystallization_layer(&no_lens), None);
    }
}
