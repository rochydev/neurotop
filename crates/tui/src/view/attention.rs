//! The Attention panel: where each head of the selected layer looks.
//!
//! Traces keep each head's weight on the first position (the "attention sink" most heads park
//! attention on) apart from its three strongest other targets. A head is drawn as a strip over
//! the previous positions (left = start of the prompt, right = the query token): the sink in
//! grey, the targets lit by weight, and below it the text of its strongest target. The head's
//! label is coloured by how focused it is. `Tab` selects a head, which the Output panel tints.

use neurotop_trace::{HeadFrame, TokenFrame};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use unicode_width::UnicodeWidthStr;

use super::layout::HEAD_CELL;
use super::{grid_columns, panel};
use crate::App;
use crate::text::{display_token, fit_width};
use crate::theme::palette;

/// Columns of a head cell before the strip: `H07 `.
const HEAD_LABEL: usize = 4;
/// Width of the top target's text under the strip.
const TARGET_TEXT: usize = 10;

/// One cell of a head's strip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripCell {
    /// Strongest weight in the cell, in `[0, 1]`.
    pub weight: f32,
    /// Whether that weight is the sink's (position 0).
    pub sink: bool,
}

/// A clean weight: clamped to `[0, 1]`, NaN counts as 0.
fn clean(weight: f32) -> f32 {
    if weight.is_nan() {
        0.0
    } else {
        weight.clamp(0.0, 1.0)
    }
}

/// The strongest weight that falls in each of `width` cells spanning positions
/// `0..query_position`. The sink sits in cell 0 unless a target there is stronger; targets at
/// or after the query position (impossible in a consistent trace) are ignored.
#[must_use]
pub fn strip_cells(head: &HeadFrame, query_position: u32, width: usize) -> Vec<StripCell> {
    let mut cells = vec![
        StripCell {
            weight: 0.0,
            sink: false,
        };
        width
    ];
    if query_position == 0 || width == 0 {
        return cells;
    }
    cells[0] = StripCell {
        weight: clean(head.sink),
        sink: true,
    };
    for target in head.top.iter().filter(|t| t.position < query_position) {
        let cell = u64::from(target.position) * width as u64 / u64::from(query_position);
        let weight = clean(target.weight);
        if let Some(slot) = usize::try_from(cell).ok().and_then(|c| cells.get_mut(c))
            && weight > slot.weight
        {
            *slot = StripCell {
                weight,
                sink: false,
            };
        }
    }
    cells
}

/// How focused a head is: 1 when all its attention is on one position, 0 when it is spread
/// evenly over all `query_position + 1` positions it can see. NaN counts as spread.
#[must_use]
pub fn head_focus(entropy_bits: f32, query_position: u32) -> f32 {
    if query_position == 0 {
        return 1.0;
    }
    let max_bits = (f64::from(query_position) + 1.0).log2();
    #[allow(clippy::cast_possible_truncation, reason = "a value in [0, 1]")]
    let focus = (1.0 - f64::from(entropy_bits) / max_bits) as f32;
    clean(focus)
}

/// Which of `n` heads get a cell when `capacity` cells fit, and how many are left out. When
/// they do not all fit, one cell goes to the "+N more heads" note, and a selected head beyond
/// the shown ones takes the last shown cell, so the selection is always visible.
#[must_use]
pub fn visible_heads(n: usize, capacity: usize, selected: Option<usize>) -> (Vec<usize>, usize) {
    if n <= capacity {
        return ((0..n).collect(), 0);
    }
    let room = capacity.saturating_sub(1);
    let mut shown: Vec<usize> = (0..room).collect();
    if let (Some(s), Some(last)) = (selected.filter(|&s| s >= room && s < n), shown.last_mut()) {
        *last = s;
    }
    (shown, n - room)
}

/// A weight as a percentage, clamped to 0–100 %, always 4 columns.
#[must_use]
pub fn percent(weight: f32) -> String {
    format!("{:>3.0}%", clean(weight) * 100.0)
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let session = app.session();
    let data = app.selected().and_then(|i| session.frame(i));
    let query = data
        .and_then(|f| f.position.checked_sub(1))
        .and_then(|p| session.token_text(p))
        .map(|text| format!(" · query “{}”", fit_width(&display_token(text), 16)))
        .unwrap_or_default();
    let selected = app.head();
    let head_title = selected.map(|h| format!(" · H{h:02}")).unwrap_or_default();
    let block = panel(format!(
        "Attention · L{:02}{head_title}{query}",
        app.layer()
    ));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let Some(data) = data else {
        return dim(frame, inner, "waiting for the first token…");
    };
    let heads = data
        .layers
        .get(app.layer())
        .map_or(&[][..], |l| l.heads.as_slice());
    if heads.is_empty() {
        return dim(frame, inner, "no attention recorded for this layer");
    }
    let columns = grid_columns(inner.width);
    let cell_width = (usize::from(inner.width) / columns).max(usize::from(HEAD_CELL));
    let capacity = columns * usize::from(inner.height / 2);
    let (shown, hidden) = visible_heads(heads.len(), capacity, selected);
    let mut lines = Vec::new();
    for row in shown.chunks(columns) {
        let mut strips = Vec::new();
        let mut texts = Vec::new();
        for &index in row {
            let (strip, text) = head_cell(
                app,
                data,
                index,
                &heads[index],
                cell_width,
                selected == Some(index),
            );
            strips.extend(strip);
            texts.extend(text);
        }
        lines.push(Line::from(strips));
        lines.push(Line::from(texts));
    }
    if hidden > 0 {
        let more = Span::styled(
            format!("+{hidden} more heads"),
            Style::new().fg(palette::DIM),
        );
        match lines.last_mut() {
            Some(last) if shown.len() % columns != 0 => last.spans.push(more),
            _ => lines.push(Line::from(more)),
        }
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

/// The two lines of one head's cell, each exactly `width` columns wide.
fn head_cell(
    app: &App,
    data: &TokenFrame,
    index: usize,
    head: &HeadFrame,
    width: usize,
    selected: bool,
) -> (Vec<Span<'static>>, Vec<Span<'static>>) {
    let strip_width = width.saturating_sub(HEAD_LABEL + 1);
    let focus = head_focus(head.entropy_bits, data.position.saturating_sub(1));
    let mut label = Style::new().fg(app.colormap().sample(0.25 + 0.75 * focus));
    if selected {
        label = label.add_modifier(Modifier::REVERSED | Modifier::BOLD);
    }
    let mut strip = vec![Span::styled(format!("H{index:02}"), label), Span::raw(" ")];
    for cell in strip_cells(head, data.position, strip_width) {
        strip.push(match cell {
            StripCell { weight, .. } if weight <= 0.0 => {
                Span::styled("·", Style::new().fg(palette::BORDER))
            }
            StripCell { weight, sink: true } => {
                Span::styled("█", Style::new().fg(sink_grey(weight)))
            }
            StripCell { weight, .. } => {
                Span::styled("█", Style::new().fg(app.colormap().sample(weight)))
            }
        });
    }
    strip.push(Span::raw(" ".repeat(width - HEAD_LABEL - strip_width)));

    let top = head
        .top
        .iter()
        .filter(|t| t.position > 0 && t.position < data.position)
        .max_by(|a, b| clean(a.weight).total_cmp(&clean(b.weight)));
    let (text, weight) = top.map_or(("·".to_owned(), String::new()), |t| {
        let text = app.session().token_text(t.position).unwrap_or("?");
        (
            fit_width(&display_token(text), TARGET_TEXT),
            percent(t.weight),
        )
    });
    let used = HEAD_LABEL + text.width() + 1 + weight.width();
    let text = vec![
        Span::raw(" ".repeat(HEAD_LABEL)),
        Span::styled(text, Style::new().fg(palette::TEXT)),
        Span::raw(" "),
        Span::styled(weight, Style::new().fg(palette::DIM)),
        Span::raw(" ".repeat(width.saturating_sub(used))),
    ];
    (strip, text)
}

/// The sink's grey: brighter for a heavier sink, never as bright as a lit target.
#[must_use]
pub(super) fn sink_grey(weight: f32) -> Color {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a value in 0x4a..=0x9a"
    )]
    let level = (f32::from(0x4a_u8) + clean(weight) * 80.0) as u8;
    Color::Rgb(level, level, level)
}

fn dim(frame: &mut Frame, area: Rect, message: &str) {
    frame.render_widget(
        Paragraph::new(message.to_owned())
            .style(Style::new().fg(palette::DIM))
            .wrap(Wrap { trim: true }),
        area,
    );
}

#[cfg(test)]
mod tests {
    use neurotop_trace::{AttnTarget, HeadFrame};

    use super::*;

    fn head(sink: f32, targets: &[(u32, f32)]) -> HeadFrame {
        HeadFrame {
            entropy_bits: 1.0,
            sink,
            top: targets
                .iter()
                .map(|&(position, weight)| AttnTarget { position, weight })
                .collect(),
        }
    }

    fn weights(cells: &[StripCell]) -> Vec<f32> {
        cells.iter().map(|c| c.weight).collect()
    }

    #[test]
    fn strip_cells_bin_targets_and_drop_future_positions() {
        let h = head(0.0, &[(9, 0.3), (12, 0.9), (4, 0.5)]);
        assert_eq!(weights(&strip_cells(&h, 10, 5)), [0.0, 0.0, 0.5, 0.0, 0.3]);
        assert!(strip_cells(&h, 0, 5).iter().all(|c| c.weight == 0.0));
        assert_eq!(strip_cells(&h, 10, 0), []);
    }

    #[test]
    fn strip_cells_keep_the_strongest_target_per_cell_and_clean_weights() {
        let h = head(0.0, &[(1, 0.7), (2, f32::NAN), (3, 4.0)]);
        assert_eq!(weights(&strip_cells(&h, 4, 2)), [0.7, 1.0]);
    }

    #[test]
    fn sink_fills_the_first_cell_unless_a_target_is_stronger() {
        let cells = strip_cells(&head(0.8, &[(7, 0.1)]), 10, 5);
        assert_eq!(
            cells[0],
            StripCell {
                weight: 0.8,
                sink: true
            }
        );
        assert_eq!(
            cells[3],
            StripCell {
                weight: 0.1,
                sink: false
            }
        );
        // Positions 0 and 1 share the first cell: the stronger target wins it.
        let cells = strip_cells(&head(0.3, &[(1, 0.6)]), 10, 5);
        assert_eq!(
            cells[0],
            StripCell {
                weight: 0.6,
                sink: false
            }
        );
        // Hostile sinks are cleaned like weights.
        assert_eq!(strip_cells(&head(f32::NAN, &[]), 10, 5)[0].weight, 0.0);
        assert_eq!(strip_cells(&head(9.0, &[]), 10, 5)[0].weight, 1.0);
    }

    #[test]
    fn head_focus_is_normalised_entropy() {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(head_focus(0.0, 9), 1.0));
        assert!(close(head_focus(10f32.log2(), 9), 0.0));
        assert!(close(head_focus(10f32.log2() / 2.0, 9), 0.5));
        assert!(close(head_focus(f32::NAN, 9), 0.0));
        assert!(close(head_focus(3.0, 0), 1.0));
        assert!(close(head_focus(99.0, 9), 0.0));
    }

    #[test]
    fn the_selected_head_is_always_among_the_visible_ones() {
        assert_eq!(visible_heads(5, 8, Some(4)), (vec![0, 1, 2, 3, 4], 0));
        assert_eq!(visible_heads(32, 18, None), ((0..17).collect(), 15));
        assert_eq!(visible_heads(32, 18, Some(3)), ((0..17).collect(), 15));
        let mut expected: Vec<usize> = (0..16).collect();
        expected.push(25);
        assert_eq!(visible_heads(32, 18, Some(25)), (expected, 15));
        assert_eq!(visible_heads(32, 1, Some(25)), (vec![], 32));
        assert_eq!(visible_heads(0, 8, None), (vec![], 0));
    }

    #[test]
    fn percentages_are_clamped() {
        assert_eq!(percent(0.731), " 73%");
        assert_eq!(percent(4.0), "100%");
        assert_eq!(percent(-1.0), "  0%");
        assert_eq!(percent(f32::NAN), "  0%");
    }
}
