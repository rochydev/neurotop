//! The Attention panel: where each head of the selected layer looks.
//!
//! Traces keep each head's three strongest targets. A head is drawn as a strip over the
//! previous positions (left = start of the prompt, right = the query token) with its targets
//! lit by weight, and the text of its strongest target below.

use neurotop_trace::{AttnTarget, HeadFrame, TokenFrame};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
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

/// The strongest weight that falls in each of `width` cells spanning positions
/// `0..query_position`. Targets at or after the query position (impossible in a consistent
/// trace) are ignored; weights are clamped to `[0, 1]` and NaN counts as 0.
#[must_use]
pub fn strip_cells(targets: &[AttnTarget], query_position: u32, width: usize) -> Vec<f32> {
    let mut cells = vec![0.0_f32; width];
    if query_position == 0 || width == 0 {
        return cells;
    }
    for target in targets.iter().filter(|t| t.position < query_position) {
        let cell = u64::from(target.position) * width as u64 / u64::from(query_position);
        let weight = if target.weight.is_nan() {
            0.0
        } else {
            target.weight.clamp(0.0, 1.0)
        };
        if let Some(slot) = usize::try_from(cell).ok().and_then(|c| cells.get_mut(c)) {
            *slot = slot.max(weight);
        }
    }
    cells
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let session = app.session();
    let data = app.selected().and_then(|i| session.frame(i));
    let query = data
        .and_then(|f| f.position.checked_sub(1))
        .and_then(|p| session.token_text(p))
        .map(|text| format!(" · query “{}”", fit_width(&display_token(text), 16)))
        .unwrap_or_default();
    let block = panel(format!("Attention · L{:02}{query}", app.layer()));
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
    let (shown, hidden) = if heads.len() > capacity {
        (
            capacity.saturating_sub(1),
            heads.len() - capacity.saturating_sub(1),
        )
    } else {
        (heads.len(), 0)
    };
    let mut lines = Vec::new();
    for row in heads[..shown].chunks(columns).enumerate() {
        let (row_index, row_heads) = row;
        let mut strips = Vec::new();
        let mut texts = Vec::new();
        for (col, head) in row_heads.iter().enumerate() {
            let index = row_index * columns + col;
            let (strip, text) = head_cell(app, data, index, &with_sink(head), cell_width);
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
            Some(last) if shown % columns != 0 => last.spans.push(more),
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
    targets: &[AttnTarget],
    width: usize,
) -> (Vec<Span<'static>>, Vec<Span<'static>>) {
    let strip_width = width.saturating_sub(HEAD_LABEL + 1);
    let mut strip = vec![Span::styled(
        format!("H{index:02} "),
        Style::new().fg(palette::TITLE),
    )];
    for weight in strip_cells(targets, data.position, strip_width) {
        strip.push(if weight > 0.0 {
            Span::styled("█", Style::new().fg(app.colormap().sample(weight)))
        } else {
            Span::styled("·", Style::new().fg(palette::BORDER))
        });
    }
    strip.push(Span::raw(" ".repeat(width - HEAD_LABEL - strip_width)));

    let top = targets
        .iter()
        .filter(|t| t.position < data.position)
        .max_by(|a, b| a.weight.total_cmp(&b.weight));
    let (label, weight) = top.map_or(("–".to_owned(), String::new()), |t| {
        let text = app.session().token_text(t.position).unwrap_or("?");
        (
            fit_width(&display_token(text), TARGET_TEXT),
            format!("{:>3.0}%", t.weight * 100.0),
        )
    });
    let used = HEAD_LABEL + label.width() + 1 + weight.width();
    let text = vec![
        Span::raw(" ".repeat(HEAD_LABEL)),
        Span::styled(label, Style::new().fg(palette::TEXT)),
        Span::raw(" "),
        Span::styled(weight, Style::new().fg(palette::DIM)),
        Span::raw(" ".repeat(width.saturating_sub(used))),
    ];
    (strip, text)
}

/// The head's targets with its sink weight as a target at position 0.
fn with_sink(head: &HeadFrame) -> Vec<AttnTarget> {
    let sink = (head.sink > 0.0).then_some(AttnTarget {
        position: 0,
        weight: head.sink,
    });
    sink.into_iter().chain(head.top.iter().copied()).collect()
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
    use neurotop_trace::AttnTarget;

    use super::*;

    #[test]
    fn strip_cells_bins_targets_and_drops_future_positions() {
        let t = [
            AttnTarget {
                position: 0,
                weight: 0.5,
            },
            AttnTarget {
                position: 9,
                weight: 0.3,
            },
            AttnTarget {
                position: 12,
                weight: 0.9,
            },
        ];
        assert_eq!(strip_cells(&t, 10, 5), [0.5, 0.0, 0.0, 0.0, 0.3]);
        assert!(strip_cells(&t, 0, 5).iter().all(|&w| w == 0.0));
        assert_eq!(strip_cells(&t, 10, 0), Vec::<f32>::new());
    }

    #[test]
    fn strip_cells_keep_the_strongest_target_per_cell_and_clean_weights() {
        let t = [
            AttnTarget {
                position: 0,
                weight: 0.2,
            },
            AttnTarget {
                position: 1,
                weight: 0.7,
            },
            AttnTarget {
                position: 2,
                weight: f32::NAN,
            },
            AttnTarget {
                position: 3,
                weight: 4.0,
            },
        ];
        assert_eq!(strip_cells(&t, 4, 2), [0.7, 1.0]);
    }
}
