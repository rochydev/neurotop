//! The Layers × neurons panel: MLP activity of every layer, two layers per text row.
//!
//! Each cell is an upper half block whose foreground is the even layer and whose background is
//! the odd layer below it, doubling the vertical resolution. The column on the right shows how
//! much each layer changed the residual stream.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::panel;
use crate::App;
use crate::draw::{resample_max, visible_window};
use crate::theme::{Colormap, palette};

/// `▸L16 `: selection marker, label, space.
const GUTTER: usize = 5;
/// ` ` + residual-change cell.
const DELTA: usize = 2;

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let block = panel(format!("Layers × neurons (MLP) · L{:02}", app.layer()));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let session = app.session();
    let Some((index, data)) = app
        .selected()
        .and_then(|i| session.frame(i).map(|f| (i, f)))
    else {
        frame.render_widget(
            Paragraph::new("waiting for the first token…").style(Style::new().fg(palette::DIM)),
            inner,
        );
        return;
    };
    let grid = session.heat_grid(index);
    let values = app.heat().values();
    let (rows, cols) = (grid.rows, grid.cols);
    let width = usize::from(inner.width).saturating_sub(GUTTER + DELTA);
    let row_values = |layer: usize| -> Option<Vec<f32>> {
        (layer < rows).then(|| {
            resample_max(
                values.get(layer * cols..(layer + 1) * cols).unwrap_or(&[]),
                width,
            )
        })
    };
    let delta_peak = data
        .layers
        .iter()
        .map(|l| l.resid_delta)
        .filter(|d| d.is_finite())
        .fold(f32::MIN_POSITIVE, f32::max);
    let delta = |layer: usize| {
        data.layers.get(layer).map(|l| {
            if l.resid_delta.is_finite() {
                l.resid_delta / delta_peak
            } else {
                1.0
            }
        })
    };
    let cmap = app.colormap();
    let pairs = rows.div_ceil(2);
    let lines: Vec<Line> = visible_window(pairs, usize::from(inner.height), app.layer() / 2)
        .map(|pair| {
            let (upper, lower) = (2 * pair, 2 * pair + 1);
            let selected = app.layer() == upper || app.layer() == lower;
            let (marker, label, label_style) = if selected {
                (
                    "▸",
                    app.layer(),
                    Style::new()
                        .fg(palette::ACCENT)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                (" ", upper, Style::new().fg(palette::DIM))
            };
            let mut spans = vec![
                Span::styled(marker, Style::new().fg(palette::ACCENT)),
                Span::styled(format!("L{label:02} "), label_style),
            ];
            let top = row_values(upper).unwrap_or_default();
            let bottom = row_values(lower);
            for (col, &v) in top.iter().enumerate() {
                let below = bottom.as_ref().map(|b| b[col]);
                spans.push(half_block(cmap, Some(v), below));
            }
            spans.push(Span::raw(" "));
            spans.push(half_block(cmap, delta(upper), delta(lower)));
            Line::from(spans)
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

/// `▀` showing `upper` in its top half and `lower` in its bottom half (terminal default if absent).
fn half_block(cmap: Colormap, upper: Option<f32>, lower: Option<f32>) -> Span<'static> {
    let color = |v: Option<f32>| v.map_or(Color::Reset, |v| cmap.sample(v));
    Span::styled("▀", Style::new().fg(color(upper)).bg(color(lower)))
}
