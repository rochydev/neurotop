//! The layer detail popup: the selected layer's strongest individual neurons.

use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};

use super::panel;
use crate::App;
use crate::draw::bar;
use crate::theme::palette;

/// A neuron index, at most 7 columns: larger ones (only in a damaged trace) read `999999+`.
fn neuron_index(index: u32) -> String {
    if index > 999_999 {
        "999999+".to_owned()
    } else {
        index.to_string()
    }
}

/// An activation, at most 8 columns: `—` when not a number, scientific when large.
fn neuron_value(value: f32) -> String {
    if !value.is_finite() {
        "—".to_owned()
    } else if value.abs() >= 1.0e4 {
        format!("{value:+.1e}")
    } else {
        format!("{value:+.2}")
    }
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let popup = area.centered(Constraint::Percentage(60), Constraint::Percentage(60));
    let block = panel(format!("Layer {:02} · top neurons", app.layer()));
    let inner = block.inner(popup);
    frame.render_widget(Clear, popup);
    frame.render_widget(block, popup);
    let layer = app
        .selected()
        .and_then(|i| app.session().frame(i))
        .and_then(|f| f.layers.get(app.layer()));
    let Some(layer) = layer else {
        frame.render_widget(
            Paragraph::new("no data for this layer").style(Style::new().fg(palette::DIM)),
            inner,
        );
        return;
    };
    let mut lines = vec![
        Line::styled(
            format!(
                "residual norm {:.1} · change {:.1}",
                layer.resid_norm, layer.resid_delta
            ),
            Style::new().fg(palette::TITLE),
        ),
        Line::raw(""),
    ];
    let peak = layer
        .top_neurons
        .iter()
        .map(|n| n.value.abs())
        .filter(|v| v.is_finite())
        .fold(f32::MIN_POSITIVE, f32::max);
    // "#12345 " + bar + " +0.00"
    let bar_width = usize::from(inner.width).saturating_sub(7 + 8);
    for neuron in &layer.top_neurons {
        let fraction = neuron.value.abs() / peak;
        lines.push(Line::from(vec![
            Span::styled(
                format!("#{:>5} ", neuron_index(neuron.index)),
                Style::new().fg(palette::DIM),
            ),
            Span::styled(
                format!("{:<bar_width$}", bar(fraction, bar_width)),
                Style::new().fg(app.colormap().sample(fraction)),
            ),
            Span::styled(
                format!(" {}", neuron_value(neuron.value)),
                Style::new().fg(palette::TEXT),
            ),
        ]));
    }
    if layer.top_neurons.is_empty() {
        lines.push(Line::styled(
            "no neurons recorded",
            Style::new().fg(palette::DIM),
        ));
    }
    frame.render_widget(Paragraph::new(lines), inner);
}
