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
                format!("#{:>5} ", neuron.index),
                Style::new().fg(palette::DIM),
            ),
            Span::styled(
                format!("{:<bar_width$}", bar(fraction, bar_width)),
                Style::new().fg(app.colormap().sample(fraction)),
            ),
            Span::styled(
                format!(" {:+.2}", neuron.value),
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
