//! The Logit lens panel: what each layer would predict if the model stopped there.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use unicode_width::UnicodeWidthStr;

use super::panel;
use crate::App;
use crate::draw::visible_window;
use crate::session::crystallization_layer;
use crate::text::{display_token, fit_width};
use crate::theme::{confidence_color, palette};

/// `▸★L16 `: selection marker, crystallization star, label, space.
const GUTTER: usize = 6;
const SHOWN: usize = 3;

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let block = panel("Logit lens");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let dim = |text: &str| {
        Paragraph::new(text.to_owned())
            .style(Style::new().fg(palette::DIM))
            .wrap(Wrap { trim: true })
    };
    let Some(data) = app.selected().and_then(|i| app.session().frame(i)) else {
        frame.render_widget(dim("waiting for the first token…"), inner);
        return;
    };
    if data.layers.iter().all(|l| l.lens.is_none()) {
        frame.render_widget(dim("logit lens not recorded (--no-logit-lens)"), inner);
        return;
    }
    let crystal = crystallization_layer(data);
    let column = usize::from(inner.width).saturating_sub(GUTTER) / SHOWN;
    let rows = usize::from(inner.height);
    // Keep both the selected and the crystallization layer in view when they fit. When they do
    // not, the crystallization wins until the user picks a layer.
    let anchor = match crystal {
        Some(c) if c.abs_diff(app.layer()) < rows => c.min(app.layer()),
        Some(c) if !app.layer_moved() => c,
        _ => app.layer(),
    };
    let lines: Vec<Line> = visible_window(data.layers.len(), rows, anchor)
        .map(|index| {
            let is_crystal = crystal == Some(index);
            let label_style = if is_crystal {
                Style::new()
                    .fg(palette::ACCENT)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::new().fg(palette::DIM)
            };
            let mut spans = vec![
                Span::styled(
                    if index == app.layer() { "▸" } else { " " },
                    Style::new().fg(palette::ACCENT),
                ),
                Span::styled(
                    if is_crystal { "★" } else { " " },
                    Style::new().fg(palette::ACCENT),
                ),
                Span::styled(format!("L{index:02} "), label_style),
            ];
            for candidate in data.layers[index]
                .lens
                .iter()
                .flat_map(|l| &l.top)
                .take(SHOWN)
            {
                let text = fit_width(&display_token(&candidate.text), column.saturating_sub(1));
                let pad = " ".repeat(column.saturating_sub(text.width()));
                let mut style = Style::new().fg(confidence_color(app.colormap(), candidate.prob));
                if candidate.id == data.token.id {
                    style = style.add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
                }
                spans.push(Span::styled(text, style));
                spans.push(Span::raw(pad));
            }
            Line::from(spans)
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}
