//! The Next token panel: the model's top candidates, the one it picked, and its uncertainty.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::UnicodeWidthStr;

use super::panel;
use crate::App;
use crate::draw::bar;
use crate::text::{display_token, fit_width};
use crate::theme::{confidence_color, palette};

const LABEL: usize = 10;

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let block = panel("Next token");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let Some(data) = app.selected().and_then(|i| app.session().frame(i)) else {
        frame.render_widget(
            Paragraph::new("waiting for the first token…").style(Style::new().fg(palette::DIM)),
            inner,
        );
        return;
    };
    let capacity = usize::from(inner.height).saturating_sub(1);
    let mut rows: Vec<(&str, f32, bool)> = data
        .candidates
        .iter()
        .take(capacity)
        .map(|c| (c.text.as_str(), c.prob, c.id == data.token.id))
        .collect();
    if capacity > 0 && !rows.iter().any(|row| row.2) {
        rows.truncate(capacity - 1);
        rows.push((data.token.text.as_str(), data.prob, true));
    }
    // marker (2) + label + space + bar + " 0.00" (5)
    let bar_width = usize::from(inner.width).saturating_sub(2 + LABEL + 1 + 5);
    let mut lines: Vec<Line> = rows
        .into_iter()
        .map(|(text, prob, chosen)| {
            let label = fit_width(&display_token(text), LABEL);
            let pad = " ".repeat(LABEL.saturating_sub(label.width()));
            let (marker, label_style) = if chosen {
                (
                    "▸ ",
                    Style::new()
                        .fg(palette::ACCENT)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                ("  ", Style::new().fg(palette::TEXT))
            };
            Line::from(vec![
                Span::styled(marker, Style::new().fg(palette::ACCENT)),
                Span::styled(format!("{label}{pad} "), label_style),
                Span::styled(
                    format!("{:<bar_width$}", bar(prob, bar_width)),
                    Style::new().fg(confidence_color(app.colormap(), prob)),
                ),
                Span::styled(format!(" {prob:.2}"), Style::new().fg(palette::TITLE)),
            ])
        })
        .collect();
    lines.push(Line::styled(
        format!("  entropy {:.2} bits", data.entropy_bits),
        Style::new().fg(palette::DIM),
    ));
    frame.render_widget(Paragraph::new(lines), inner);
}
