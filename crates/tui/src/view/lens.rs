//! The Logit lens panel: what each layer would predict if the model stopped there.

use neurotop_trace::LensRank;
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
/// The crystallization column: a space and [`chosen_label`].
const CHOSEN: usize = 7;
/// Narrowest token column worth keeping when the crystallization column takes room.
const MIN_COLUMN: usize = 8;

/// Width of the crystallization column for a panel interior this wide: [`CHOSEN`] when the
/// three token columns still get [`MIN_COLUMN`] each beside it, otherwise 0 (not drawn).
fn chosen_width(width: usize) -> usize {
    if width >= GUTTER + CHOSEN + SHOWN * MIN_COLUMN {
        CHOSEN
    } else {
        0
    }
}

/// The panel title, naming the chosen token when it fits in `inner_width` columns.
fn title(token: Option<&str>, inner_width: usize) -> String {
    // ` Logit lens · p(“` and `”) ` around the token: 20 columns.
    match token {
        Some(token) if inner_width > 20 => format!(
            "Logit lens · p(“{}”)",
            fit_width(&display_token(token), (inner_width - 20).min(12))
        ),
        _ => "Logit lens".to_owned(),
    }
}
const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// One of eight bar heights for a probability; blank for 0, negative or NaN.
#[must_use]
pub fn bar_glyph(p: f32) -> char {
    if p.is_nan() || p <= 0.0 {
        return ' ';
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a value in 0..=8"
    )]
    let level = (p.min(1.0) * 8.0).ceil() as usize;
    BARS[level.clamp(1, BARS.len()) - 1]
}

/// The chosen token's probability at one layer, always 6 columns: a bar and a percentage
/// (`▅  62%`, `▁  <1%`), clamped to 0–100 %. Blank when unknown or NaN.
#[must_use]
pub fn chosen_label(chosen: Option<LensRank>) -> String {
    let Some(p) = chosen.map(|c| c.prob).filter(|p| !p.is_nan()) else {
        return " ".repeat(CHOSEN - 1);
    };
    let p = p.clamp(0.0, 1.0);
    let pct = if p > 0.0 && p < 0.005 {
        " <1".to_owned()
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a value in 0..=100"
        )]
        let pct = (p * 100.0).round() as u32;
        format!("{pct:>3}")
    };
    format!("{} {pct}%", bar_glyph(p))
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let data = app.selected().and_then(|i| app.session().frame(i));
    let token = data
        .filter(|f| f.layers.iter().any(|l| l.lens.is_some()))
        .map(|f| f.token.text.as_str());
    let block = panel(title(token, usize::from(area.width.saturating_sub(2))));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let dim = |text: &str| {
        Paragraph::new(text.to_owned())
            .style(Style::new().fg(palette::DIM))
            .wrap(Wrap { trim: true })
    };
    let Some(data) = data else {
        frame.render_widget(dim("waiting for the first token…"), inner);
        return;
    };
    if data.layers.iter().all(|l| l.lens.is_none()) {
        frame.render_widget(dim("logit lens not recorded (--no-logit-lens)"), inner);
        return;
    }
    let crystal = crystallization_layer(data);
    let width = usize::from(inner.width);
    let chosen_width = chosen_width(width);
    let column = width.saturating_sub(GUTTER + chosen_width) / SHOWN;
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
            if chosen_width > 0 {
                let chosen = data.layers[index].lens.as_ref().and_then(|l| l.chosen);
                let label = chosen_label(chosen);
                let used: usize = spans.iter().map(|s| s.content.width()).sum();
                let gap = width.saturating_sub(used + label.width());
                let prob = chosen.map_or(0.0, |c| c.prob);
                let mut chars = label.chars();
                let glyph: String = chars.next().into_iter().collect();
                spans.push(Span::raw(" ".repeat(gap)));
                spans.push(Span::styled(
                    glyph,
                    Style::new().fg(confidence_color(app.colormap(), prob)),
                ));
                spans.push(Span::styled(
                    chars.collect::<String>(),
                    Style::new().fg(palette::DIM),
                ));
            }
            Line::from(spans)
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_column_keeps_token_columns_readable() {
        // 120 columns give the lens a 33-column interior: no room for the column.
        assert_eq!(chosen_width(33), 0);
        assert_eq!(chosen_width(36), 0);
        assert_eq!(chosen_width(37), CHOSEN);
        for width in 0..120 {
            let chosen = chosen_width(width);
            let column = width.saturating_sub(GUTTER + chosen) / SHOWN;
            assert!(chosen == 0 || column >= MIN_COLUMN, "{width}: {column}");
        }
    }

    #[test]
    fn title_fits_its_panel() {
        for width in 0..60 {
            let shown = format!(" {} ", title(Some("a-very-long-token"), width));
            assert!(
                shown.width() <= width.max(" Logit lens ".width()),
                "{width}: {shown}"
            );
        }
        assert_eq!(title(Some("Paris"), 40), "Logit lens · p(“Paris”)");
        assert_eq!(title(None, 40), "Logit lens");
    }

    #[test]
    fn chosen_label_formats_and_clamps() {
        let r = |prob| Some(LensRank { rank: 1, prob });
        assert_eq!(chosen_label(r(1.0)), "█ 100%");
        assert_eq!(chosen_label(r(0.62)), "▅  62%");
        assert_eq!(chosen_label(r(0.001)), "▁  <1%");
        assert_eq!(chosen_label(r(0.0)), "    0%");
        assert_eq!(chosen_label(r(7.0)), "█ 100%");
        assert_eq!(chosen_label(r(-1.0)), "    0%");
        assert_eq!(chosen_label(r(f32::NAN)), "      ");
        assert_eq!(chosen_label(None), "      ");
        for p in [0.0, 0.001, 0.3, 0.62, 1.0, 7.0, f32::NAN] {
            assert_eq!(chosen_label(r(p)).width(), CHOSEN - 1, "{p}");
        }
    }

    #[test]
    fn bar_glyph_has_eight_levels() {
        assert_eq!(bar_glyph(f32::NAN), ' ');
        assert_eq!(bar_glyph(0.0), ' ');
        assert_eq!(bar_glyph(0.001), '▁');
        assert_eq!(bar_glyph(0.125), '▁');
        assert_eq!(bar_glyph(0.13), '▂');
        assert_eq!(bar_glyph(0.62), '▅');
        assert_eq!(bar_glyph(1.0), '█');
        assert_eq!(bar_glyph(3.0), '█');
    }
}
