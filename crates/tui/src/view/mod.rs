//! Drawing the app. Reads [`App`] and never changes it; anything worth testing on its own is a
//! pure helper.

mod attention;
mod header;
mod heatmap;
mod help;
mod layer_detail;
mod layout;
mod lens;
mod next_token;
mod output;
mod start;
mod timeline;

use ratatui::Frame;
use ratatui::layout::{Alignment, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, BorderType, Borders, Paragraph, Wrap};

pub use attention::strip_cells;
pub use help::{HelpItem, help_items};
pub use layout::{Areas, MIN_HEIGHT, MIN_WIDTH, areas, grid_columns};
pub use output::wrap_tokens;

use crate::shell::LiveApp;
use crate::text::fit_width;
use crate::text::printable;
use crate::theme::palette;
use crate::{App, Overlay};

/// The key bar of the full layout, for replay and live sessions alike; `?` lists the rest.
const KEYS: &str =
    "space pause · n step · ←→ token · ↑↓ layer · tab head · ⏎ neurons · v view · ? help · q quit";

/// Draws the whole interface for the current state.
pub fn view(app: &App, frame: &mut Frame) {
    dashboard(app, frame, false, None);
}

/// Draws a live session: the start screen, the failure screen, or the dashboard (with a
/// banner when generation failed after it started).
pub fn view_live(app: &LiveApp, frame: &mut Frame) {
    match (app.dashboard(), app.error()) {
        (Some(dashboard_app), error) => {
            dashboard(dashboard_app, frame, app.options().recording, error);
        }
        (None, Some(message)) => start::render_failure(message, frame),
        (None, None) => start::render(app, frame),
    }
}

/// The dashboard: every panel, the status line and the key hints (or the error `banner`).
fn dashboard(app: &App, frame: &mut Frame, recording: bool, banner: Option<&str>) {
    let area = frame.area();
    let n_heads = usize::from(app.session().meta().model.n_heads);
    let Some(areas) = areas(area, n_heads) else {
        too_small(frame, area);
        return;
    };
    let (left, right) = header::titles(app, recording);
    frame.render_widget(rounded().title(left).title_top(right.right_aligned()), area);
    output::render(app, frame, areas.output);
    next_token::render(app, frame, areas.next_token);
    heatmap::render(app, frame, areas.heatmap);
    lens::render(app, frame, areas.lens);
    attention::render(app, frame, areas.attention);
    timeline::render(app, frame, areas.timeline);
    let width = usize::from(areas.keys.width);
    let hint = if let Some(message) = banner {
        let text = fit_width(&printable(&format!("error: {message}")), width);
        Paragraph::new(text).style(Style::new().fg(palette::WARN).add_modifier(Modifier::BOLD))
    } else {
        Paragraph::new(fit_width(KEYS, width)).style(Style::new().fg(palette::DIM))
    };
    frame.render_widget(hint, areas.keys);
    match app.overlay() {
        Some(Overlay::LayerDetail) => layer_detail::render(app, frame, area),
        Some(Overlay::Help) => help::render(app, frame, area),
        None => {}
    }
}

/// A rounded, discreetly coloured border.
fn rounded() -> Block<'static> {
    Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(palette::BORDER))
        .title_style(Style::new().fg(palette::TITLE))
}

/// A panel with a title.
pub(crate) fn panel(title: impl Into<String>) -> Block<'static> {
    rounded().title(Line::from(format!(" {} ", title.into())))
}

fn too_small(frame: &mut Frame, area: Rect) {
    if area.is_empty() {
        return;
    }
    let message = format!(
        "Terminal too small: {}×{} — neurotop needs at least {MIN_WIDTH}×{MIN_HEIGHT}.",
        area.width, area.height
    );
    let top = area.height.saturating_sub(1) / 2;
    let line = Rect {
        y: area.y + top,
        height: area.height - top,
        ..area
    };
    frame.render_widget(
        Paragraph::new(message)
            .alignment(Alignment::Center)
            .wrap(Wrap { trim: true })
            .style(Style::new().fg(palette::WARN).add_modifier(Modifier::BOLD)),
        line,
    );
}

#[cfg(test)]
mod tests {
    use unicode_width::UnicodeWidthStr;

    use super::KEYS;

    /// A 100-column terminal leaves 98 columns inside the frame.
    #[test]
    fn key_bar_fits_a_100_column_terminal() {
        assert!(KEYS.width() <= 98, "{}", KEYS.width());
        assert!(KEYS.contains("tab head") && KEYS.contains("? help"));
    }
}
