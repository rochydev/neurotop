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
pub use layout::{
    Areas, COMPACT_MIN_HEIGHT, COMPACT_MIN_WIDTH, CompactAreas, MIN_HEIGHT, MIN_WIDTH, areas,
    compact_areas, grid_columns,
};
pub use output::wrap_tokens;

use crate::shell::LiveApp;
use crate::text::fit_width;
use crate::text::printable;
use crate::theme::palette;
use crate::{App, Focus, Overlay, View, next_view};

/// The key bar of the full layout, for replay and live sessions alike; `?` lists the rest.
const KEYS: &str =
    "space pause · n step · ←→ token · ↑↓ layer · tab head · ⏎ neurons · v view · ? help · q quit";
/// The key bar of the compact layout.
const COMPACT_KEYS: &str = "space pause · ←→ tok · ↑↓ layer · v view · ? help · q quit";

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
    let fits = areas(area, n_heads);
    let full = match app.view() {
        View::Full => fits,
        View::Compact(_) => None,
    };
    let keys_area = if let Some(areas) = full {
        output::render(app, frame, areas.output);
        next_token::render(app, frame, areas.next_token);
        heatmap::render(app, frame, areas.heatmap);
        lens::render(app, frame, areas.lens);
        attention::render(app, frame, areas.attention);
        timeline::render(app, frame, areas.timeline);
        areas.keys
    } else if let Some(areas) = compact_areas(area) {
        let focus = match app.view() {
            View::Compact(focus) => focus,
            View::Full => Focus::Neurons,
        };
        output::render(app, frame, areas.output);
        next_token::render(app, frame, areas.next_token);
        match focus {
            Focus::Neurons => heatmap::render(app, frame, areas.focus),
            Focus::Lens => lens::render(app, frame, areas.focus),
            Focus::Attention => attention::render(app, frame, areas.focus),
        }
        frame.render_widget(next_focus_hint(focus, fits.is_some()), areas.focus);
        timeline::render(app, frame, areas.timeline);
        areas.keys
    } else {
        too_small(frame, area);
        return;
    };
    let (left, right) = header::titles(app, recording, area.width);
    frame.render_widget(rounded().title(left).title_top(right.right_aligned()), area);
    let width = usize::from(keys_area.width);
    let hint = if let Some(message) = banner {
        let text = fit_width(&printable(&format!("error: {message}")), width);
        Paragraph::new(text).style(Style::new().fg(palette::WARN).add_modifier(Modifier::BOLD))
    } else {
        let keys = if full.is_some() { KEYS } else { COMPACT_KEYS };
        Paragraph::new(fit_width(keys, width)).style(Style::new().fg(palette::DIM))
    };
    frame.render_widget(hint, keys_area);
    match app.overlay() {
        Some(Overlay::LayerDetail) => layer_detail::render(app, frame, area),
        Some(Overlay::Help) => help::render(app, frame, area),
        None => {}
    }
}

/// The compact focus panel's top-right corner: what `v` shows next.
fn next_focus_hint(focus: Focus, full_fits: bool) -> Block<'static> {
    let next = match next_view(View::Compact(focus), full_fits) {
        View::Full => "all panels",
        View::Compact(Focus::Neurons) => "neurons",
        View::Compact(Focus::Lens) => "lens",
        View::Compact(Focus::Attention) => "attention",
    };
    Block::new().title_top(
        Line::styled(format!(" v → {next} "), Style::new().fg(palette::DIM)).right_aligned(),
    )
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
        "Terminal too small: {}×{} — neurotop needs at least {COMPACT_MIN_WIDTH}×{COMPACT_MIN_HEIGHT} ({MIN_WIDTH}×{MIN_HEIGHT} for every panel).",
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

    use super::{COMPACT_KEYS, KEYS};

    /// A 100-column terminal leaves 98 columns inside the frame.
    #[test]
    fn key_bar_fits_a_100_column_terminal() {
        assert!(KEYS.width() <= 98, "{}", KEYS.width());
        assert!(KEYS.contains("tab head") && KEYS.contains("? help"));
    }

    /// A 60-column terminal leaves 58 columns inside the frame.
    #[test]
    fn compact_key_bar_fits_a_60_column_terminal() {
        assert!(COMPACT_KEYS.width() <= 58, "{}", COMPACT_KEYS.width());
        assert!(COMPACT_KEYS.contains("v view") && COMPACT_KEYS.contains("? help"));
    }
}
