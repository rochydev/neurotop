//! Drawing the app. Reads [`App`] and never changes it; anything worth testing on its own is a
//! pure helper.

mod attention;
mod header;
mod heatmap;
mod layer_detail;
mod layout;
mod lens;
mod next_token;
mod output;
mod timeline;

use ratatui::Frame;
use ratatui::layout::{Alignment, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, BorderType, Borders, Paragraph, Wrap};

pub use attention::strip_cells;
pub use layout::{Areas, MIN_HEIGHT, MIN_WIDTH, areas, grid_columns};
pub use output::wrap_tokens;

use crate::text::fit_width;
use crate::theme::palette;
use crate::{App, Overlay};

const KEYS: &str =
    "space pause · n step · ←/→ token · ↑/↓ layer · enter neurons · +/- speed · c colors · q quit";

/// Draws the whole interface for the current state.
pub fn view(app: &App, frame: &mut Frame) {
    let area = frame.area();
    let n_heads = usize::from(app.session().meta().model.n_heads);
    let Some(areas) = areas(area, n_heads) else {
        too_small(frame, area);
        return;
    };
    let (left, right) = header::titles(app);
    frame.render_widget(rounded().title(left).title_top(right.right_aligned()), area);
    output::render(app, frame, areas.output);
    next_token::render(app, frame, areas.next_token);
    heatmap::render(app, frame, areas.heatmap);
    lens::render(app, frame, areas.lens);
    attention::render(app, frame, areas.attention);
    timeline::render(app, frame, areas.timeline);
    let keys = fit_width(KEYS, usize::from(areas.keys.width));
    frame.render_widget(
        Paragraph::new(keys).style(Style::new().fg(palette::DIM)),
        areas.keys,
    );
    if app.overlay() == Some(Overlay::LayerDetail) {
        layer_detail::render(app, frame, area);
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
