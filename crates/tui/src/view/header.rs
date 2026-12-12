//! The outer border's titles: what is playing and how.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use crate::App;
use crate::theme::palette;

/// Left title (model, device, speed, position) and right title (mode).
pub(super) fn titles(app: &App) -> (Line<'static>, Line<'static>) {
    let session = app.session();
    let meta = session.meta();
    let model = meta.model.id.rsplit('/').next().unwrap_or_default();
    let selected = app.selected().and_then(|i| session.frame(i));
    let rate = selected
        .map(|f| f.timing.tokens_per_sec)
        .filter(|r| r.is_finite() && *r > 0.0)
        .map_or_else(|| "—".to_owned(), |r| format!("{r:.1}"));
    let position = app.selected().map_or(0, |i| i + 1);
    let left = Line::from(vec![
        Span::raw(" "),
        Span::styled(
            "neurotop",
            Style::new()
                .fg(palette::ACCENT)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
            " ─ {model} ─ {} ─ {rate} tok/s ─ token {position}/{} ",
            meta.model.device,
            session.total()
        )),
    ]);
    let mode = if app.has_ended() {
        "[REPLAY ■]".to_owned()
    } else if app.is_paused() {
        "[PAUSED]".to_owned()
    } else {
        format!("[REPLAY ▶ {}×]", app.speed())
    };
    let right = Line::from(vec![
        Span::styled(mode, Style::new().fg(palette::ACCENT)),
        Span::raw(" "),
    ]);
    (left, right)
}
