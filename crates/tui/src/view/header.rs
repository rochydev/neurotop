//! The outer border's titles: what is playing and how.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use unicode_width::UnicodeWidthStr;

use crate::App;
use crate::app::Mode;
use crate::text::{fit_width, printable};
use crate::theme::palette;

/// Left title (model, device, speed, position) and right title (mode, and `● REC` while
/// recording).
/// Both fit a terminal `width` columns wide: the left one is cut with `…` first.
pub(super) fn titles(app: &App, recording: bool, width: u16) -> (Line<'static>, Line<'static>) {
    let session = app.session();
    let meta = session.meta();
    // Trace metadata is untrusted: no control or bidi characters reach the terminal.
    let model = printable(meta.model.id.rsplit('/').next().unwrap_or_default());
    let device = printable(&meta.model.device);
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
    ]);
    let mode = match app.mode() {
        Mode::Replay { speed } => format!("[REPLAY ▶ {speed}×]"),
        Mode::ReplayPaused | Mode::Paused => "[PAUSED]".to_owned(),
        Mode::ReplayEnded => "[REPLAY ■]".to_owned(),
        Mode::Live => "[LIVE ●]".to_owned(),
        Mode::Step => "[STEP]".to_owned(),
        Mode::Done => "[LIVE ■]".to_owned(),
    };
    let mut spans = vec![Span::styled(mode, Style::new().fg(palette::ACCENT))];
    if recording {
        spans.push(Span::styled(
            " ● REC",
            Style::new().fg(palette::WARN).add_modifier(Modifier::BOLD),
        ));
    }
    spans.push(Span::raw(" "));
    let right = Line::from(spans);
    // Two corners, a gap before the right title, and " neurotop".
    let room = usize::from(width).saturating_sub(right.width() + 3 + left.width());
    let token = format!("token {position}/{}", session.total());
    let rate = format!("{rate} tok/s");
    // Least useful first to go: the model name, then the device, then the speed.
    let candidates = [
        vec![
            model.as_str(),
            device.as_str(),
            rate.as_str(),
            token.as_str(),
        ],
        vec![device.as_str(), rate.as_str(), token.as_str()],
        vec![rate.as_str(), token.as_str()],
        vec![token.as_str()],
    ];
    let details = candidates
        .iter()
        .map(|parts| format!(" ─ {} ", parts.join(" ─ ")))
        .find(|text| text.width() <= room)
        .unwrap_or_else(|| fit_width(&format!(" ─ {token} "), room));
    let mut left = left;
    left.spans.push(Span::raw(details));
    (left, right)
}
