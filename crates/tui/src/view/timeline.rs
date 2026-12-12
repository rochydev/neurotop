//! The timeline: an entropy sparkline over the session and a bar to travel through it.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::App;
use crate::theme::palette;

const LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// The single track cell marking token `selected`: the centre of the cells that token covers.
fn marker_cell(selected: Option<usize>, total: usize, width: usize) -> Option<usize> {
    let selected = selected?;
    if total == 0 || width == 0 {
        return None;
    }
    Some(((2 * selected.min(total - 1) + 1) * width / (2 * total)).min(width - 1))
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let session = app.session();
    let width = usize::from(area.width).saturating_sub(2);
    let total = session.total();
    let revealed = session.revealed();
    let entropies: Vec<f32> = (0..revealed)
        .filter_map(|i| session.frame(i))
        .map(|f| {
            if f.entropy_bits.is_finite() {
                f.entropy_bits.max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let peak = entropies.iter().copied().fold(f32::MIN_POSITIVE, f32::max);

    let marker = marker_cell(app.selected(), total, width);
    let mut spark = vec![Span::raw(" ")];
    let mut track = vec![Span::styled("◀", Style::new().fg(palette::DIM))];
    for cell in 0..width {
        let frames = if total == 0 {
            0..0
        } else {
            let start = cell * total / width;
            start..((cell + 1) * total).div_ceil(width).max(start + 1)
        };
        let shown = frames.start..frames.end.min(revealed);
        let level = entropies
            .get(shown.clone())
            .and_then(|e| e.iter().copied().reduce(f32::max));
        spark.push(match level {
            Some(e) => {
                let v = e / peak;
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "v is in [0, 1]"
                )]
                let index = (v * 7.0).round() as usize;
                Span::styled(
                    LEVELS[index.min(7)].to_string(),
                    Style::new().fg(app.colormap().sample(v)),
                )
            }
            None => Span::raw(" "),
        });
        track.push(if marker == Some(cell) {
            Span::styled("●", Style::new().fg(palette::ACCENT))
        } else if !shown.is_empty() {
            Span::styled("━", Style::new().fg(palette::TITLE))
        } else {
            Span::styled("┄", Style::new().fg(palette::DIM))
        });
    }
    track.push(Span::styled("▶", Style::new().fg(palette::DIM)));
    frame.render_widget(
        Paragraph::new(vec![Line::from(spark), Line::from(track)]),
        area,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_is_one_cell_centred_on_the_selected_token() {
        assert_eq!(marker_cell(Some(0), 6, 120), Some(10));
        assert_eq!(marker_cell(Some(5), 6, 120), Some(110));
        assert_eq!(marker_cell(Some(99), 200, 100), Some(49));
        assert_eq!(marker_cell(None, 6, 120), None);
        assert_eq!(marker_cell(Some(0), 0, 120), None);
        assert_eq!(marker_cell(Some(0), 6, 0), None);
    }
}
