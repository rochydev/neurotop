//! Where each panel goes.

use ratatui::layout::{Constraint, Layout, Margin, Rect};

/// Narrowest terminal the full layout supports (a compact layout is planned for smaller ones).
pub const MIN_WIDTH: u16 = 100;
/// Shortest terminal the full layout supports.
pub const MIN_HEIGHT: u16 = 30;

const TOP: u16 = 8;
const TIMELINE: u16 = 2;
const KEYS: u16 = 1;
/// The heatmap and logit lens never get less than this, however many heads there are.
const MIN_MIDDLE: u16 = 8;
/// Width of one attention-head cell.
pub(crate) const HEAD_CELL: u16 = 16;

/// Screen areas of the panels (inside the outer border).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Areas {
    /// Generated text.
    pub output: Rect,
    /// Top candidates for the selected token.
    pub next_token: Rect,
    /// Layers × neurons heatmap.
    pub heatmap: Rect,
    /// Logit lens per layer.
    pub lens: Rect,
    /// Attention heads of the selected layer.
    pub attention: Rect,
    /// Entropy sparkline and position bar.
    pub timeline: Rect,
    /// Key hints.
    pub keys: Rect,
}

/// Attention-grid columns that fit in a panel whose inside is `inner_width` wide (1 to 8).
#[must_use]
pub fn grid_columns(inner_width: u16) -> usize {
    usize::from(inner_width / HEAD_CELL).clamp(1, 8)
}

/// The panel areas for a terminal of size `area`, or `None` below [`MIN_WIDTH`]×[`MIN_HEIGHT`].
#[must_use]
pub fn areas(area: Rect, n_heads: usize) -> Option<Areas> {
    if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
        return None;
    }
    let inner = area.inner(Margin::new(1, 1));
    let grid_rows = n_heads.div_ceil(grid_columns(inner.width.saturating_sub(2)));
    let wanted = u16::try_from(2 + 2 * grid_rows).unwrap_or(u16::MAX);
    let room = inner.height - TOP - TIMELINE - KEYS - MIN_MIDDLE;
    let [top, middle, attention, timeline, keys] = Layout::vertical([
        Constraint::Length(TOP),
        Constraint::Fill(1),
        Constraint::Length(wanted.min(room)),
        Constraint::Length(TIMELINE),
        Constraint::Length(KEYS),
    ])
    .areas(inner);
    let [output, next_token] =
        Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)]).areas(top);
    let [heatmap, lens] =
        Layout::horizontal([Constraint::Percentage(70), Constraint::Percentage(30)]).areas(middle);
    Some(Areas {
        output,
        next_token,
        heatmap,
        lens,
        attention,
        timeline,
        keys,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_the_minimum_there_is_no_layout() {
        assert!(areas(Rect::new(0, 0, 99, 30), 15).is_none());
        assert!(areas(Rect::new(0, 0, 100, 29), 15).is_none());
    }

    #[test]
    fn attention_grows_with_heads_but_leaves_the_heatmap_room() {
        let few = areas(Rect::new(0, 0, 100, 30), 15).unwrap();
        assert_eq!(few.attention.height, 2 + 2 * 3);
        let many = areas(Rect::new(0, 0, 100, 30), 64).unwrap();
        assert_eq!(many.heatmap.height, MIN_MIDDLE);
        assert_eq!(few.keys.y, 28);
    }

    #[test]
    fn grid_columns_are_bounded() {
        assert_eq!(grid_columns(0), 1);
        assert_eq!(grid_columns(96), 6);
        assert_eq!(grid_columns(400), 8);
    }
}
