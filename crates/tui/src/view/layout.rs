//! Where each panel goes.

use ratatui::layout::{Constraint, Layout, Margin, Rect};

/// Narrowest terminal the full layout supports; smaller ones get the compact layout.
pub const MIN_WIDTH: u16 = 100;
/// Shortest terminal the full layout supports.
pub const MIN_HEIGHT: u16 = 30;

/// Narrowest terminal neurotop supports (the compact layout).
pub const COMPACT_MIN_WIDTH: u16 = 60;
/// Shortest terminal neurotop supports (the compact layout).
pub const COMPACT_MIN_HEIGHT: u16 = 20;

const TOP: u16 = 8;
/// Output and next token in the compact layout.
const COMPACT_TOP: u16 = 7;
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

/// Screen areas of the compact layout (inside the outer border).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactAreas {
    /// Generated text.
    pub output: Rect,
    /// Top candidates for the selected token.
    pub next_token: Rect,
    /// The one big panel (neurons, lens or attention).
    pub focus: Rect,
    /// Entropy sparkline and position bar.
    pub timeline: Rect,
    /// Key hints.
    pub keys: Rect,
}

/// The compact layout for a terminal of size `area`, or `None` below
/// [`COMPACT_MIN_WIDTH`]×[`COMPACT_MIN_HEIGHT`].
#[must_use]
pub fn compact_areas(area: Rect) -> Option<CompactAreas> {
    if area.width < COMPACT_MIN_WIDTH || area.height < COMPACT_MIN_HEIGHT {
        return None;
    }
    let inner = area.inner(Margin::new(1, 1));
    let [top, focus, timeline, keys] = Layout::vertical([
        Constraint::Length(COMPACT_TOP),
        Constraint::Fill(1),
        Constraint::Length(TIMELINE),
        Constraint::Length(KEYS),
    ])
    .areas(inner);
    let [output, next_token] =
        Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)]).areas(top);
    Some(CompactAreas {
        output,
        next_token,
        focus,
        timeline,
        keys,
    })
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

    fn inside(inner: Rect, rect: Rect) -> bool {
        rect.x >= inner.x
            && rect.y >= inner.y
            && rect.right() <= inner.right()
            && rect.bottom() <= inner.bottom()
    }

    #[test]
    fn compact_areas_tile_the_screen() {
        for (w, h) in [(60, 20), (80, 24), (99, 29), (140, 42)] {
            let area = Rect::new(0, 0, w, h);
            let a = compact_areas(area).unwrap();
            let inner = area.inner(Margin::new(1, 1));
            let all = [a.output, a.next_token, a.focus, a.timeline, a.keys];
            for (i, r) in all.iter().enumerate() {
                assert!(inside(inner, *r), "{w}x{h}: {r:?}");
                for other in &all[i + 1..] {
                    assert!(!r.intersects(*other), "{w}x{h}: {r:?} overlaps {other:?}");
                }
            }
            assert!(a.focus.height >= 8, "{w}x{h}: {:?}", a.focus);
            assert_eq!(a.keys.bottom(), inner.bottom(), "{w}x{h}");
        }
        assert!(compact_areas(Rect::new(0, 0, 59, 20)).is_none());
        assert!(compact_areas(Rect::new(0, 0, 60, 19)).is_none());
    }

    #[test]
    fn grid_columns_are_bounded() {
        assert_eq!(grid_columns(0), 1);
        assert_eq!(grid_columns(96), 6);
        assert_eq!(grid_columns(400), 8);
    }
}
