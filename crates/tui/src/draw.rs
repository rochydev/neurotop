//! Small pure helpers shared by the panels.

use std::ops::Range;

const PARTIAL: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];

/// A horizontal bar `fraction` of `width` columns long, in eighths of a column (rounded down).
#[must_use]
pub fn bar(fraction: f32, width: usize) -> String {
    if fraction.is_nan() || fraction <= 0.0 {
        return String::new();
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "fraction is in (0, 1] and widths are terminal-sized"
    )]
    let eighths = (fraction.min(1.0) * (width * 8) as f32).floor() as usize;
    let mut out = "█".repeat(eighths / 8);
    out.push_str(PARTIAL[eighths % 8]);
    out
}

/// `values` stretched or squeezed to `width` columns, each column keeping the largest value it
/// covers so narrow peaks never disappear. Empty input gives zeros.
#[must_use]
pub fn resample_max(values: &[f32], width: usize) -> Vec<f32> {
    if values.is_empty() {
        return vec![0.0; width];
    }
    let len = values.len();
    (0..width)
        .map(|col| {
            let start = col * len / width;
            let end = ((col + 1) * len).div_ceil(width).max(start + 1);
            let peak = values[start..end]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            if peak.is_finite() { peak } else { 0.0 }
        })
        .collect()
}

/// Which of `len` rows to show in `capacity` lines: the last ones by default (the final layers
/// are where predictions form), scrolled up just enough to keep `selected` in view.
#[must_use]
pub fn visible_window(len: usize, capacity: usize, selected: usize) -> Range<usize> {
    if len <= capacity {
        return 0..len;
    }
    let selected = selected.min(len - 1);
    if capacity == 0 {
        return selected..selected;
    }
    let start = (len - capacity).min(selected);
    start..start + capacity
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_uses_eighth_blocks() {
        assert_eq!(bar(1.0, 4), "████");
        assert_eq!(bar(0.5, 4), "██");
        assert_eq!(bar(0.0625, 4), "▎");
        assert_eq!(bar(0.0, 4), "");
        assert_eq!(bar(f32::NAN, 4), "");
        assert_eq!(bar(3.0, 4), "████");
        assert_eq!(bar(-1.0, 4), "");
    }

    #[test]
    fn resample_max_keeps_peaks() {
        assert_eq!(resample_max(&[1.0, 5.0, 2.0, 8.0], 2), [5.0, 8.0]);
        assert_eq!(resample_max(&[1.0, 2.0], 4), [1.0, 1.0, 2.0, 2.0]);
        assert_eq!(resample_max(&[], 3), [0.0; 3]);
        assert_eq!(resample_max(&[1.0], 0), Vec::<f32>::new());
        assert_eq!(resample_max(&[1.0, 9.0, 3.0], 2), [9.0, 9.0]);
    }

    #[test]
    fn visible_window_is_bottom_anchored_and_follows_selection() {
        assert_eq!(visible_window(32, 16, 20), 16..32);
        assert_eq!(visible_window(32, 16, 3), 3..19);
        assert_eq!(visible_window(10, 16, 5), 0..10);
        assert_eq!(visible_window(32, 0, 5), 5..5);
        assert_eq!(visible_window(0, 5, 0), 0..0);
        assert_eq!(visible_window(32, 16, 99), 16..32);
    }
}
