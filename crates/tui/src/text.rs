//! Turning token texts into safe, single-line terminal labels.
//!
//! Token texts come from trace files, which may come from anywhere: no control character may
//! ever reach the terminal, where it could move the cursor, clear the screen or worse.

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// A token as a one-line label: surrounding spaces dropped, line breaks and tabs shown as
/// symbols, every other control character replaced by `U+FFFD`. A token made only of spaces
/// shows as `␣` and an empty one (half of a split character) as `∅`.
#[must_use]
pub fn display_token(text: &str) -> String {
    if text.is_empty() {
        return "∅".to_owned();
    }
    let trimmed = text.trim_matches(' ');
    if trimmed.is_empty() {
        return "␣".to_owned();
    }
    trimmed
        .chars()
        .map(|c| match c {
            '\n' | '\r' => '⏎',
            '\t' => '⇥',
            c if c.is_control() => char::REPLACEMENT_CHARACTER,
            c => c,
        })
        .collect()
}

/// `text` cut to at most `width` terminal columns, ending in `…` when something was cut.
#[must_use]
pub fn fit_width(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_owned();
    }
    let Some(room) = width.checked_sub(1) else {
        return String::new();
    };
    let mut used = 0;
    let mut out: String = text
        .chars()
        .take_while(|c| {
            used += c.width().unwrap_or(0);
            used <= room
        })
        .collect();
    out.push('…');
    out
}

/// `text` with every control character (ESC, line breaks, C1 codes…) replaced by a space, so
/// it can be drawn without affecting the terminal.
#[must_use]
pub fn printable(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::printable;

    #[test]
    fn printable_replaces_control_characters() {
        assert_eq!(printable("a\x1b[2J\u{9b}\nb\t東"), "a [2J  b 東");
    }

    use super::*;

    #[test]
    fn display_token_sanitises_labels() {
        for (input, shown) in [
            (" the", "the"),
            ("Paris", "Paris"),
            ("\n", "⏎"),
            ("a\nb", "a⏎b"),
            ("\t", "⇥"),
            ("  ", "␣"),
            ("", "∅"),
            ("\u{1b}[2J", "�[2J"),
            ("\u{7f}", "�"),
            ("日本", "日本"),
        ] {
            assert_eq!(display_token(input), shown, "{input:?}");
        }
    }

    #[test]
    fn fit_width_counts_display_columns() {
        assert_eq!(fit_width("Paris", 3), "Pa…");
        assert_eq!(fit_width("日本語", 4), "日…");
        assert_eq!(fit_width("ab", 5), "ab");
        assert_eq!(fit_width("ab", 0), "");
        assert_eq!(fit_width("abc", 1), "…");
    }
}
