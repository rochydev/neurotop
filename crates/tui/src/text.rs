//! Turning token texts into safe, single-line terminal labels.
//!
//! Token texts come from trace files, which may come from anywhere: no control character may
//! ever reach the terminal, where it could move the cursor, clear the screen or worse.

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Whether `c` is a bidirectional-text control (marks, embeddings, overrides, isolates). They
/// are not control characters to Rust, but a terminal that does bidi would reorder the line.
#[must_use]
pub fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
    )
}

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
            c if c.is_control() || is_bidi_control(c) => char::REPLACEMENT_CHARACTER,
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

/// `text` with every control character (ESC, line breaks, C1 codes…) replaced by a space and
/// every bidirectional control by `U+FFFD`, so it can be drawn without affecting the terminal.
#[must_use]
pub fn printable(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            c if c.is_control() => ' ',
            c if is_bidi_control(c) => char::REPLACEMENT_CHARACTER,
            c => c,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::printable;

    /// Bidirectional-text controls: they can reorder what a terminal shows.
    const BIDI: [char; 12] = [
        '\u{61c}', '\u{200e}', '\u{200f}', '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}',
        '\u{202e}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
    ];

    #[test]
    fn bidi_controls_never_reach_the_terminal() {
        for c in BIDI {
            let text = format!("a{c}b");
            for shown in [printable(&text), display_token(&text)] {
                assert!(!shown.contains(c), "{c:?} in {shown:?}");
                assert!(shown.contains('\u{fffd}'), "{c:?} not replaced: {shown:?}");
            }
        }
    }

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
