//! The help overlay: every key, and one plain-language sentence per panel.

use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use unicode_width::UnicodeWidthStr;

use super::panel;
use crate::App;
use crate::theme::palette;

/// One row of the help: a section heading, or a key (or panel name) with what it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpItem {
    /// A section title.
    Heading(&'static str),
    /// A key or a panel name, and its explanation.
    Entry {
        /// The key(s), or the panel name.
        key: &'static str,
        /// What it does, in plain words.
        text: &'static str,
    },
}

const fn entry(key: &'static str, text: &'static str) -> HelpItem {
    HelpItem::Entry { key, text }
}

const ITEMS: &[HelpItem] = &[
    HelpItem::Heading("Keys"),
    entry("space", "pause or resume"),
    entry("n", "one more token, then stay paused (step mode)"),
    entry(
        "← →  h l",
        "travel to the previous or next token: every panel shows that moment",
    ),
    entry(
        "home end  g G",
        "first token; back to the newest one, following new tokens",
    ),
    entry("↑ ↓  k j", "select a layer (in this help: scroll)"),
    entry(
        "tab  shift+tab",
        "select an attention head and light up what it reads",
    ),
    entry(
        "⏎ enter",
        "the selected layer's strongest individual neurons",
    ),
    entry("+ -", "replay faster or slower"),
    entry("c", "next colormap: viridis, magma, inferno"),
    entry("v", "switch view: every panel, or one big panel at a time"),
    entry("?", "this help"),
    entry("esc", "close a popup; with none open, deselect the head"),
    entry("q  ctrl+c", "quit"),
    HelpItem::Heading("Panels"),
    entry(
        "Output",
        "the text so far, coloured by how sure the model was of each token. ←/→ travel to any \
         token.",
    ),
    entry(
        "Next token",
        "the candidates the model weighed for the selected token. Entropy says how undecided \
         it was: 0 bits is certain, higher is torn between options.",
    ),
    entry(
        "Layers × neurons",
        "each row is a layer, each column a group of MLP neurons; brighter means they fired \
         harder. The thin column on the right is how much the layer changed the residual \
         stream, the model's running \"thought\" vector.",
    ),
    entry(
        "Logit lens",
        "what the model would say if it stopped at that layer. ★ marks the first layer that \
         already picks the final token; % is its probability there.",
    ),
    entry(
        "Attention",
        "where each head of the selected layer looks among earlier tokens. Grey is the first \
         token, where heads park attention they do not need. Tab picks a head and lights its \
         targets in the text.",
    ),
    entry(
        "Timeline",
        "entropy per token over the whole session: peaks are moments of doubt.",
    ),
];

/// Everything the help shows, in order. Scrolling moves one item at a time.
#[must_use]
pub fn help_items() -> &'static [HelpItem] {
    ITEMS
}

/// Widest popup, in columns.
const MAX_WIDTH: u16 = 78;
/// Width of the key column.
const KEY_WIDTH: usize = 17;

/// Greedy word wrap to `width` columns; words wider than a line are split.
fn wrap_words(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let mut word = word.to_owned();
        loop {
            let needed = if line.is_empty() {
                word.width()
            } else {
                line.width() + 1 + word.width()
            };
            if needed <= width {
                if !line.is_empty() {
                    line.push(' ');
                }
                line.push_str(&word);
                break;
            }
            if !line.is_empty() {
                lines.push(std::mem::take(&mut line));
                continue;
            }
            // A single word wider than the line: cut it.
            let mut head = String::new();
            let mut rest = word.chars();
            for c in rest.by_ref() {
                head.push(c);
                if head.width() >= width {
                    break;
                }
            }
            lines.push(head);
            word = rest.collect();
            if word.is_empty() {
                break;
            }
        }
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line);
    }
    lines
}

/// The rendered lines of one item at `width` columns (a blank line precedes later headings).
fn item_lines(item: HelpItem, first: bool, width: usize) -> Vec<Line<'static>> {
    match item {
        HelpItem::Heading(title) => {
            let heading = Line::styled(
                title,
                Style::new().fg(palette::TITLE).add_modifier(Modifier::BOLD),
            );
            if first {
                vec![heading]
            } else {
                vec![Line::raw(""), heading]
            }
        }
        HelpItem::Entry { key, text } => {
            let key_width = KEY_WIDTH.min(width / 3);
            let text_width = width.saturating_sub(key_width);
            wrap_words(text, text_width)
                .into_iter()
                .enumerate()
                .map(|(i, chunk)| {
                    let label = if i == 0 {
                        crate::fit_width(key, key_width.saturating_sub(1))
                    } else {
                        String::new()
                    };
                    Line::from(vec![
                        Span::styled(
                            format!("{label:<key_width$}"),
                            Style::new().fg(palette::ACCENT),
                        ),
                        Span::styled(chunk, Style::new().fg(palette::TEXT)),
                    ])
                })
                .collect()
        }
    }
}

/// The first item to show so the help starts at `scroll` but never leaves empty rows at the
/// bottom once the end is in view.
fn first_item(scroll: usize, width: usize, height: usize) -> usize {
    let rows = |i: usize| item_lines(ITEMS[i], i == 0, width).len();
    let mut start = scroll.min(ITEMS.len().saturating_sub(1));
    let mut below: usize = (start..ITEMS.len()).map(rows).sum();
    while start > 0 && below + rows(start - 1) <= height {
        start -= 1;
        below += rows(start);
    }
    start
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let width = MAX_WIDTH.min(area.width.saturating_sub(2));
    let content_width = usize::from(width.saturating_sub(2));
    let total: usize = ITEMS
        .iter()
        .enumerate()
        .map(|(i, item)| item_lines(*item, i == 0, content_width).len())
        .sum();
    let height = u16::try_from(total + 2)
        .unwrap_or(u16::MAX)
        .min(area.height.saturating_sub(2));
    let popup = area.centered(Constraint::Length(width), Constraint::Length(height));
    let block = panel("Help · ↑↓ scroll · esc close".to_owned());
    let inner = block.inner(popup);
    frame.render_widget(Clear, popup);
    frame.render_widget(block, popup);
    let rows = usize::from(inner.height);
    let start = first_item(app.help_scroll(), content_width, rows);
    let lines: Vec<Line> = ITEMS
        .iter()
        .enumerate()
        .skip(start)
        .flat_map(|(i, item)| item_lines(*item, i == start, content_width))
        .take(rows)
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text() -> String {
        help_items()
            .iter()
            .map(|item| match item {
                HelpItem::Heading(title) => (*title).to_owned(),
                HelpItem::Entry { key, text } => format!(" {key} {text}"),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn help_lists_every_key_binding() {
        let text = text();
        for key in [
            "space", " n ", "←", "→", "↑", "↓", "tab", "⏎", "+", " - ", " c ", " v ", "?", "esc",
            " q ",
        ] {
            assert!(text.contains(key), "missing {key:?} in:\n{text}");
        }
    }

    #[test]
    fn help_explains_every_panel() {
        let text = text();
        for panel in [
            "Output",
            "Next token",
            "Layers × neurons",
            "Logit lens",
            "Attention",
            "Timeline",
        ] {
            assert!(text.contains(panel), "missing {panel:?}");
        }
    }

    #[test]
    fn wrap_keeps_words_whole_and_lines_within_width() {
        assert_eq!(wrap_words("ab cd ef", 5), ["ab cd", "ef"]);
        assert_eq!(wrap_words("abcdefgh", 3), ["abc", "def", "gh"]);
        assert_eq!(wrap_words("", 4), [""]);
        for line in wrap_words(ITEMS.len().to_string().as_str(), 1) {
            assert!(line.width() <= 1);
        }
    }

    #[test]
    fn the_last_page_is_always_full() {
        let last = ITEMS.len() - 1;
        for (width, height) in [(40, 10), (76, 30), (56, 16)] {
            let start = first_item(last, width, height);
            let shown: usize = (start..ITEMS.len())
                .map(|i| item_lines(ITEMS[i], i == start, width).len())
                .sum();
            assert!(
                shown <= height,
                "{width}x{height}: start {start}, rows {shown}"
            );
            let above = item_lines(ITEMS[start - 1], start == 1, width).len();
            assert!(
                shown + above > height,
                "{width}x{height}: item {} still fits",
                start - 1
            );
            assert_eq!(first_item(0, width, height), 0);
        }
    }
}
