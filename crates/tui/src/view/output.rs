//! The Output panel: the prompt and the generated text, coloured by confidence.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::panel;
use crate::App;
use crate::theme::{confidence_color, palette};

/// Wrapped text: lines of segments, each tagged with the index of the token it belongs to
/// (`None` for prompt text).
pub type Wrapped = Vec<Vec<(String, Option<usize>)>>;

/// Lays out the prompt and the generated tokens in lines of `width` columns.
///
/// Lines break between tokens (the prompt breaks between words); a token wider than a line is
/// split; `\n` starts a new line; a line started by wrapping drops leading spaces. Tabs become
/// a space and other control characters `U+FFFD`, so nothing can reach the terminal as a
/// command. Also returns the line on which token `selected` starts.
#[must_use]
pub fn wrap_tokens(
    prompt: &str,
    tokens: &[&str],
    width: usize,
    selected: Option<usize>,
) -> (Wrapped, Option<usize>) {
    if width == 0 {
        return (Vec::new(), None);
    }
    let mut wrapper = Wrapper {
        lines: vec![Vec::new()],
        used: 0,
        width,
        soft: false,
    };
    for word in prompt.split_inclusive(' ') {
        wrapper.push(word, None);
    }
    let mut selected_line = None;
    for (index, token) in tokens.iter().enumerate() {
        let line = wrapper.push(token, Some(index));
        if selected == Some(index) {
            selected_line = Some(line);
        }
    }
    (wrapper.lines, selected_line)
}

struct Wrapper {
    lines: Wrapped,
    /// Columns used on the current line.
    used: usize,
    width: usize,
    /// Whether the current line was started by wrapping (not by a line break).
    soft: bool,
}

impl Wrapper {
    /// Adds `text`; returns the line where it starts.
    fn push(&mut self, text: &str, owner: Option<usize>) -> usize {
        let mut first = None;
        for (i, part) in text.split('\n').enumerate() {
            if i > 0 {
                self.break_line(false);
            }
            let clean: String = part
                .chars()
                .map(|c| match c {
                    '\t' => ' ',
                    c if c.is_control() => char::REPLACEMENT_CHARACTER,
                    c => c,
                })
                .collect();
            self.place(&clean, owner, &mut first);
        }
        first.unwrap_or(self.lines.len() - 1)
    }

    fn place(&mut self, text: &str, owner: Option<usize>, first: &mut Option<usize>) {
        if self.used > 0 && self.used + text.width() > self.width {
            self.break_line(true);
        }
        let mut rest = text;
        while !rest.is_empty() {
            if self.used == 0 && self.soft {
                rest = rest.trim_start_matches(' ');
                if rest.is_empty() {
                    return;
                }
            }
            let room = self.width - self.used;
            let mut taken = 0;
            let mut cut = 0;
            for (at, c) in rest.char_indices() {
                let w = c.width().unwrap_or(0);
                if taken + w > room && !(taken == 0 && self.used == 0) {
                    break;
                }
                taken += w;
                cut = at + c.len_utf8();
                if taken >= room {
                    break;
                }
            }
            if cut == 0 {
                self.break_line(true);
                continue;
            }
            let line = self.lines.len() - 1;
            first.get_or_insert(line);
            self.lines[line].push((rest[..cut].to_owned(), owner));
            self.used += taken;
            rest = &rest[cut..];
            if !rest.is_empty() {
                self.break_line(true);
            }
        }
    }

    fn break_line(&mut self, soft: bool) {
        self.lines.push(Vec::new());
        self.used = 0;
        self.soft = soft;
    }
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let block = panel("Output");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let session = app.session();
    let meta = session.meta();
    let tokens: Vec<&str> = (0..session.revealed())
        .filter_map(|i| session.frame(i))
        .map(|f| f.token.text.as_str())
        .collect();
    // A raw prompt flows straight into its continuation; a chat-templated one is set apart.
    let templated: String = meta.prompt_tokens.iter().map(|t| t.text.as_str()).collect();
    let prompt = if templated == meta.prompt {
        meta.prompt.clone()
    } else {
        format!("{}\n\n", meta.prompt)
    };
    let (lines, selected_line) =
        wrap_tokens(&prompt, &tokens, usize::from(inner.width), app.selected());
    let height = usize::from(inner.height);
    let focus = selected_line.unwrap_or(lines.len().saturating_sub(1));
    let offset = (focus + 1).saturating_sub(height);
    let styled: Vec<Line> = lines
        .into_iter()
        .skip(offset)
        .take(height)
        .map(|segments| {
            Line::from(
                segments
                    .into_iter()
                    .map(|(text, owner)| Span::styled(text, style_for(app, owner)))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    frame.render_widget(Paragraph::new(styled), inner);
}

fn style_for(app: &App, owner: Option<usize>) -> Style {
    let Some(index) = owner else {
        return Style::new().fg(palette::DIM);
    };
    let prob = app.session().frame(index).map_or(0.0, |f| f.prob);
    let style = Style::new().fg(confidence_color(app.colormap(), prob));
    if app.selected() == Some(index) {
        style.add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
    } else {
        style
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Lines = Vec<Vec<(String, Option<usize>)>>;

    fn seg(text: &str, owner: Option<usize>) -> (String, Option<usize>) {
        (text.to_owned(), owner)
    }

    #[test]
    fn breaks_at_token_boundaries() {
        let (lines, sel) = wrap_tokens("", &["ab", "cd", "ef"], 4, Some(2));
        let expected: Lines = vec![
            vec![seg("ab", Some(0)), seg("cd", Some(1))],
            vec![seg("ef", Some(2))],
        ];
        assert_eq!(lines, expected);
        assert_eq!(sel, Some(1));
    }

    #[test]
    fn splits_a_token_wider_than_the_line() {
        let (lines, _) = wrap_tokens("", &["abcdef"], 4, None);
        let expected: Lines = vec![vec![seg("abcd", Some(0))], vec![seg("ef", Some(0))]];
        assert_eq!(lines, expected);
    }

    #[test]
    fn newlines_start_a_new_line() {
        let (lines, sel) = wrap_tokens("", &["a", "\n", "b"], 10, Some(2));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1], vec![seg("b", Some(2))]);
        assert_eq!(sel, Some(1));
    }

    #[test]
    fn control_characters_become_replacement_characters() {
        let (lines, _) = wrap_tokens("\u{7}hi", &["\u{1b}[2J", "\t"], 20, None);
        let text: String = lines.iter().flatten().map(|(t, _)| t.as_str()).collect();
        assert_eq!(text, "�hi�[2J ");
    }

    #[test]
    fn prompt_wraps_at_spaces_and_wrapped_lines_drop_the_leading_space() {
        let (lines, _) = wrap_tokens("hello world", &[" x", " yz"], 8, None);
        let expected: Lines = vec![
            vec![seg("hello ", None)],
            vec![seg("world", None), seg(" x", Some(0))],
            vec![seg("yz", Some(1))],
        ];
        assert_eq!(lines, expected);
    }

    #[test]
    fn zero_width_gives_no_lines() {
        assert_eq!(wrap_tokens("abc", &["d"], 0, Some(0)), (Vec::new(), None));
    }
}
