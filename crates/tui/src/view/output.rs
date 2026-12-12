//! The Output panel: the prompt and the generated text, coloured by confidence.
//!
//! Text is laid out token by token so that, with an attention head selected, the tokens it
//! looks at can be tinted where they appear.

use neurotop_trace::TokenFrame;
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::attention::sink_grey;
use super::panel;
use crate::theme::{confidence_color, palette, readable_text};
use crate::{App, PromptPiece};

/// What a piece of laid-out text belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    /// Text that is not one token (the gap after a templated prompt).
    Plain,
    /// The prompt token at this sequence position.
    Prompt(u32),
    /// The generated token of this frame.
    Generated(usize),
}

/// Wrapped text: lines of segments, each tagged with what it belongs to.
pub type Wrapped = Vec<Vec<(String, Owner)>>;

/// How a selected attention head marks a token it looks at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tint {
    /// The first position, where heads park unused attention, with this weight.
    Sink(f32),
    /// A target with this weight.
    Target(f32),
}

/// The positions head `head` of layer `layer` attends to in `frame`, by sequence position:
/// the sink (position 0) when it has weight, then the targets before the query.
#[must_use]
pub fn head_tints(frame: &TokenFrame, layer: usize, head: usize) -> Vec<(u32, Tint)> {
    let Some(head) = frame.layers.get(layer).and_then(|l| l.heads.get(head)) else {
        return Vec::new();
    };
    let sink = (head.sink > 0.0).then_some((0, Tint::Sink(head.sink)));
    sink.into_iter()
        .chain(
            head.top
                .iter()
                .filter(|t| t.position > 0 && t.position < frame.position)
                .map(|t| (t.position, Tint::Target(t.weight))),
        )
        .collect()
}

/// Lays out the prompt pieces and the generated tokens in lines of `width` columns.
///
/// Lines break only between words: before text that starts with whitespace, or at `\n`. A word
/// wider than a line is split, at token boundaries first. A line started by wrapping drops
/// leading spaces. Tabs become a space and other control characters `U+FFFD`, so nothing can
/// reach the terminal as a command. Also returns the line on which token `selected` starts.
#[must_use]
pub fn wrap_tokens(
    prompt: &[PromptPiece],
    tokens: &[&str],
    width: usize,
    selected: Option<usize>,
) -> (Wrapped, Option<usize>) {
    if width == 0 {
        return (Vec::new(), None);
    }
    let pieces = prompt
        .iter()
        .map(|p| {
            (
                p.text.as_str(),
                p.position.map_or(Owner::Plain, Owner::Prompt),
            )
        })
        .chain(
            tokens
                .iter()
                .enumerate()
                .map(|(i, t)| (*t, Owner::Generated(i))),
        );
    let mut atoms = Vec::new();
    for (text, owner) in pieces {
        split_atoms(text, owner, &mut atoms);
    }
    let selected = selected.map(Owner::Generated);
    let mut wrapper = Wrapper {
        lines: vec![Vec::new()],
        used: 0,
        width,
        soft: false,
    };
    let mut selected_line = None;
    let mut i = 0;
    while i < atoms.len() {
        let Atom::Text(_, _) = &atoms[i] else {
            wrapper.break_line(false);
            if Some(atoms[i].owner()) == selected {
                selected_line.get_or_insert(wrapper.lines.len() - 1);
            }
            i += 1;
            continue;
        };
        // A word: this text and the texts after it that do not start with whitespace.
        let end = (i + 1..atoms.len())
            .find(|&j| match &atoms[j] {
                Atom::Text(text, _) => text.starts_with(char::is_whitespace),
                Atom::Break(_) => true,
            })
            .unwrap_or(atoms.len());
        let word_width: usize = atoms[i..end].iter().map(Atom::width).sum();
        if wrapper.used > 0 && wrapper.used + word_width > width {
            wrapper.break_line(true);
        }
        for atom in &atoms[i..end] {
            if let Atom::Text(text, owner) = atom {
                let line = wrapper.place(text, *owner);
                if Some(*owner) == selected {
                    selected_line.get_or_insert(line);
                }
            }
        }
        i = end;
    }
    if selected_line.is_none() && selected.is_some_and(|s| atoms.iter().all(|a| a.owner() != s)) {
        // An empty token: it sits where the text ends.
        selected_line = selected
            .filter(|s| matches!(s, Owner::Generated(i) if *i < tokens.len()))
            .map(|_| wrapper.lines.len() - 1);
    }
    (wrapper.lines, selected_line)
}

/// Text cut where it can wrap, or a line break.
enum Atom {
    Text(String, Owner),
    Break(Owner),
}

impl Atom {
    fn owner(&self) -> Owner {
        match self {
            Atom::Text(_, owner) | Atom::Break(owner) => *owner,
        }
    }

    fn width(&self) -> usize {
        match self {
            Atom::Text(text, _) => text.width(),
            Atom::Break(_) => 0,
        }
    }
}

/// Cleans `text` and cuts it into atoms: at `\n` (a break) and before each run of whitespace
/// that follows other text, so every place a line may wrap starts an atom.
fn split_atoms(text: &str, owner: Owner, atoms: &mut Vec<Atom>) {
    for (i, part) in text.split('\n').enumerate() {
        if i > 0 {
            atoms.push(Atom::Break(owner));
        }
        let clean: String = part
            .chars()
            .map(|c| match c {
                '\t' => ' ',
                c if c.is_control() || crate::text::is_bidi_control(c) => {
                    char::REPLACEMENT_CHARACTER
                }
                c => c,
            })
            .collect();
        let mut current = String::new();
        for c in clean.chars() {
            let after_text = current.chars().last().is_some_and(|p| !p.is_whitespace());
            if c.is_whitespace() && after_text {
                atoms.push(Atom::Text(std::mem::take(&mut current), owner));
            }
            current.push(c);
        }
        if !current.is_empty() {
            atoms.push(Atom::Text(current, owner));
        }
    }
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
    /// Places `text`, breaking before it if it does not fit and splitting it if it is wider than
    /// a line; returns the line where it starts.
    fn place(&mut self, text: &str, owner: Owner) -> usize {
        let mut first = None;
        if self.used > 0 && self.used + text.width() > self.width {
            self.break_line(true);
        }
        let mut rest = text;
        while !rest.is_empty() {
            if self.used == 0 && self.soft {
                rest = rest.trim_start_matches(' ');
                if rest.is_empty() {
                    break;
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
        first.unwrap_or(self.lines.len() - 1)
    }

    fn break_line(&mut self, soft: bool) {
        self.lines.push(Vec::new());
        self.used = 0;
        self.soft = soft;
    }
}

/// A visible stand-in for a token that shows nothing (empty, spaces, line breaks): `∅`, `␣`
/// or `⏎`, drawn in front of it when it is selected so the selection can be seen.
fn blank_marker(text: &str) -> Option<String> {
    text.chars()
        .all(char::is_whitespace)
        .then(|| crate::text::display_token(text))
}

pub(super) fn render(app: &App, frame: &mut Frame, area: Rect) {
    let block = panel("Output");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let session = app.session();
    let texts: Vec<std::borrow::Cow<str>> = (0..session.revealed())
        .filter_map(|i| session.frame(i).map(|f| (i, f.token.text.as_str())))
        .map(|(i, text)| match blank_marker(text) {
            Some(marker) if app.selected() == Some(i) => format!("{marker}{text}").into(),
            _ => text.into(),
        })
        .collect();
    let tokens: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
    let (lines, selected_line) = wrap_tokens(
        session.prompt_pieces(),
        &tokens,
        usize::from(inner.width),
        app.selected(),
    );
    let tints = app
        .head()
        .zip(app.selected().and_then(|i| session.frame(i)))
        .map(|(head, data)| head_tints(data, app.layer(), head))
        .unwrap_or_default();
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
                    .map(|(text, owner)| Span::styled(text, style_for(app, owner, &tints)))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    frame.render_widget(Paragraph::new(styled), inner);
}

fn style_for(app: &App, owner: Owner, tints: &[(u32, Tint)]) -> Style {
    let (base, position) = match owner {
        Owner::Plain => (Style::new().fg(palette::DIM), None),
        Owner::Prompt(position) => (Style::new().fg(palette::DIM), Some(position)),
        Owner::Generated(index) => {
            let frame = app.session().frame(index);
            let prob = frame.map_or(0.0, |f| f.prob);
            let mut style = Style::new().fg(confidence_color(app.colormap(), prob));
            if app.selected() == Some(index) {
                style = style.add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
                if frame.is_some_and(|f| blank_marker(&f.token.text).is_some()) {
                    style = style.add_modifier(Modifier::REVERSED);
                }
            }
            (style, frame.map(|f| f.position))
        }
    };
    let tint = position.and_then(|p| tints.iter().find(|(q, _)| *q == p).map(|(_, t)| *t));
    match tint {
        Some(Tint::Target(weight)) => {
            let weight = if weight.is_nan() {
                0.0
            } else {
                weight.clamp(0.0, 1.0)
            };
            let bg = app.colormap().sample(0.35 + 0.65 * weight);
            base.fg(readable_text(bg)).bg(bg)
        }
        Some(Tint::Sink(weight)) => {
            let bg = sink_grey(weight);
            base.fg(readable_text(bg)).bg(bg)
        }
        None => base,
    }
}

#[cfg(test)]
mod tests {
    use neurotop_trace::{AttnTarget, HeadFrame, sample_trace};

    use super::*;

    #[test]
    fn bidi_controls_never_reach_the_output() {
        let (lines, _) = wrap_tokens(&[], &["a\u{202e}b", " c\u{2066}"], 20, None);
        let text: String = lines.iter().flatten().map(|(t, _)| t.as_str()).collect();
        assert!(
            !text.contains('\u{202e}') && !text.contains('\u{2066}'),
            "{text:?}"
        );
    }
    use crate::PromptPiece;

    fn seg(text: &str, owner: Owner) -> (String, Owner) {
        (text.to_owned(), owner)
    }

    fn plain(text: &str) -> Vec<PromptPiece> {
        vec![PromptPiece {
            position: None,
            text: text.to_owned(),
        }]
    }

    fn text_of(line: &[(String, Owner)]) -> String {
        line.iter().map(|(t, _)| t.as_str()).collect()
    }

    use Owner::{Generated, Plain, Prompt};

    #[test]
    fn breaks_at_word_boundaries() {
        let (lines, sel) = wrap_tokens(&[], &[" ab", " cd", " ef"], 6, Some(2));
        let expected: Wrapped = vec![
            vec![seg(" ab", Generated(0)), seg(" cd", Generated(1))],
            vec![seg("ef", Generated(2))],
        ];
        assert_eq!(lines, expected);
        assert_eq!(sel, Some(1));
    }

    #[test]
    fn words_are_not_split_across_lines() {
        let (lines, _) = wrap_tokens(&[], &[" The", " E", "iff", "el", " Tower"], 12, None);
        let texts: Vec<String> = lines.iter().map(|l| text_of(l)).collect();
        assert_eq!(texts, [" The Eiffel", "Tower"]);
    }

    #[test]
    fn a_word_wider_than_the_line_is_still_split() {
        let (lines, _) = wrap_tokens(&[], &["abcdef"], 4, None);
        let expected: Wrapped = vec![
            vec![seg("abcd", Generated(0))],
            vec![seg("ef", Generated(0))],
        ];
        assert_eq!(lines, expected);
        let (lines, _) = wrap_tokens(&[], &[" x", " ab", "cd", "ef"], 4, None);
        let texts: Vec<String> = lines.iter().map(|l| text_of(l)).collect();
        assert_eq!(texts, [" x", "abcd", "ef"]);
    }

    #[test]
    fn newlines_start_a_new_line() {
        let (lines, sel) = wrap_tokens(&[], &["a", "\n", "b"], 10, Some(2));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1], vec![seg("b", Generated(2))]);
        assert_eq!(sel, Some(1));
        let (_, sel) = wrap_tokens(&[], &["a", "\n", "b"], 10, Some(1));
        assert_eq!(sel, Some(1));
    }

    #[test]
    fn control_characters_become_replacement_characters() {
        let (lines, _) = wrap_tokens(&plain("\u{7}hi"), &["\u{1b}[2J", "\t"], 20, None);
        let text: String = lines.iter().map(|l| text_of(l)).collect();
        assert_eq!(text, "�hi�[2J ");
    }

    #[test]
    fn prompt_wraps_at_spaces_and_wrapped_lines_drop_the_leading_space() {
        let (lines, _) = wrap_tokens(&plain("hello world"), &[" x", " yz"], 8, None);
        let expected: Wrapped = vec![
            vec![seg("hello", Plain)],
            vec![seg("world", Plain), seg(" x", Generated(0))],
            vec![seg("yz", Generated(1))],
        ];
        assert_eq!(lines, expected);
    }

    #[test]
    fn prompt_pieces_keep_their_positions() {
        let prompt = [
            PromptPiece {
                position: Some(3),
                text: "Hi".to_owned(),
            },
            PromptPiece {
                position: Some(4),
                text: " there".to_owned(),
            },
            PromptPiece {
                position: None,
                text: "\n\n".to_owned(),
            },
        ];
        let (lines, _) = wrap_tokens(&prompt, &["Hello"], 20, None);
        let expected: Wrapped = vec![
            vec![seg("Hi", Prompt(3)), seg(" there", Prompt(4))],
            vec![],
            vec![seg("Hello", Generated(0))],
        ];
        assert_eq!(lines, expected);
    }

    #[test]
    fn zero_width_gives_no_lines() {
        assert_eq!(
            wrap_tokens(&plain("abc"), &["d"], 0, Some(0)),
            (Vec::new(), None)
        );
    }

    #[test]
    fn head_tints_follow_the_selected_head() {
        let mut frame = sample_trace(1, 3).frames.remove(0);
        frame.position = 6;
        frame.layers[1].heads[2] = HeadFrame {
            entropy_bits: 1.0,
            sink: 0.4,
            top: vec![
                AttnTarget {
                    position: 3,
                    weight: 0.5,
                },
                AttnTarget {
                    position: 9,
                    weight: 0.1,
                },
            ],
        };
        assert_eq!(
            head_tints(&frame, 1, 2),
            [(0, Tint::Sink(0.4)), (3, Tint::Target(0.5))]
        );
        assert_eq!(head_tints(&frame, 1, 99), []);
        assert_eq!(head_tints(&frame, 99, 0), []);
    }
}
