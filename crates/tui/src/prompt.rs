//! The prompt box: a single-line text editor driven by key events.

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Longest prompt accepted, in characters.
pub const MAX_PROMPT_CHARS: usize = 4000;

/// The text being typed and the cursor (a byte offset on a char boundary).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptInput {
    text: String,
    cursor: usize,
    /// Characters in `text`, kept as it changes so a long paste stays linear.
    chars: usize,
}

/// What a key press did to the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptOutcome {
    /// Still editing.
    Editing,
    /// Enter on a non-empty prompt: the trimmed text.
    Submit(String),
    /// Esc or Ctrl+C.
    Cancel,
}

impl PromptInput {
    /// An empty prompt.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The text typed so far.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Display columns before the cursor.
    #[must_use]
    pub fn cursor_width(&self) -> usize {
        self.text[..self.cursor].width()
    }

    /// Applies one key press. Releases are ignored. Ctrl+C and Esc cancel; other Ctrl chords do
    /// nothing, except Ctrl+Alt (`AltGr` on Windows), which types its character.
    pub fn handle_key(&mut self, key: KeyEvent) -> PromptOutcome {
        if key.kind == KeyEventKind::Release {
            return PromptOutcome::Editing;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let altgr = ctrl && key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc => return PromptOutcome::Cancel,
            KeyCode::Char('c') if ctrl && !altgr => return PromptOutcome::Cancel,
            KeyCode::Enter => {
                let prompt = self.text.trim();
                if !prompt.is_empty() {
                    return PromptOutcome::Submit(prompt.to_owned());
                }
            }
            KeyCode::Char(c) if !ctrl || altgr => self.insert(c),
            KeyCode::Backspace => {
                if let Some(c) = self.text[..self.cursor].chars().next_back() {
                    self.cursor -= c.len_utf8();
                    self.text.remove(self.cursor);
                    self.chars -= 1;
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.text.len() {
                    self.text.remove(self.cursor);
                    self.chars -= 1;
                }
            }
            KeyCode::Left => {
                if let Some(c) = self.text[..self.cursor].chars().next_back() {
                    self.cursor -= c.len_utf8();
                }
            }
            KeyCode::Right => {
                if let Some(c) = self.text[self.cursor..].chars().next() {
                    self.cursor += c.len_utf8();
                }
            }
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.text.len(),
            _ => {}
        }
        PromptOutcome::Editing
    }

    /// The text broken into lines of at most `width` display columns (by character, not by
    /// word), and the cursor as (line, column). A cursor at the end of a full line moves to the
    /// start of the next one, which is then included (empty).
    #[must_use]
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let width = width.max(1);
        let mut lines = vec![String::new()];
        let mut column = 0;
        let mut cursor = (0, 0);
        for (offset, c) in self.text.char_indices() {
            if offset == self.cursor {
                cursor = (lines.len() - 1, column);
            }
            let w = UnicodeWidthChar::width(c).unwrap_or(0);
            if column + w > width && column > 0 {
                lines.push(String::new());
                column = 0;
                if offset == self.cursor {
                    cursor = (lines.len() - 1, 0);
                }
            }
            if let Some(line) = lines.last_mut() {
                line.push(c);
            }
            column += w;
        }
        if self.cursor == self.text.len() {
            if column >= width {
                lines.push(String::new());
                column = 0;
            }
            cursor = (lines.len() - 1, column);
        }
        (lines, cursor)
    }

    /// Inserts pasted text at the cursor: line breaks and tabs become spaces, other control
    /// characters are dropped.
    pub fn paste(&mut self, text: &str) {
        let room = MAX_PROMPT_CHARS.saturating_sub(self.chars);
        let clean: String = text
            .replace("\r\n", "\n")
            .chars()
            .map(|c| {
                if matches!(c, '\r' | '\n' | '\t') {
                    ' '
                } else {
                    c
                }
            })
            .filter(|c| !c.is_control())
            .take(room)
            .collect();
        self.text.insert_str(self.cursor, &clean);
        self.cursor += clean.len();
        self.chars += clean.chars().count();
    }

    /// Inserts `c` at the cursor unless it is a control character or the prompt is full.
    fn insert(&mut self, c: char) {
        if c.is_control() || self.chars >= MAX_PROMPT_CHARS {
            return;
        }
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.chars += 1;
    }
}

#[cfg(test)]
mod tests {
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

    use super::*;

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn type_text(input: &mut PromptInput, text: &str) {
        for c in text.chars() {
            assert_eq!(
                input.handle_key(press(KeyCode::Char(c))),
                PromptOutcome::Editing
            );
        }
    }

    #[test]
    fn typing_and_editing_respect_multibyte_characters() {
        let mut input = PromptInput::new();
        type_text(&mut input, "héllo 東京");
        input.handle_key(press(KeyCode::Left));
        input.handle_key(press(KeyCode::Left));
        input.handle_key(press(KeyCode::Backspace));
        assert_eq!(input.text(), "héllo東京");
        assert_eq!(input.cursor_width(), 5);
        input.handle_key(press(KeyCode::End));
        assert_eq!(input.cursor_width(), 9);
        input.handle_key(press(KeyCode::Backspace));
        assert_eq!(input.text(), "héllo東");
        input.handle_key(press(KeyCode::Home));
        input.handle_key(press(KeyCode::Delete));
        input.handle_key(press(KeyCode::Right));
        assert_eq!((input.text(), input.cursor_width()), ("éllo東", 1));
    }

    #[test]
    fn layout_wraps_by_display_width_and_places_the_cursor() {
        let mut input = PromptInput::new();
        input.paste("abcd東京x");
        // "東京x" fills the 5 columns, so the cursor after it starts a new line.
        assert_eq!(
            input.layout(5),
            (
                vec!["abcd".to_owned(), "東京x".to_owned(), String::new()],
                (2, 0)
            )
        );
        assert_eq!(
            input.layout(6),
            (vec!["abcd東".to_owned(), "京x".to_owned()], (1, 3))
        );
        input.handle_key(press(KeyCode::Home));
        assert_eq!(input.layout(5).1, (0, 0));
        input.handle_key(press(KeyCode::End));
        input.handle_key(press(KeyCode::Backspace));
        // "abcd東京" ends a full line: the cursor moves to a new empty line.
        assert_eq!(
            input.layout(4),
            (
                vec!["abcd".to_owned(), "東京".to_owned(), String::new()],
                (2, 0)
            )
        );
        assert_eq!(PromptInput::new().layout(0), (vec![String::new()], (0, 0)));
    }

    #[test]
    fn enter_submits_trimmed_text_and_ignores_empty() {
        let mut input = PromptInput::new();
        type_text(&mut input, "  ");
        assert_eq!(
            input.handle_key(press(KeyCode::Enter)),
            PromptOutcome::Editing
        );
        type_text(&mut input, "hi ");
        assert_eq!(
            input.handle_key(press(KeyCode::Enter)),
            PromptOutcome::Submit("hi".to_owned())
        );
    }

    #[test]
    fn paste_flattens_newlines_and_drops_control_characters() {
        let mut input = PromptInput::new();
        input.paste("a\r\nb\tc\x1b[31m\u{7}d");
        assert_eq!(input.text(), "a b c[31md");
        assert_eq!(input.cursor_width(), 10);
    }

    #[test]
    fn a_large_paste_is_accepted_up_to_the_limit() {
        let mut input = PromptInput::new();
        input.paste("ab");
        input.handle_key(press(KeyCode::Left));
        input.paste(&"é".repeat(5000));
        assert_eq!(input.text().chars().count(), MAX_PROMPT_CHARS);
        assert!(input.text().starts_with("aé") && input.text().ends_with("éb"));
        // The cursor sits after the last pasted character, before "b".
        assert_eq!(input.cursor_width(), MAX_PROMPT_CHARS - 1);
        input.handle_key(press(KeyCode::Backspace));
        input.handle_key(press(KeyCode::Char('x')));
        assert_eq!(input.text().chars().count(), MAX_PROMPT_CHARS);
        input.handle_key(press(KeyCode::Char('y')));
        assert_eq!(input.text().chars().count(), MAX_PROMPT_CHARS);
        assert!(
            input.text().ends_with("éxb"),
            "{}",
            &input.text()[input.text().len() - 8..]
        );
    }

    #[test]
    fn input_is_capped_and_releases_are_ignored() {
        let mut input = PromptInput::new();
        input.paste(&"x".repeat(MAX_PROMPT_CHARS + 1000));
        assert_eq!(input.text().chars().count(), MAX_PROMPT_CHARS);
        input.handle_key(press(KeyCode::Char('y')));
        assert_eq!(input.text().chars().count(), MAX_PROMPT_CHARS);

        let mut input = PromptInput::new();
        let release = KeyEvent::new_with_kind(
            KeyCode::Char('x'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        input.handle_key(release);
        assert_eq!(input.text(), "");
    }

    #[test]
    fn escape_and_ctrl_c_cancel_and_ctrl_keys_do_not_type() {
        let mut input = PromptInput::new();
        assert_eq!(input.handle_key(press(KeyCode::Esc)), PromptOutcome::Cancel);
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(input.handle_key(ctrl_c), PromptOutcome::Cancel);
        let ctrl_a = KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL);
        assert_eq!(input.handle_key(ctrl_a), PromptOutcome::Editing);
        assert_eq!(input.text(), "");
        // Shifted and AltGr characters still type.
        input.handle_key(KeyEvent::new(KeyCode::Char('Q'), KeyModifiers::SHIFT));
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        input.handle_key(KeyEvent::new(KeyCode::Char('@'), altgr));
        assert_eq!(input.text(), "Q@");
    }
}
