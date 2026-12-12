//! Everything that can change the app's state, and the key bindings that produce it.

use std::time::Duration;

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

/// A change to the app's state. Produced by keys ([`action_for`]) and by the clock (`Tick`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Time passed: advance playback and animations.
    Tick(Duration),
    /// Pause or resume playback.
    TogglePause,
    /// One more token: generate one (live) or reveal one (replay), then stay paused.
    Step,
    /// Select the previous token.
    PrevToken,
    /// Select the next token (past the newest one: follow new tokens again).
    NextToken,
    /// Select the first generated token.
    FirstToken,
    /// Select the newest token and follow new ones.
    LastToken,
    /// Select the layer above (towards L00).
    LayerUp,
    /// Select the layer below.
    LayerDown,
    /// Open or close the selected layer's neuron detail.
    ToggleLayerDetail,
    /// Close any open popup; with none open, clear the head selection.
    CloseOverlay,
    /// Select the next attention head (after the last one: none).
    NextHead,
    /// Select the previous attention head (before the first one: none).
    PrevHead,
    /// Play twice as fast.
    SpeedUp,
    /// Play half as fast.
    SpeedDown,
    /// Switch to the next colormap.
    CycleColormap,
    /// Open or close the help overlay.
    ToggleHelp,
    /// Switch between the full layout and one big panel at a time.
    CycleView,
    /// The terminal changed size (sent at start and on every resize).
    Resize {
        /// Columns.
        width: u16,
        /// Rows.
        height: u16,
    },
    /// Leave the app.
    Quit,
}

/// The action bound to `key`, if any.
///
/// Only presses and auto-repeats count: Windows reports key releases too, and acting on them
/// would run every action twice.
#[must_use]
pub fn action_for(key: KeyEvent) -> Option<Action> {
    if key.kind == KeyEventKind::Release {
        return None;
    }
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return (key.code == KeyCode::Char('c')).then_some(Action::Quit);
    }
    // Alt chords belong to the terminal or the window manager (Alt+Tab), never to the app.
    if key.modifiers.contains(KeyModifiers::ALT) {
        return None;
    }
    Some(match key.code {
        KeyCode::Char(' ') => Action::TogglePause,
        // A held `n` must not generate a run of tokens.
        KeyCode::Char('n') if key.kind == KeyEventKind::Repeat => return None,
        KeyCode::Char('n') => Action::Step,
        KeyCode::Left | KeyCode::Char('h') => Action::PrevToken,
        KeyCode::Right | KeyCode::Char('l') => Action::NextToken,
        KeyCode::Home | KeyCode::Char('g') => Action::FirstToken,
        KeyCode::End | KeyCode::Char('G') => Action::LastToken,
        KeyCode::Up | KeyCode::Char('k') => Action::LayerUp,
        KeyCode::Down | KeyCode::Char('j') => Action::LayerDown,
        KeyCode::Enter => Action::ToggleLayerDetail,
        KeyCode::Esc => Action::CloseOverlay,
        KeyCode::Tab => Action::NextHead,
        KeyCode::BackTab => Action::PrevHead,
        KeyCode::Char('+' | '=') => Action::SpeedUp,
        KeyCode::Char('-') => Action::SpeedDown,
        KeyCode::Char('c') => Action::CycleColormap,
        KeyCode::Char('?') => Action::ToggleHelp,
        KeyCode::Char('v') => Action::CycleView,
        KeyCode::Char('q') => Action::Quit,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

    use super::*;

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new_with_kind(code, KeyModifiers::NONE, KeyEventKind::Press)
    }

    #[test]
    fn n_steps() {
        let n = KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE);
        assert_eq!(action_for(n), Some(Action::Step));
    }

    #[test]
    fn release_events_are_ignored() {
        let release = KeyEvent::new_with_kind(
            KeyCode::Char('q'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert_eq!(action_for(release), None);
        assert_eq!(action_for(press(KeyCode::Char('q'))), Some(Action::Quit));
        let repeat =
            KeyEvent::new_with_kind(KeyCode::Left, KeyModifiers::NONE, KeyEventKind::Repeat);
        assert_eq!(action_for(repeat), Some(Action::PrevToken));
    }

    #[test]
    fn question_mark_toggles_help_with_or_without_shift() {
        assert_eq!(
            action_for(press(KeyCode::Char('?'))),
            Some(Action::ToggleHelp)
        );
        let shifted =
            KeyEvent::new_with_kind(KeyCode::Char('?'), KeyModifiers::SHIFT, KeyEventKind::Press);
        assert_eq!(action_for(shifted), Some(Action::ToggleHelp));
    }

    #[test]
    fn alt_chords_do_nothing() {
        for code in [
            KeyCode::Tab,
            KeyCode::Char('q'),
            KeyCode::Left,
            KeyCode::Char('v'),
        ] {
            let alt = KeyEvent::new_with_kind(code, KeyModifiers::ALT, KeyEventKind::Press);
            assert_eq!(action_for(alt), None, "{code:?}");
        }
        let ctrl_c = KeyEvent::new_with_kind(
            KeyCode::Char('c'),
            KeyModifiers::CONTROL,
            KeyEventKind::Press,
        );
        assert_eq!(action_for(ctrl_c), Some(Action::Quit));
    }

    #[test]
    fn tab_and_backtab_select_heads() {
        assert_eq!(action_for(press(KeyCode::Tab)), Some(Action::NextHead));
        let back_tab =
            KeyEvent::new_with_kind(KeyCode::BackTab, KeyModifiers::SHIFT, KeyEventKind::Press);
        assert_eq!(action_for(back_tab), Some(Action::PrevHead));
        // AltGr arrives as Ctrl+Alt on Windows: chords never move the head.
        let chord = KeyEvent::new_with_kind(
            KeyCode::Tab,
            KeyModifiers::CONTROL | KeyModifiers::ALT,
            KeyEventKind::Press,
        );
        assert_eq!(action_for(chord), None);
    }

    #[test]
    fn key_table() {
        for (code, action) in [
            (KeyCode::Char(' '), Action::TogglePause),
            (KeyCode::Left, Action::PrevToken),
            (KeyCode::Char('h'), Action::PrevToken),
            (KeyCode::Right, Action::NextToken),
            (KeyCode::Char('l'), Action::NextToken),
            (KeyCode::Home, Action::FirstToken),
            (KeyCode::Char('g'), Action::FirstToken),
            (KeyCode::End, Action::LastToken),
            (KeyCode::Char('G'), Action::LastToken),
            (KeyCode::Up, Action::LayerUp),
            (KeyCode::Char('k'), Action::LayerUp),
            (KeyCode::Down, Action::LayerDown),
            (KeyCode::Char('j'), Action::LayerDown),
            (KeyCode::Enter, Action::ToggleLayerDetail),
            (KeyCode::Esc, Action::CloseOverlay),
            (KeyCode::Char('+'), Action::SpeedUp),
            (KeyCode::Char('='), Action::SpeedUp),
            (KeyCode::Char('-'), Action::SpeedDown),
            (KeyCode::Char('c'), Action::CycleColormap),
        ] {
            assert_eq!(action_for(press(code)), Some(action), "{code:?}");
        }
        assert_eq!(action_for(press(KeyCode::Char('x'))), None);
    }

    #[test]
    fn ctrl_c_quits_instead_of_cycling_colours() {
        let ctrl_c = KeyEvent::new_with_kind(
            KeyCode::Char('c'),
            KeyModifiers::CONTROL,
            KeyEventKind::Press,
        );
        assert_eq!(action_for(ctrl_c), Some(Action::Quit));
    }
}
