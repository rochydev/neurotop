//! The event loop: the only code that touches the real terminal.

use std::io::IsTerminal;
use std::time::{Duration, Instant};

use neurotop_trace::Trace;
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event};

use crate::{Action, App, ReplayOptions, Session, TuiError, action_for, view};

/// Frame budget while something moves (~60 fps).
const FRAME: Duration = Duration::from_millis(16);
/// How long to wait for input when nothing moves; nothing is redrawn meanwhile.
const IDLE: Duration = Duration::from_millis(250);

/// Plays `trace` in the terminal until the user quits.
///
/// The terminal is restored on every exit path: normal return, error, and panic (ratatui's
/// panic hook restores it before the panic message is printed).
///
/// # Errors
/// [`TuiError::NotATerminal`] if stdout is redirected, [`TuiError::Io`] if the terminal fails.
pub fn run_replay(trace: Trace, options: ReplayOptions) -> Result<(), TuiError> {
    ensure_terminal(std::io::stdout().is_terminal())?;
    let app = App::new(Session::new(trace), options);
    let mut terminal = ratatui::try_init()?;
    let _restore = RestoreOnDrop;
    event_loop(&mut terminal, app)
}

fn ensure_terminal(stdout_is_terminal: bool) -> Result<(), TuiError> {
    if stdout_is_terminal {
        Ok(())
    } else {
        Err(TuiError::NotATerminal)
    }
}

/// Leaves raw mode and the alternate screen when dropped.
struct RestoreOnDrop;

impl Drop for RestoreOnDrop {
    fn drop(&mut self) {
        ratatui::restore();
    }
}

fn event_loop(terminal: &mut DefaultTerminal, mut app: App) -> Result<(), TuiError> {
    let mut last = Instant::now();
    let mut dirty = true;
    while !app.should_quit() {
        let now = Instant::now();
        let moving = app.is_animating();
        app.update(Action::Tick(now - last));
        last = now;
        if dirty || moving {
            terminal.draw(|frame| view(&app, frame))?;
            dirty = false;
        }
        let timeout = if app.is_animating() {
            FRAME.saturating_sub(now.elapsed())
        } else {
            IDLE
        };
        if event::poll(timeout)? {
            match event::read()? {
                Event::Key(key) => {
                    if let Some(action) = action_for(key) {
                        app.update(action);
                        dirty = true;
                    }
                }
                Event::Resize(..) => dirty = true,
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn not_a_terminal_is_reported() {
        assert!(matches!(
            ensure_terminal(false),
            Err(TuiError::NotATerminal)
        ));
        assert!(ensure_terminal(true).is_ok());
        assert!(
            TuiError::NotATerminal
                .to_string()
                .contains("interactive terminal")
        );
    }
}
