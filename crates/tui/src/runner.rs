//! The event loop: the only code that touches the real terminal.

use std::io::IsTerminal;
use std::panic::PanicHookInfo;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use neurotop_trace::Trace;
use ratatui::crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyEvent,
};
use ratatui::{DefaultTerminal, Frame};

use crate::live::{LiveCommand, LiveEvent, WORKER_THREAD};
use crate::shell::{LiveApp, LiveOptions, LiveOutcome};
use crate::{Action, App, ReplayOptions, Session, TuiError, action_for, view, view_live};

/// Frame budget while something moves (~60 fps).
const FRAME: Duration = Duration::from_millis(16);
/// Longest wait for news from the inference thread while it is working.
const PUMP: Duration = Duration::from_millis(50);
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
    let mut app = App::new(Session::new(trace), options);
    let mut terminal = ratatui::try_init()?;
    let _restore = RestoreOnDrop::new();
    event_loop(&mut terminal, &mut app)
}

/// Runs a live session in the terminal until the user quits: `commands` go to the inference
/// thread, `events` come from it. Returns what was generated and any failure.
///
/// The inference thread is never joined: it may still be busy (a long prompt) when the user
/// quits, and it stops on its own once `commands` is dropped. A panic in that thread (named
/// [`WORKER_THREAD`]) is logged instead of tearing the terminal down under the running UI.
///
/// # Errors
/// [`TuiError::NotATerminal`] if stdout is redirected, [`TuiError::Io`] if the terminal fails.
pub fn run_live(
    options: LiveOptions,
    commands: Sender<LiveCommand>,
    events: Receiver<LiveEvent>,
) -> Result<LiveOutcome, TuiError> {
    ensure_terminal(std::io::stdout().is_terminal())?;
    let mut program = Live {
        app: LiveApp::new(options),
        commands,
        events,
        disconnected: false,
    };
    let mut terminal = ratatui::try_init()?;
    let restore = RestoreOnDrop::new();
    let hook = install_worker_hook();
    let result = event_loop(&mut terminal, &mut program);
    drop(hook);
    drop(restore);
    result.map(|()| program.app.into_outcome())
}

fn ensure_terminal(stdout_is_terminal: bool) -> Result<(), TuiError> {
    if stdout_is_terminal {
        Ok(())
    } else {
        Err(TuiError::NotATerminal)
    }
}

/// Turns on bracketed paste; when dropped, turns it off and leaves raw mode and the alternate
/// screen.
struct RestoreOnDrop;

impl RestoreOnDrop {
    fn new() -> Self {
        // Best effort: the legacy Windows console has no bracketed paste, and pasting then
        // arrives as key presses.
        if let Err(error) = ratatui::crossterm::execute!(std::io::stdout(), EnableBracketedPaste) {
            tracing::debug!(%error, "bracketed paste unavailable");
        }
        Self
    }
}

impl Drop for RestoreOnDrop {
    fn drop(&mut self) {
        let _ = ratatui::crossterm::execute!(std::io::stdout(), DisableBracketedPaste);
        ratatui::restore();
    }
}

/// Whether a panic on the thread called `name` must stay off the terminal.
fn is_worker_thread(name: Option<&str>) -> bool {
    name == Some(WORKER_THREAD)
}

type Hook = Box<dyn Fn(&PanicHookInfo<'_>) + Send + Sync + 'static>;

/// Puts the previous panic hook back when dropped.
struct HookGuard {
    previous: Arc<Hook>,
}

impl Drop for HookGuard {
    fn drop(&mut self) {
        // Changing the hook while panicking aborts the process.
        if std::thread::panicking() {
            return;
        }
        let previous = Arc::clone(&self.previous);
        let _ours = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| previous(info)));
    }
}

/// Wraps the current panic hook (ratatui's, which restores the terminal): a panic on the
/// inference thread is only logged; any other runs the previous hook.
fn install_worker_hook() -> HookGuard {
    let previous: Arc<Hook> = Arc::new(std::panic::take_hook());
    let chained = Arc::clone(&previous);
    std::panic::set_hook(Box::new(move |info| {
        if is_worker_thread(std::thread::current().name()) {
            let message = info
                .payload()
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic payload");
            let location = info.location().map(ToString::to_string).unwrap_or_default();
            tracing::error!(message, location, "the inference thread panicked");
        } else {
            chained(info);
        }
    }));
    HookGuard { previous }
}

/// What the event loop drives: the replay [`App`] or a live session.
trait Program {
    fn on_key(&mut self, key: KeyEvent);
    fn on_paste(&mut self, _text: &str) {}
    fn tick(&mut self, dt: Duration);
    fn draw(&self, frame: &mut Frame);
    fn should_quit(&self) -> bool;
    fn is_animating(&self) -> bool;
    /// Exchanges messages with the inference thread; returns whether anything arrived.
    fn pump(&mut self) -> bool {
        false
    }
    /// Longest the loop may wait for input before calling [`Program::pump`] again.
    fn patience(&self) -> Duration {
        IDLE
    }
}

impl Program for App {
    fn on_key(&mut self, key: KeyEvent) {
        if let Some(action) = action_for(key) {
            self.update(action);
        }
    }

    fn tick(&mut self, dt: Duration) {
        self.update(Action::Tick(dt));
    }

    fn draw(&self, frame: &mut Frame) {
        view(self, frame);
    }

    fn should_quit(&self) -> bool {
        App::should_quit(self)
    }

    fn is_animating(&self) -> bool {
        App::is_animating(self)
    }
}

/// A live session and its channels to the inference thread.
struct Live {
    app: LiveApp,
    commands: Sender<LiveCommand>,
    events: Receiver<LiveEvent>,
    disconnected: bool,
}

impl Program for Live {
    fn on_key(&mut self, key: KeyEvent) {
        self.app.on_key(key);
    }

    fn on_paste(&mut self, text: &str) {
        self.app.on_paste(text);
    }

    fn tick(&mut self, dt: Duration) {
        self.app.tick(dt);
    }

    fn draw(&self, frame: &mut Frame) {
        view_live(&self.app, frame);
    }

    fn should_quit(&self) -> bool {
        self.app.should_quit()
    }

    fn is_animating(&self) -> bool {
        self.app.is_animating()
    }

    fn pump(&mut self) -> bool {
        let mut changed = false;
        while !self.disconnected {
            match self.events.try_recv() {
                Ok(event) => {
                    self.app.on_event(event);
                    changed = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.disconnected = true;
                    self.app.on_disconnect();
                    changed = true;
                }
            }
        }
        for command in self.app.take_commands() {
            // The inference thread may already be gone; nothing is waiting for the answer.
            let _ = self.commands.send(command);
        }
        changed
    }

    fn patience(&self) -> Duration {
        if self.disconnected { IDLE } else { PUMP }
    }
}

fn event_loop(terminal: &mut DefaultTerminal, program: &mut impl Program) -> Result<(), TuiError> {
    let mut last = Instant::now();
    let mut dirty = true;
    loop {
        dirty |= program.pump();
        if program.should_quit() {
            return Ok(());
        }
        let now = Instant::now();
        let moving = program.is_animating();
        program.tick(now - last);
        last = now;
        if dirty || moving {
            terminal.draw(|frame| program.draw(frame))?;
            dirty = false;
        }
        let timeout = if program.is_animating() {
            FRAME.saturating_sub(now.elapsed())
        } else {
            program.patience()
        };
        if event::poll(timeout)? {
            match event::read()? {
                Event::Key(key) => {
                    program.on_key(key);
                    dirty = true;
                }
                Event::Paste(text) => {
                    program.on_paste(&text);
                    dirty = true;
                }
                Event::Resize(..) => dirty = true,
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::{LiveEvent, WORKER_THREAD};
    use crate::shell::LiveOptions;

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

    #[test]
    fn only_the_worker_thread_is_kept_off_the_terminal() {
        assert!(is_worker_thread(Some(WORKER_THREAD)));
        assert!(!is_worker_thread(Some("main")));
        assert!(!is_worker_thread(None));
    }

    #[test]
    fn run_live_needs_a_terminal() {
        // cargo test captures stdout, so it is never a terminal here.
        let (commands, _) = std::sync::mpsc::channel();
        let (_, events) = std::sync::mpsc::channel();
        let options = LiveOptions {
            prompt: None,
            step: false,
            recording: false,
            model: "m".to_owned(),
            device: "cpu".to_owned(),
        };
        assert!(matches!(
            run_live(options, commands, events),
            Err(TuiError::NotATerminal)
        ));
    }

    #[test]
    fn a_panicking_worker_prints_nothing_and_disconnects() {
        let guard = install_worker_hook();
        let (sender, events) = std::sync::mpsc::channel::<LiveEvent>();
        let worker = std::thread::Builder::new()
            .name(WORKER_THREAD.to_owned())
            .spawn(move || {
                let _sender = sender;
                panic!("boom in the worker");
            })
            .unwrap();
        assert!(worker.join().is_err());
        drop(guard);
        assert_eq!(
            events.try_recv(),
            Err(TryRecvError::Disconnected)
        );
    }
}
