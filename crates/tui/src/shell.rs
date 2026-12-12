//! The live application: the start screen (model loading and prompt), then the dashboard fed
//! by the inference thread, and any failure. Like [`App`], state changes only here; commands for
//! the inference thread wait in an outbox the runner drains.

use std::time::Duration;

use neurotop_trace::Trace;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use crate::color::ColorMode;
use crate::live::{LiveCommand, LiveEvent, LoadStatus};
use crate::prompt::{PromptInput, PromptOutcome};
use crate::{Action, App, Session, action_for};

/// Shown when the inference thread ends without saying why.
pub const WORKER_LOST: &str = "the inference thread stopped unexpectedly (see the log file)";

/// How a live session starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveOptions {
    /// The prompt from the command line; `None` shows the prompt box.
    pub prompt: Option<String>,
    /// Start paused in step mode.
    pub step: bool,
    /// The session is being recorded (shows `● REC`).
    pub recording: bool,
    /// Model id as requested, until the model reports its own.
    pub model: String,
    /// Device as requested, until the model reports its own.
    pub device: String,
    /// How colours reach the terminal.
    pub color: ColorMode,
}

/// What a live session leaves behind.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveOutcome {
    /// Everything generated, once generation started.
    pub trace: Option<Trace>,
    /// The failure shown to the user, if any.
    pub error: Option<String>,
    /// The terminal failed during the session (drawing or reading input); what was generated
    /// until then is still in `trace`.
    pub terminal_error: Option<String>,
}

#[derive(Debug, Clone)]
enum Prompt {
    Editing(PromptInput),
    Submitted(String),
}

/// The state of a live session.
#[derive(Debug, Clone)]
pub struct LiveApp {
    options: LiveOptions,
    /// `None` once the model is loaded.
    load: Option<LoadStatus>,
    prompt: Prompt,
    dashboard: Option<App>,
    error: Option<String>,
    /// Generation ended (finished or failed); the inference thread may go away.
    done: bool,
    outbox: Vec<LiveCommand>,
    clock: Duration,
    quit: bool,
    /// The last terminal size, handed to the dashboard when it appears.
    size: Option<(u16, u16)>,
}

impl LiveApp {
    /// The start screen. With a prompt, generation is requested at once (paused first in step
    /// mode); without one, the prompt box takes it.
    #[must_use]
    pub fn new(options: LiveOptions) -> Self {
        let prompt = options.prompt.clone();
        let mut app = Self {
            options,
            load: Some(LoadStatus::Resolving),
            prompt: Prompt::Editing(PromptInput::new()),
            dashboard: None,
            error: None,
            done: false,
            outbox: Vec::new(),
            clock: Duration::ZERO,
            quit: false,
            size: None,
        };
        if let Some(prompt) = prompt {
            app.submit(prompt);
        }
        app
    }

    fn submit(&mut self, prompt: String) {
        if self.options.step {
            self.outbox.push(LiveCommand::Pause);
        }
        self.outbox.push(LiveCommand::Generate {
            prompt: prompt.clone(),
        });
        self.prompt = Prompt::Submitted(prompt);
    }

    fn quit(&mut self) {
        self.outbox.push(LiveCommand::Stop);
        self.quit = true;
    }

    /// One key press. Ctrl+C always quits. On the start screen keys edit the prompt (Esc
    /// quits); on the dashboard they are the usual actions; on the failure screen `q`/Esc quit.
    pub fn on_key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        let ctrl_c = key.code == KeyCode::Char('c')
            && key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        if ctrl_c {
            return self.quit();
        }
        if let Some(app) = &mut self.dashboard {
            if let Some(action) = action_for(key) {
                app.update(action);
                if app.should_quit() {
                    self.quit();
                }
            }
            return;
        }
        if self.error.is_some() {
            if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc) {
                self.quit();
            }
            return;
        }
        match &mut self.prompt {
            Prompt::Editing(input) => match input.handle_key(key) {
                PromptOutcome::Editing => {}
                PromptOutcome::Submit(prompt) => self.submit(prompt),
                PromptOutcome::Cancel => self.quit(),
            },
            Prompt::Submitted(_) => {
                if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc) {
                    self.quit();
                }
            }
        }
    }

    /// Keys that arrived together. On the prompt box, a burst of several characters is a paste
    /// (Windows delivers pastes as key presses): line breaks inside it become spaces instead of
    /// submitting, and only an Enter that ends the burst submits.
    pub fn on_keys(&mut self, keys: &[KeyEvent]) {
        let presses: Vec<KeyEvent> = keys
            .iter()
            .filter(|key| key.kind != KeyEventKind::Release)
            .copied()
            .collect();
        let editing = self.dashboard.is_none()
            && self.error.is_none()
            && matches!(self.prompt, Prompt::Editing(_));
        let text_only = presses.iter().all(|key| {
            let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
            let altgr = ctrl && key.modifiers.contains(KeyModifiers::ALT);
            match key.code {
                KeyCode::Char(_) => !ctrl || altgr,
                KeyCode::Enter | KeyCode::Tab => true,
                _ => false,
            }
        });
        if !(editing && text_only && presses.len() > 1) {
            for key in presses {
                self.on_key(key);
            }
            return;
        }
        let (body, submit) = match presses.split_last() {
            Some((last, body)) if last.code == KeyCode::Enter => (body, true),
            _ => (presses.as_slice(), false),
        };
        let text: String = body
            .iter()
            .map(|key| match key.code {
                KeyCode::Char(c) => c,
                _ => ' ',
            })
            .collect();
        self.on_paste(&text);
        if submit {
            self.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        }
    }

    /// Pasted text, for the prompt box.
    pub fn on_paste(&mut self, text: &str) {
        if let (Prompt::Editing(input), None) = (&mut self.prompt, &self.dashboard) {
            input.paste(text);
        }
    }

    /// A message from the inference thread.
    pub fn on_event(&mut self, event: LiveEvent) {
        match event {
            LiveEvent::Loading(status) => self.load = Some(status),
            LiveEvent::Loaded { model, device } => {
                self.options.model = model;
                self.options.device = device;
                self.load = None;
            }
            LiveEvent::Started(meta) => {
                self.load = None;
                let session = Session::live(*meta);
                let mut dashboard = App::live(session, self.options.step);
                if let Some((width, height)) = self.size {
                    dashboard.update(Action::Resize { width, height });
                }
                self.dashboard = Some(dashboard);
            }
            LiveEvent::Frame(frame) => {
                if let Some(app) = &mut self.dashboard {
                    app.push_frame(*frame);
                }
            }
            LiveEvent::Finished { .. } => self.end(None),
            LiveEvent::Failed { message } => self.end(Some(message)),
        }
    }

    /// The inference thread is gone. Expected after generation ended; otherwise a failure.
    pub fn on_disconnect(&mut self) {
        if !self.done {
            self.end(Some(WORKER_LOST.to_owned()));
        }
    }

    fn end(&mut self, error: Option<String>) {
        self.done = true;
        if error.is_some() {
            self.error = error;
        }
        if let Some(app) = &mut self.dashboard {
            app.finish();
        }
    }

    /// The terminal changed size.
    pub fn on_resize(&mut self, width: u16, height: u16) {
        self.size = Some((width, height));
        if let Some(app) = &mut self.dashboard {
            app.update(Action::Resize { width, height });
        }
    }

    /// Time passes: animations and the loading spinner advance.
    pub fn tick(&mut self, dt: Duration) {
        self.clock += dt;
        if let Some(app) = &mut self.dashboard {
            app.update(Action::Tick(dt));
        }
    }

    /// Commands for the inference thread queued since the last call.
    pub fn take_commands(&mut self) -> Vec<LiveCommand> {
        let mut commands = self
            .dashboard
            .as_mut()
            .map(App::take_commands)
            .unwrap_or_default();
        commands.append(&mut self.outbox);
        commands
    }

    /// Whether the user asked to leave.
    #[must_use]
    pub fn should_quit(&self) -> bool {
        self.quit
    }

    /// Whether the screen changes without input (generation, easing, the loading spinner).
    #[must_use]
    pub fn is_animating(&self) -> bool {
        match &self.dashboard {
            Some(app) => app.is_animating(),
            None => self.error.is_none() && self.load.is_some(),
        }
    }

    /// What the session produced: the trace once generation started, and the failure.
    #[must_use]
    pub fn into_outcome(self) -> LiveOutcome {
        LiveOutcome {
            trace: self.dashboard.map(|app| app.into_session().into_trace()),
            error: self.error,
            terminal_error: None,
        }
    }

    pub(crate) fn options(&self) -> &LiveOptions {
        &self.options
    }

    pub(crate) fn load(&self) -> Option<&LoadStatus> {
        self.load.as_ref()
    }

    pub(crate) fn prompt_input(&self) -> Option<&PromptInput> {
        match &self.prompt {
            Prompt::Editing(input) => Some(input),
            Prompt::Submitted(_) => None,
        }
    }

    pub(crate) fn submitted(&self) -> Option<&str> {
        match &self.prompt {
            Prompt::Editing(_) => None,
            Prompt::Submitted(prompt) => Some(prompt),
        }
    }

    pub(crate) fn dashboard(&self) -> Option<&App> {
        self.dashboard.as_ref()
    }

    pub(crate) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub(crate) fn clock(&self) -> Duration {
        self.clock
    }
}
