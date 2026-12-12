//! Application state and its single update function (the Elm architecture).
//!
//! Key presses and the clock become [`Action`]s; [`App::update`] is the only place state
//! changes; the view only reads [`App`].

use std::time::Duration;

use crate::Action;
use crate::anim::Smoothed;
use crate::live::LiveCommand;
use crate::playback::{ReplayOptions, SPEED_RANGE, frame_delay};
use crate::session::Session;
use crate::theme::Colormap;

/// A popup drawn over the panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlay {
    /// The selected layer's strongest neurons.
    LayerDetail,
    /// Every key and a sentence per panel.
    Help,
}

/// The panel that gets the screen in the compact view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    /// Layers × neurons heatmap.
    Neurons,
    /// Logit lens.
    Lens,
    /// Attention heads.
    Attention,
}

/// How the dashboard is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// Every panel (needs [`MIN_WIDTH`](crate::view::MIN_WIDTH)×[`MIN_HEIGHT`](crate::view::MIN_HEIGHT)).
    Full,
    /// Output, next token, timeline and one big panel.
    Compact(Focus),
}

/// The view after `view` when `v` is pressed: Full, then each compact panel, then Full again
/// (skipped while the full layout does not fit).
#[must_use]
pub fn next_view(view: View, full_fits: bool) -> View {
    match view {
        View::Compact(Focus::Neurons) => View::Compact(Focus::Lens),
        View::Compact(Focus::Lens) => View::Compact(Focus::Attention),
        View::Compact(Focus::Attention) if full_fits => View::Full,
        View::Full | View::Compact(Focus::Attention) => View::Compact(Focus::Neurons),
    }
}

/// Where frames come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feed {
    /// A recorded trace revealed at its recorded pace.
    Replay,
    /// A model generating now; frames are pushed as they arrive.
    Live {
        /// The last pause came from `n` (step mode).
        stepping: bool,
        /// Generation has ended; nothing more will arrive.
        finished: bool,
        /// A step was asked for and its token has not arrived yet.
        step_pending: bool,
    },
}

/// What the status bar shows as the playback mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    /// Replaying at `speed`×.
    Replay {
        /// Playback speed multiplier.
        speed: f32,
    },
    /// Replay paused.
    ReplayPaused,
    /// Every recorded frame is visible.
    ReplayEnded,
    /// Generating continuously.
    Live,
    /// Generation paused with `space`.
    Paused,
    /// Generation paused, one token per `n`.
    Step,
    /// Generation has ended.
    Done,
}

/// The whole state of the interface.
#[derive(Debug, Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "following, paused, quit and layer_moved are independent flags, not one state machine"
)]
pub struct App {
    session: Session,
    selected: Option<usize>,
    following: bool,
    layer: usize,
    paused: bool,
    speed: f32,
    /// Time spent waiting for the next frame to appear.
    waited: Duration,
    overlay: Option<Overlay>,
    /// First help item shown while the help is open.
    help_scroll: usize,
    /// The layout the user chose; Full falls back to compact while it does not fit.
    view: View,
    /// Whether the terminal is big enough for the full layout (last [`Action::Resize`]).
    full_fits: bool,
    /// The chosen attention head, kept as chosen: [`App::head`] clamps it to the layer shown.
    head: Option<usize>,
    colormap: Colormap,
    heat: Smoothed,
    quit: bool,
    /// Whether the user has picked a layer; until then the lens keeps the crystallization in view.
    layer_moved: bool,
    feed: Feed,
    /// Commands for the inference thread, drained by [`App::take_commands`].
    outbox: Vec<LiveCommand>,
}

impl App {
    /// A replay of `session`, playing, following the newest token, on the middle layer.
    #[must_use]
    pub fn new(session: Session, options: ReplayOptions) -> Self {
        let layer = session.n_layers() / 2;
        let mut app = Self {
            session,
            selected: None,
            following: true,
            layer,
            paused: false,
            speed: options.speed.clamp(SPEED_RANGE.0, SPEED_RANGE.1),
            waited: Duration::ZERO,
            overlay: None,
            help_scroll: 0,
            view: View::Full,
            full_fits: true,
            head: None,
            colormap: Colormap::Viridis,
            heat: Smoothed::new(),
            quit: false,
            layer_moved: false,
            feed: Feed::Replay,
            outbox: Vec::new(),
        };
        app.sync_selection();
        app
    }

    /// A dashboard for a live generation: frames arrive with [`App::push_frame`]. With
    /// `step`, it starts paused in step mode.
    #[must_use]
    pub fn live(session: Session, step: bool) -> Self {
        let mut app = Self::new(
            session,
            ReplayOptions {
                speed: 1.0,
                color: crate::color::ColorMode::TrueColor,
            },
        );
        app.feed = Feed::Live {
            stepping: step,
            finished: false,
            step_pending: false,
        };
        app.paused = step;
        app
    }

    /// Adds a frame that just arrived from the model.
    pub fn push_frame(&mut self, frame: neurotop_trace::TokenFrame) {
        if let Feed::Live { step_pending, .. } = &mut self.feed {
            *step_pending = false;
        }
        self.session.push(frame);
        self.sync_selection();
    }

    /// Marks a live generation as ended: pause and step no longer send anything.
    pub fn finish(&mut self) {
        if let Feed::Live { finished, .. } = &mut self.feed {
            *finished = true;
        }
    }

    /// Whether frames come from a model generating now.
    #[must_use]
    pub fn is_live(&self) -> bool {
        matches!(self.feed, Feed::Live { .. })
    }

    /// The session, with every frame received or revealed so far.
    #[must_use]
    pub fn into_session(self) -> Session {
        self.session
    }

    /// Commands queued for the inference thread since the last call.
    pub fn take_commands(&mut self) -> Vec<LiveCommand> {
        std::mem::take(&mut self.outbox)
    }

    /// The playback mode, for the status bar.
    #[must_use]
    pub fn mode(&self) -> Mode {
        match self.feed {
            Feed::Replay if self.has_ended() => Mode::ReplayEnded,
            Feed::Replay if self.paused => Mode::ReplayPaused,
            Feed::Replay => Mode::Replay { speed: self.speed },
            Feed::Live { finished: true, .. } => Mode::Done,
            Feed::Live { stepping: true, .. } if self.paused => Mode::Step,
            Feed::Live { .. } if self.paused => Mode::Paused,
            Feed::Live { .. } => Mode::Live,
        }
    }

    /// Space: pause or resume the replay, or tell the inference thread to run or pause.
    fn toggle_pause(&mut self) {
        match &mut self.feed {
            Feed::Replay => self.paused = !self.paused,
            Feed::Live { finished: true, .. } => {}
            Feed::Live {
                stepping,
                step_pending,
                ..
            } => {
                self.paused = !self.paused;
                *stepping = false;
                // Running or pausing drops a step the inference thread has not taken.
                *step_pending = false;
                self.outbox.push(if self.paused {
                    LiveCommand::Pause
                } else {
                    LiveCommand::Run
                });
            }
        }
    }

    /// `n`: one more token, then stay paused.
    fn step(&mut self) {
        match &mut self.feed {
            Feed::Replay => {
                self.paused = true;
                self.waited = Duration::ZERO;
                self.session.reveal(self.session.revealed() + 1);
            }
            Feed::Live { finished: true, .. } => {}
            Feed::Live {
                stepping,
                step_pending,
                ..
            } => {
                self.paused = true;
                *stepping = true;
                // One token at a time: a held key must not queue a run of steps.
                if !*step_pending {
                    *step_pending = true;
                    self.outbox.push(LiveCommand::Step);
                }
            }
        }
    }

    /// Applies one action.
    pub fn update(&mut self, action: Action) {
        let last = self.session.revealed().checked_sub(1);
        match action {
            Action::Tick(dt) => self.tick(dt),
            Action::TogglePause => self.toggle_pause(),
            Action::Step => self.step(),
            Action::PrevToken => {
                self.selected = self.selected.map(|s| s.saturating_sub(1));
                self.following = false;
            }
            Action::NextToken => match (self.selected, last) {
                (Some(s), Some(last)) if s < last => {
                    self.selected = Some(s + 1);
                    self.following = false;
                }
                _ => self.following = true,
            },
            Action::FirstToken => {
                self.selected = last.map(|_| 0);
                self.following = false;
            }
            Action::LastToken => self.following = true,
            Action::LayerUp if self.overlay == Some(Overlay::Help) => self.scroll_help(-1),
            Action::LayerDown if self.overlay == Some(Overlay::Help) => self.scroll_help(1),
            Action::LayerUp => {
                self.layer = self.layer.saturating_sub(1);
                self.layer_moved = true;
            }
            Action::LayerDown => {
                self.layer = (self.layer + 1).min(self.session.n_layers().saturating_sub(1));
                self.layer_moved = true;
            }
            Action::ToggleLayerDetail => self.toggle_overlay(Overlay::LayerDetail),
            Action::ToggleHelp => self.toggle_overlay(Overlay::Help),
            Action::CloseOverlay if self.overlay.is_some() => self.overlay = None,
            Action::CloseOverlay => self.head = None,
            Action::NextHead => {
                let n = self.n_heads();
                self.head = match self.head() {
                    None => (n > 0).then_some(0),
                    Some(h) if h + 1 < n => Some(h + 1),
                    Some(_) => None,
                };
            }
            Action::PrevHead => {
                self.head = match self.head() {
                    None => self.n_heads().checked_sub(1),
                    Some(h) => h.checked_sub(1),
                };
            }
            Action::SpeedUp if self.feed == Feed::Replay => {
                self.speed = (self.speed * 2.0).min(SPEED_RANGE.1);
            }
            Action::SpeedDown if self.feed == Feed::Replay => {
                self.speed = (self.speed / 2.0).max(SPEED_RANGE.0);
            }
            Action::SpeedUp | Action::SpeedDown => {}
            Action::CycleColormap => self.colormap = self.colormap.next(),
            Action::CycleView => {
                let shown = match self.view {
                    View::Full if !self.full_fits => View::Compact(Focus::Neurons),
                    view => view,
                };
                self.view = next_view(shown, self.full_fits);
            }
            Action::Resize { width, height } => {
                self.full_fits =
                    width >= crate::view::MIN_WIDTH && height >= crate::view::MIN_HEIGHT;
            }
            Action::Quit => self.quit = true,
        }
        self.sync_selection();
    }

    /// Opens `overlay` (replacing any other; help opens at the top), or closes it if open.
    fn toggle_overlay(&mut self, overlay: Overlay) {
        if self.overlay == Some(overlay) {
            self.overlay = None;
        } else {
            self.help_scroll = 0;
            self.overlay = Some(overlay);
        }
    }

    /// Moves the help by `step` items, within the list.
    fn scroll_help(&mut self, step: isize) {
        let last = crate::view::help_items().len().saturating_sub(1);
        self.help_scroll = self.help_scroll.saturating_add_signed(step).min(last);
    }

    fn tick(&mut self, dt: Duration) {
        if self.feed == Feed::Replay && !self.paused {
            self.waited += dt;
            while let Some(timing) = self.session.next_timing() {
                let delay = frame_delay(timing, self.speed);
                if self.waited < delay {
                    break;
                }
                self.waited -= delay;
                self.session.reveal(self.session.revealed() + 1);
            }
            if self.has_ended() {
                self.waited = Duration::ZERO;
            }
        }
        self.sync_selection();
        self.heat.advance(dt);
    }

    /// Keeps the selection on the newest token while following, and the heatmap aimed at the
    /// selected frame (its values also change when newly revealed frames raise a layer's scale).
    fn sync_selection(&mut self) {
        if self.following {
            self.selected = self.session.revealed().checked_sub(1);
        } else if self.selected.is_none() && self.session.revealed() > 0 {
            // The user went to the start before any token existed: that is the first one.
            self.selected = Some(0);
        }
        let target = self
            .selected
            .map(|index| self.session.heat_grid(index).values)
            .unwrap_or_default();
        self.heat.set_target(target);
    }

    /// The trace being played.
    #[must_use]
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Index of the selected frame; `None` until the first token appears.
    #[must_use]
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }

    /// The selected layer.
    #[must_use]
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Whether the user has moved the layer selection since the replay started.
    #[must_use]
    pub fn layer_moved(&self) -> bool {
        self.layer_moved
    }

    /// The selected attention head, clamped to the heads of the selected layer; `None` when
    /// no head is chosen or the layer has none.
    #[must_use]
    pub fn head(&self) -> Option<usize> {
        let last = self.n_heads().checked_sub(1)?;
        self.head.map(|h| h.min(last))
    }

    /// Heads of the selected layer in the selected frame (from the model metadata before the
    /// first frame).
    fn n_heads(&self) -> usize {
        match self.selected.and_then(|i| self.session.frame(i)) {
            Some(frame) => frame.layers.get(self.layer).map_or(0, |l| l.heads.len()),
            None => usize::from(self.session.meta().model.n_heads),
        }
    }

    /// The open popup, if any.
    #[must_use]
    pub fn overlay(&self) -> Option<Overlay> {
        self.overlay
    }

    /// The layout the user chose (the full layout is drawn only where it fits).
    #[must_use]
    pub fn view(&self) -> View {
        self.view
    }

    /// The first help item shown.
    #[must_use]
    pub fn help_scroll(&self) -> usize {
        self.help_scroll
    }

    /// The colormap of the data panels.
    #[must_use]
    pub fn colormap(&self) -> Colormap {
        self.colormap
    }

    /// Playback speed multiplier.
    #[must_use]
    pub fn speed(&self) -> f32 {
        self.speed
    }

    /// Whether playback is paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Whether the selection follows the newest token.
    #[must_use]
    pub fn is_following(&self) -> bool {
        self.following
    }

    /// Whether every frame of the trace is visible.
    #[must_use]
    pub fn has_ended(&self) -> bool {
        match self.feed {
            Feed::Replay => self.session.revealed() == self.session.total(),
            Feed::Live { finished, .. } => finished,
        }
    }

    /// The heatmap values to draw (eased toward the selected frame's).
    #[must_use]
    pub fn heat(&self) -> &Smoothed {
        &self.heat
    }

    /// Whether the user asked to leave.
    #[must_use]
    pub fn should_quit(&self) -> bool {
        self.quit
    }

    /// Whether the screen will change without input: playback running or values still easing.
    /// When false the event loop can sleep until a key arrives.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        let playing = matches!(self.feed, Feed::Replay) && !self.paused && !self.has_ended();
        // Live frames arrive as events, which redraw on their own: only easing needs frames.
        playing || !self.heat.is_settled()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use neurotop_trace::sample_trace;

    use super::*;
    use crate::live::LiveCommand;
    use crate::theme::Colormap;
    use crate::{Action, ReplayOptions, Session, frame_delay};

    const LONG: Duration = Duration::from_secs(10);

    fn app(frames: usize) -> App {
        App::new(
            Session::new(sample_trace(frames, 3)),
            ReplayOptions {
                speed: 1.0,
                color: crate::color::ColorMode::TrueColor,
            },
        )
    }

    fn revealed(app: &App) -> usize {
        app.session().revealed()
    }

    fn live(step: bool) -> (App, Vec<neurotop_trace::TokenFrame>) {
        let trace = sample_trace(4, 3);
        let app = App::live(Session::live(trace.meta.clone()), step);
        (app, trace.frames)
    }

    #[test]
    fn live_frames_are_followed_as_they_arrive() {
        let (mut app, frames) = live(false);
        assert_eq!((app.mode(), app.selected()), (Mode::Live, None));
        for frame in frames[..3].iter().cloned() {
            app.push_frame(frame);
        }
        assert_eq!(app.selected(), Some(2));
        app.update(Action::PrevToken);
        app.push_frame(frames[3].clone());
        app.update(Action::Tick(LONG));
        assert_eq!((app.selected(), revealed(&app)), (Some(1), 4));
        assert_eq!(app.take_commands(), Vec::<LiveCommand>::new());
    }

    #[test]
    fn space_pauses_and_resumes_generation() {
        let (mut app, _) = live(false);
        app.update(Action::TogglePause);
        assert_eq!(
            (app.take_commands(), app.mode()),
            (vec![LiveCommand::Pause], Mode::Paused)
        );
        app.update(Action::TogglePause);
        assert_eq!(
            (app.take_commands(), app.mode()),
            (vec![LiveCommand::Run], Mode::Live)
        );
        assert_eq!(app.take_commands(), Vec::<LiveCommand>::new());
    }

    #[test]
    fn n_steps_one_token_and_shows_step_mode() {
        let (mut app, _) = live(false);
        app.update(Action::Step);
        app.update(Action::Step);
        assert_eq!(app.take_commands(), [LiveCommand::Step]);
        assert_eq!(app.mode(), Mode::Step);
        assert!(!app.is_animating());
        app.update(Action::TogglePause);
        assert_eq!(
            (app.take_commands(), app.mode()),
            (vec![LiveCommand::Run], Mode::Live)
        );
    }

    #[test]
    fn holding_n_queues_one_step() {
        use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
        let (mut app, frames) = live(true);
        let n = |kind| KeyEvent::new_with_kind(KeyCode::Char('n'), KeyModifiers::NONE, kind);
        let mut keys = vec![n(KeyEventKind::Press)];
        // Windows reports a held key as repeated presses; other terminals as repeats.
        keys.extend((0..5).map(|_| n(KeyEventKind::Repeat)));
        keys.extend((0..5).map(|_| n(KeyEventKind::Press)));
        for key in keys {
            if let Some(action) = crate::action_for(key) {
                app.update(action);
            }
        }
        assert_eq!(app.take_commands(), [LiveCommand::Step]);
        app.push_frame(frames[0].clone());
        app.update(Action::Step);
        assert_eq!(app.take_commands(), [LiveCommand::Step]);
    }

    #[test]
    fn idle_live_app_stops_animating() {
        let (mut app, frames) = live(false);
        app.push_frame(frames[0].clone());
        assert_eq!(app.mode(), Mode::Live);
        app.update(Action::Tick(LONG));
        assert!(!app.is_animating());
        app.push_frame(frames[1].clone());
        assert!(app.is_animating(), "a new frame eases in");
    }

    #[test]
    fn step_option_starts_in_step_mode() {
        let (app, _) = live(true);
        assert_eq!(app.mode(), Mode::Step);
    }

    #[test]
    fn finished_live_sends_nothing() {
        let (mut app, frames) = live(false);
        app.push_frame(frames[0].clone());
        app.finish();
        app.update(Action::TogglePause);
        app.update(Action::Step);
        assert_eq!(app.take_commands(), Vec::<LiveCommand>::new());
        assert_eq!(app.mode(), Mode::Done);
        app.update(Action::Tick(LONG));
        assert!(!app.is_animating());
    }

    #[test]
    fn speed_keys_are_ignored_live() {
        let (mut app, _) = live(false);
        let before = app.speed();
        app.update(Action::SpeedUp);
        app.update(Action::SpeedDown);
        app.update(Action::SpeedDown);
        assert!((app.speed() - before).abs() < f32::EPSILON);
    }

    #[test]
    fn n_in_replay_reveals_one_frame_while_paused() {
        let mut app = app(4);
        app.update(Action::Step);
        assert_eq!((revealed(&app), app.mode()), (1, Mode::ReplayPaused));
        app.update(Action::Tick(LONG));
        assert_eq!(revealed(&app), 1);
        app.update(Action::Step);
        assert_eq!(revealed(&app), 2);
        assert_eq!(app.take_commands(), Vec::<LiveCommand>::new());
    }

    #[test]
    fn replay_modes_follow_playback() {
        let mut app = app(2);
        assert_eq!(app.mode(), Mode::Replay { speed: 1.0 });
        app.update(Action::TogglePause);
        assert_eq!(app.mode(), Mode::ReplayPaused);
        app.update(Action::TogglePause);
        app.update(Action::Tick(LONG));
        assert_eq!(app.mode(), Mode::ReplayEnded);
    }

    #[test]
    fn starts_playing_and_following_mid_layer() {
        let app = app(4);
        assert!(!app.is_paused() && app.is_following());
        assert_eq!(
            (app.layer(), app.selected(), app.overlay()),
            (1, None, None)
        );
        assert_eq!(app.colormap(), Colormap::Viridis);
    }

    #[test]
    fn ticks_reveal_frames_at_the_recorded_pace() {
        let trace = sample_trace(4, 3);
        let d = frame_delay(&trace.frames[0].timing, 1.0);
        let mut app = App::new(
            Session::new(trace),
            ReplayOptions {
                speed: 1.0,
                color: crate::color::ColorMode::TrueColor,
            },
        );
        app.update(Action::Tick(
            d.checked_sub(Duration::from_millis(1)).unwrap(),
        ));
        assert_eq!((revealed(&app), app.selected()), (0, None));
        app.update(Action::Tick(Duration::from_millis(1)));
        assert_eq!((revealed(&app), app.selected()), (1, Some(0)));
        app.update(Action::Tick(d * 2));
        assert_eq!((revealed(&app), app.selected()), (3, Some(2)));
    }

    #[test]
    fn pause_stops_revealing() {
        let mut app = app(4);
        app.update(Action::TogglePause);
        app.update(Action::Tick(LONG));
        assert_eq!(revealed(&app), 0);
        app.update(Action::TogglePause);
        app.update(Action::Tick(LONG));
        assert_eq!(revealed(&app), 4);
        assert!(app.has_ended());
    }

    fn with_revealed(frames: usize, shown: usize) -> App {
        let mut session = Session::new(sample_trace(frames, 3));
        session.reveal(shown);
        let mut app = App::new(
            session,
            ReplayOptions {
                speed: 1.0,
                color: crate::color::ColorMode::TrueColor,
            },
        );
        app.update(Action::TogglePause);
        app.update(Action::Tick(Duration::ZERO));
        app
    }

    #[test]
    fn browsing_back_pins_selection_and_end_resumes_following() {
        let mut app = with_revealed(6, 3);
        assert_eq!(app.selected(), Some(2));
        app.update(Action::PrevToken);
        assert_eq!(app.selected(), Some(1));
        assert!(!app.is_following());
        app.update(Action::TogglePause);
        app.update(Action::Tick(LONG));
        assert_eq!(app.selected(), Some(1));
        app.update(Action::LastToken);
        assert!(app.is_following());
        assert_eq!(app.selected(), Some(revealed(&app) - 1));
    }

    #[test]
    fn next_past_the_newest_token_resumes_following() {
        let mut app = with_revealed(6, 3);
        app.update(Action::FirstToken);
        app.update(Action::NextToken);
        assert_eq!(app.selected(), Some(1));
        assert!(!app.is_following());
        app.update(Action::NextToken);
        assert_eq!(app.selected(), Some(2));
        app.update(Action::NextToken);
        assert_eq!(app.selected(), Some(2));
        assert!(app.is_following());
    }

    #[test]
    fn selection_and_layer_are_clamped() {
        let mut app = with_revealed(6, 3);
        app.update(Action::FirstToken);
        app.update(Action::PrevToken);
        assert_eq!(app.selected(), Some(0));
        for _ in 0..99 {
            app.update(Action::LayerUp);
        }
        assert_eq!(app.layer(), 0);
        for _ in 0..99 {
            app.update(Action::LayerDown);
        }
        assert_eq!(app.layer(), 2);
    }

    #[test]
    fn speed_doubles_and_halves_within_bounds() {
        let mut app = app(2);
        for _ in 0..10 {
            app.update(Action::SpeedUp);
        }
        assert!((app.speed() - 16.0).abs() < f32::EPSILON);
        for _ in 0..20 {
            app.update(Action::SpeedDown);
        }
        assert!((app.speed() - 1.0 / 16.0).abs() < f32::EPSILON);
    }

    #[test]
    fn head_selection_cycles_through_none() {
        let mut app = app(3);
        app.update(Action::Tick(LONG));
        assert_eq!(app.head(), None);
        let mut seen = Vec::new();
        for _ in 0..5 {
            app.update(Action::NextHead);
            seen.push(app.head());
        }
        // The sample trace has 4 heads per layer.
        assert_eq!(seen, [Some(0), Some(1), Some(2), Some(3), None]);
        app.update(Action::PrevHead);
        assert_eq!(app.head(), Some(3));
        app.update(Action::PrevHead);
        assert_eq!(app.head(), Some(2));
    }

    #[test]
    fn help_and_layer_detail_replace_each_other_and_esc_closes() {
        let mut app = app(3);
        app.update(Action::ToggleHelp);
        assert_eq!(app.overlay(), Some(Overlay::Help));
        app.update(Action::ToggleLayerDetail);
        assert_eq!(app.overlay(), Some(Overlay::LayerDetail));
        app.update(Action::ToggleHelp);
        assert_eq!(app.overlay(), Some(Overlay::Help));
        app.update(Action::ToggleHelp);
        assert_eq!(app.overlay(), None);
        app.update(Action::ToggleHelp);
        app.update(Action::CloseOverlay);
        assert_eq!(app.overlay(), None);
    }

    #[test]
    fn arrows_scroll_the_help_instead_of_the_layer() {
        let mut app = app(3);
        let layer = app.layer();
        app.update(Action::ToggleHelp);
        app.update(Action::LayerDown);
        app.update(Action::LayerDown);
        assert_eq!((app.layer(), app.help_scroll()), (layer, 2));
        app.update(Action::LayerUp);
        assert_eq!(app.help_scroll(), 1);
        for _ in 0..500 {
            app.update(Action::LayerDown);
        }
        assert_eq!(app.help_scroll(), crate::view::help_items().len() - 1);
        app.update(Action::ToggleHelp);
        app.update(Action::ToggleHelp);
        assert_eq!(app.help_scroll(), 0, "help reopens at the top");
        app.update(Action::CloseOverlay);
        app.update(Action::LayerDown);
        assert_eq!(app.layer(), layer + 1);
    }

    #[test]
    fn views_cycle_and_skip_full_when_it_does_not_fit() {
        use Focus::{Attention, Lens, Neurons};
        assert_eq!(next_view(View::Full, true), View::Compact(Neurons));
        assert_eq!(next_view(View::Compact(Neurons), true), View::Compact(Lens));
        assert_eq!(
            next_view(View::Compact(Lens), true),
            View::Compact(Attention)
        );
        assert_eq!(next_view(View::Compact(Attention), true), View::Full);
        assert_eq!(
            next_view(View::Compact(Attention), false),
            View::Compact(Neurons)
        );

        let mut app = app(3);
        assert_eq!(app.view(), View::Full);
        app.update(Action::Resize {
            width: 80,
            height: 24,
        });
        // Full does not fit, so Neurons is on screen: v moves on from what is shown.
        app.update(Action::CycleView);
        assert_eq!(app.view(), View::Compact(Lens));
        app.update(Action::CycleView);
        app.update(Action::CycleView);
        assert_eq!(app.view(), View::Compact(Neurons));
    }

    #[test]
    fn the_chosen_view_survives_a_resize_round_trip() {
        let mut app = app(3);
        app.update(Action::Resize {
            width: 140,
            height: 42,
        });
        app.update(Action::CycleView);
        app.update(Action::CycleView);
        assert_eq!(app.view(), View::Compact(Focus::Lens));
        app.update(Action::Resize {
            width: 80,
            height: 24,
        });
        app.update(Action::Resize {
            width: 140,
            height: 42,
        });
        assert_eq!(app.view(), View::Compact(Focus::Lens));

        let mut full = self::app(3);
        full.update(Action::Resize {
            width: 80,
            height: 24,
        });
        full.update(Action::Resize {
            width: 140,
            height: 42,
        });
        assert_eq!(
            full.view(),
            View::Full,
            "a small window does not change the choice"
        );
    }

    #[test]
    fn left_before_the_first_frame_still_selects_it() {
        let trace = sample_trace(3, 3);
        for action in [Action::PrevToken, Action::FirstToken] {
            let mut app = App::live(Session::live(trace.meta.clone()), false);
            app.update(action);
            app.push_frame(trace.frames[0].clone());
            assert_eq!(app.selected(), Some(0), "{action:?}");
            app.push_frame(trace.frames[1].clone());
            assert_eq!(
                app.selected(),
                Some(0),
                "{action:?}: stays where the user went"
            );
        }
    }

    #[test]
    fn esc_clears_the_head_after_closing_popups() {
        let mut app = app(3);
        app.update(Action::Tick(LONG));
        app.update(Action::NextHead);
        app.update(Action::ToggleLayerDetail);
        app.update(Action::CloseOverlay);
        assert_eq!((app.overlay(), app.head()), (None, Some(0)));
        app.update(Action::CloseOverlay);
        assert_eq!(app.head(), None);
        assert!(!app.should_quit());
    }

    #[test]
    fn head_index_is_clamped_on_a_layer_with_fewer_heads() {
        let mut trace = sample_trace(2, 3);
        for frame in &mut trace.frames {
            frame.layers[0].heads.truncate(2);
            frame.layers[2].heads.clear();
        }
        let mut app = App::new(
            Session::new(trace),
            ReplayOptions {
                speed: 1.0,
                color: crate::color::ColorMode::TrueColor,
            },
        );
        app.update(Action::Tick(LONG));
        while app.layer() > 1 {
            app.update(Action::LayerUp);
        }
        for _ in 0..4 {
            app.update(Action::NextHead);
        }
        assert_eq!(app.head(), Some(3));
        app.update(Action::LayerUp);
        assert_eq!(app.head(), Some(1));
        app.update(Action::LayerDown);
        assert_eq!(
            app.head(),
            Some(3),
            "the choice survives a visit to a smaller layer"
        );
        app.update(Action::LayerDown);
        assert_eq!(
            app.head(),
            None,
            "a layer without heads has no head to select"
        );
    }

    #[test]
    fn layer_detail_toggles_and_escape_only_closes() {
        let mut app = app(2);
        app.update(Action::ToggleLayerDetail);
        assert_eq!(app.overlay(), Some(Overlay::LayerDetail));
        app.update(Action::CloseOverlay);
        assert_eq!(app.overlay(), None);
        app.update(Action::CloseOverlay);
        assert!(!app.should_quit());
        app.update(Action::ToggleLayerDetail);
        app.update(Action::ToggleLayerDetail);
        assert_eq!(app.overlay(), None);
    }

    #[test]
    fn quit_and_colormap_cycling() {
        let mut app = app(2);
        app.update(Action::CycleColormap);
        assert_eq!(app.colormap(), Colormap::Magma);
        app.update(Action::Quit);
        assert!(app.should_quit());
    }

    #[test]
    fn empty_trace_never_selects_and_ends() {
        let mut app = app(0);
        for action in [
            Action::Tick(LONG),
            Action::NextToken,
            Action::PrevToken,
            Action::LastToken,
            Action::FirstToken,
        ] {
            app.update(action);
            assert_eq!(app.selected(), None);
        }
        assert!(app.has_ended());
    }

    #[test]
    fn heat_follows_the_selected_frame() {
        let mut app = with_revealed(6, 3);
        app.update(Action::Tick(LONG));
        assert!(app.heat().is_settled());
        let expected = app.session().heat_grid(2).values;
        assert_eq!(app.heat().values(), expected.as_slice());
        app.update(Action::FirstToken);
        assert!(!app.heat().is_settled());
        app.update(Action::Tick(LONG));
        assert_eq!(
            app.heat().values(),
            app.session().heat_grid(0).values.as_slice()
        );
    }

    #[test]
    fn is_animating_false_when_paused_and_settled() {
        let mut app = app(4);
        assert!(app.is_animating());
        app.update(Action::TogglePause);
        app.update(Action::Tick(LONG));
        assert!(!app.is_animating());
    }

    #[test]
    fn ended_and_settled_is_not_animating() {
        let mut app = app(2);
        app.update(Action::Tick(LONG));
        app.update(Action::Tick(LONG));
        assert!(app.has_ended() && !app.is_animating());
    }
}
