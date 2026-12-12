//! Application state and its single update function (the Elm architecture).
//!
//! Key presses and the clock become [`Action`]s; [`App::update`] is the only place state
//! changes; the view only reads [`App`].

use std::time::Duration;

use crate::Action;
use crate::anim::Smoothed;
use crate::playback::{ReplayOptions, SPEED_RANGE, frame_delay};
use crate::session::Session;
use crate::theme::Colormap;

/// A popup drawn over the panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlay {
    /// The selected layer's strongest neurons.
    LayerDetail,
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
    colormap: Colormap,
    heat: Smoothed,
    quit: bool,
    /// Whether the user has picked a layer; until then the lens keeps the crystallization in view.
    layer_moved: bool,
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
            colormap: Colormap::Viridis,
            heat: Smoothed::new(),
            quit: false,
            layer_moved: false,
        };
        app.sync_selection();
        app
    }

    /// Applies one action.
    pub fn update(&mut self, action: Action) {
        let last = self.session.revealed().checked_sub(1);
        match action {
            Action::Tick(dt) => self.tick(dt),
            Action::TogglePause => self.paused = !self.paused,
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
            Action::LayerUp => {
                self.layer = self.layer.saturating_sub(1);
                self.layer_moved = true;
            }
            Action::LayerDown => {
                self.layer = (self.layer + 1).min(self.session.n_layers().saturating_sub(1));
                self.layer_moved = true;
            }
            Action::ToggleLayerDetail => {
                self.overlay = match self.overlay {
                    Some(Overlay::LayerDetail) => None,
                    None => Some(Overlay::LayerDetail),
                };
            }
            Action::CloseOverlay => self.overlay = None,
            Action::SpeedUp => self.speed = (self.speed * 2.0).min(SPEED_RANGE.1),
            Action::SpeedDown => self.speed = (self.speed / 2.0).max(SPEED_RANGE.0),
            Action::CycleColormap => self.colormap = self.colormap.next(),
            Action::Quit => self.quit = true,
        }
        self.sync_selection();
    }

    fn tick(&mut self, dt: Duration) {
        if !self.paused {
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

    /// The open popup, if any.
    #[must_use]
    pub fn overlay(&self) -> Option<Overlay> {
        self.overlay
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
        self.session.revealed() == self.session.total()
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
        (!self.paused && !self.has_ended()) || !self.heat.is_settled()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use neurotop_trace::sample_trace;

    use super::*;
    use crate::theme::Colormap;
    use crate::{Action, ReplayOptions, Session, frame_delay};

    const LONG: Duration = Duration::from_secs(10);

    fn app(frames: usize) -> App {
        App::new(
            Session::new(sample_trace(frames, 3)),
            ReplayOptions { speed: 1.0 },
        )
    }

    fn revealed(app: &App) -> usize {
        app.session().revealed()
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
        let mut app = App::new(Session::new(trace), ReplayOptions { speed: 1.0 });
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
        let mut app = App::new(session, ReplayOptions { speed: 1.0 });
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
