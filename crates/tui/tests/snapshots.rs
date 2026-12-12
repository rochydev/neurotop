//! Rendering tests: the whole interface drawn into an in-memory terminal.

use std::time::Duration;

use neurotop_trace::{Trace, sample_trace};
use neurotop_tui::{Action, App, ReplayOptions, Session, view};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::Modifier;

/// A replay with every frame visible, `k` tokens after the first selected, animation settled.
fn settled(trace: Trace, k: usize) -> App {
    let mut app = App::new(Session::fully_revealed(trace), ReplayOptions { speed: 1.0 });
    app.update(Action::FirstToken);
    for _ in 0..k {
        app.update(Action::NextToken);
    }
    app.update(Action::Tick(Duration::from_secs(5)));
    app
}

fn draw(app: &App, w: u16, h: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|f| view(app, f)).unwrap();
    terminal.backend().buffer().clone()
}

fn render(app: &App, w: u16, h: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|f| view(app, f)).unwrap();
    terminal.backend().to_string()
}

#[test]
fn sample_mid_replay_120x40() {
    insta::assert_snapshot!(render(&settled(sample_trace(6, 3), 3), 120, 40));
}

#[test]
fn zero_frames_120x40() {
    insta::assert_snapshot!(render(&settled(sample_trace(0, 3), 0), 120, 40));
}

#[test]
fn too_small_80x24() {
    insta::assert_snapshot!(render(&settled(sample_trace(6, 3), 3), 80, 24));
}

#[test]
fn degenerate_sizes_do_not_panic() {
    let app = settled(sample_trace(6, 3), 3);
    for (w, h) in [
        (0, 0),
        (1, 1),
        (0, 40),
        (120, 0),
        (99, 30),
        (100, 29),
        (100, 30),
    ] {
        // `draw`, not `render`: TestBackend's Display panics on a zero-width buffer.
        draw(&app, w, h);
    }
}

fn hostile_trace() -> Trace {
    const NASTY: [&str; 6] = ["\u{1b}[2J", "\n", "\t", "日本語", "", "\u{7}bell"];
    let mut trace = sample_trace(6, 3);
    "evil \u{1b}]0;title\u{7} prompt".clone_into(&mut trace.meta.prompt);
    for (i, token) in trace.meta.prompt_tokens.iter_mut().enumerate() {
        NASTY[i % NASTY.len()].clone_into(&mut token.text);
    }
    for (i, frame) in trace.frames.iter_mut().enumerate() {
        NASTY[i % NASTY.len()].clone_into(&mut frame.token.text);
        for (j, candidate) in frame.candidates.iter_mut().enumerate() {
            NASTY[(i + j) % NASTY.len()].clone_into(&mut candidate.text);
        }
        for layer in &mut frame.layers {
            for candidate in layer.lens.iter_mut().flatten() {
                NASTY[(i + 1) % NASTY.len()].clone_into(&mut candidate.text);
            }
        }
    }
    trace
}

#[test]
fn hostile_token_texts_never_reach_the_terminal() {
    let out = render(&settled(hostile_trace(), 5), 120, 40);
    assert!(!out.contains('\u{1b}') && !out.contains('\u{7}'), "{out}");
    insta::assert_snapshot!(out);
}

#[test]
fn selected_token_is_underlined() {
    let app = settled(sample_trace(6, 3), 3);
    let buffer = draw(&app, 120, 40);
    let underlined: String = buffer
        .content
        .iter()
        .filter(|cell| cell.modifier.contains(Modifier::UNDERLINED))
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    let token = &app.session().frame(3).unwrap().token.text;
    assert_eq!(underlined.trim(), token.trim());
}
