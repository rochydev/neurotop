//! The live interface: start screen, failures and the dashboard fed by the inference thread.

use std::time::Duration;

use neurotop_trace::sample_trace;
use neurotop_tui::live::{LiveCommand, LiveEvent, LoadStatus};
use neurotop_tui::{LiveApp, LiveOptions, view_live};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

fn options(prompt: Option<&str>, step: bool) -> LiveOptions {
    LiveOptions {
        prompt: prompt.map(str::to_owned),
        step,
        recording: true,
        model: "HuggingFaceTB/SmolLM2-360M-Instruct".to_owned(),
        device: "cpu".to_owned(),
        color: neurotop_tui::color::ColorMode::TrueColor,
    }
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn ctrl_c() -> KeyEvent {
    KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
}

fn type_text(app: &mut LiveApp, text: &str) {
    for c in text.chars() {
        app.on_key(key(KeyCode::Char(c)));
    }
}

fn draw(app: &LiveApp, w: u16, h: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|f| view_live(app, f)).unwrap();
    terminal.backend().buffer().clone()
}

fn render(app: &LiveApp, w: u16, h: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|f| view_live(app, f)).unwrap();
    terminal.backend().to_string()
}

/// A live app that has started generating and received `n` of the sample frames.
fn generating(n: usize, step: bool) -> LiveApp {
    let trace = sample_trace(6, 3);
    let mut app = LiveApp::new(options(Some("The capital of France is"), step));
    app.on_event(LiveEvent::Loaded {
        model: "HuggingFaceTB/SmolLM2-360M-Instruct".to_owned(),
        device: "cpu".to_owned(),
    });
    app.on_event(LiveEvent::Started(Box::new(trace.meta.clone())));
    for frame in trace.frames.into_iter().take(n) {
        app.on_event(LiveEvent::Frame(Box::new(frame)));
    }
    app.tick(Duration::from_secs(5));
    app.take_commands();
    app
}

#[test]
fn start_screen_while_downloading_120x40() {
    let mut app = LiveApp::new(options(None, false));
    type_text(&mut app, "The capital of");
    app.on_event(LiveEvent::Loading(LoadStatus::Downloading {
        file: "model.safetensors".to_owned(),
        done: 108_000_000,
        total: 270_000_000,
    }));
    insta::assert_snapshot!(render(&app, 120, 40));
}

#[test]
fn start_screen_loading_weights_with_prompt_given_100x30() {
    let mut app = LiveApp::new(options(Some("Explain gravity in one sentence."), false));
    app.on_event(LiveEvent::Loading(LoadStatus::LoadingWeights));
    insta::assert_snapshot!(render(&app, 100, 30));
}

#[test]
fn failure_screen_wraps_long_messages_120x40() {
    let mut app = LiveApp::new(options(None, false));
    let message = format!(
        "could not load model `nope/nope`: download of config.json failed: {}",
        "the Hub answered 404 Not Found; check the model id and HF_TOKEN. ".repeat(5)
    );
    app.on_event(LiveEvent::Failed { message });
    insta::assert_snapshot!(render(&app, 120, 40));
}

#[test]
fn live_dashboard_in_step_mode_120x40() {
    let out = render(&generating(3, true), 120, 40);
    assert!(out.contains("[STEP]") && out.contains("● REC"), "{out}");
    insta::assert_snapshot!(out);
}

#[test]
fn generation_error_keeps_the_dashboard_with_a_banner_120x40() {
    let mut app = generating(3, false);
    app.on_event(LiveEvent::Failed {
        message: "generation failed: the prompt plus 128 tokens exceeds the context".to_owned(),
    });
    let out = render(&app, 120, 40);
    assert!(
        out.contains("[LIVE ■]") && out.contains("error: generation failed"),
        "{out}"
    );
    insta::assert_snapshot!(out);
}

#[test]
fn prompt_with_hostile_text_never_draws_control_characters() {
    let mut app = LiveApp::new(options(None, false));
    app.on_paste("\x1b]52;c;aGk=\x07 東京🙂\r\nnext\x1b[2J");
    let given = LiveApp::new(options(Some("evil\x1b[2J\u{9b}31m\ttext"), false));
    for app in [&app, &given] {
        for size in [(120, 40), (40, 12), (10, 5), (0, 0)] {
            let buffer = draw(app, size.0, size.1);
            for cell in &buffer.content {
                assert!(
                    !cell.symbol().chars().any(char::is_control),
                    "control character drawn at {size:?}: {:?}",
                    cell.symbol()
                );
            }
        }
    }
}

/// Key presses as a Windows console delivers a paste: one per character, Enter for a line break.
fn burst(text: &str) -> Vec<KeyEvent> {
    text.chars()
        .map(|c| match c {
            '\n' => key(KeyCode::Enter),
            '\t' => key(KeyCode::Tab),
            c => key(KeyCode::Char(c)),
        })
        .collect()
}

#[test]
fn a_burst_of_keys_on_the_prompt_is_a_paste() {
    let mut app = LiveApp::new(options(None, false));
    app.on_keys(&burst("Explain:\nquick\tsort"));
    assert!(!app.should_quit());
    assert_eq!(app.take_commands(), Vec::<LiveCommand>::new());
    app.on_keys(&[key(KeyCode::Enter)]);
    assert_eq!(
        app.take_commands(),
        [LiveCommand::Generate {
            prompt: "Explain: quick sort".to_owned()
        }]
    );

    // Typing a word and Enter fast enough to land in one batch still submits.
    let mut typed = LiveApp::new(options(None, false));
    typed.on_keys(&burst("hi\n"));
    assert_eq!(
        typed.take_commands(),
        [LiveCommand::Generate {
            prompt: "hi".to_owned()
        }]
    );
}

#[test]
fn generation_starts_with_the_submitted_prompt() {
    let mut app = LiveApp::new(options(None, false));
    app.on_key(key(KeyCode::Enter));
    assert_eq!(app.take_commands(), Vec::<LiveCommand>::new());
    type_text(&mut app, "hi");
    app.on_key(key(KeyCode::Enter));
    assert_eq!(
        app.take_commands(),
        [LiveCommand::Generate {
            prompt: "hi".to_owned()
        }]
    );
}

#[test]
fn step_option_pauses_before_generating() {
    let mut app = LiveApp::new(options(Some("hi"), true));
    assert_eq!(
        app.take_commands(),
        [
            LiveCommand::Pause,
            LiveCommand::Generate {
                prompt: "hi".to_owned()
            }
        ]
    );
}

#[test]
fn quit_queues_stop_in_every_phase() {
    // Start screen: q is text, Ctrl+C quits.
    let mut start = LiveApp::new(options(None, false));
    start.on_key(key(KeyCode::Char('q')));
    assert!(!start.should_quit());
    start.on_key(ctrl_c());
    assert!(start.should_quit());
    assert_eq!(start.take_commands(), [LiveCommand::Stop]);

    // Dashboard: q quits.
    let mut dashboard = generating(2, false);
    dashboard.on_key(key(KeyCode::Char('q')));
    assert!(dashboard.should_quit());
    assert!(dashboard.take_commands().contains(&LiveCommand::Stop));

    // Failure screen: q and Esc quit.
    for code in [KeyCode::Char('q'), KeyCode::Esc] {
        let mut failed = LiveApp::new(options(None, false));
        failed.on_event(LiveEvent::Failed {
            message: "boom".to_owned(),
        });
        failed.on_key(key(code));
        assert!(failed.should_quit());
        assert_eq!(failed.take_commands(), [LiveCommand::Stop]);
    }
}

#[test]
fn dashboard_keys_reach_the_generation() {
    let mut app = generating(2, false);
    app.on_key(key(KeyCode::Char(' ')));
    app.on_key(key(KeyCode::Char('n')));
    assert_eq!(app.take_commands(), [LiveCommand::Pause, LiveCommand::Step]);
}

#[test]
fn worker_disconnect_becomes_a_failure() {
    let mut start = LiveApp::new(options(Some("hi"), false));
    start.on_disconnect();
    let out = render(&start, 100, 30);
    assert!(
        out.contains("inference thread stopped unexpectedly"),
        "{out}"
    );
    assert!(!start.is_animating());

    // After a normal finish, the thread ending is not an error.
    let mut done = generating(2, false);
    done.on_event(LiveEvent::Finished {
        stop: "end of text".to_owned(),
    });
    done.on_disconnect();
    assert_eq!(done.into_outcome().error, None);
}

#[test]
fn frames_before_started_are_ignored() {
    let mut app = LiveApp::new(options(Some("hi"), false));
    let frame = sample_trace(1, 3).frames.remove(0);
    app.on_event(LiveEvent::Frame(Box::new(frame)));
    assert_eq!(app.into_outcome().trace, None);
}

#[test]
fn outcome_carries_frames_so_far_and_the_error() {
    let mut app = generating(3, false);
    app.on_event(LiveEvent::Failed {
        message: "boom".to_owned(),
    });
    let outcome = app.into_outcome();
    let trace = outcome.trace.unwrap();
    assert_eq!(trace.frames.len(), 3);
    assert_eq!(trace.frames, sample_trace(6, 3).frames[..3]);
    assert_eq!(outcome.error.as_deref(), Some("boom"));
}

#[test]
fn a_size_seen_before_the_dashboard_still_counts() {
    let trace = sample_trace(6, 3);
    let mut app = LiveApp::new(options(Some("x"), false));
    app.on_resize(80, 24);
    app.on_event(LiveEvent::Started(Box::new(trace.meta.clone())));
    // Full does not fit at 80×24, so v goes from neurons (shown) to the lens.
    app.on_key(key(KeyCode::Char('v')));
    let screen = render(&app, 80, 24);
    assert!(screen.contains("Logit lens"), "{screen}");
}
