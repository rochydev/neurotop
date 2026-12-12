//! Rendering tests: the whole interface drawn into an in-memory terminal.

use std::time::Duration;

use neurotop_trace::{Trace, sample_trace};
use neurotop_tui::view::areas;
use neurotop_tui::{Action, App, ReplayOptions, Session, view};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::Modifier;

/// A replay with every frame visible, `k` tokens after the first selected, animation settled.
fn settled(trace: Trace, k: usize) -> App {
    let mut app = App::new(
        Session::fully_revealed(trace),
        ReplayOptions {
            speed: 1.0,
            color: neurotop_tui::color::ColorMode::TrueColor,
        },
    );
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
fn too_small_59x19() {
    insta::assert_snapshot!(render(&settled(sample_trace(6, 3), 3), 59, 19));
}

fn compact(focus_presses: usize, w: u16, h: u16) -> String {
    let mut app = settled(demo(), 12);
    app.update(Action::Resize {
        width: w,
        height: h,
    });
    for _ in 0..focus_presses {
        app.update(Action::CycleView);
    }
    render(&app, w, h)
}

#[test]
fn compact_80x24_neurons() {
    insta::assert_snapshot!(compact(0, 80, 24));
}

#[test]
fn compact_80x24_lens() {
    insta::assert_snapshot!(compact(1, 80, 24));
}

#[test]
fn compact_80x24_attention() {
    insta::assert_snapshot!(compact(2, 80, 24));
}

#[test]
fn compact_60x20() {
    insta::assert_snapshot!(compact(0, 60, 20));
}

#[test]
fn compact_lens_by_choice_on_a_big_terminal_140x42() {
    // v from the full layout: neurons, then lens; the full layout fits but is not chosen.
    insta::assert_snapshot!(compact(2, 140, 42));
}

#[test]
fn help_60x20_at_the_top_and_the_end() {
    let mut app = settled(demo(), 12);
    app.update(Action::Resize {
        width: 60,
        height: 20,
    });
    app.update(Action::ToggleHelp);
    let top = render(&app, 60, 20);
    for _ in 0..100 {
        app.update(Action::LayerDown);
    }
    let end = render(&app, 60, 20);
    assert!(end.contains("doubt."), "{end}");
    insta::assert_snapshot!(format!("{top}\n{end}"));
}

#[test]
fn header_fits_sixty_columns() {
    for width in [60, 80, 100] {
        let screen = compact(0, width, 24);
        let first = screen.lines().next().unwrap();
        assert!(
            first.contains("token 13/64") && first.contains("[REPLAY"),
            "{first}"
        );
    }
}

#[test]
fn degenerate_sizes_do_not_panic() {
    let sizes = [
        (0, 0),
        (1, 1),
        (0, 40),
        (120, 0),
        (59, 19),
        (59, 20),
        (60, 19),
        (60, 20),
        (61, 21),
        (99, 29),
        (99, 30),
        (100, 29),
        (100, 30),
    ];
    for views in 0..4 {
        for overlay in [
            None,
            Some(Action::ToggleHelp),
            Some(Action::ToggleLayerDetail),
        ] {
            let mut app = settled(sample_trace(6, 3), 3);
            for _ in 0..views {
                app.update(Action::CycleView);
            }
            if let Some(action) = overlay {
                app.update(action);
            }
            for (w, h) in sizes {
                app.update(Action::Resize {
                    width: w,
                    height: h,
                });
                // `draw`, not `render`: TestBackend's Display panics on a zero-width buffer.
                draw(&app, w, h);
            }
        }
    }
}

fn hostile_trace() -> Trace {
    const NASTY: [&str; 7] = [
        "\u{1b}[2J",
        "\n",
        "\t",
        "日本語",
        "",
        "\u{7}bell",
        "\u{202e}evil",
    ];
    let mut trace = sample_trace(6, 3);
    "evil \u{1b}]0;title\u{7} prompt".clone_into(&mut trace.meta.prompt);
    "org/\u{202e}model\u{1b}[2J".clone_into(&mut trace.meta.model.id);
    "\u{202e}cpu\u{7}".clone_into(&mut trace.meta.model.device);
    for (i, token) in trace.meta.prompt_tokens.iter_mut().enumerate() {
        NASTY[i % NASTY.len()].clone_into(&mut token.text);
    }
    for (i, frame) in trace.frames.iter_mut().enumerate() {
        NASTY[i % NASTY.len()].clone_into(&mut frame.token.text);
        for (j, candidate) in frame.candidates.iter_mut().enumerate() {
            NASTY[(i + j) % NASTY.len()].clone_into(&mut candidate.text);
        }
        for layer in &mut frame.layers {
            for candidate in layer.lens.iter_mut().flat_map(|l| &mut l.top) {
                NASTY[(i + 1) % NASTY.len()].clone_into(&mut candidate.text);
            }
        }
    }
    trace
}

#[test]
fn hostile_token_texts_never_reach_the_terminal() {
    let out = render(&settled(hostile_trace(), 5), 120, 40);
    assert!(
        !out.contains('\u{1b}') && !out.contains('\u{7}') && !out.contains('\u{202e}'),
        "{out}"
    );
    insta::assert_snapshot!(out);
}

#[test]
fn selected_blank_tokens_are_marked() {
    for (text, marker) in [("\n", "⏎"), ("", "∅"), ("  ", "␣")] {
        let mut trace = sample_trace(6, 3);
        text.clone_into(&mut trace.frames[3].token.text);
        let app = settled(trace, 3);
        let buffer = draw(&app, 120, 40);
        let n_heads = usize::from(app.session().meta().model.n_heads);
        let output = areas(buffer.area, n_heads).unwrap().output;
        let marked = output
            .positions()
            .map(|p| &buffer[p])
            .any(|cell| cell.symbol() == marker && cell.modifier.contains(Modifier::REVERSED));
        assert!(marked, "no reversed {marker} for {text:?}");
    }
}

#[test]
fn lens_title_is_never_cut_at_100x30() {
    let mut trace = demo();
    "a-very-long-token-indeed".clone_into(&mut trace.frames[12].token.text);
    let buffer = draw(&settled(trace, 12), 100, 30);
    let n_heads = 15;
    let lens = areas(buffer.area, n_heads).unwrap().lens;
    let title: String = (lens.x..lens.right())
        .map(|x| buffer[(x, lens.y)].symbol().to_owned())
        .collect();
    assert!(title.contains("”)"), "{title}");
}

#[test]
fn layer_detail_clamps_hostile_labels() {
    let mut trace = sample_trace(6, 3);
    for frame in &mut trace.frames {
        for layer in &mut frame.layers {
            if let Some(first) = layer.top_neurons.first_mut() {
                first.index = u32::MAX;
                first.value = f32::NAN;
            }
            if let Some(second) = layer.top_neurons.get_mut(1) {
                second.value = 3.0e30;
            }
        }
    }
    let mut app = settled(trace, 3);
    app.update(Action::ToggleLayerDetail);
    let screen = render(&app, 120, 40);
    assert!(
        screen.contains("999999+") && screen.contains('—'),
        "{screen}"
    );
    assert!(
        !screen.contains("NaN") && !screen.contains("4294967295"),
        "{screen}"
    );
    assert!(!screen.contains("000000000000"), "{screen}");
}

#[test]
fn selected_token_is_underlined() {
    let app = settled(sample_trace(6, 3), 3);
    let buffer = draw(&app, 120, 40);
    let n_heads = usize::from(app.session().meta().model.n_heads);
    let output = areas(buffer.area, n_heads).unwrap().output;
    let underlined: String = output
        .positions()
        .map(|p| &buffer[p])
        .filter(|cell| cell.modifier.contains(Modifier::UNDERLINED))
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    let token = &app.session().frame(3).unwrap().token.text;
    assert_eq!(underlined.trim(), token.trim());
}

#[allow(
    clippy::unwrap_used,
    reason = "test helper: the demo trace is committed"
)]
fn demo() -> Trace {
    Trace::load(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../cli/assets/demo.ntrace"
    )))
    .unwrap()
}

#[test]
fn demo_100x30() {
    insta::assert_snapshot!(render(&settled(demo(), 12), 100, 30));
}

#[test]
fn demo_140x42() {
    insta::assert_snapshot!(render(&settled(demo(), 12), 140, 42));
}

#[test]
fn demo_200x56() {
    insta::assert_snapshot!(render(&settled(demo(), 12), 200, 56));
}

#[test]
fn demo_head_selected_140x42() {
    let mut app = settled(demo(), 12);
    for _ in 0..6 {
        app.update(Action::NextHead);
    }
    assert_eq!(app.head(), Some(5));
    let out = render(&app, 140, 42);
    assert!(out.contains("· H05 ·"), "{out}");
    insta::assert_snapshot!(out);
}

/// The text of the Output cells that have a background.
#[allow(
    clippy::unwrap_used,
    reason = "test helper: 140x42 always has a layout"
)]
fn tinted_output_text(app: &App) -> String {
    let buffer = draw(app, 140, 42);
    let n_heads = usize::from(app.session().meta().model.n_heads);
    let output = areas(buffer.area, n_heads).unwrap().output;
    output
        .positions()
        .map(|p| &buffer[p])
        .filter(|cell| cell.bg != ratatui::style::Color::Reset)
        .map(ratatui::buffer::Cell::symbol)
        .collect()
}

#[test]
fn selected_head_tints_its_targets_in_the_output() {
    let mut app = settled(demo(), 12);
    for _ in 0..6 {
        app.update(Action::NextHead);
    }
    let frame = app.session().frame(12).unwrap();
    let head = &frame.layers[app.layer()].heads[5];
    let mut expected: String = std::iter::once(0)
        .filter(|_| head.sink > 0.0)
        .chain(head.top.iter().map(|t| t.position))
        .map(|p| app.session().token_text(p).unwrap().trim().to_owned())
        .collect::<Vec<_>>()
        .concat();
    let mut tinted = tinted_output_text(&app).replace(' ', "");
    let sorted = |s: &mut String| {
        let mut chars: Vec<char> = s.chars().collect();
        chars.sort_unstable();
        *s = chars.into_iter().collect();
    };
    sorted(&mut expected);
    sorted(&mut tinted);
    assert_eq!(tinted, expected);
}

#[test]
fn no_tint_without_a_selected_head() {
    assert_eq!(tinted_output_text(&settled(demo(), 12)), "");
}

/// A 32-head model (TinyLlama, Llama-3.2-1B) does not fit at 100×30: the selected head must
/// still get a visible, reversed cell.
#[test]
#[allow(clippy::unwrap_used, reason = "test: 100x30 always has a layout")]
fn a_selected_head_past_the_visible_ones_is_shown() {
    let mut trace = sample_trace(4, 3);
    trace.meta.model.n_heads = 32;
    for layer in trace.frames.iter_mut().flat_map(|f| &mut f.layers) {
        let head = layer.heads[0].clone();
        layer.heads = vec![head; 32];
    }
    let mut app = settled(trace, 3);
    for _ in 0..26 {
        app.update(Action::NextHead);
    }
    assert_eq!(app.head(), Some(25));
    let buffer = draw(&app, 100, 30);
    let attention = areas(buffer.area, 32).unwrap().attention;
    let reversed: String = attention
        .positions()
        .map(|p| &buffer[p])
        .filter(|cell| cell.modifier.contains(Modifier::REVERSED))
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert_eq!(reversed, "H25");
}

#[test]
fn only_the_selected_head_label_is_reversed() {
    let mut app = settled(demo(), 12);
    let reversed_labels = |app: &App| -> Vec<String> {
        let buffer = draw(app, 140, 42);
        let n_heads = usize::from(app.session().meta().model.n_heads);
        let attention = areas(buffer.area, n_heads).unwrap().attention;
        let mut labels = Vec::new();
        for y in attention.top()..attention.bottom() {
            let label: String = (attention.left()..attention.right())
                .map(|x| &buffer[(x, y)])
                .filter(|cell| cell.modifier.contains(Modifier::REVERSED))
                .map(ratatui::buffer::Cell::symbol)
                .collect();
            if !label.is_empty() {
                labels.push(label);
            }
        }
        labels
    };
    assert_eq!(reversed_labels(&app), Vec::<String>::new());
    for _ in 0..6 {
        app.update(Action::NextHead);
    }
    assert_eq!(reversed_labels(&app), ["H05"]);
}

#[test]
fn demo_layer_detail_140x42() {
    let mut app = settled(demo(), 12);
    app.update(Action::ToggleLayerDetail);
    insta::assert_snapshot!(render(&app, 140, 42));
}

#[test]
fn lens_missing_120x40() {
    let mut trace = sample_trace(6, 3);
    for layer in trace.frames.iter_mut().flat_map(|f| &mut f.layers) {
        layer.lens = None;
    }
    insta::assert_snapshot!(render(&settled(trace, 3), 120, 40));
}

/// Traces migrated from format v1 often do not know the chosen token's lens rank.
#[test]
fn lens_with_unknown_ranks_140x42() {
    let mut trace = demo();
    for lens in trace
        .frames
        .iter_mut()
        .flat_map(|f| &mut f.layers)
        .filter_map(|l| l.lens.as_mut())
    {
        lens.chosen = None;
    }
    insta::assert_snapshot!(render(&settled(trace, 12), 140, 42));
}

#[test]
fn crystallization_is_starred() {
    let trace = demo();
    let (k, layer) = trace
        .frames
        .iter()
        .enumerate()
        .find_map(|(k, f)| neurotop_tui::crystallization_layer(f).map(|l| (k, l)))
        .expect("the demo has a frame whose prediction crystallises");
    let mut app = settled(trace, k);
    while app.layer() > layer {
        app.update(Action::LayerUp);
    }
    while app.layer() < layer {
        app.update(Action::LayerDown);
    }
    let out = render(&app, 140, 42);
    let starred: Vec<&str> = out.lines().filter(|l| l.contains('★')).collect();
    assert_eq!(starred.len(), 1, "{out}");
    assert!(
        starred[0].contains(&format!("L{layer:02}")),
        "{}",
        starred[0]
    );
}

#[test]
fn heatmap_cell_colors_follow_the_colormap() {
    use neurotop_tui::theme::Colormap;
    use ratatui::layout::{Position, Rect};
    let mut trace = sample_trace(6, 3);
    for frame in &mut trace.frames {
        let buckets = &mut frame.layers[0].mlp_buckets;
        buckets.fill(0.0);
        buckets[0] = 10.0;
    }
    let mut app = settled(trace, 3);
    let n_heads = usize::from(app.session().meta().model.n_heads);
    let heatmap = areas(Rect::new(0, 0, 120, 40), n_heads).unwrap().heatmap;
    // Inside the border, after the 5-column gutter: layer 0 (top half) of the first column.
    let cell = Position::new(heatmap.x + 1 + 5, heatmap.y + 1);
    let buffer = draw(&app, 120, 40);
    assert_eq!(buffer[cell].symbol(), "▀");
    assert_eq!(buffer[cell].fg, Colormap::Viridis.sample(1.0));
    app.update(Action::CycleColormap);
    assert_eq!(draw(&app, 120, 40)[cell].fg, Colormap::Magma.sample(1.0));
}

#[test]
fn inconsistent_traces_render_without_panicking() {
    let mut trace = sample_trace(6, 3);
    trace.meta.model.n_layers = 40;
    trace.frames[1].layers.truncate(1);
    trace.frames[2].candidates.clear();
    for layer in &mut trace.frames[3].layers {
        layer.heads.clear();
        layer.top_neurons.clear();
    }
    for target in trace.frames[4]
        .layers
        .iter_mut()
        .flat_map(|l| &mut l.heads)
        .flat_map(|h| &mut h.top)
    {
        target.position = 10_000;
    }
    let frame = &mut trace.frames[5];
    frame.prob = f32::NAN;
    frame.entropy_bits = f32::INFINITY;
    for layer in &mut frame.layers {
        layer.mlp_buckets.fill(f32::NAN);
        layer.resid_delta = f32::INFINITY;
        layer.mlp_buckets.push(f32::NEG_INFINITY);
        for n in &mut layer.top_neurons {
            n.value = f32::NAN;
        }
    }
    for k in 0..6 {
        let mut app = settled(trace.clone(), k);
        draw(&app, 120, 40);
        app.update(Action::ToggleLayerDetail);
        draw(&app, 120, 40);
    }
}

#[test]
fn crystallization_is_visible_at_120x30_until_the_layer_moves() {
    let trace = demo();
    let crystal: Vec<Option<usize>> = trace
        .frames
        .iter()
        .map(neurotop_tui::crystallization_layer)
        .collect();
    for (k, layer) in crystal.iter().enumerate().take(16) {
        let Some(layer) = layer else { continue };
        let out = render(&settled(trace.clone(), k), 120, 30);
        let label = format!("★L{layer:02}");
        assert!(out.contains(&label), "frame {k}: {label} missing\n{out}");
    }
    // Once the user picks a layer, the lens keeps that layer in view instead.
    let mut app = settled(trace, 12);
    for _ in 0..12 {
        app.update(Action::LayerUp);
    }
    let out = render(&app, 120, 30);
    assert!(out.contains(&format!("▸ L{:02}", app.layer())), "{out}");
}

#[test]
fn the_whole_dashboard_downgrades_to_256_colours() {
    use neurotop_tui::color::{ColorMode, downgrade};
    use ratatui::style::Color;
    let mut buffer = draw(&settled(demo(), 12), 140, 42);
    let had_rgb = buffer
        .content()
        .iter()
        .any(|cell| matches!(cell.fg, Color::Rgb(..)) || matches!(cell.bg, Color::Rgb(..)));
    assert!(had_rgb, "the dashboard draws in truecolor");
    downgrade(&mut buffer, ColorMode::Ansi256);
    for cell in buffer.content() {
        assert!(
            !matches!(cell.fg, Color::Rgb(..)) && !matches!(cell.bg, Color::Rgb(..)),
            "{cell:?}"
        );
    }
}

#[test]
fn help_140x42() {
    let mut app = settled(demo(), 12);
    app.update(Action::ToggleHelp);
    insta::assert_snapshot!(render(&app, 140, 42));
}

#[test]
fn help_100x30_at_the_top() {
    let mut app = settled(demo(), 12);
    app.update(Action::ToggleHelp);
    insta::assert_snapshot!(render(&app, 100, 30));
}

#[test]
fn help_100x30_scrolled_to_the_end() {
    let mut app = settled(demo(), 12);
    app.update(Action::ToggleHelp);
    for _ in 0..100 {
        app.update(Action::LayerDown);
    }
    let screen = render(&app, 100, 30);
    assert!(screen.contains("of doubt."), "{screen}");
    insta::assert_snapshot!(screen);
}
