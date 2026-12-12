//! The start screen (model loading and the prompt box) and the failure screen.

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};

use super::panel;
use crate::draw::bar;
use crate::live::LoadStatus;
use crate::shell::LiveApp;
use crate::text::{fit_width, printable};
use crate::theme::palette;

/// Widest the start screen grows.
const MAX_WIDTH: u16 = 72;
/// Most prompt lines shown at once; longer prompts scroll to the cursor.
const MAX_PROMPT_ROWS: usize = 6;
/// Spinner frames for steps without a byte count.
const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

pub(super) fn render(app: &LiveApp, frame: &mut Frame) {
    let area = frame.area();
    if area.is_empty() {
        return;
    }
    let width = area.width.saturating_sub(4).clamp(1, MAX_WIDTH);
    let inner_width = usize::from(width.saturating_sub(2));
    let prompt_rows = app.prompt_input().map_or(1, |input| {
        input.layout(inner_width).0.len().clamp(1, MAX_PROMPT_ROWS)
    });
    let box_height = u16::try_from(prompt_rows).unwrap_or(1) + 2;
    let [title, model, _, load, progress, _, prompt, hint] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(box_height),
        Constraint::Length(1),
    ])
    .areas(area.centered(
        Constraint::Length(width),
        Constraint::Length((box_height + 7).min(area.height)),
    ));

    let accent = Style::new().fg(palette::ACCENT);
    frame.render_widget(
        Paragraph::new("neurotop")
            .alignment(Alignment::Center)
            .style(accent.add_modifier(Modifier::BOLD)),
        title,
    );
    let options = app.options();
    let id = printable(&format!("{} · {}", options.model, options.device));
    frame.render_widget(
        Paragraph::new(fit_width(&id, usize::from(width)))
            .alignment(Alignment::Center)
            .style(Style::new().fg(palette::DIM)),
        model,
    );
    render_load(app, frame, load, progress);

    if let Some(input) = app.prompt_input() {
        let block = panel("Prompt");
        let inner = block.inner(prompt);
        frame.render_widget(block, prompt);
        render_prompt(input, frame, inner);
    } else if let Some(text) = app.submitted() {
        let line = Line::from(vec![
            Span::styled("prompt  ", Style::new().fg(palette::DIM)),
            Span::raw(fit_width(
                &printable(text),
                usize::from(width).saturating_sub(8),
            )),
        ]);
        frame.render_widget(Paragraph::new(line), prompt);
    }
    let keys = if app.prompt_input().is_some() {
        "enter generate · esc quit"
    } else {
        "esc quit"
    };
    frame.render_widget(
        Paragraph::new(keys)
            .alignment(Alignment::Center)
            .style(Style::new().fg(palette::DIM)),
        hint,
    );
}

fn render_load(app: &LiveApp, frame: &mut Frame, line: Rect, progress: Rect) {
    let spinner = {
        let step = app.clock().as_millis() / 80;
        SPINNER[usize::try_from(step).unwrap_or(0) % SPINNER.len()]
    };
    let width = usize::from(line.width);
    let text = match app.load() {
        None => "✓ model ready".to_owned(),
        Some(LoadStatus::Resolving) => format!("{spinner} resolving model"),
        Some(LoadStatus::LoadingWeights) => format!("{spinner} loading weights"),
        Some(LoadStatus::Downloading { file, done, total }) => {
            let megabytes = |bytes: u64| bytes as f64 / 1e6;
            let fraction = if *total == 0 {
                0.0
            } else {
                *done as f32 / *total as f32
            };
            let filled = bar(fraction, width);
            frame.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(filled.clone(), Style::new().fg(palette::ACCENT)),
                    Span::styled(
                        "·".repeat(width.saturating_sub(unicode_width::UnicodeWidthStr::width(
                            filled.as_str(),
                        ))),
                        Style::new().fg(palette::BORDER),
                    ),
                ])),
                progress,
            );
            format!(
                "downloading {} · {:.0} / {:.0} MB",
                printable(file),
                megabytes(*done),
                megabytes(*total)
            )
        }
    };
    frame.render_widget(
        Paragraph::new(fit_width(&text, width)).style(Style::new().fg(palette::TITLE)),
        line,
    );
}

fn render_prompt(input: &crate::prompt::PromptInput, frame: &mut Frame, inner: Rect) {
    if inner.is_empty() {
        return;
    }
    let (lines, (row, column)) = input.layout(usize::from(inner.width));
    let rows = usize::from(inner.height);
    let first = row.saturating_sub(rows.saturating_sub(1));
    let text: Vec<Line> = if input.text().is_empty() {
        vec![Line::styled(
            "type a prompt…",
            Style::new().fg(palette::DIM),
        )]
    } else {
        lines
            .into_iter()
            .skip(first)
            .take(rows)
            .map(Line::raw)
            .collect()
    };
    frame.render_widget(Paragraph::new(text), inner);
    let x = inner
        .x
        .saturating_add(u16::try_from(column).unwrap_or(u16::MAX));
    let y = inner
        .y
        .saturating_add(u16::try_from(row - first).unwrap_or(u16::MAX));
    let cursor = Position::new(x, y);
    if inner.contains(cursor) {
        let cell = &mut frame.buffer_mut()[cursor];
        cell.set_style(cell.style().add_modifier(Modifier::REVERSED));
    }
}

/// The failure screen: what went wrong before generation could start.
pub(super) fn render_failure(message: &str, frame: &mut Frame) {
    let area = frame.area();
    if area.is_empty() {
        return;
    }
    let width = area.width.saturating_sub(4).clamp(1, 80);
    let region = area.centered(
        Constraint::Length(width),
        Constraint::Length(area.height.min(16)),
    );
    let [title, _, body, hint] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Fill(1),
        Constraint::Length(1),
    ])
    .areas(region);
    frame.render_widget(
        Paragraph::new("Could not start")
            .style(Style::new().fg(palette::WARN).add_modifier(Modifier::BOLD)),
        title,
    );
    frame.render_widget(
        Paragraph::new(printable(message))
            .wrap(Wrap { trim: true })
            .style(Style::new().fg(palette::WARN)),
        body,
    );
    frame.render_widget(
        Paragraph::new("q quit").style(Style::new().fg(palette::DIM)),
        hint,
    );
}
