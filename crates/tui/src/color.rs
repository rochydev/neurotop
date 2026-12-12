//! Colour modes: truecolor where the terminal supports it, the xterm 256-colour palette
//! elsewhere.
//!
//! Every view draws in truecolor; [`downgrade`] converts a finished frame once, at the single
//! point where it is handed to the terminal, so no widget needs to know the mode.

use std::collections::HashMap;

use ratatui::{buffer::Buffer, style::Color};

/// How colours reach the terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ColorMode {
    /// 24-bit colour, as drawn.
    #[default]
    TrueColor,
    /// The xterm 256-colour palette (cube and grey ramp).
    Ansi256,
}

/// `TERM_PROGRAM` values of terminals known to do 24-bit colour.
const TRUECOLOR_PROGRAMS: [&str; 4] = ["iTerm.app", "WezTerm", "vscode", "ghostty"];
/// Fragments of `TERM` that mean 24-bit colour.
const TRUECOLOR_TERMS: [&str; 5] = ["kitty", "alacritty", "direct", "truecolor", "24bit"];

/// Picks the colour mode from the environment (`var` reads a variable; injectable for tests).
///
/// Truecolor when `COLORTERM` says so, in Windows Terminal (`WT_SESSION`), in a few terminals
/// known by `TERM_PROGRAM` or `TERM`, and on Windows, whose consoles do 24-bit colour since
/// Windows 10. Everything else (macOS Terminal, the Linux console) gets 256.
///
/// Inside tmux or screen it is always 256: those variables are inherited from the terminal
/// that started the multiplexer and say nothing about whether the multiplexer passes 24-bit
/// colour through (tmux needs `Tc` for that). A multiplexer that has to convert colours
/// itself picks the plain nearest colour, which can make the heatmap darker as values rise;
/// the 256 palette here keeps it ordered. `--color truecolor` overrides.
#[must_use]
pub fn detect_color_mode(var: impl Fn(&str) -> Option<String>, windows: bool) -> ColorMode {
    let multiplexer = var("TMUX").is_some()
        || var("TERM").is_some_and(|v| v.starts_with("tmux") || v.starts_with("screen"));
    if multiplexer {
        return ColorMode::Ansi256;
    }
    let truecolor = var("COLORTERM").is_some_and(|v| v == "truecolor" || v == "24bit")
        || var("WT_SESSION").is_some()
        || var("TERM_PROGRAM").is_some_and(|v| TRUECOLOR_PROGRAMS.contains(&v.as_str()))
        || var("TERM").is_some_and(|v| TRUECOLOR_TERMS.iter().any(|t| v.contains(t)))
        || windows;
    if truecolor {
        ColorMode::TrueColor
    } else {
        ColorMode::Ansi256
    }
}

/// Channel levels of the xterm 6×6×6 colour cube (indices 16–231).
const CUBE: [u8; 6] = [0, 95, 135, 175, 215, 255];

/// The RGB value of an xterm palette entry from the cube (16–231) or the grey ramp (232–255).
/// The 16 system colours (0–15) vary by terminal; they read as black here and
/// [`to_ansi256`] never produces them.
#[must_use]
pub fn palette_rgb(index: u8) -> (u8, u8, u8) {
    match index {
        16..=231 => {
            let i = usize::from(index - 16);
            (CUBE[i / 36], CUBE[i / 6 % 6], CUBE[i % 6])
        }
        232..=255 => {
            let level = 8 + 10 * (index - 232);
            (level, level, level)
        }
        _ => (0, 0, 0),
    }
}

/// Rec. 709 luma of an RGB colour, 0–255.
fn luma(r: u8, g: u8, b: u8) -> i32 {
    (2126 * i32::from(r) + 7152 * i32::from(g) + 722 * i32::from(b)) / 10_000
}

/// How much a luma mismatch counts against an entry, on top of the RGB distance. Plain nearest
/// colour can step a colormap backwards in brightness by up to 31 of 255 (viridis turns darker
/// as values rise); weight 8 keeps every backward step under 3 while keeping the hue.
const LUMA_WEIGHT: i32 = 8;

/// The nearest xterm 256-colour entry (cube or grey ramp) to an RGB colour, by squared RGB
/// distance plus a luma penalty, so colormaps keep getting brighter as values rise. Any other colour is returned unchanged.
#[must_use]
pub fn to_ansi256(color: Color) -> Color {
    let Color::Rgb(r, g, b) = color else {
        return color;
    };
    let distance = |index: u8| {
        let (pr, pg, pb) = palette_rgb(index);
        let d = |a: u8, b: u8| (i32::from(a) - i32::from(b)).pow(2);
        let luma_gap = (luma(r, g, b) - luma(pr, pg, pb)).pow(2);
        d(r, pr) + d(g, pg) + d(b, pb) + LUMA_WEIGHT * luma_gap
    };
    let nearest = (16..=255u8)
        .min_by_key(|&index| distance(index))
        .unwrap_or(16);
    Color::Indexed(nearest)
}

/// Converts every cell's foreground and background to `mode`. A no-op for truecolor.
///
/// For one-off conversions; a render loop keeps a [`Downgrader`], which remembers colours
/// across frames.
pub fn downgrade(buffer: &mut Buffer, mode: ColorMode) {
    Downgrader::new(mode).apply(buffer);
}

/// Colours remembered before the cache starts over: the heatmap eases through new shades on
/// every frame, so the set of colours seen is unbounded over a long session.
const CACHE_LIMIT: usize = 1 << 16;

/// Converts frames to a [`ColorMode`], searching the palette once per distinct colour.
///
/// A frame has thousands of cells but few distinct colours, and [`to_ansi256`] searches all
/// 240 palette entries, so converting every cell of every frame would cost milliseconds per
/// frame on slow machines.
#[derive(Debug)]
pub struct Downgrader {
    mode: ColorMode,
    cache: HashMap<(u8, u8, u8), Color>,
    searches: usize,
}

impl Downgrader {
    /// A converter to `mode` with nothing remembered yet.
    #[must_use]
    pub fn new(mode: ColorMode) -> Self {
        Self {
            mode,
            cache: HashMap::new(),
            searches: 0,
        }
    }

    /// Converts every cell's foreground and background. A no-op for truecolor.
    pub fn apply(&mut self, buffer: &mut Buffer) {
        if self.mode == ColorMode::TrueColor {
            return;
        }
        for cell in &mut buffer.content {
            cell.fg = self.convert(cell.fg);
            cell.bg = self.convert(cell.bg);
        }
    }

    /// How many palette searches have run (the colours not found in the cache).
    #[must_use]
    pub fn searches(&self) -> usize {
        self.searches
    }

    fn convert(&mut self, color: Color) -> Color {
        let Color::Rgb(r, g, b) = color else {
            return color;
        };
        if let Some(&indexed) = self.cache.get(&(r, g, b)) {
            return indexed;
        }
        if self.cache.len() >= CACHE_LIMIT {
            self.cache.clear();
        }
        self.searches += 1;
        let indexed = to_ansi256(color);
        self.cache.insert((r, g, b), indexed);
        indexed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::Colormap;
    use ratatui::{buffer::Buffer, layout::Rect, style::Color};

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn detection_follows_the_environment() {
        use ColorMode::{Ansi256, TrueColor};
        type Case<'a> = (&'a [(&'a str, &'a str)], bool, ColorMode);
        let cases: &[Case] = &[
            (&[("COLORTERM", "truecolor")], false, TrueColor),
            (&[("COLORTERM", "24bit")], false, TrueColor),
            (&[("WT_SESSION", "x")], false, TrueColor),
            (
                &[
                    ("TERM_PROGRAM", "Apple_Terminal"),
                    ("TERM", "xterm-256color"),
                ],
                false,
                Ansi256,
            ),
            (&[("TERM", "xterm-kitty")], false, TrueColor),
            (&[("TERM", "alacritty")], false, TrueColor),
            (&[("TERM_PROGRAM", "vscode")], false, TrueColor),
            (&[("TERM_PROGRAM", "WezTerm")], false, TrueColor),
            (&[("TERM", "xterm-256color")], false, Ansi256),
            (&[("COLORTERM", "")], false, Ansi256),
            (&[], true, TrueColor),
            (&[], false, Ansi256),
            // Inside a multiplexer the outer terminal's variables are inherited and say
            // nothing about what the multiplexer passes through.
            (
                &[
                    ("TMUX", "/tmp/tmux-1000/default,1,0"),
                    ("COLORTERM", "truecolor"),
                ],
                false,
                Ansi256,
            ),
            (
                &[("TERM", "tmux-256color"), ("COLORTERM", "truecolor")],
                false,
                Ansi256,
            ),
            (
                &[("TERM", "screen-256color"), ("WT_SESSION", "x")],
                false,
                Ansi256,
            ),
            (
                &[("TMUX", "x"), ("TERM_PROGRAM", "WezTerm")],
                false,
                Ansi256,
            ),
        ];
        for (pairs, windows, expected) in cases {
            assert_eq!(
                detect_color_mode(env(pairs), *windows),
                *expected,
                "{pairs:?} windows={windows}"
            );
        }
    }

    #[test]
    fn ansi256_maps_cube_corners_and_greys_exactly() {
        for (rgb, index) in [
            ((0, 0, 0), 16),
            ((255, 255, 255), 231),
            ((95, 135, 175), 67),
            ((128, 128, 128), 244),
            ((8, 8, 8), 232),
            ((255, 0, 0), 196),
        ] {
            assert_eq!(
                to_ansi256(Color::Rgb(rgb.0, rgb.1, rgb.2)),
                Color::Indexed(index),
                "{rgb:?}"
            );
        }
        for other in [Color::Reset, Color::Indexed(7), Color::Black] {
            assert_eq!(to_ansi256(other), other);
        }
    }

    fn luminance(color: Color) -> f32 {
        let Color::Indexed(i) = color else {
            panic!("not indexed: {color:?}")
        };
        let (r, g, b) = palette_rgb(i);
        0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b)
    }

    /// Backward brightness steps up to this (of 255) are invisible next to a 256-colour step.
    const REVERSAL_TOLERANCE: f32 = 3.0;

    #[test]
    fn colormaps_stay_ordered_in_256_colours() {
        for cmap in [Colormap::Viridis, Colormap::Magma, Colormap::Inferno] {
            let steps: Vec<f32> = (0..=40)
                .map(|i| luminance(to_ansi256(cmap.sample(i as f32 / 40.0))))
                .collect();
            for pair in steps.windows(2) {
                assert!(
                    pair[1] >= pair[0] - REVERSAL_TOLERANCE,
                    "{cmap:?}: {steps:?}"
                );
            }
        }
    }

    #[test]
    fn downgrade_leaves_no_rgb_in_the_buffer() {
        let mut buffer = Buffer::empty(Rect::new(0, 0, 4, 1));
        buffer[(0, 0)].set_fg(Color::Rgb(250, 10, 10));
        buffer[(1, 0)].set_bg(Color::Rgb(10, 10, 250));
        buffer[(2, 0)].set_fg(Color::Indexed(3));
        let mut truecolor = buffer.clone();
        downgrade(&mut truecolor, ColorMode::TrueColor);
        assert_eq!(truecolor, buffer, "truecolor is a no-op");

        downgrade(&mut buffer, ColorMode::Ansi256);
        for cell in buffer.content() {
            assert!(!matches!(cell.fg, Color::Rgb(..)), "{cell:?}");
            assert!(!matches!(cell.bg, Color::Rgb(..)), "{cell:?}");
        }
        assert_eq!(buffer[(2, 0)].fg, Color::Indexed(3));
    }

    #[test]
    fn downgrader_converts_each_distinct_colour_once() {
        // A 200×56 frame of 64 distinct colours: the palette search runs 64 times, not 22400.
        let area = Rect::new(0, 0, 200, 56);
        let mut buffer = Buffer::empty(area);
        let colour = |i: usize| {
            let level = u8::try_from(i % 64 * 4).unwrap_or(u8::MAX);
            Color::Rgb(level, 255 - level, level / 2)
        };
        for (i, cell) in buffer.content.iter_mut().enumerate() {
            cell.fg = colour(i);
            cell.bg = colour(i + 7);
        }
        let expected: Vec<_> = buffer
            .content
            .iter()
            .map(|cell| (to_ansi256(cell.fg), to_ansi256(cell.bg)))
            .collect();

        let mut downgrader = Downgrader::new(ColorMode::Ansi256);
        downgrader.apply(&mut buffer);
        downgrader.apply(&mut buffer);

        let got: Vec<_> = buffer
            .content
            .iter()
            .map(|cell| (cell.fg, cell.bg))
            .collect();
        assert_eq!(got, expected);
        assert_eq!(downgrader.searches(), 64);
    }

    #[test]
    fn downgrader_does_nothing_in_truecolor() {
        let mut buffer = Buffer::empty(Rect::new(0, 0, 3, 1));
        buffer[(0, 0)].fg = Color::Rgb(1, 2, 3);
        let mut downgrader = Downgrader::new(ColorMode::TrueColor);
        downgrader.apply(&mut buffer);
        assert_eq!(buffer[(0, 0)].fg, Color::Rgb(1, 2, 3));
        assert_eq!(downgrader.searches(), 0);
    }
}
