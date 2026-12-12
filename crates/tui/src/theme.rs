//! Perceptual colormaps and the fixed UI palette.
//!
//! The colormap tables are 16 evenly spaced samples (indices round(i·255/15)) of matplotlib's
//! `_cm_listed.py` viridis, magma and inferno, by Stéfan van der Walt and Nathaniel J. Smith,
//! released under CC0. Values in between are interpolated linearly.

use ratatui::style::Color;

/// A perceptually uniform colormap: equal steps in value look like equal steps in colour, and
/// brightness grows monotonically, so the heatmap reads correctly even in greyscale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colormap {
    /// Blue-green-yellow (the default).
    Viridis,
    /// Black-purple-peach.
    Magma,
    /// Black-red-yellow.
    Inferno,
}

impl Colormap {
    /// The colour at `t` in `[0, 1]` (clamped; NaN counts as 0).
    #[must_use]
    pub fn sample(self, t: f32) -> Color {
        let table = match self {
            Self::Viridis => &VIRIDIS,
            Self::Magma => &MAGMA,
            Self::Inferno => &INFERNO,
        };
        let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        #[allow(clippy::cast_precision_loss, reason = "STOPS is 16")]
        let pos = t * (STOPS - 1) as f32;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "pos is in [0, STOPS - 1]"
        )]
        let low = (pos.floor() as usize).min(STOPS - 2);
        #[allow(clippy::cast_precision_loss, reason = "low < 16")]
        let frac = pos - low as f32;
        let channel = |c: usize| {
            let (a, b) = (f32::from(table[low][c]), f32::from(table[low + 1][c]));
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a lerp between two u8 values stays in 0..=255"
            )]
            let value = (a + (b - a) * frac).round() as u8;
            value
        };
        Color::Rgb(channel(0), channel(1), channel(2))
    }

    /// The next colormap, cycling viridis → magma → inferno.
    #[must_use]
    pub fn next(self) -> Self {
        match self {
            Self::Viridis => Self::Magma,
            Self::Magma => Self::Inferno,
            Self::Inferno => Self::Viridis,
        }
    }

    /// Lower-case name, as shown to users.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Viridis => "viridis",
            Self::Magma => "magma",
            Self::Inferno => "inferno",
        }
    }
}

/// Colour of a token generated with probability `p`. The darkest third of the colormap is
/// skipped so that low-confidence text stays readable on dark backgrounds.
#[must_use]
pub fn confidence_color(cmap: Colormap, p: f32) -> Color {
    cmap.sample(0.3 + 0.7 * p)
}

/// Black or white (exact RGB: ANSI white is often light grey), whichever contrasts more with
/// `bg` by WCAG relative luminance; ANSI black for colours that are not truecolor.
#[must_use]
pub fn readable_text(bg: Color) -> Color {
    let Color::Rgb(r, g, b) = bg else {
        return Color::Black;
    };
    let channel = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.039_28 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let lum = 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
    // Contrast with black is (L + 0.05) / 0.05, with white 1.05 / (L + 0.05).
    if (lum + 0.05) * (lum + 0.05) >= 1.05 * 0.05 {
        Color::Rgb(0, 0, 0)
    } else {
        Color::Rgb(0xff, 0xff, 0xff)
    }
}

/// The fixed UI colours: neutral greys plus one accent, so the data colours stand out.
pub mod palette {
    use ratatui::style::Color;

    /// Regular text (the terminal's own foreground).
    pub const TEXT: Color = Color::Reset;
    /// Secondary text: prompts, hints, empty-state messages.
    pub const DIM: Color = Color::Rgb(0x6c, 0x6c, 0x6c);
    /// Panel borders.
    pub const BORDER: Color = Color::Rgb(0x4a, 0x4a, 0x4a);
    /// Panel titles.
    pub const TITLE: Color = Color::Rgb(0xa8, 0xa8, 0xa8);
    /// Selection and the chosen token (viridis' brightest yellow).
    pub const ACCENT: Color = Color::Rgb(0xfd, 0xe7, 0x25);
    /// Warnings (inferno's orange).
    pub const WARN: Color = Color::Rgb(0xf6, 0x81, 0x0f);
}

const STOPS: usize = 16;

const VIRIDIS: [[u8; 3]; STOPS] = [
    [68, 1, 84],
    [72, 26, 108],
    [71, 47, 125],
    [65, 68, 135],
    [57, 86, 140],
    [49, 104, 142],
    [42, 120, 142],
    [35, 136, 142],
    [31, 152, 139],
    [34, 168, 132],
    [53, 183, 121],
    [84, 197, 104],
    [122, 209, 81],
    [165, 219, 54],
    [210, 226, 27],
    [253, 231, 37],
];

const MAGMA: [[u8; 3]; STOPS] = [
    [0, 0, 4],
    [11, 9, 36],
    [32, 17, 75],
    [59, 15, 112],
    [87, 21, 126],
    [114, 31, 129],
    [140, 41, 129],
    [168, 50, 125],
    [196, 60, 117],
    [222, 73, 104],
    [241, 96, 93],
    [250, 127, 94],
    [254, 159, 109],
    [254, 191, 132],
    [253, 222, 160],
    [252, 253, 191],
];

const INFERNO: [[u8; 3]; STOPS] = [
    [0, 0, 4],
    [12, 8, 38],
    [36, 12, 79],
    [66, 10, 104],
    [93, 18, 110],
    [120, 28, 109],
    [147, 38, 103],
    [174, 48, 92],
    [199, 62, 76],
    [221, 81, 58],
    [237, 105, 37],
    [248, 133, 15],
    [252, 165, 10],
    [250, 198, 45],
    [242, 230, 97],
    [252, 255, 164],
];

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Colormap; 3] = [Colormap::Viridis, Colormap::Magma, Colormap::Inferno];

    /// WCAG relative luminance of an sRGB colour.
    fn wcag_luminance(color: Color) -> f64 {
        let (r, g, b) = rgb(color);
        let channel = |c: u8| {
            let c = f64::from(c) / 255.0;
            if c <= 0.039_28 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
    }

    fn contrast(a: Color, b: Color) -> f64 {
        let (la, lb) = (wcag_luminance(a), wcag_luminance(b));
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    /// Text on a tinted background (the Output panel's attention tint) meets WCAG AA (4.5:1)
    /// for every colormap colour and every grey.
    #[test]
    fn readable_text_contrasts_with_any_background() {
        let greys = (0..=255u8).map(|v| Color::Rgb(v, v, v));
        let ramps = ALL
            .iter()
            .flat_map(|&cmap| (0..=100u8).map(move |i| cmap.sample(f32::from(i) / 100.0)));
        for bg in greys.chain(ramps) {
            let fg = readable_text(bg);
            assert!(
                contrast(fg, bg) >= 4.5,
                "{fg:?} on {bg:?}: {:.2}",
                contrast(fg, bg)
            );
        }
        assert_eq!(readable_text(Color::Indexed(17)), Color::Black);
    }

    fn rgb(color: Color) -> (u8, u8, u8) {
        match color {
            Color::Rgb(r, g, b) => (r, g, b),
            other => panic!("not truecolor: {other:?}"),
        }
    }

    fn luminance(color: Color) -> f32 {
        let (r, g, b) = rgb(color);
        0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b)
    }

    #[test]
    fn colormap_endpoints_match_matplotlib() {
        assert_eq!(Colormap::Viridis.sample(0.0), Color::Rgb(0x44, 0x01, 0x54));
        assert_eq!(Colormap::Viridis.sample(1.0), Color::Rgb(0xfd, 0xe7, 0x25));
        assert_eq!(Colormap::Magma.sample(1.0), Color::Rgb(0xfc, 0xfd, 0xbf));
        assert_eq!(Colormap::Inferno.sample(1.0), Color::Rgb(0xfc, 0xff, 0xa4));
        assert_eq!(Colormap::Inferno.sample(0.0), Color::Rgb(0x00, 0x00, 0x04));
    }

    #[test]
    fn colormap_clamps_and_ignores_nan() {
        for cmap in ALL {
            assert_eq!(cmap.sample(-1.0), cmap.sample(0.0), "{cmap:?}");
            assert_eq!(cmap.sample(2.0), cmap.sample(1.0), "{cmap:?}");
            assert_eq!(cmap.sample(f32::NAN), cmap.sample(0.0), "{cmap:?}");
        }
    }

    #[test]
    fn colormaps_are_perceptually_monotonic() {
        for cmap in ALL {
            let lum: Vec<f32> = (0..=10)
                .map(|i| luminance(cmap.sample(i as f32 / 10.0)))
                .collect();
            assert!(lum.windows(2).all(|w| w[1] > w[0]), "{cmap:?}: {lum:?}");
        }
    }

    #[test]
    fn colormap_cycles_through_all_three() {
        assert_eq!(Colormap::Viridis.next(), Colormap::Magma);
        assert_eq!(Colormap::Viridis.next().next().next(), Colormap::Viridis);
        assert_eq!(Colormap::Inferno.name(), "inferno");
    }

    #[test]
    fn confidence_skips_the_darkest_third() {
        assert_eq!(
            confidence_color(Colormap::Viridis, 0.0),
            Colormap::Viridis.sample(0.3)
        );
        assert_eq!(
            confidence_color(Colormap::Viridis, 1.0),
            Colormap::Viridis.sample(1.0)
        );
    }
}
