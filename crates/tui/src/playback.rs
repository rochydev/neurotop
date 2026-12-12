//! Replay pacing.

use std::time::Duration;

use neurotop_trace::Timing;

use crate::color::ColorMode;

/// Options of a replay session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayOptions {
    /// Playback speed multiplier: 1 plays at the pace the trace was recorded at.
    pub speed: f32,
    /// How colours reach the terminal.
    pub color: ColorMode,
}

/// Slowest and fastest playback speeds.
pub const SPEED_RANGE: (f32, f32) = (1.0 / 16.0, 16.0);

const MIN_DELAY: Duration = Duration::from_millis(10);
const MAX_DELAY: Duration = Duration::from_secs(2);

/// How long a frame stays the newest one during replay: the time it took to compute when it
/// was recorded, divided by `speed`, kept between 10 ms and 2 s.
#[must_use]
pub fn frame_delay(timing: &Timing, speed: f32) -> Duration {
    let ms = (timing.forward_ms + timing.reduce_ms) / speed;
    if !ms.is_finite() || ms <= 0.0 {
        return MIN_DELAY;
    }
    // Whole microseconds: f32 milliseconds carry rounding noise.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ms is finite and positive; the clamp bounds the result"
    )]
    let micros = (ms.min(1e9) * 1000.0).round() as u64;
    Duration::from_micros(micros).clamp(MIN_DELAY, MAX_DELAY)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use neurotop_trace::Timing;

    use super::*;

    fn timing(forward_ms: f32, reduce_ms: f32) -> Timing {
        Timing {
            forward_ms,
            reduce_ms,
            tokens_per_sec: 0.0,
        }
    }

    #[test]
    fn frame_delay_scales_and_clamps() {
        assert_eq!(
            frame_delay(&timing(40.0, 10.0), 1.0),
            Duration::from_millis(50)
        );
        assert_eq!(
            frame_delay(&timing(40.0, 10.0), 0.25),
            Duration::from_millis(200)
        );
        assert_eq!(
            frame_delay(&timing(0.0, 0.0), 1.0),
            Duration::from_millis(10)
        );
        assert_eq!(
            frame_delay(&timing(10_000.0, 0.0), 1.0),
            Duration::from_secs(2)
        );
        assert_eq!(
            frame_delay(&timing(f32::NAN, 0.0), 1.0),
            Duration::from_millis(10)
        );
        assert_eq!(
            frame_delay(&timing(50.0, 0.0), 0.0),
            Duration::from_millis(10)
        );
    }
}
