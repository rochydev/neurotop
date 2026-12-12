//! Easing between frames, so the heatmap glides instead of flickering.

use std::time::Duration;

/// Time constant of the easing: after τ the values have covered ~63 % of the way.
const TAU: Duration = Duration::from_millis(90);
/// Below this distance from the target the values snap to it and count as settled.
const EPSILON: f32 = 1e-3;

/// Values that ease exponentially toward a target.
#[derive(Debug, Clone, Default)]
pub struct Smoothed {
    current: Vec<f32>,
    target: Vec<f32>,
}

impl Smoothed {
    /// Empty and settled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets where the values head. A target of a different length replaces them at once.
    pub fn set_target(&mut self, values: Vec<f32>) {
        if values.len() != self.current.len() {
            self.current.clone_from(&values);
        }
        self.target = values;
    }

    /// Moves the values `dt` closer to the target.
    pub fn advance(&mut self, dt: Duration) {
        let k = 1.0 - (-dt.as_secs_f32() / TAU.as_secs_f32()).exp();
        for (value, &target) in self.current.iter_mut().zip(&self.target) {
            *value += (target - *value) * k;
        }
        if self.is_settled() {
            self.current.clone_from(&self.target);
        }
    }

    /// The values to draw now.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.current
    }

    /// Whether the values have reached their target.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.current
            .iter()
            .zip(&self.target)
            .all(|(a, b)| (a - b).abs() < EPSILON || (a.is_nan() && b.is_nan()))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn smoothed_eases_toward_the_target_and_settles() {
        let mut s = Smoothed::new();
        s.set_target(vec![0.0]);
        s.set_target(vec![1.0]);
        assert!(!s.is_settled());
        s.advance(Duration::from_millis(16));
        assert!(
            s.values()[0] > 0.0 && s.values()[0] < 1.0,
            "{:?}",
            s.values()
        );
        s.advance(Duration::from_secs(2));
        assert!(s.is_settled());
        assert_eq!(s.values(), [1.0]);
    }

    #[test]
    fn a_new_shape_snaps_immediately() {
        let mut s = Smoothed::new();
        s.set_target(vec![0.5, 0.5]);
        assert_eq!(s.values(), [0.5, 0.5]);
        assert!(s.is_settled());
    }

    #[test]
    fn zero_time_changes_nothing() {
        let mut s = Smoothed::new();
        s.set_target(vec![0.0]);
        s.set_target(vec![1.0]);
        s.advance(Duration::ZERO);
        assert_eq!(s.values(), [0.0]);
    }
}
