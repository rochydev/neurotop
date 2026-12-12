//! Turning logits into probabilities and picking the next token.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Numerically stable softmax. Non-finite logits (NaN, ±inf) get probability 0; if no logit is
/// finite, every probability is 0.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    softmax_with_temperature(logits, 1.0)
}

/// Softmax of `logits / temperature` (for `temperature > 0`). The maximum is subtracted *before*
/// dividing, so even a tiny temperature cannot overflow: the scaled values stay `<= 0`.
fn softmax_with_temperature(logits: &[f32], temperature: f32) -> Vec<f32> {
    let max = logits
        .iter()
        .copied()
        .filter(|l| l.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return vec![0.0; logits.len()];
    }
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&l| {
            if l.is_finite() {
                ((l - max) / temperature).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum;
    }
    probs
}

/// Index of the largest finite logit; ties go to the lowest index. Returns 0 if none is finite.
fn argmax(logits: &[f32]) -> u32 {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() && best.is_none_or(|(_, b)| l > b) {
            best = Some((i, l));
        }
    }
    best.map_or(0, |(i, _)| i as u32)
}

/// How the next token is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature; `0` means greedy decoding.
    pub temperature: f32,
    /// Nucleus sampling threshold in `(0, 1]`.
    pub top_p: f32,
    /// Seed of the random generator, for reproducible runs.
    pub seed: u64,
}

/// Seeded temperature + top-p (nucleus) sampler.
#[derive(Debug)]
pub struct Sampler {
    params: SamplingParams,
    rng: StdRng,
}

impl Sampler {
    /// Creates a sampler whose random sequence is fully determined by `params.seed`.
    pub fn new(params: SamplingParams) -> Self {
        Self {
            params,
            rng: StdRng::seed_from_u64(params.seed),
        }
    }

    /// Picks the next token id from raw logits.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.params.temperature <= 0.0 {
            return argmax(logits);
        }
        let probs = softmax_with_temperature(logits, self.params.temperature);
        let mut order: Vec<usize> = (0..probs.len()).filter(|&i| probs[i] > 0.0).collect();
        if order.len() <= 1 {
            return argmax(logits);
        }
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));

        // Smallest prefix whose mass reaches top_p (always at least one token).
        let mut kept = 0;
        let mut mass = 0.0;
        for &i in &order {
            kept += 1;
            mass += probs[i];
            if mass >= self.params.top_p {
                break;
            }
        }
        let nucleus = &order[..kept];

        // Inverse CDF over the renormalised nucleus.
        let target = self.rng.random::<f32>() * mass;
        let mut cumulative = 0.0;
        for &i in nucleus {
            cumulative += probs[i];
            if target < cumulative {
                return i as u32;
            }
        }
        // Rounding can leave `target` a hair above the last cumulative sum.
        nucleus[nucleus.len() - 1] as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(temperature: f32, top_p: f32, seed: u64) -> Sampler {
        Sampler::new(SamplingParams {
            temperature,
            top_p,
            seed,
        })
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let probs = softmax(&[1.0, 2.0, 3.0]);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(probs[0] < probs[1] && probs[1] < probs[2]);
    }

    #[test]
    fn softmax_is_shift_invariant() {
        assert_close(&softmax(&[1000.0, 1001.0]), &softmax(&[0.0, 1.0]));
    }

    #[test]
    fn softmax_ignores_non_finite() {
        assert_close(
            &softmax(&[f32::NAN, 0.0, f32::NEG_INFINITY]),
            &[0.0, 1.0, 0.0],
        );
    }

    #[test]
    fn softmax_of_empty_is_empty() {
        assert_eq!(softmax(&[]), Vec::<f32>::new());
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let mut s = sampler(0.0, 0.9, 1);
        for _ in 0..100 {
            assert_eq!(s.sample(&[0.1, 5.0, 4.9]), 1);
        }
    }

    #[test]
    fn greedy_ties_pick_the_lowest_index() {
        assert_eq!(sampler(0.0, 1.0, 1).sample(&[1.0, 3.0, 3.0]), 1);
    }

    #[test]
    fn tiny_positive_temperature_is_greedy_and_finite() {
        let mut s = sampler(1e-45, 1.0, 3);
        for _ in 0..100 {
            assert_eq!(s.sample(&[0.1, 5.0, 4.9, -3.0]), 1);
        }
    }

    #[test]
    fn tiny_top_p_is_greedy() {
        let mut s = sampler(1.0, 1e-6, 2);
        for _ in 0..100 {
            assert_eq!(s.sample(&[0.1, 5.0, 4.9]), 1);
        }
    }

    #[test]
    fn same_seed_same_sequence() {
        let logits = [0.5, 0.4, 0.3, 0.2, 0.1];
        let mut a = sampler(1.0, 1.0, 42);
        let mut b = sampler(1.0, 1.0, 42);
        let draws_a: Vec<u32> = (0..50).map(|_| a.sample(&logits)).collect();
        let draws_b: Vec<u32> = (0..50).map(|_| b.sample(&logits)).collect();
        assert_eq!(draws_a, draws_b);
        assert!(
            draws_a.iter().any(|&t| t != draws_a[0]),
            "temperature 1 should vary"
        );
    }

    #[test]
    fn top_p_excludes_tail() {
        let logits = [0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()];
        let mut s = sampler(1.0, 0.85, 7);
        let draws: Vec<u32> = (0..1000).map(|_| s.sample(&logits)).collect();
        assert!(!draws.contains(&2), "token outside the nucleus was drawn");
        assert!(draws.contains(&0) && draws.contains(&1));
    }

    #[test]
    fn sampling_follows_the_distribution() {
        let logits = [0.75f32.ln(), 0.25f32.ln()];
        let mut s = sampler(1.0, 1.0, 11);
        let zeros = (0..4000).filter(|_| s.sample(&logits) == 0).count();
        assert!(
            (2800..3200).contains(&zeros),
            "drew token 0 {zeros}/4000 times"
        );
    }

    #[test]
    fn never_samples_nan_logit() {
        let mut s = sampler(1.0, 1.0, 5);
        for _ in 0..200 {
            assert_eq!(s.sample(&[f32::NAN, 1.0, f32::NEG_INFINITY]), 1);
        }
    }
}
