//! Pure reductions from raw activations to the small summaries stored in frames.

use std::cmp::Ordering;

pub use neurotop_trace::BucketReduce;

/// Shannon entropy of a probability distribution, in bits. Entries that are not positive and
/// finite contribute nothing.
#[must_use]
pub fn entropy_bits(probs: &[f32]) -> f32 {
    let nats: f64 = probs
        .iter()
        .filter(|p| p.is_finite() && **p > 0.0)
        .map(|&p| {
            let p = f64::from(p);
            -p * p.ln()
        })
        .sum();
    (nats / std::f64::consts::LN_2) as f32
}

/// The `k` largest finite values with their indices, largest first; ties go to the lower index.
#[must_use]
pub fn top_k(values: &[f32], k: usize) -> Vec<(u32, f32)> {
    top_k_by(values, k, |v| v)
}

/// The `k` finite values of largest magnitude with their indices and original signs, largest
/// magnitude first; ties go to the lower index.
#[must_use]
pub fn top_k_abs(values: &[f32], k: usize) -> Vec<(u32, f32)> {
    top_k_by(values, k, f32::abs)
}

/// Top-k by `key` in O(n) (selection) plus O(k log k) (sorting the winners), so a 49k-entry
/// vocabulary costs no full sort.
fn top_k_by(values: &[f32], k: usize, key: impl Fn(f32) -> f32) -> Vec<(u32, f32)> {
    let mut items: Vec<(u32, f32)> = (0..)
        .zip(values.iter().copied())
        .filter(|(_, v)| v.is_finite())
        .collect();
    // Total order: key descending, then index ascending, so results never depend on the
    // selection algorithm.
    let order = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        key(b.1).total_cmp(&key(a.1)).then(a.0.cmp(&b.0))
    };
    if k == 0 {
        return Vec::new();
    }
    if k < items.len() {
        items.select_nth_unstable_by(k - 1, order);
        items.truncate(k);
    }
    items.sort_unstable_by(order);
    items
}

/// Splits one head's attention row into its weight on position 0 (the attention sink, 0 when
/// the row is empty or that weight is not finite) and the top `k` of the other positions,
/// whose indices stay sequence positions.
#[must_use]
pub fn attention_summary(row: &[f32], k: usize) -> (f32, Vec<(u32, f32)>) {
    let Some((&first, rest)) = row.split_first() else {
        return (0.0, Vec::new());
    };
    let sink = if first.is_finite() { first } else { 0.0 };
    let top = top_k(rest, k)
        .into_iter()
        .map(|(i, w)| (i + 1, w))
        .collect();
    (sink, top)
}

/// Rank (1 = most likely) and probability of `id` in `probs`, in [`top_k`]'s order: higher
/// values first, ties to the lower index, non-finite values never ahead. `None` when `id` is
/// out of range or its value is not finite.
#[must_use]
pub fn rank_of(probs: &[f32], id: u32) -> Option<(u32, f32)> {
    let index = usize::try_from(id).ok()?;
    let p = *probs.get(index)?;
    if !p.is_finite() {
        return None;
    }
    let ahead = probs
        .iter()
        .enumerate()
        // `total_cmp`, like `top_k`'s ordering.
        .filter(|&(j, &q)| {
            q.is_finite()
                && match q.total_cmp(&p) {
                    Ordering::Greater => true,
                    Ordering::Equal => j < index,
                    Ordering::Less => false,
                }
        })
        .count();
    Some((u32::try_from(ahead + 1).unwrap_or(u32::MAX), p))
}

/// Reduces `values` into `n` contiguous buckets (`n` is clamped to `values.len()`); bucket `i`
/// covers `values[i * len / n .. (i + 1) * len / n]`. Non-finite values count as 0.
#[must_use]
pub fn bucketize(values: &[f32], n: usize, how: BucketReduce) -> Vec<f32> {
    let len = values.len();
    let n = n.min(len);
    (0..n)
        .map(|i| {
            let bucket = &values[i * len / n..(i + 1) * len / n];
            let magnitudes = bucket
                .iter()
                .map(|v| if v.is_finite() { v.abs() } else { 0.0 });
            match how {
                BucketReduce::MaxAbs => magnitudes.fold(0.0, f32::max),
                BucketReduce::MeanAbs => magnitudes.sum::<f32>() / bucket.len() as f32,
            }
        })
        .collect()
}

/// Euclidean norm.
#[must_use]
pub fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32
}

/// Euclidean distance between two vectors of the same length (extra entries are ignored).
#[must_use]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        .sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn entropy_of_uniform_four_is_two_bits() {
        assert!(close(entropy_bits(&[0.25; 4]), 2.0));
    }

    #[test]
    fn entropy_of_one_hot_is_zero() {
        assert_eq!(entropy_bits(&[0.0, 1.0, 0.0]), 0.0);
    }

    #[test]
    fn entropy_ignores_non_positive_and_non_finite() {
        assert!(close(entropy_bits(&[0.5, 0.5, -0.1, f32::NAN]), 1.0));
    }

    #[test]
    fn top_k_orders_desc_and_breaks_ties_low_index() {
        assert_eq!(
            top_k(&[0.1, 0.5, 0.5, 0.2], 3),
            [(1, 0.5), (2, 0.5), (3, 0.2)]
        );
    }

    #[test]
    fn top_k_larger_than_input() {
        assert_eq!(top_k(&[0.3, 0.7], 10), [(1, 0.7), (0, 0.3)]);
    }

    #[test]
    fn top_k_zero_is_empty() {
        assert_eq!(top_k(&[1.0], 0), []);
    }

    #[test]
    fn top_k_skips_nan_and_infinities() {
        let values = [f32::NAN, 0.2, f32::INFINITY, 0.9, f32::NEG_INFINITY];
        assert_eq!(top_k(&values, 5), [(3, 0.9), (1, 0.2)]);
    }

    #[test]
    fn top_k_matches_a_full_sort_on_a_large_input() {
        let values: Vec<f32> = (0..5000u32).map(|i| ((i * 7919) % 1013) as f32).collect();
        let mut expected: Vec<(u32, f32)> = (0..).zip(values.iter().copied()).collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expected.truncate(10);
        assert_eq!(top_k(&values, 10), expected);
    }

    #[test]
    fn top_k_abs_keeps_sign() {
        assert_eq!(top_k_abs(&[1.0, -3.0, 2.0], 1), [(1, -3.0)]);
        assert_eq!(
            top_k_abs(&[1.0, -3.0, 2.0], 3),
            [(1, -3.0), (2, 2.0), (0, 1.0)]
        );
    }

    #[test]
    fn bucketize_max_abs() {
        assert_eq!(
            bucketize(&[1.0, -4.0, 2.0, 3.0], 2, BucketReduce::MaxAbs),
            [4.0, 3.0]
        );
    }

    #[test]
    fn bucketize_mean_abs() {
        assert_eq!(
            bucketize(&[1.0, -4.0, 2.0, 3.0], 2, BucketReduce::MeanAbs),
            [2.5, 2.5]
        );
    }

    #[test]
    fn bucketize_uneven_lengths_cover_all() {
        // Buckets of sizes 3, 3 and 4: the mean of each is the mean of its own indices.
        let values: Vec<f32> = (0..10).map(|i| i as f32).collect();
        assert_eq!(
            bucketize(&values, 3, BucketReduce::MeanAbs),
            [1.0, 4.0, 7.5]
        );
    }

    #[test]
    fn bucketize_more_buckets_than_values() {
        assert_eq!(
            bucketize(&[1.0, -2.0, 3.0], 64, BucketReduce::MaxAbs),
            [1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn bucketize_empty_and_zero_buckets() {
        assert_eq!(bucketize(&[], 4, BucketReduce::MaxAbs), Vec::<f32>::new());
        assert_eq!(
            bucketize(&[1.0], 0, BucketReduce::MaxAbs),
            Vec::<f32>::new()
        );
    }

    #[test]
    fn l2_norm_of_three_four_is_five() {
        assert!(close(l2_norm(&[3.0, -4.0]), 5.0));
    }

    #[test]
    fn attention_summary_splits_the_first_position() {
        assert_eq!(
            attention_summary(&[0.5, 0.1, 0.3, 0.1], 2),
            (0.5, vec![(2, 0.3), (1, 0.1)])
        );
        assert_eq!(attention_summary(&[], 3), (0.0, vec![]));
        assert_eq!(attention_summary(&[1.0], 3), (1.0, vec![]));
        assert_eq!(attention_summary(&[f32::NAN, 1.0], 3).0, 0.0);
    }

    #[test]
    fn rank_follows_top_k_tie_order() {
        let p = [0.2, 0.5, 0.2, 0.1];
        assert_eq!(rank_of(&p, 1), Some((1, 0.5)));
        assert_eq!(rank_of(&p, 0), Some((2, 0.2)));
        assert_eq!(rank_of(&p, 2), Some((3, 0.2)));
        assert_eq!(rank_of(&p, 3), Some((4, 0.1)));
        assert_eq!(rank_of(&p, 9), None);
        assert_eq!(rank_of(&[f32::NAN, 0.5], 0), None);
        // Non-finite values never outrank anything, as in `top_k`.
        assert_eq!(rank_of(&[f32::NAN, f32::INFINITY, 0.5], 2), Some((1, 0.5)));
    }

    #[test]
    fn l2_distance_of_identical_is_zero() {
        assert_eq!(l2_distance(&[1.5, -2.0, 3.0], &[1.5, -2.0, 3.0]), 0.0);
        assert!(close(l2_distance(&[0.0, 0.0], &[3.0, 4.0]), 5.0));
    }
}
