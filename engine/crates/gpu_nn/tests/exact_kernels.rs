//! The bit-exact kernels (layout, im2col, arg-max, top-k) against algorithms that share nothing
//! with the oracle's: a transposition checked element by element, a convolution done directly,
//! and a selection by repeated removal. They also show that the judge rejects the defects these
//! kernels plausibly carry (a padding off by one, a tie broken to the higher index).

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a malformed shape must fail the test"
)]

use gpu_nn::reference::elementwise::{im2col, nchw_to_nhwc, nhwc_to_nchw};
use gpu_nn::reference::select::{
    NONE, argmax, argmax_small, kth_ordered, ordered, topk, topk_radix,
};
use gpu_nn::reference::yolo::{Ranked, decode_rows, gather_scores};
use gpu_nn::shape::{Im2colShape, Levels};

/// Deterministic values (xorshift32), small integers so a convolution sums exactly in f64.
fn integers(len: usize, seed: u32) -> Vec<f64> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state % 17) - 8.0
        })
        .collect()
}

#[test]
fn layout_moves_every_element_and_round_trips() {
    for (n, c, h, w) in [(1, 1, 1, 1), (2, 3, 5, 7), (3, 8, 1, 9), (1, 5, 4, 1)] {
        let nchw: Vec<u32> = (0..(n * c * h * w) as u32).collect();
        let nhwc = nchw_to_nhwc(&nchw, c, h, w);
        for b in 0..n {
            for ch in 0..c {
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(
                            nhwc[((b * h + y) * w + x) * c + ch],
                            nchw[((b * c + ch) * h + y) * w + x],
                            "n{n} c{c} h{h} w{w} at {b},{ch},{y},{x}"
                        );
                    }
                }
            }
        }
        assert_eq!(nhwc_to_nchw(&nhwc, c, h, w), nchw);
    }
}

/// A convolution straight from its definition: `out[n][oy][ox][o] = sum over (ky, kx, c)`.
fn direct_convolution(
    src: &[f64],
    weights: &[f64],
    shape: &Im2colShape,
    out_channels: usize,
) -> Vec<f64> {
    let (oh, ow) = shape.out_size().unwrap();
    let (kh, kw) = shape.kernel;
    let mut out = Vec::new();
    for n in 0..shape.batch {
        for oy in 0..oh {
            for ox in 0..ow {
                for o in 0..out_channels {
                    let mut sum = 0.0;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let y = (oy * shape.stride.0 + ky * shape.dilation.0) as i64
                                - shape.pad.0 as i64;
                            let x = (ox * shape.stride.1 + kx * shape.dilation.1) as i64
                                - shape.pad.1 as i64;
                            if y < 0 || x < 0 || y >= shape.h as i64 || x >= shape.w as i64 {
                                continue;
                            }
                            for c in 0..shape.c {
                                let pixel = src[((n * shape.h + y as usize) * shape.w
                                    + x as usize)
                                    * shape.c
                                    + c];
                                sum += pixel
                                    * weights[o * kh * kw * shape.c + (ky * kw + kx) * shape.c + c];
                            }
                        }
                    }
                    out.push(sum);
                }
            }
        }
    }
    out
}

#[test]
fn im2col_times_the_weight_matrix_is_the_convolution() {
    let cases = [
        // batch, h, w, c, kernel, stride, pad, dilation
        (1, 8, 8, 3, (3, 3), (1, 1), (1, 1), (1, 1)),
        (2, 9, 7, 4, (3, 3), (2, 2), (1, 1), (1, 1)),
        (1, 11, 13, 2, (5, 3), (1, 2), (2, 0), (1, 1)),
        (2, 10, 10, 3, (3, 3), (1, 1), (2, 2), (2, 2)),
        (1, 5, 5, 6, (1, 1), (1, 1), (0, 0), (1, 1)),
        (1, 7, 9, 1, (2, 4), (3, 2), (0, 1), (1, 3)),
    ];
    for (i, (batch, h, w, c, kernel, stride, pad, dilation)) in cases.into_iter().enumerate() {
        let shape = Im2colShape {
            batch,
            h,
            w,
            c,
            kernel,
            stride,
            pad,
            dilation,
        };
        let out_channels = 4;
        let src = integers(shape.input_len().unwrap(), 100 + i as u32);
        let weights = integers(out_channels * kernel.0 * kernel.1 * c, 200 + i as u32);
        let columns = im2col(&src, &shape, 0.0);
        assert_eq!(columns.len(), shape.output_len().unwrap());
        let k = kernel.0 * kernel.1 * c;
        let product: Vec<f64> = columns
            .chunks(k)
            .flat_map(|row| {
                let weights = &weights;
                (0..out_channels).map(move |o| {
                    row.iter()
                        .zip(&weights[o * k..(o + 1) * k])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                })
            })
            .collect();
        assert_eq!(
            product,
            direct_convolution(&src, &weights, &shape, out_channels),
            "case {i}"
        );
    }
}

#[test]
fn a_padding_off_by_one_changes_the_matrix() {
    let shape = Im2colShape {
        batch: 1,
        h: 4,
        w: 4,
        c: 1,
        kernel: (3, 3),
        stride: (1, 1),
        pad: (1, 1),
        dilation: (1, 1),
    };
    let src = integers(16, 9);
    let right = im2col(&src, &shape, 0.0);
    let shifted = im2col(
        &src,
        &Im2colShape {
            pad: (0, 1),
            ..shape
        },
        0.0,
    );
    assert_ne!(right.len(), shifted.len());
    let wrong_zero = im2col(&src, &shape, 1.0);
    assert_ne!(right, wrong_zero);
}

/// The `k` best by repeated removal of the first maximum.
fn by_removal(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut left: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u32, *v))
        .filter(|(_, v)| !v.is_nan())
        .collect();
    let mut out = Vec::new();
    while out.len() < k {
        let mut best: Option<usize> = None;
        for (at, (_, value)) in left.iter().enumerate() {
            if best.is_none_or(|b| *value > left[b].1) {
                best = Some(at);
            }
        }
        out.push(best.map_or(NONE, |b| left.remove(b)));
    }
    out
}

#[test]
fn selection_agrees_with_repeated_removal_on_ties_and_nan() {
    let mut state = 0x9e37_79b9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for d in [1usize, 2, 7, 64, 300, 1001] {
        let row: Vec<f32> = (0..d)
            .map(|_| match next() % 11 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                v => (v % 5) as f32 - 2.0, // few distinct values, so many ties
            })
            .collect();
        for k in [1, 3, 8] {
            assert_eq!(topk(&row, d, k), by_removal(&row, k), "d {d} k {k}");
        }
        assert_eq!(argmax(&row, d), by_removal(&row, 1));
    }
}

#[test]
fn a_tie_broken_to_the_higher_index_is_not_the_reference() {
    let row = [2.0f32, 5.0, 5.0, 1.0];
    assert_eq!(argmax(&row, 4), [(1, 5.0)]);
    assert_ne!(argmax(&row, 4), [(2, 5.0)]);
}

/// The values of one row of the top-k tests: many ties, NaN, minus infinity, both zeros.
fn tied_row(d: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..d)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            match state % 13 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => -0.0,
                3 => 0.0,
                v => (v % 6) as f32 - 2.0,
            }
        })
        .collect()
}

/// The bits of a selection, so `-0.0` against `+0.0` and NaN count.
fn bits(selection: &[(u32, f32)]) -> Vec<(u32, u32)> {
    selection.iter().map(|(i, v)| (*i, v.to_bits())).collect()
}

#[test]
fn the_narrow_arg_max_is_the_oracle_bit_for_bit() {
    for (d, seed) in [(1usize, 21u32), (2, 23), (7, 29), (80, 31), (256, 37)] {
        let mut rows: Vec<f32> = (0..300)
            .flat_map(|row| tied_row(d, seed * 1000 + row))
            .collect();
        for value in [f32::NAN, f32::NEG_INFINITY, -0.0, 0.0] {
            rows.extend(std::iter::repeat_n(value, d));
        }
        assert_eq!(
            bits(&argmax_small(&rows, d)),
            bits(&argmax(&rows, d)),
            "d {d}"
        );
    }
}

/// The rows of the end-to-end decode of one class whose first top-k reads `scores`
/// (`[images][anchors]`), the rest of the decode reading the probabilities `cls`.
fn one_class_rows(scores: &[f32], cls: &[f32], boxes: &[f32], k: usize) -> Vec<u32> {
    let anchors = 84;
    let levels = Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    };
    let first: Vec<Ranked> = scores
        .chunks(anchors)
        .map(|image| topk(image, anchors, k))
        .collect();
    let ids: Vec<Vec<u32>> = first
        .iter()
        .map(|ranked| ranked.iter().map(|(id, _)| *id).collect())
        .collect();
    let second: Vec<Ranked> = gather_scores(cls, anchors, 1, &ids)
        .chunks(k)
        .map(|image| topk(image, k, k))
        .collect();
    decode_rows(boxes, anchors, 1, &levels, (&first, &second))
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

#[test]
fn a_one_class_decode_gives_the_same_rows_without_the_arg_max() {
    // Image 0 has ties, zeros and NaN; in image 1 only three anchors score, so most ranks have
    // nothing to select. The arg-max makes a NaN `-inf`, which the first top-k selects and the
    // second finds NaN again; without it the top-k skips the anchor. Both end in zero rows.
    let mut cls: Vec<f32> = (0..84)
        .map(|i| {
            if i % 5 == 0 {
                f32::NAN
            } else {
                (i % 4) as f32 * 0.25
            }
        })
        .collect();
    cls.extend((0..84).map(|i| {
        if [3, 40, 83].contains(&i) {
            0.5
        } else {
            f32::NAN
        }
    }));
    let boxes: Vec<f32> = (0..2 * 84 * 4).map(|i| (i % 7) as f32 * 0.5).collect();
    let best: Vec<f32> = argmax(&cls, 1).iter().map(|(_, score)| *score).collect();
    for k in [10, 84] {
        let want = one_class_rows(&best, &cls, &boxes, k);
        assert_eq!(one_class_rows(&cls, &cls, &boxes, k), want, "k {k}");
    }
}

#[test]
fn the_radix_select_equals_the_oracle_on_ties_nan_zeros_and_padding() {
    for (d, seed) in [
        (1usize, 3u32),
        (2, 5),
        (7, 9),
        (255, 11),
        (256, 13),
        (1001, 17),
        (8400, 19),
    ] {
        let row = tied_row(d, seed);
        // k below, at and above the row's length and up to the largest the kernel takes.
        for k in [1, 2, 5, 300, 512, d, d + 1] {
            if k > 512 {
                continue;
            }
            assert_eq!(
                bits(&topk_radix(&row, d, k)),
                bits(&topk(&row, d, k)),
                "d {d} k {k}"
            );
        }
    }
}

#[test]
fn the_radix_select_handles_rows_of_one_value_and_rows_of_nan() {
    for row in [
        vec![2.5f32; 700],
        vec![f32::NAN; 40],
        vec![-0.0f32; 33],
        vec![0.0, -0.0, 0.0, -0.0],
    ] {
        let d = row.len();
        for k in [1, 3, 300] {
            assert_eq!(
                bits(&topk_radix(&row, d, k)),
                bits(&topk(&row, d, k)),
                "d {d} k {k}"
            );
        }
    }
}

#[test]
fn the_radix_select_works_on_several_rows_at_once() {
    let rows: Vec<f32> = [tied_row(300, 1), tied_row(300, 2), tied_row(300, 3)].concat();
    assert_eq!(
        bits(&topk_radix(&rows, 300, 40)),
        bits(&topk(&rows, 300, 40))
    );
}

#[test]
fn the_kth_ordered_score_is_the_exact_rank_of_a_sorted_list_and_counts_the_ties_wanted() {
    let mut state = 0x2545_f491u32;
    let values: Vec<u32> = (0..2000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Few distinct values in the high digits and many repeats, so every pass has candidates
            // and ties cross the threshold.
            (state % 7) << 24 | (state % 5) << 8 | (state % 3)
        })
        .collect();
    let mut sorted = values.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    for rank in [1, 2, 3, 100, 999, 1000, 1999, 2000] {
        let (threshold, ties_wanted) = kth_ordered(&values, rank);
        assert_eq!(threshold, sorted[rank - 1], "rank {rank}");
        let above = values.iter().filter(|v| **v > threshold).count();
        assert_eq!(above + ties_wanted, rank, "rank {rank}: ties wanted");
        assert!(values.iter().filter(|v| **v == threshold).count() >= ties_wanted);
    }
}

#[test]
fn an_off_by_one_threshold_or_tie_count_keeps_the_wrong_number_of_scores() {
    // The right threshold and tie count keep exactly k scores; a threshold one rank off or one tie too
    // many or too few does not (an extra score takes a slot a wanted one needs, or a wanted one is lost).
    let row = tied_row(600, 23);
    let values: Vec<u32> = row.iter().map(|v| ordered(*v)).collect();
    let real = values.iter().filter(|v| **v > 0).count();
    let kept = |threshold: u32, take: usize| {
        values.iter().filter(|v| **v > threshold && **v > 0).count()
            + take.min(
                values
                    .iter()
                    .filter(|v| **v == threshold && **v > 0)
                    .count(),
            )
    };
    for k in [5usize, 40, 300] {
        let (threshold, take) = kth_ordered(&values, k);
        assert_eq!(kept(threshold, take), k, "k {k}");
        assert_eq!(
            kept(threshold, take + 1),
            (k + 1).min(real).max(k),
            "k {k} one tie too many"
        );
        let (higher, higher_take) = kth_ordered(&values, k + 1);
        assert_eq!(
            kept(higher, higher_take),
            k + 1,
            "k {k} threshold one rank low"
        );
        let (lower, lower_take) = kth_ordered(&values, k - 1);
        assert_eq!(
            kept(lower, lower_take),
            k - 1,
            "k {k} threshold one rank high"
        );
    }
}

#[test]
fn ties_taken_from_the_highest_indices_are_not_the_reference() {
    // All scores equal: the k best are the k lowest indices.
    let row = vec![1.0f32; 50];
    let got = topk_radix(&row, 50, 4);
    assert_eq!(bits(&got), bits(&[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]));
    assert_ne!(
        bits(&got),
        bits(&[(46, 1.0), (47, 1.0), (48, 1.0), (49, 1.0)])
    );
}

#[test]
fn a_pass_that_ignores_the_prefix_is_caught() {
    // Counting every value in every pass (no prefix match) finds a wrong digit as soon as the higher
    // digits differ.
    let values: Vec<u32> = (0..300u32)
        .map(|i| (i % 5) << 24 | (i * 7919 % 251) << 8)
        .collect();
    let mut sorted = values.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let ignoring_prefix = |values: &[u32], rank: usize| {
        let (mut found, mut remaining) = (0u32, rank);
        for pass in 0..4u32 {
            let shift = 24 - 8 * pass;
            let mut bins = [0usize; 256];
            for value in values {
                bins[((value >> shift) & 255) as usize] += 1;
            }
            let (mut bin, mut above) = (255usize, 0usize);
            while bin > 0 && above + bins[bin] < remaining {
                above += bins[bin];
                bin -= 1;
            }
            found |= (bin as u32) << shift;
            remaining -= above;
        }
        found
    };
    assert_ne!(ignoring_prefix(&values, 100), sorted[99]);
    assert_eq!(kth_ordered(&values, 100).0, sorted[99]);
}

#[test]
fn the_top_k_launcher_refuses_what_the_kernel_cannot_take() {
    use gpu_nn::kernels::norm::{MAX_K, MAX_N, TopkSizes};
    assert!(TopkSizes::new(8, MAX_N, MAX_K).is_ok());
    assert!(TopkSizes::new(8, MAX_N + 1, 300).is_err());
    assert!(TopkSizes::new(8, 100, MAX_K + 1).is_err());
    assert!(TopkSizes::new(8, 0, 1).is_err());
    assert!(TopkSizes::new(8, 100, 0).is_err());
}
