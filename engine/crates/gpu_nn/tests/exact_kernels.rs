//! The bit-exact kernels (layout, im2col, arg-max, top-k) against algorithms that share nothing
//! with the oracle's: a transposition checked element by element, a convolution done directly,
//! and a selection by repeated removal. They also show that the judge rejects the defects these
//! kernels plausibly carry (a padding off by one, a tie broken to the higher index).

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a malformed shape must fail the test"
)]

use gpu_nn::reference::elementwise::{im2col, nchw_to_nhwc, nhwc_to_nchw};
use gpu_nn::reference::select::{NONE, argmax, topk};
use gpu_nn::shape::Im2colShape;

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
