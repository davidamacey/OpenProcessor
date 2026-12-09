//! Rung 2 of the parity ladder on the host for the `attn` area and the L2 row kernel (plan
//! section 7, card P3.1): each kernel's arithmetic as written (`gpu_nn::reference::attn`,
//! `emulate::l2norm`) against its f64 oracle, judged by the kernel's row of
//! `engine/kernels/tolerances.toml`, and then with a defect the kernel could plausibly carry,
//! which must miss its limit by at least [`gpu_parity::PLANTED_MARGIN`].
//! `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

mod common;

use common::{
    cmp16, cmp32, halves, measuring, passes, round16, round32, tolerance, values, wide, wide32,
};
use gpu_nn::reference::attn::{SdpaViews, add_rows, rope, sdpa_emulate, sdpa_oracle, set_rows};
use gpu_nn::reference::emulate;
use gpu_nn::reference::norm::l2norm;
use gpu_nn::shape::{Layout, RopeShape, RowsShape, SdpaShape};
use gpu_parity::{Agreement, PLANTED_MARGIN};
use half::f16;

/// Checks that a planted defect misses the row by the margin.
fn caught(kernel: &str, defect: &str, agreement: &Agreement) {
    if measuring() {
        eprintln!("{kernel}, planted {defect}: {agreement:?}");
        return;
    }
    let ratio = tolerance(kernel)
        .check_planted(agreement, defect, PLANTED_MARGIN)
        .unwrap_or_else(|error| panic!("{kernel}: {error}; {agreement:?}"));
    eprintln!("{kernel}, planted {defect}: {ratio:.1} times the limit");
}

const EPS: f32 = 1e-12;

#[test]
fn l2norm_as_written_passes_and_the_classic_defects_are_caught() {
    // Rows of 64, 300 (past the block) and 1,001 (odd), a mean away from zero.
    for (d, rows, seed) in [(64, 120, 61), (300, 30, 62), (1001, 12, 63)] {
        let x: Vec<f32> = values(d * rows, seed, -1.0, 1.0)
            .iter()
            .map(|v| v * 3.0 + 0.5)
            .collect();
        let h = halves(&x);
        let label = format!("{rows} rows of {d}");
        let want16 = round16(l2norm(&wide(&h), d, f64::from(EPS)).into_iter());
        passes(
            "norm_l2_f16",
            &label,
            &cmp16(&emulate::l2norm(&h, d, EPS), &want16),
        );
        let want32 = round32(l2norm(&wide32(&x), d, f64::from(EPS)).into_iter());
        passes(
            "norm_l2_f32",
            &label,
            &cmp32(&emulate::l2norm(&x, d, EPS), &want32),
        );
        if d == 64 {
            // The sum of absolute values instead of squares: an L1 norm.
            let l1 = |row: &[f32]| row.iter().map(|v| v.abs()).sum::<f32>();
            let wrong: Vec<f32> = x
                .chunks(d)
                .flat_map(|r| {
                    let n = l1(r);
                    r.iter().map(move |v| v / n)
                })
                .collect();
            caught("norm_l2_f32", "L1 norm", &cmp32(&wrong, &want32));
            caught("norm_l2_f16", "L1 norm", &cmp16(&halves(&wrong), &want16));
            // The square root forgotten: divides by the sum of squares.
            let unrooted: Vec<f32> = x
                .chunks(d)
                .flat_map(|r| {
                    let n = r.iter().map(|v| v * v).sum::<f32>();
                    r.iter().map(move |v| v / n)
                })
                .collect();
            caught("norm_l2_f32", "no square root", &cmp32(&unrooted, &want32));
        }
    }
}

/// Tables as the rotary embedding of PE-Core builds them in the half-split layout: one angle per
/// `(token, j)`, repeated in the two halves of the head.
fn tables(tokens: usize, head_dim: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let angles = values(tokens * half, seed, -6.0, 6.0);
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for t in 0..tokens {
        for _ in 0..2 {
            cos.extend((0..half).map(|j| f64::from(angles[t * half + j]).cos() as f32));
            sin.extend((0..half).map(|j| f64::from(angles[t * half + j]).sin() as f32));
        }
    }
    (cos, sin)
}

/// The rotation with the sign of the sine flipped, a plausible convention slip.
fn rope_wrong_sign(
    shape: &RopeShape,
    x: &[f32],
    layout: Layout,
    cos: &[f32],
    sin: &[f32],
) -> Vec<f32> {
    let flipped: Vec<f32> = sin.iter().map(|s| -s).collect();
    rope(shape, x, layout, cos, &flipped)
}

/// The rotation of interleaved pairs `(2j, 2j + 1)` with the half-split tables.
fn rope_interleaved(
    shape: &RopeShape,
    x: &[f32],
    layout: Layout,
    cos: &[f32],
    sin: &[f32],
) -> Vec<f32> {
    let RopeShape {
        batch,
        tokens,
        heads,
        head_dim,
    } = *shape;
    let mut out = Vec::new();
    for n in 0..batch {
        for t in 0..tokens {
            for h in 0..heads {
                let at = |c: usize| layout.at(n, t, h * head_dim + c);
                for c in 0..head_dim {
                    let (a, b) = (x[at(c & !1)], x[at(c | 1)]);
                    let rotated = if c % 2 == 0 { -b } else { a };
                    out.push(x[at(c)] * cos[t * head_dim + c] + rotated * sin[t * head_dim + c]);
                }
            }
        }
    }
    out
}

#[test]
fn rope_as_written_passes_and_the_classic_defects_are_caught() {
    // Queries and keys of a fused qkv buffer: 4 heads (2 query, 2 key) of 64 of 37 tokens, read
    // through the strides of a `3 * 128` channel row.
    let shape = RopeShape {
        batch: 2,
        tokens: 37,
        heads: 4,
        head_dim: 64,
    };
    let layout = Layout {
        pix: 384,
        img: 37 * 384,
    };
    let x = values(2 * 37 * 384, 71, -3.0, 3.0);
    let (cos, sin) = tables(37, 64, 72);
    let h = halves(&x);
    let hx: Vec<f32> = h.iter().map(|v| v.to_f32()).collect();
    let (hcos, hsin) = (wide32(&cos), wide32(&sin));
    let want16 = round16(rope(&shape, &wide(&h), layout, &hcos, &hsin).into_iter());
    passes(
        "attn_rope_f16",
        "2 images, 37 tokens, 4 heads of 64",
        &cmp16(&halves(&rope(&shape, &hx, layout, &cos, &sin)), &want16),
    );
    let want32 = round32(rope(&shape, &wide32(&x), layout, &hcos, &hsin).into_iter());
    passes(
        "attn_rope_f32",
        "2 images, 37 tokens, 4 heads of 64",
        &cmp32(&rope(&shape, &x, layout, &cos, &sin), &want32),
    );
    caught(
        "attn_rope_f32",
        "sine of the wrong sign",
        &cmp32(&rope_wrong_sign(&shape, &x, layout, &cos, &sin), &want32),
    );
    caught(
        "attn_rope_f32",
        "interleaved pairs",
        &cmp32(&rope_interleaved(&shape, &x, layout, &cos, &sin), &want32),
    );
    caught(
        "attn_rope_f16",
        "sine of the wrong sign",
        &cmp16(
            &halves(&rope_wrong_sign(&shape, &hx, layout, &cos, &sin)),
            &want16,
        ),
    );
}

/// The online recurrence with a defect: `which` selects what is wrong.
#[derive(Clone, Copy)]
enum Defect {
    NoScale,
    AccumulatorNotRescaled,
    SumNotRescaled,
}

fn sdpa_defective(shape: &SdpaShape, views: &SdpaViews<'_, f32>, defect: Defect) -> Vec<f32> {
    let SdpaShape {
        batch,
        lq,
        lk,
        heads,
        head_dim,
        scale,
        ..
    } = *shape;
    let mut out = Vec::new();
    for n in 0..batch {
        for qi in 0..lq {
            for h in 0..heads {
                let base = h * head_dim;
                let mut acc = vec![0.0f32; head_dim];
                let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
                for j in 0..lk {
                    let mut dot = 0.0f32;
                    for c in 0..head_dim {
                        dot += views.q.0[views.q.1.at(n, qi, base + c)]
                            * views.k.0[views.k.1.at(n, j, base + c)];
                    }
                    let score = if matches!(defect, Defect::NoScale) {
                        dot
                    } else {
                        dot * scale
                    };
                    let new_m = m.max(score);
                    let correction = (m - new_m).exp();
                    let weight = (score - new_m).exp();
                    l = if matches!(defect, Defect::SumNotRescaled) {
                        l + weight
                    } else {
                        l * correction + weight
                    };
                    for (c, slot) in acc.iter_mut().enumerate() {
                        let v = views.v.0[views.v.1.at(n, j, base + c)];
                        *slot = if matches!(defect, Defect::AccumulatorNotRescaled) {
                            *slot + weight * v
                        } else {
                            *slot * correction + weight * v
                        };
                    }
                    m = new_m;
                }
                out.extend(acc.iter().map(|a| a / l));
            }
        }
    }
    out
}

/// One attention case: `(batch, lq, lk, heads, head_dim)`, queries and keys and values read from
/// one fused buffer of `3 * heads * head_dim` channels when `fused`, else from three buffers.
struct SdpaCase {
    name: &'static str,
    dims: (usize, usize, usize, usize, usize),
    seed: u32,
}

fn sdpa_cases() -> [SdpaCase; 5] {
    [
        // The vision blocks of PE-Core in miniature: 16 heads of 64 over a few hundred tokens.
        SdpaCase {
            name: "self attention 2 images, 41 queries over 41 keys, 3 heads of 64",
            dims: (2, 41, 41, 3, 64),
            seed: 81,
        },
        // The pooling head: one query over a grid of tokens, wider heads.
        SdpaCase {
            name: "pooling head, 1 query over 257 keys, 2 heads of 128",
            dims: (2, 1, 257, 2, 128),
            seed: 82,
        },
        SdpaCase {
            name: "a head of 32 over an odd 53",
            dims: (1, 7, 53, 2, 32),
            seed: 83,
        },
        // The plate reader (card P3.2): heads of 56 (lanes 24 to 31 hold one channel fewer) and
        // of 28 (lanes 28 to 31 hold none); the token reducer reads 512 keys with 10 queries.
        SdpaCase {
            name: "plate reader blocks, 2 heads of 56 over 64 tokens",
            dims: (2, 64, 64, 2, 56),
            seed: 84,
        },
        SdpaCase {
            name: "token reducer, 10 queries over 512 keys, 4 heads of 28",
            dims: (2, 10, 512, 4, 28),
            seed: 85,
        },
    ]
}

#[test]
fn sdpa_as_written_passes_and_the_classic_defects_are_caught() {
    let cases = sdpa_cases();
    for (index, case) in cases.iter().enumerate() {
        let (batch, lq, lk, heads, head_dim) = case.dims;
        let c = heads * head_dim;
        let shape = SdpaShape {
            batch,
            lq,
            lk,
            heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            causal: false,
        };
        // The queries and the keys and values sit in two fused buffers, so the views are strided.
        let q = values(batch * lq * c, case.seed, -1.5, 1.5);
        let kv = values(batch * lk * 2 * c, case.seed + 10, -1.5, 1.5);
        let (q_layout, kv_layout) = (
            Layout::dense(lq, 1, c),
            Layout {
                pix: 2 * c,
                img: lk * 2 * c,
            },
        );
        let q32 = (&q[..], q_layout);
        let (k32, v32) = ((&kv[..], kv_layout), (&kv[c..], kv_layout));
        let views = SdpaViews {
            q: q32,
            k: k32,
            v: v32,
        };
        let hq = halves(&q);
        let hkv = halves(&kv);
        let hviews = SdpaViews {
            q: (&hq[..], q_layout),
            k: (&hkv[..], kv_layout),
            v: (&hkv[c..], kv_layout),
        };
        let (wq, wkv): (Vec<f64>, Vec<f64>) = (wide(&hq), wide(&hkv));
        let oracle16 = sdpa_oracle(
            &shape,
            &SdpaViews {
                q: (&wq[..], q_layout),
                k: (&wkv[..], kv_layout),
                v: (&wkv[c..], kv_layout),
            },
        );
        let want16 = round16(oracle16.into_iter());
        passes(
            "attn_sdpa_f16",
            case.name,
            &cmp16(&sdpa_emulate(&shape, &hviews), &want16),
        );
        let (q64, kv64) = (wide32(&q), wide32(&kv));
        let oracle32 = sdpa_oracle(
            &shape,
            &SdpaViews {
                q: (&q64[..], q_layout),
                k: (&kv64[..], kv_layout),
                v: (&kv64[c..], kv_layout),
            },
        );
        let want32 = round32(oracle32.into_iter());
        passes(
            "attn_sdpa_f32",
            case.name,
            &cmp32(&sdpa_emulate(&shape, &views), &want32),
        );
        if index == 0 {
            for (defect, what) in [
                (Defect::NoScale, "scale forgotten"),
                (
                    Defect::AccumulatorNotRescaled,
                    "accumulator not rescaled on a new maximum",
                ),
                (
                    Defect::SumNotRescaled,
                    "running sum not rescaled on a new maximum",
                ),
            ] {
                let wrong = sdpa_defective(&shape, &views, defect);
                caught("attn_sdpa_f32", what, &cmp32(&wrong, &want32));
                caught("attn_sdpa_f16", what, &cmp16(&halves(&wrong), &want16));
            }
        }
    }
}

/// `rows` tokens of `c` channels per image in reverse token order.
fn reversed(x: &[f32], batch: usize, rows: usize, c: usize) -> Vec<f32> {
    (0..batch)
        .flat_map(|n| (0..rows).rev().map(move |t| (n, t)))
        .flat_map(|(n, t)| x[(n * rows + t) * c..(n * rows + t + 1) * c].to_vec())
        .collect()
}

#[test]
fn causal_sdpa_as_written_passes_and_the_missing_or_reversed_mask_is_caught() {
    // The text tower of PE-Core in miniature: self-attention of 2 images, 19 tokens, 3 heads of 64.
    let (batch, t, heads, head_dim) = (2, 19, 3, 64);
    let c = heads * head_dim;
    let shape = SdpaShape {
        batch,
        lq: t,
        lk: t,
        heads,
        head_dim,
        scale: (head_dim as f32).powf(-0.5),
        causal: true,
    };
    let (q, k, v) = (
        values(batch * t * c, 101, -1.5, 1.5),
        values(batch * t * c, 102, -1.5, 1.5),
        values(batch * t * c, 103, -1.5, 1.5),
    );
    let layout = Layout::dense(t, 1, c);
    let views = SdpaViews {
        q: (&q[..], layout),
        k: (&k[..], layout),
        v: (&v[..], layout),
    };
    let (wq, wk, wv) = (wide32(&q), wide32(&k), wide32(&v));
    let want = round32(
        sdpa_oracle(
            &shape,
            &SdpaViews {
                q: (&wq[..], layout),
                k: (&wk[..], layout),
                v: (&wv[..], layout),
            },
        )
        .into_iter(),
    );
    passes(
        "attn_sdpa_f32",
        "causal, 2 images of 19 tokens, 3 heads of 64",
        &cmp32(&sdpa_emulate(&shape, &views), &want),
    );
    // Query 0 sees only key 0, so its output is the value of token 0.
    let first = &sdpa_emulate(&shape, &views)[..c];
    assert_eq!(first, &v[..c], "the first query attends to itself alone");
    // The mask forgotten.
    let open = sdpa_emulate(
        &SdpaShape {
            causal: false,
            ..shape
        },
        &views,
    );
    caught(
        "attn_sdpa_f32",
        "causal mask forgotten",
        &cmp32(&open, &want),
    );
    // The mask the other way: query i sees the keys i.. (the sequence reversed under a causal
    // mask, reversed back).
    let (rq, rk, rv) = (
        reversed(&q, batch, t, c),
        reversed(&k, batch, t, c),
        reversed(&v, batch, t, c),
    );
    let flipped = sdpa_emulate(
        &shape,
        &SdpaViews {
            q: (&rq[..], layout),
            k: (&rk[..], layout),
            v: (&rv[..], layout),
        },
    );
    caught(
        "attn_sdpa_f32",
        "mask on the wrong side",
        &cmp32(&reversed(&flipped, batch, t, c), &want),
    );
}

#[test]
fn row_tables_are_exact_and_an_offset_row_is_caught() {
    let shape = RowsShape {
        batch: 2,
        rows: 5,
        c: 37,
    };
    // Images of 9 tokens: the first 5 rows are the table's.
    let layout = Layout {
        pix: 37,
        img: 9 * 37,
    };
    let x = values(2 * 9 * 37, 91, -4.0, 4.0);
    let table = values(5 * 37, 92, -2.0, 2.0);
    let (hx, ht) = (halves(&x), halves(&table));
    let sum16 = |a: &[f16], t: &[f16]| -> Vec<f64> {
        (0..2)
            .flat_map(|n| (0..5).flat_map(move |r| (0..37).map(move |c| (n, r, c))))
            .map(|(n, r, c)| f64::from(a[layout.at(n, r, c)]) + f64::from(t[r * 37 + c]))
            .collect()
    };
    let want16 = round16(sum16(&hx, &ht).into_iter());
    passes(
        "attn_addrows_f16",
        "2 images, 5 rows of 37",
        &cmp16(&add_rows(&shape, &hx, layout, &ht), &want16),
    );
    let want32 = round32(
        (0..2)
            .flat_map(|n| (0..5).flat_map(move |r| (0..37).map(move |c| (n, r, c))))
            .map(|(n, r, c)| f64::from(x[layout.at(n, r, c)]) + f64::from(table[r * 37 + c])),
    );
    passes(
        "attn_addrows_f32",
        "2 images, 5 rows of 37",
        &cmp32(&add_rows(&shape, &x, layout, &table), &want32),
    );
    // The table shifted by one row.
    let shifted: Vec<f32> = (0..2)
        .flat_map(|n| (0..5).flat_map(move |r| (0..37).map(move |c| (n, r, c))))
        .map(|(n, r, c)| x[layout.at(n, r, c)] + table[((r + 1) % 5) * 37 + c])
        .collect();
    caught(
        "attn_addrows_f32",
        "table shifted by one row",
        &cmp32(&shifted, &want32),
    );
    let want_set16 = round16((0..2).flat_map(|_| ht.iter().map(|v| f64::from(*v))));
    passes(
        "attn_setrows_f16",
        "2 images, 5 rows of 37",
        &cmp16(&set_rows(&shape, &ht), &want_set16),
    );
    let want_set32 = round32((0..2).flat_map(|_| table.iter().map(|v| f64::from(*v))));
    passes(
        "attn_setrows_f32",
        "2 images, 5 rows of 37",
        &cmp32(&set_rows(&shape, &table), &want_set32),
    );
    let mut flipped = set_rows(&shape, &table);
    flipped.rotate_left(37);
    caught(
        "attn_setrows_f32",
        "rows rotated by one",
        &cmp32(&flipped, &want_set32),
    );
}
