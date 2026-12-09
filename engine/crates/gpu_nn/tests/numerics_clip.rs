//! Rung 2 of the parity ladder on the host for the `clip` area (plan section 7, card P4.4): each
//! kernel's arithmetic as written (`gpu_nn::reference::clip` at `f32`) against its f64 oracle,
//! judged by the kernel's row of `engine/kernels/tolerances.toml`, and then with a defect the
//! kernel could plausibly carry, which must miss its limit by at least [`PLANTED_MARGIN`].
//! `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp32, measuring, passes, round32, tolerance, values, wide32};
use gpu_nn::reference::clip::{eot_position, eot_rows, gather, scale_channels};
use gpu_nn::shape::{EotShape, GatherShape, Layout, MapShape};
use gpu_parity::{Agreement, PLANTED_MARGIN};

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

#[test]
fn the_gate_product_is_exact_and_a_gate_on_the_wrong_axis_is_caught() {
    // 2 images of a 7 x 9 map (63 pixels, odd) of 40 channels; the map is a channel range of a
    // wider buffer (strided view), the gate a one-row buffer of its own.
    let shape = MapShape {
        batch: 2,
        h: 7,
        w: 9,
        c: 40,
    };
    let (pix, img) = (48, 63 * 48);
    let layout = Layout { pix, img };
    let x = values(2 * img, 201, -3.0, 3.0);
    let gate = values(2 * 40, 202, 0.0, 1.0);
    let gate_layout = Layout::dense(1, 1, 40);
    let (wx, wg) = (wide32(&x), wide32(&gate));
    let want = round32(scale_channels(&shape, (&wx, layout), (&wg, gate_layout)).into_iter());
    passes(
        "clip_scale_f32",
        "2 x 7 x 9 x 40, strided",
        &cmp32(
            &scale_channels(&shape, (&x, layout), (&gate, gate_layout)),
            &want,
        ),
    );
    // The gate indexed by pixel instead of channel.
    let by_pixel: Vec<f32> = (0..2)
        .flat_map(|n| (0..63).flat_map(move |p| (0..40).map(move |c| (n, p, c))))
        .map(|(n, p, c)| x[layout.at(n, p, c)] * gate[n * 40 + p % 40])
        .collect();
    caught(
        "clip_scale_f32",
        "gate indexed by pixel",
        &cmp32(&by_pixel, &want),
    );
    // Every image scaled by the first image's gate.
    let one_gate: Vec<f32> = (0..2)
        .flat_map(|n| (0..63).flat_map(move |p| (0..40).map(move |c| (n, p, c))))
        .map(|(n, p, c)| x[layout.at(n, p, c)] * gate[c])
        .collect();
    caught(
        "clip_scale_f32",
        "first image's gate for all",
        &cmp32(&one_gate, &want),
    );
    // 1 - gate: the sigmoid's complement.
    let complement: Vec<f32> = (0..2)
        .flat_map(|n| (0..63).flat_map(move |p| (0..40).map(move |c| (n, p, c))))
        .map(|(n, p, c)| x[layout.at(n, p, c)] * (1.0 - gate[n * 40 + c]))
        .collect();
    caught(
        "clip_scale_f32",
        "gate complemented",
        &cmp32(&complement, &want),
    );
}

#[test]
fn the_gather_is_exact_and_an_off_by_one_row_or_an_unguarded_id_is_caught() {
    let shape = GatherShape {
        batch: 2,
        tokens: 9,
        width: 24,
        vocab: 50,
    };
    let table = values(50 * 24, 211, -2.0, 2.0);
    let ids: Vec<i32> = (0..18).map(|i| (i * 7 + 3) % 50).collect();
    let wide_table = wide32(&table);
    let want = round32(gather(&shape, &ids, &wide_table).into_iter());
    passes(
        "clip_gather_f32",
        "2 rows of 9 ids",
        &cmp32(&gather(&shape, &ids, &table), &want),
    );
    let shifted: Vec<i32> = ids.iter().map(|id| (id + 1) % 50).collect();
    caught(
        "clip_gather_f32",
        "the next row",
        &cmp32(&gather(&shape, &shifted, &table), &want),
    );
    // The position of the id instead of its value.
    let by_position: Vec<i32> = (0..18).collect();
    caught(
        "clip_gather_f32",
        "the row of the position",
        &cmp32(&gather(&shape, &by_position, &table), &want),
    );
}

#[test]
fn an_id_outside_the_vocabulary_gathers_zeros_never_a_read_past_the_table() {
    let shape = GatherShape {
        batch: 1,
        tokens: 3,
        width: 2,
        vocab: 4,
    };
    let table = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(
        gather(&shape, &[3, -1, 4], &table),
        [7.0, 8.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn the_end_of_text_row_is_the_first_largest_id_and_other_choices_are_caught() {
    let shape = EotShape {
        batch: 3,
        tokens: 11,
        c: 40,
    };
    let layout = Layout {
        pix: 48,
        img: 11 * 48,
    };
    let x = values(3 * layout.img, 221, -2.0, 2.0);
    // The end-of-text id (49) twice in the first row: the first one is pooled. The second row
    // has it last, the third in the middle.
    let mut ids = vec![0i32; 33];
    for (i, id) in ids.iter_mut().enumerate() {
        *id = (i as i32 * 5 + 1) % 40;
    }
    ids[4] = 49;
    ids[8] = 49;
    ids[11 + 10] = 49;
    ids[22 + 6] = 49;
    assert_eq!(
        [
            eot_position(&ids[..11]),
            eot_position(&ids[11..22]),
            eot_position(&ids[22..])
        ],
        [4, 10, 6]
    );
    let wx = wide32(&x);
    let want = round32(eot_rows(&shape, &ids, &wx, layout).into_iter());
    passes(
        "clip_eot_f32",
        "3 rows of 11 ids, a tie",
        &cmp32(&eot_rows(&shape, &ids, &x, layout), &want),
    );
    let pool = |at: &dyn Fn(usize) -> usize| -> Vec<f32> {
        (0..3)
            .flat_map(|n| (0..40).map(move |c| (n, c)))
            .map(|(n, c)| x[layout.at(n, at(n), c)])
            .collect()
    };
    caught(
        "clip_eot_f32",
        "the last token",
        &cmp32(&pool(&|_| 10), &want),
    );
    caught(
        "clip_eot_f32",
        "the first token",
        &cmp32(&pool(&|_| 0), &want),
    );
    // The last of the equal maxima instead of the first.
    caught(
        "clip_eot_f32",
        "last of the tied maxima",
        &cmp32(&pool(&|n| [8, 10, 6][n]), &want),
    );
}
