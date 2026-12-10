//! The oracle of the row-compaction kernel (`norm_rows_above_f32`): at or above the floor, NaN
//! never, only the key column counts.

use gpu_nn::reference::select::rows_above;

#[test]
fn a_row_at_the_floor_is_kept_and_a_nan_key_is_not() {
    // Rows of 3 with the key in column 1.
    let src = [
        0.0,
        0.49,
        9.0, //
        0.0,
        0.5,
        9.0, //
        0.0,
        f32::NAN,
        9.0, //
        0.0,
        0.51,
        9.0, //
        0.0,
        f32::INFINITY,
        9.0, //
        0.0,
        f32::NEG_INFINITY,
        9.0,
    ];
    assert_eq!(rows_above(&src, 3, 1, 0.5), [1, 3, 4]);
}

#[test]
fn only_the_key_column_decides() {
    let src = [9.0, 0.0, 0.0, 0.0, 9.0, 0.0];
    assert_eq!(rows_above(&src, 3, 0, 0.5), [0]);
    assert_eq!(rows_above(&src, 3, 1, 0.5), [1]);
    assert_eq!(rows_above(&src, 3, 2, 0.5), Vec::<usize>::new());
    assert_eq!(rows_above(&src, 3, 2, 0.0), [0, 1]);
}

#[test]
fn a_floor_of_negative_infinity_keeps_every_row_but_a_nan_one() {
    let src = [f32::NEG_INFINITY, 1.0, f32::NAN, -1e30];
    assert_eq!(rows_above(&src, 1, 0, f32::NEG_INFINITY), [0, 1, 3]);
}
