use super::*;

fn solid(rgb: [u8; 3], pixels: usize) -> Vec<u8> {
    rgb.repeat(pixels)
}

fn index(name: &str) -> usize {
    NAMES.iter().position(|n| *n == name).expect("a colour")
}

/// The counts of a `w x h` solid patch: every pixel of the whole picture and of its centre box in
/// `class`.
fn solid_counts(rgb: [u8; 3], w: u32, h: u32, class: usize) -> [[i64; CLASSES]; 2] {
    let counts = host_counts(&solid(rgb, (w * h) as usize), w, h);
    let (x0, x1, y0, y1) = centre_box(w, h);
    let mut want = [[0_i64; CLASSES]; 2];
    want[0][class] = i64::from(w * h);
    want[1][class] = i64::from((x1 - x0) * (y1 - y0));
    assert_eq!(counts, want);
    counts
}

#[test]
fn the_table_has_one_entry_per_cell_and_every_class_owns_a_cell() {
    let table = class_table();
    assert_eq!(table.len(), TABLE_ENTRIES);
    assert!(table.iter().all(|c| usize::from(*c) < CLASSES));
    for class in 0..CLASSES {
        assert!(
            table.iter().any(|c| usize::from(*c) == class),
            "class {class} owns no cell"
        );
    }
}

#[test]
fn solid_patches_count_all_their_pixels_into_one_colour() {
    for (rgb, name) in [
        ([255, 0, 0], "red"),
        ([0, 0, 0], "black"),
        ([255, 255, 255], "white"),
        ([30, 144, 255], "blue"),
        ([0, 128, 0], "green"),
        ([255, 255, 0], "yellow"),
        ([255, 105, 180], "pink"),
        ([139, 69, 19], "brown"),
        ([240, 240, 245], "white"),
        ([0, 0, 128], "blue"),
        ([0, 0, 255], "blue"),
        ([0, 0, 205], "blue"),
        ([138, 43, 226], "purple"),
        ([75, 0, 130], "purple"),
        ([128, 128, 0], "green"),
    ] {
        solid_counts(rgb, 10, 10, index(name));
    }
}

#[test]
fn skin_and_beige_are_unnamed_and_count_toward_no_colour() {
    for rgb in [[0xe0, 0xac, 0x8c], [0xf5, 0xf5, 0xdc]] {
        let counts = solid_counts(rgb, 10, 10, usize::from(UNNAMED));
        assert!(counts[0][..COUNT].iter().all(|n| *n == 0), "{rgb:?}");
    }
}

#[test]
fn a_mixed_picture_counts_each_class_in_both_rows_and_a_partial_pixel_is_left_out() {
    // 5 x 5: the centre box is x 1..4, y 1..4; red on the first row, blue on the rest
    let mut rgb = solid([255, 0, 0], 5);
    rgb.extend(solid([30, 144, 255], 20));
    rgb.extend([9, 9]);
    let counts = host_counts(&rgb, 5, 5);
    assert_eq!(counts[0][index("red")], 5);
    assert_eq!(counts[0][index("blue")], 20);
    assert_eq!(counts[1][index("red")], 0);
    assert_eq!(counts[1][index("blue")], 9);
    assert_eq!(counts[0].iter().sum::<i64>(), 25);
}

#[test]
fn the_centre_box_is_the_middle_sixty_percent_rounded_half_to_even() {
    // the same box as Python's round(0.2 * side) and round(0.8 * side)
    for side in 1_u32..2000 {
        let lo = (0.2 * f64::from(side)).round_ties_even() as u32;
        let hi = (0.8 * f64::from(side)).round_ties_even() as u32;
        assert_eq!(centre_box(side, side), (lo, hi, lo, hi), "side {side}");
    }
    assert_eq!(centre_box(10, 5), (2, 8, 1, 4));
    assert_eq!(centre_box(1, 1), (0, 1, 0, 1));
}

#[test]
fn the_names_are_unique_and_in_the_stored_order() {
    let mut sorted = NAMES.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), COUNT);
    assert_eq!(NAMES[0], "black");
    assert_eq!(NAMES[COUNT - 1], "brown");
    assert_eq!(usize::from(UNNAMED), COUNT);
    assert_eq!(CLASSES, COUNT + 1);
}
