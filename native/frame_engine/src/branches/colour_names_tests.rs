use super::*;

fn solid(rgb: [u8; 3], pixels: usize) -> Vec<u8> {
    rgb.repeat(pixels)
}

fn index(name: &str) -> usize {
    NAMES.iter().position(|n| *n == name).expect("a colour")
}

#[test]
fn the_table_has_one_entry_per_cell_and_only_known_colours() {
    let table = class_table();
    assert_eq!(table.len(), TABLE_ENTRIES);
    assert!(table.iter().all(|c| usize::from(*c) < COUNT));
    for (colour, name) in NAMES.iter().enumerate() {
        assert!(
            table.iter().any(|c| usize::from(*c) == colour),
            "{name} owns no cell"
        );
    }
}

#[test]
fn every_prototype_is_its_own_colour() {
    for (colour, list) in PROTOTYPES.iter().enumerate() {
        for p in *list {
            let px = [(p >> 16) as u8, (p >> 8) as u8, *p as u8];
            assert_eq!(
                usize::from(class_table()[cell(&px)]),
                colour,
                "{p:06x} of {}",
                NAMES[colour]
            );
        }
    }
}

#[test]
fn solid_patches_count_all_their_pixels_into_one_colour() {
    for (rgb, name) in [
        ([255, 0, 0], "red"),
        ([0, 0, 0], "black"),
        ([255, 255, 255], "white"),
        ([0, 0, 255], "blue"),
        ([0, 128, 0], "green"),
        ([255, 255, 0], "yellow"),
        ([255, 192, 203], "pink"),
        ([139, 69, 19], "brown"),
    ] {
        let counts = host_counts(&solid(rgb, 100));
        let mut want = [0_i64; COUNT];
        want[index(name)] = 100;
        assert_eq!(counts, want, "{name}");
    }
}

#[test]
fn a_mixed_picture_counts_each_colour_and_a_partial_pixel_is_left_out() {
    let mut rgb = solid([255, 0, 0], 3);
    rgb.extend(solid([0, 0, 255], 2));
    rgb.extend([9, 9]);
    let counts = host_counts(&rgb);
    assert_eq!(counts[index("red")], 3);
    assert_eq!(counts[index("blue")], 2);
    assert_eq!(counts.iter().sum::<i64>(), 5);
}

#[test]
fn the_names_are_unique_and_in_the_stored_order() {
    let mut sorted = NAMES.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), COUNT);
    assert_eq!(NAMES[0], "black");
    assert_eq!(NAMES[COUNT - 1], "brown");
}
