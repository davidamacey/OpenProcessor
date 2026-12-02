//! Text layout with the real fonts: wrapping by shaped width, shrinking to the minimum size, the ellipsis, forced
//! breaks, and the glyph check.

use std::path::PathBuf;

use op_print::document::Font;
use op_print::pdf::text::{FontFiles, Laid, Typeface, fit};

fn fonts() -> FontFiles {
    FontFiles::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/fonts"))
        .expect("the vendored fonts")
}

fn with_sans<T>(body: impl FnOnce(&Typeface<'_>) -> T) -> T {
    let files = fonts();
    let faces = files.typefaces().expect("fonts open");
    body(faces.get(Font::Sans))
}

fn widest(face: &Typeface<'_>, laid: &Laid) -> f32 {
    laid.lines
        .iter()
        .map(|line| face.width_pt(line, laid.size_pt))
        .fold(0.0, f32::max)
}

#[test]
fn a_short_text_stays_on_one_line_at_the_asked_size() {
    with_sans(|face| {
        let laid = fit(face, "Alfama, June 14", 200.0, 20.0, 11.0, 8.0);
        assert_eq!(laid.lines, vec!["Alfama, June 14".to_owned()]);
        assert_eq!((laid.size_pt, laid.cut), (11.0, None));
    });
}

#[test]
fn a_longer_text_wraps_inside_the_width() {
    with_sans(|face| {
        let text = "Fern and Ola walked the Alfama hills to the Sao Jorge castle, then took tram 28 down to the river.";
        let laid = fit(face, text, 180.0, 200.0, 11.0, 8.0);
        assert!(laid.lines.len() > 1, "{:?}", laid.lines);
        assert_eq!(laid.size_pt, 11.0);
        assert!(widest(face, &laid) <= 180.0, "{}", widest(face, &laid));
        assert_eq!(laid.lines.join(" "), text, "wrapping loses no word");
    });
}

#[test]
fn a_text_that_does_not_fit_is_set_smaller_but_not_below_the_minimum() {
    with_sans(|face| {
        let text = "word ".repeat(40);
        // At 14 pt this needs more lines than a 60 pt high box holds; at 9 pt it fits.
        let laid = fit(face, text.trim(), 200.0, 60.0, 14.0, 8.0);
        assert!(
            laid.size_pt < 14.0 && laid.size_pt >= 8.0,
            "{}",
            laid.size_pt
        );
        assert_eq!(laid.cut, None);
        assert!(widest(face, &laid) <= 200.0);
        let again = fit(face, text.trim(), 200.0, 60.0, laid.size_pt, laid.size_pt);
        assert_eq!(
            again.lines, laid.lines,
            "the chosen size is a size that fits"
        );
    });
}

#[test]
fn the_largest_fitting_size_is_chosen() {
    with_sans(|face| {
        let text = "word ".repeat(40);
        let laid = fit(face, text.trim(), 200.0, 60.0, 14.0, 8.0);
        let slightly_larger = fit(
            face,
            text.trim(),
            200.0,
            60.0,
            laid.size_pt + 0.25,
            laid.size_pt + 0.25,
        );
        assert!(
            slightly_larger.cut.is_some(),
            "a quarter point more must not fit"
        );
    });
}

#[test]
fn a_text_that_still_does_not_fit_at_the_minimum_is_cut_with_an_ellipsis() {
    with_sans(|face| {
        let text = "A caption that is much too long for a box of this size. ".repeat(12);
        let laid = fit(face, text.trim(), 100.0, 30.0, 14.0, 8.0);
        assert_eq!(laid.size_pt, 8.0);
        let (kept, total) = laid.cut.expect("cut");
        assert!(0 < kept && kept < total, "{kept} of {total}");
        assert!(
            laid.lines
                .last()
                .is_some_and(|line| line.ends_with('\u{2026}'))
        );
        assert!(widest(face, &laid) <= 100.0);
        // 8 pt: one line takes about 1.36 em, each further 1.25 em: 30 pt holds 2 lines.
        assert!(laid.lines.len() <= 2, "{:?}", laid.lines);
    });
}

#[test]
fn a_word_wider_than_the_box_is_broken_not_left_to_overflow() {
    with_sans(|face| {
        let laid = fit(face, &"W".repeat(60), 50.0, 400.0, 12.0, 8.0);
        assert!(laid.lines.len() > 1);
        assert!(widest(face, &laid) <= 50.0);
        assert_eq!(laid.lines.concat(), "W".repeat(60));
    });
}

#[test]
fn a_newline_starts_a_new_line() {
    with_sans(|face| {
        let laid = fit(face, "one\ntwo\n\nfour", 200.0, 200.0, 11.0, 8.0);
        assert_eq!(laid.lines, vec!["one", "two", "", "four"]);
    });
}

#[test]
fn width_is_linear_in_the_size() {
    with_sans(|face| {
        let ten = face.width_pt("Łódź São Paulo", 10.0);
        assert!(ten > 0.0);
        assert!((face.width_pt("Łódź São Paulo", 20.0) - 2.0 * ten).abs() < 0.01);
    });
}

#[test]
fn characters_the_font_has_no_glyph_for_are_split_off_once_each() {
    with_sans(|face| {
        let (printable, missing) = face.split_unprintable("Zoë 日本 and 日 São");
        assert_eq!(printable, "Zoë  and  São");
        assert_eq!(missing, "日本");
    });
}

#[test]
fn a_font_folder_without_the_files_is_refused_by_name() {
    let folder = tempfile::tempdir().expect("a folder");
    let err = FontFiles::load(folder.path()).err().expect("refused");
    assert_eq!(err.file_name(), Some("NotoSans-Regular.ttf"));
}
