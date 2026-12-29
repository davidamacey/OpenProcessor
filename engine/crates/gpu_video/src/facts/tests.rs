//! The orientation of a matrix and of a pose, held to where the corners of a picture go.

use super::*;

/// `degrees` clockwise with y down, then left and right swapped: what FFmpeg's
/// `av_display_rotation_set` and `av_display_matrix_flip` write.
fn matrix(degrees: f64, mirrored: bool) -> Matrix {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let fixed = |v: f64| (v * 65_536.0).round() as i32;
    let side = if mirrored { -1.0 } else { 1.0 };
    Matrix {
        a: fixed(cos * side),
        b: fixed(sin),
        c: fixed(-sin * side),
        d: fixed(cos),
        ..Matrix::default()
    }
}

fn of(matrix: &Matrix) -> Option<(i32, bool)> {
    Orientation::of_matrices(matrix, &Matrix::default()).map(|o| (o.rotation_deg, o.mirrored))
}

fn pose(yaw: f64, pitch: f64, roll: f64) -> Option<(i32, bool)> {
    let pose = Pose {
        kind: 0,
        yaw,
        pitch,
        roll,
    };
    Orientation::of_pose(pose).map(|o| (o.rotation_deg, o.mirrored))
}

#[test]
fn the_quarter_turns_are_read_with_and_without_a_mirroring() {
    for degrees in [0, 90, 180, 270] {
        for mirrored in [false, true] {
            let m = matrix(f64::from(degrees), mirrored);
            assert_eq!(of(&m), Some((degrees, mirrored)), "{m:?}");
        }
    }
}

#[test]
fn a_turn_of_90_takes_the_right_of_the_picture_to_the_bottom() {
    // p' = a p + c q, q' = b p + d q: the point (1, 0) goes to (0, 1), and y grows down
    let m = matrix(90.0, false);
    assert_eq!((m.a, m.b, m.c, m.d), (0, 65_536, -65_536, 0));
    assert_eq!(of(&m), Some((90, false)));
}

#[test]
fn an_angle_between_the_quarters_is_no_orientation() {
    for degrees in [1.0, 45.0, 89.0, 181.5, 300.0] {
        assert_eq!(of(&matrix(degrees, false)), None, "{degrees}");
        assert_eq!(of(&matrix(degrees, true)), None, "{degrees} mirrored");
    }
    assert_eq!(of(&matrix(90.1, false)), Some((90, false)), "a rounding");
}

#[test]
fn a_matrix_that_is_no_turn_is_no_orientation() {
    let sheared = Matrix {
        b: 30_000,
        ..Matrix::default()
    };
    let flat = Matrix {
        d: 0,
        ..Matrix::default()
    };
    let perspective = Matrix {
        u: 1 << 20,
        ..Matrix::default()
    };
    for m in [sheared, flat, perspective] {
        assert_eq!(of(&m), None, "{m:?}");
    }
}

#[test]
fn a_matrix_left_out_turns_nothing_and_scale_and_place_are_not_looked_at() {
    let zeros = Matrix {
        a: 0,
        d: 0,
        ..Matrix::default()
    };
    assert_eq!(of(&zeros), Some((0, false)));
    let placed = Matrix {
        a: 2 * 65_536,
        d: 3 * 65_536,
        x: 40 * 65_536,
        ..Matrix::default()
    };
    assert_eq!(of(&placed), Some((0, false)));
}

#[test]
fn the_movies_matrix_comes_after_the_tracks() {
    let both = |track: &Matrix, movie: &Matrix| {
        Orientation::of_matrices(track, movie).map(|o| (o.rotation_deg, o.mirrored))
    };
    let (quarter, mirror) = (matrix(90.0, false), matrix(0.0, true));
    assert_eq!(both(&quarter, &quarter), Some((180, false)));
    assert_eq!(both(&quarter, &mirror), Some((90, true)));
    // mirrored first and turned after is a turn the other way, mirrored
    assert_eq!(both(&mirror, &quarter), Some((270, true)));
}

#[test]
fn a_pose_rolls_counter_clockwise_and_mirrors_before_it_rolls() {
    assert_eq!(pose(0.0, 0.0, 0.0), Some((0, false)));
    assert_eq!(pose(0.0, 0.0, -90.0), Some((90, false)));
    assert_eq!(pose(0.0, 0.0, 90.0), Some((270, false)));
    assert_eq!(pose(0.0, 0.0, 180.0), Some((180, false)));
    assert_eq!(pose(180.0, 0.0, 0.0), Some((0, true)));
    assert_eq!(pose(-180.0, 0.0, 90.0), Some((90, true)));
    assert_eq!(pose(180.0, 0.0, -90.0), Some((270, true)));
}

#[test]
fn a_pose_no_turn_can_show_is_no_orientation() {
    for (yaw, pitch, roll) in [
        (0.0, 0.0, 30.0),
        (90.0, 0.0, 0.0),
        (0.0, 45.0, 0.0),
        (0.0, 0.0, f64::NAN),
    ] {
        assert_eq!(pose(yaw, pitch, roll), None, "{yaw} {pitch} {roll}");
    }
    let sphere = Pose {
        kind: 1,
        yaw: 30.0,
        ..Pose::default()
    };
    assert_eq!(Orientation::of_pose(sphere), Some(Orientation::default()));
}

#[test]
fn a_file_that_breaks_off_holds_the_frames_before_the_first_it_lacks() {
    // decode order I P B B: the P frame is there, the first B frame is not
    let listed = [(0, 40), (120, 160), (40, 80), (80, 120)];
    let whole = ClipFacts::of_listed(None, &listed, 4);
    assert_eq!(
        (whole.frames.as_slice(), whole.end_us, whole.missing_us),
        (&[0, 120, 40, 80][..], 160, None)
    );
    let cut = ClipFacts::of_listed(None, &listed, 2);
    assert_eq!(
        (cut.frames.as_slice(), cut.end_us, cut.missing_us),
        (&[0][..], 160, Some(40))
    );
}

#[test]
fn a_frame_before_the_start_is_not_shown_and_the_last_one_always_lasts() {
    let facts = ClipFacts::of_listed(None, &[(-40, 0), (0, 0)], 2);
    assert_eq!((facts.frames.as_slice(), facts.end_us), (&[0][..], 1));
}

#[test]
fn damaged_element_headers_are_errors() {
    for bytes in [&[][..], &[0x00], &[0x40], &[0x1A, 0x45]] {
        assert!(number(&mut &*bytes).is_err(), "{bytes:?}");
    }
    assert_eq!(number(&mut &[0x81_u8][..]).ok(), Some((0x81, Some(1))));
    assert_eq!(number(&mut &[0xFF_u8][..]).ok(), Some((0xFF, None)));
    assert!(children(&[0xAE, 0x85, 1]).is_err(), "more than there is");
}
