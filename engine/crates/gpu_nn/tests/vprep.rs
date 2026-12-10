//! The host form of the video-conversion kernels against the golden bytes of `video.cu`'s cubin, and
//! the pieces of its arithmetic against hand values; planted defects must each leave the golden.

#[path = "common/vprep_cases.rs"]
mod vprep_cases;

use gpu_nn::reference::vprep::{Coefficients, Cut, Format, Layout, convert, source_of, to_u8};

use vprep_cases::{CASES, SEED, golden, golden_of, noise};

#[test]
fn the_host_form_reproduces_every_byte_of_the_old_cubin() {
    let all = golden();
    assert_eq!(
        all.len(),
        CASES
            .iter()
            .map(vprep_cases::Case::output_len)
            .sum::<usize>()
    );
    for (n, case) in CASES.iter().enumerate() {
        let layout = case.layout();
        let planes = noise(layout.bytes(), SEED);
        let got = convert(
            &planes,
            &layout,
            &case.cut,
            case.turns,
            &case.coefficients(),
        );
        assert_eq!(got, golden_of(&all, n), "case {n}");
    }
}

#[test]
fn swapped_chroma_a_wrong_turn_and_a_plain_multiply_add_leave_the_golden() {
    let all = golden();
    let case = CASES[5];
    let layout = case.layout();
    let planes = noise(layout.bytes(), SEED);
    let want = golden_of(&all, 5);
    // The turn the other way round.
    let other = convert(&planes, &layout, &case.cut, 3, &case.coefficients());
    assert_ne!(other, want);
    // Cb and Cr exchanged in the plane.
    let mut swapped = planes.clone();
    let (pairs, _) = swapped[layout.chroma_offset()..].as_chunks_mut::<2>();
    for pair in pairs {
        pair.swap(0, 1);
    }
    assert_ne!(
        convert(
            &swapped,
            &layout,
            &case.cut,
            case.turns,
            &case.coefficients()
        ),
        want
    );
    // The full range instead of the studio range.
    let full = Coefficients::new(0.2126, 0.0722, true);
    assert_ne!(
        convert(&planes, &layout, &case.cut, case.turns, &full),
        want
    );
}

#[test]
fn a_uniform_grey_frame_is_grey_at_both_swings() {
    for (y, expected) in [(16u8, 0u8), (126, 128), (235, 255)] {
        let layout = Layout {
            format: Format::Nv12,
            pitch: 8,
            coded_width: 8,
            coded_height: 4,
        };
        let mut planes = vec![y; 8 * 4];
        planes.extend(std::iter::repeat_n(128u8, 8 * 2));
        let cut = Cut {
            left: 0,
            top: 0,
            width: 8,
            height: 4,
        };
        let studio = Coefficients::new(0.2126, 0.0722, false);
        let out = convert(&planes, &layout, &cut, 0, &studio);
        assert!(
            out.iter().all(|v| *v == expected),
            "luma {y}: {:?}",
            &out[..3]
        );
    }
}

#[test]
fn a_quarter_turn_moves_the_corners_clockwise() {
    // The cut is 5 wide and 3 high: after one clockwise turn its top-left pixel is the bottom-left.
    assert_eq!(source_of(0, 0, 1, 5, 3), (0, 2));
    assert_eq!(source_of(2, 4, 1, 5, 3), (4, 0));
    assert_eq!(source_of(0, 0, 2, 5, 3), (4, 2));
    assert_eq!(source_of(0, 0, 3, 5, 3), (4, 0));
    assert_eq!(source_of(2, 4, 3, 5, 3), (0, 2));
    assert_eq!(source_of(3, 1, 0, 5, 3), (3, 1));
}

#[test]
fn rounding_to_the_nearest_even_is_what_the_magic_addition_does() {
    for v in [
        -3.5f32,
        -0.5,
        0.0,
        0.499_999_97,
        0.5,
        1.5,
        2.5,
        126.5,
        127.5,
        254.5,
        255.0,
        255.4,
        255.5,
        300.0,
        1e6,
    ] {
        let want = v.round_ties_even().clamp(0.0, 255.0) as u8;
        assert_eq!(to_u8(v), want, "{v}");
    }
    assert_eq!(to_u8(f32::NAN), 0);
    let mut x = 1u32;
    for _ in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let v = (x as f32 / u32::MAX as f32) * 300.0 - 20.0;
        assert_eq!(to_u8(v), v.round_ties_even().clamp(0.0, 255.0) as u8, "{v}");
    }
}
