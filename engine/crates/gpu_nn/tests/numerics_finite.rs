//! The non-finite guard kernel (`norm_finite_flag_f32`, tolerance class `exact`, plan 09 section
//! 3.4) on the host: the kernel's test as written (the exponent field of the bits, a grid-stride
//! scan, one vote per warp) against the oracle (`f32::is_finite`), over every kind of value a
//! trunk's FP16 overflow can leave, and the defects the kernel could plausibly carry, which must
//! each disagree with the oracle.

use gpu_nn::reference::norm::finite_flags;

/// The kernel's test of one value.
fn exponent_all_ones(v: f32) -> bool {
    v.to_bits() & 0x7f80_0000 == 0x7f80_0000
}

/// The kernel's structure on the host: `blocks` blocks of 256 threads stride over each image, each
/// warp votes, the lowest lane flags.
fn emulated(
    x: &[f32],
    (per_image, scan): (usize, usize),
    blocks: usize,
    bad: impl Fn(f32) -> bool,
) -> Vec<u32> {
    const THREADS: usize = 256;
    x.chunks(per_image)
        .map(|image| {
            let mut flag = 0;
            for block in 0..blocks {
                for warp in 0..THREADS / 32 {
                    let vote = (0..32).any(|lane| {
                        let mut i = block * THREADS + warp * 32 + lane;
                        let mut hit = false;
                        while i < scan {
                            hit |= bad(image[i]);
                            i += blocks * THREADS;
                        }
                        hit
                    });
                    if vote {
                        flag = 1;
                    }
                }
            }
            flag
        })
        .collect()
}

fn finite_values(len: usize) -> Vec<f32> {
    let mut state = 0x1234_5679_u32;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Every finite magnitude, signs, subnormals and zeros included, never the exponent 255.
            let bits = state & !0x7f80_0000 | ((state >> 3) % 255) << 23;
            f32::from_bits(bits)
        })
        .collect()
}

#[test]
fn the_oracle_flags_what_is_not_finite_and_nothing_else() {
    let mut x = finite_values(5 * 700);
    assert_eq!(finite_flags(&x, 700), [0; 5]);
    x[700 + 3] = f32::NAN;
    x[2 * 700 + 699] = f32::INFINITY;
    x[4 * 700] = f32::NEG_INFINITY;
    assert_eq!(finite_flags(&x, 700), [0, 1, 1, 0, 1]);
}

#[test]
fn the_kernels_bit_test_equals_is_finite_on_every_kind_of_value() {
    for v in [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        65504.0,
        1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffff_ffff),
        f32::from_bits(0x7f80_0001),
    ] {
        assert_eq!(
            exponent_all_ones(v),
            !v.is_finite(),
            "{:#010x}",
            v.to_bits()
        );
    }
}

#[test]
fn the_grid_stride_scan_flags_exactly_the_images_the_oracle_does() {
    // Rows past one block's reach, so the stride matters; one bad value in the last position of
    // a block's share, one in the first, one image clean.
    let per_image = 1531;
    let mut x = finite_values(4 * per_image);
    x[per_image - 1] = f32::NAN;
    x[per_image + 256] = f32::INFINITY;
    x[3 * per_image] = f32::NEG_INFINITY;
    let want = finite_flags(&x, per_image);
    assert_eq!(want, [1, 1, 0, 1]);
    for blocks in [1, 2, 5, 6] {
        assert_eq!(
            emulated(&x, (per_image, per_image), blocks, exponent_all_ones),
            want,
            "{blocks} blocks"
        );
    }
}

#[test]
fn planted_defects_disagree_with_the_oracle() {
    let per_image = 600;
    let mut x = finite_values(3 * per_image);
    x[10] = f32::INFINITY;
    x[per_image + 599] = f32::NAN;
    x[2 * per_image + 300] = f32::NEG_INFINITY;
    let want = finite_flags(&x, per_image);
    assert_eq!(want, [1, 1, 1]);
    // A NaN-only test misses the infinities; an infinity-only test misses the NaN.
    let nan_only = emulated(&x, (per_image, per_image), 2, f32::is_nan);
    let inf_only = emulated(&x, (per_image, per_image), 2, f32::is_infinite);
    // A scan that stops one value short of the image misses a value in its last position.
    let one_short = emulated(&x, (per_image, per_image - 1), 2, exponent_all_ones);
    // A flag that is the last image's alone.
    let last_only: Vec<u32> = want
        .iter()
        .enumerate()
        .map(|(i, f)| if i == want.len() - 1 { *f } else { 0 })
        .collect();
    for (what, got) in [
        ("nan only", nan_only),
        ("infinity only", inf_only),
        ("one value short", one_short),
        ("last image only", last_only),
    ] {
        assert_ne!(got, want, "{what} was not caught");
    }
}
