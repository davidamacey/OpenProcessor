//! The padded-side limit of the kernels' 32-bit tap arithmetic (`MAX_PADDED_SIDE`): a shape past it
//! is refused before a launch, and one at it is not.

use gpu_nn::shape::{ConvShape, Im2colShape, MAX_PADDED_SIDE, MapShape, POOL5_PAD, ShapeError};

fn conv(h: usize, pad: usize) -> ConvShape {
    ConvShape {
        batch: 1,
        h,
        w: 4,
        c_in: 1,
        c_out: 1,
        k: 3,
        stride: 1,
        pad,
    }
}

#[test]
fn a_conv_side_past_the_32_bit_coordinates_is_refused() {
    assert!(conv(MAX_PADDED_SIDE, 0).out_size().is_ok());
    assert_eq!(
        conv(MAX_PADDED_SIDE + 1, 0).out_size(),
        Err(ShapeError::TooLarge("height"))
    );
    assert_eq!(
        conv(MAX_PADDED_SIDE - 1, 1).out_size(),
        Err(ShapeError::TooLarge("height"))
    );
    assert_eq!(
        conv(4, usize::MAX / 2 + 1).out_size(),
        Err(ShapeError::TooLarge("height"))
    );
}

#[test]
fn an_im2col_side_past_the_32_bit_coordinates_is_refused() {
    let shape = |w: usize, pad: usize| Im2colShape {
        batch: 1,
        h: 4,
        w,
        c: 1,
        kernel: (3, 3),
        stride: (1, 1),
        pad: (0, pad),
        dilation: (1, 1),
    };
    assert!(shape(MAX_PADDED_SIDE, 0).out_size().is_ok());
    assert_eq!(
        shape(MAX_PADDED_SIDE, 1).out_size(),
        Err(ShapeError::TooLarge("width"))
    );
}

#[test]
fn a_pooled_map_past_the_32_bit_coordinates_is_refused() {
    let map = |h: usize| MapShape {
        batch: 1,
        h,
        w: 4,
        c: 1,
    };
    assert_eq!(
        map(MAX_PADDED_SIDE - 2 * POOL5_PAD).check_reach(POOL5_PAD),
        Ok(())
    );
    assert_eq!(
        map(MAX_PADDED_SIDE - 2 * POOL5_PAD + 1).check_reach(POOL5_PAD),
        Err(ShapeError::TooLarge("height"))
    );
}
