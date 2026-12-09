//! The prototype head of the segmentation models, Ultralytics 8.4.220 `nn/modules/block.py`:
//!
//! - `Proto` (YOLO11): `cv1` (`Conv` 3x3 from P3), `upsample` (`ConvTranspose2d(c, c, 2, 2)`, here the
//!   [`gpu_nn::net::segpose::ConvT2`] step), `cv2` (`Conv` 3x3), `cv3` (`Conv` 1x1 to `nm` channels);
//! - `Proto26` (YOLO26): first the 1x1-convolved P4 and P5, nearest-upsampled by 2 and 4, are added to P3
//!   (`feat_refine`) and fused with a `Conv` 3x3 (`feat_fuse`), then the same four layers. Its training-only
//!   `semseg` branch is not part of the model that runs.
//!
//! A nearest upsample commutes with a pointwise convolution and its activation, so `feat_refine` is
//! lowered as the upsample first, then the 1x1 convolution at P3's size with the running sum as its
//! residual (`act(sum + bias) + residual`): the same values as `feat + upsample(conv(x))`, with no
//! element-wise add step. The map the head returns has twice P3's height and width and `nm` channels.

use gpu_nn::shape::Activation;

use crate::arch::blocks::conv::{conv_new, conv_to};
use crate::arch::graph::{Lowering, Map};

/// The lowering of the prototype head named `<name>.proto` over the head's levels.
pub(super) fn lower(
    lw: &mut Lowering,
    name: &str,
    levels: &[Map],
    (npr, nm, proto26): (usize, usize, bool),
) -> Map {
    let proto = format!("{name}.proto");
    let mut x = levels[0];
    if proto26 {
        let first = levels[0].view.c;
        for (i, level) in levels[1..].iter().enumerate() {
            let mut up = *level;
            for _ in 0..=i {
                let next = lw.new_map((up.hw.0 * 2, up.hw.1 * 2), up.view.c);
                lw.upsample2(up, next);
                up = next;
            }
            let sum = lw.new_map(x.hw, first);
            conv_to(
                lw,
                &format!("{proto}.feat_refine.{i}"),
                up,
                sum,
                (1, 1),
                Activation::Silu,
                Some(x),
            );
            x = sum;
        }
        x = conv_new(
            lw,
            &format!("{proto}.feat_fuse"),
            x,
            npr,
            (3, 1),
            Activation::Silu,
        );
    }
    let t1 = conv_new(
        lw,
        &format!("{proto}.cv1"),
        x,
        npr,
        (3, 1),
        Activation::Silu,
    );
    let up = lw.new_map((t1.hw.0 * 2, t1.hw.1 * 2), npr);
    lw.convt2(&format!("{proto}.upsample"), t1, up);
    let t2 = conv_new(
        lw,
        &format!("{proto}.cv2"),
        up,
        npr,
        (3, 1),
        Activation::Silu,
    );
    conv_new(
        lw,
        &format!("{proto}.cv3"),
        t2,
        nm,
        (1, 1),
        Activation::Silu,
    )
}
