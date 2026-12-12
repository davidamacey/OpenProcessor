//! The steps of the face family (card P4.2) that no other family needs: the per-channel `PReLU`
//! of the `ArcFace` network and its classifier, a product over a whole feature map.
//!
//! Everything else of `SCRFD` and `ArcFace` is the shared steps: the batch norms fold into the
//! convolutions (or, ahead of one, are a 1 x 1 depthwise convolution), the `ResNet` shortcut is the
//! convolution's residual, the max pool of `SCRFD`'s stem is [`super::MaxBlur`] with a one-tap
//! kernel and its average pool a 2 x 2 convolution at stride 2.

use super::{Program, ProgramError, View, WeightId};

/// `x = x < 0 ? x * slope[c] : x` over a map, in place (`conv_prelu_f32`): `PyTorch`'s `PReLU` with
/// one slope per channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prelu {
    /// The map, `hw.0 * hw.1` pixels.
    pub x: View,
    /// Map height and width.
    pub hw: (usize, usize),
    /// The slopes, `x.c` values.
    pub slope: WeightId,
}

/// `dst = flatten(src) * weight^T + bias` over a whole map: one `cuBLASLt` product of one row per
/// image (one launch over the batch, [`crate::kernels::linear`]) whose reduction axis is the map's
/// `hw.0 * hw.1 * src.c` values in NHWC order (the classifier of a network that flattens its last
/// feature map).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapLinear {
    /// The map: all the channels of its buffer, `hw.0 * hw.1` pixels.
    pub src: View,
    /// The output, one pixel of `dst.c` channels per image.
    pub dst: View,
    /// Map height and width.
    pub hw: (usize, usize),
    /// The weight `[dst.c][hw.0 * hw.1 * src.c]`, the reduction axis in NHWC order.
    pub weight: WeightId,
    /// The bias, `dst.c` values.
    pub bias: WeightId,
}

impl Program {
    pub(super) fn check_prelu(&self, step: usize, p: &Prelu) -> Result<(), ProgramError> {
        if p.hw.0 == 0 || p.hw.1 == 0 {
            return Err(ProgramError::Geometry {
                step,
                reason: "a PReLU over an empty map",
            });
        }
        self.check_view(step, p.x, p.hw.0 * p.hw.1)?;
        self.check_weight(step, p.slope, p.x.c)
    }

    pub(super) fn check_map_linear(&self, step: usize, l: &MapLinear) -> Result<(), ProgramError> {
        let bad = |reason| ProgramError::Geometry { step, reason };
        let pixels = l.hw.0 * l.hw.1;
        if pixels == 0 {
            return Err(bad("a classifier over an empty map"));
        }
        self.check_view(step, l.src, pixels)?;
        self.check_view(step, l.dst, 1)?;
        let b = self.buffer(step, l.src.buf)?;
        if l.src.c_off != 0 || l.src.c != b.c {
            return Err(bad(
                "a classifier reads every channel of its map's buffer: the flattened map is contiguous",
            ));
        }
        if l.src.buf == l.dst.buf {
            return Err(bad("a classifier writes a buffer other than its map"));
        }
        self.check_weight(step, l.weight, l.dst.c * pixels * l.src.c)?;
        self.check_weight(step, l.bias, l.dst.c)
    }
}
