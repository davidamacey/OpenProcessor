//! The flat op list of the recogniser: the lowering of an [`ArcfaceSpec`] to a `gpu_nn` program.
//!
//! - a block's **batch norm** ahead of its first convolution is a 1 x 1 depthwise convolution (scale
//!   and shift): the padding of the convolution after it must stay zero, so it cannot be folded in;
//! - the **`PReLU`** is its own in-place step;
//! - the **shortcut** is a strided 1 x 1 convolution whose output is the residual of the block's second
//!   convolution (no activation follows the sum);
//! - the **classifier** is one `cuBLASLt` product per image over the whole last map, the two batch norms
//!   around the flatten having been folded into it;
//! - the pixels are read centred (`(v - 127.5) / 255`) and the normalisation's `255 / std` scale is in
//!   the first convolution's weights.

use gpu_nn::net::faces::MapLinear;
use gpu_nn::net::{FirstConv, Step};
use gpu_nn::shape::Activation;

use super::spec::ArcfaceSpec;
use crate::SpecError;
use crate::builder::{Builder, Lowered, Map, Taps};
use crate::recipe::Recipe;

/// Lowers the recogniser for an input of `input_hw` pixels, which is the spec's: the classifier
/// reads a map of one size.
///
/// # Errors
///
/// [`SpecError::InputSize`] for any other size.
pub fn lower(spec: &ArcfaceSpec, input_hw: (usize, usize)) -> Result<Lowered, SpecError> {
    if input_hw != <(usize, usize)>::from(spec.input_size) {
        return Err(SpecError::InputSize {
            height: input_hw.0,
            width: input_hw.1,
            multiple: spec.input_size[0],
        });
    }
    let mut b = Builder::default();
    let x = b.map(input_hw, spec.stem);
    let wc = 3_usize.next_multiple_of(8);
    let rows = x.view.c;
    let weight = b.weight(
        Recipe::DenseTaps {
            name: "stem.weight".to_owned(),
            shape: (spec.stem, 3, 3, wc),
            rows,
        },
        rows * 9 * wc,
    );
    let bias = b.padded_plain("stem.bias", spec.stem, rows);
    b.push(Step::First(FirstConv {
        dst: x.view,
        weight,
        bias,
        wc,
        k: 3,
        stride: 1,
        pad: 1,
        act: Activation::None,
        centred: true,
        in_hw: input_hw,
    }));
    b.prelu("stem.prelu", x);
    let mut x = x;
    for (i, stage) in spec.stages.iter().enumerate() {
        for j in 0..stage.blocks {
            x = block(
                &mut b,
                &format!("layer{}.{j}", i + 1),
                x,
                stage.planes,
                j == 0,
            );
        }
    }
    let out = b.buffer(1, spec.embedding);
    let (weight, bias) = (
        b.weight(
            Recipe::MapRows {
                name: "fc.weight".to_owned(),
                n: spec.embedding,
                c: (x.real, x.view.c),
                hw: x.hw,
            },
            spec.embedding * x.hw.0 * x.hw.1 * x.view.c,
        ),
        b.plain("fc.bias", spec.embedding),
    );
    b.push(Step::MapLinear(MapLinear {
        src: x.view,
        dst: out,
        hw: x.hw,
        weight,
        bias,
    }));
    Ok(b.finish(input_hw, out.buf))
}

/// One block: `x + conv2(prelu(conv1(bn(x))))`, or with a strided 1 x 1 shortcut when it downsamples.
fn block(b: &mut Builder, name: &str, x: Map, planes: usize, down: bool) -> Map {
    let normed = b.map(x.hw, x.real);
    b.affine(&format!("{name}.bn"), (x, normed));
    let a = b.map(x.hw, planes);
    b.conv(
        &format!("{name}.conv1"),
        (normed, a),
        Taps::new(3, 1),
        Activation::None,
        None,
    );
    b.prelu(&format!("{name}.prelu"), a);
    let hw = if down { (x.hw.0 / 2, x.hw.1 / 2) } else { x.hw };
    let short = if down {
        let d = b.map(hw, planes);
        b.conv(
            &format!("{name}.shortcut"),
            (x, d),
            Taps::new(1, 2),
            Activation::None,
            None,
        );
        d
    } else {
        x
    };
    let out = b.map(hw, planes);
    b.conv(
        &format!("{name}.conv2"),
        (a, out),
        Taps::new(3, if down { 2 } else { 1 }),
        Activation::None,
        Some(short),
    );
    out
}
