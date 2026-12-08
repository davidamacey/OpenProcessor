//! `Attention` of `nn/modules/block.py`: a fused `qkv` 1x1 convolution, multi-head attention over
//! the tokens of the map (`yolo_attn_f32`), a depthwise 3x3 positional-encoding convolution of the
//! value channels added to the context, and a 1x1 projection, none of them activated.

use gpu_nn::net::{Attn, ConvKind};
use gpu_nn::shape::Activation;

use super::conv::{conv_new, conv_to};
use crate::SpecError;
use crate::arch::graph::{ConvSpec, Lowering, Map, Params};

/// Most tokens `yolo_attn_f32` takes (`gpu_nn::kernels::yolo::MAX_TOKENS`).
const MAX_TOKENS: usize = gpu_nn::kernels::yolo::MAX_TOKENS;

/// Attention of `x` into `out` (the projection's output), the sum `out + residual` when given.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] when the map has more tokens than the kernel takes or the heads do not
/// divide the channels.
pub fn lower(
    lw: &mut Lowering,
    name: &str,
    x: Map,
    out: Map,
    (heads, residual): (usize, Option<Map>),
) -> Result<(), SpecError> {
    let dim = x.view.c;
    let tokens = x.hw.0 * x.hw.1;
    if heads == 0 || !dim.is_multiple_of(heads) || tokens > MAX_TOKENS {
        return Err(SpecError::NotBuilt(format!(
            "{name}: attention over {tokens} tokens ({MAX_TOKENS} at most) with {heads} heads on {dim} channels"
        )));
    }
    let head_dim = dim / heads;
    let key_dim = head_dim / 2;
    let qkv = conv_new(
        lw,
        &format!("{name}.qkv"),
        x,
        dim + 2 * heads * key_dim,
        (1, 1),
        Activation::None,
    );
    let ctx = lw.new_map(x.hw, dim);
    let v = lw.new_map(x.hw, dim);
    lw.attn(Attn {
        qkv: qkv.view,
        ctx: ctx.view,
        v_out: v.view,
        hw: x.hw,
        heads,
        key_dim,
        head_dim,
        scale: (key_dim as f64).powf(-0.5) as f32,
    });
    let sum = lw.new_map(x.hw, dim);
    lw.conv(&ConvSpec {
        params: Params::Folded(&format!("{name}.pe")),
        kind: ConvKind::Depthwise,
        src: v,
        dst: sum,
        residual: Some(ctx),
        k: 3,
        stride: 1,
        act: Activation::None,
    });
    conv_to(
        lw,
        &format!("{name}.proj"),
        sum,
        out,
        (1, 1),
        Activation::None,
        residual,
    );
    Ok(())
}
