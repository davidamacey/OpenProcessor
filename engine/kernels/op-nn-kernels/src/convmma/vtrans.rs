// SPDX-License-Identifier: AGPL-3.0-or-later
//! The value transpose of attention arm A (K7): `P @ V` runs on the convolution kernel with `V`
//! as the weight matrix, which wants `[channel][token]` rows contiguous along the tokens
//! (yolo.cu `k_vtrans`). The same thread also writes the value channel to `v_out` in head-major
//! channel order, the copy the fused kernel and `yolo_attn_f32` make for the positional-encoding
//! convolution, so arm A needs no kernel of its own for it.

use cuda_device::{DisjointSlice, kernel, thread};

/// `vt[image][head][c][token] = qkv[image][token][head * (2 * key_dim + head_dim) + 2 * key_dim + c]`
/// and `v_out[image][token][head * head_dim + c]` the same value.
///
/// One thread per output element over a 1-D grid covering `batch * heads * head_dim * n`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn convmma_vtrans_f16(
    qkv: &[u16],
    mut vt: DisjointSlice<u16>,
    mut v_out: DisjointSlice<u16>,
    batch: u32,
    n: u32,
    heads: u32,
    key_dim: u32,
    head_dim: u32,
    qkv_pix: u32,
    qkv_img: u32,
    v_pix: u32,
    v_img: u32,
) {
    let i = thread::index_1d().get();
    let (n, heads, hd) = (n as usize, heads as usize, head_dim as usize);
    if i >= batch as usize * heads * hd * n {
        return;
    }
    let (token, rest) = (i % n, i / n);
    let (c, rest) = (rest % hd, rest / hd);
    let (head, image) = (rest % heads, rest / heads);
    let span = 2 * key_dim as usize + hd;
    let at = image * qkv_img as usize
        + token * qkv_pix as usize
        + head * span
        + 2 * key_dim as usize
        + c;
    let value = qkv[at];
    // SAFETY: `i` is below the output count the launcher sized `vt` for and this thread owns it;
    // the launcher sized `v_out` for `batch * n` tokens of `heads * head_dim` channels and this
    // thread owns channel `head * head_dim + c` of its token.
    unsafe {
        *vt.as_mut_ptr().add(i) = value;
        *v_out
            .as_mut_ptr()
            .add(image * v_img as usize + token * v_pix as usize + head * hd + c) = value;
    }
}
