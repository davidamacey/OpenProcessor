// SPDX-License-Identifier: AGPL-3.0-or-later
//! The 2-D rotary embedding of PE-Core's queries and keys, in the half-split layout, in place.
//!
//! The stock graph (`core/vision_encoder/rope.py`, `rotate_half`) rotates interleaved channel
//! pairs. The shipped build permutes the channels of every head so the pairs become two
//! contiguous halves (`export/pe_rope_layout.py`: all even channels, then all odd ones), which
//! changes no dot product between a query and a key, and rotates as
//!
//! ```text
//! out[j]        = x[j]        * cos[t][j]        - x[j + half] * sin[t][j]
//! out[j + half] = x[j + half] * cos[t][j + half] + x[j]        * sin[t][j + half]
//! ```
//!
//! which is `x * cos + concat(-x[half:], x[:half]) * sin`. The tables are `[token][head_dim]` in
//! the permuted channel order, shared by every head and image; the class token's row is the
//! identity (cos 1, sin 0). One thread owns a pair `(j, j + half)`, so reading and writing the
//! same buffer is race free. Applied to the query and key channels of the fused `qkv` product
//! as `heads = 2 * attention heads` heads; the value channels are not touched.

use cuda_device::{DisjointSlice, device, kernel, thread};

use crate::common::Act;

/// Rotates every `(j, j + head_dim / 2)` pair of `heads` heads of `n` tokens of `batch` images.
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
#[device]
fn run<A: Act>(
    x: &mut DisjointSlice<A>,
    cos: &[f32],
    sin: &[f32],
    batch: u32,
    n: u32,
    heads: u32,
    head_dim: u32,
    pix: u32,
    img: u32,
) {
    let (batch, n, heads, head_dim) = (batch as usize, n as usize, heads as usize, head_dim as usize);
    let half = head_dim / 2;
    let i = thread::index_1d().get();
    if i >= batch * n * heads * half {
        return;
    }
    let (j, rest) = (i % half, i / half);
    let (head, rest) = (rest % heads, rest / heads);
    let (token, image) = (rest % n, rest / n);
    let at = image * img as usize + token * pix as usize + head * head_dim;
    let table = token * head_dim;
    // SAFETY: the launcher checks `x` covers `batch` images of `n` tokens of at least `heads *
    // head_dim` channels at these strides and the tables hold `n * head_dim` values; this thread
    // is the only one that touches the pair `(j, j + half)` of this head and token.
    unsafe {
        let pair = x.as_mut_ptr().add(at);
        let (lo, hi) = ((*pair.add(j)).load(), (*pair.add(j + half)).load());
        *pair.add(j) = A::store(lo * cos[table + j] - hi * sin[table + j]);
        *pair.add(j + half) = A::store(hi * cos[table + j + half] + lo * sin[table + j + half]);
    }
}

/// Half-split rotary embedding in place over FP16 values; tables FP32. One thread per pair.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn attn_rope_f16(
    mut x: DisjointSlice<u16>,
    cos: &[f32],
    sin: &[f32],
    batch: u32,
    n: u32,
    heads: u32,
    head_dim: u32,
    pix: u32,
    img: u32,
) {
    run(&mut x, cos, sin, batch, n, heads, head_dim, pix, img);
}

/// Half-split rotary embedding in place over FP32 values; tables FP32. One thread per pair.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn attn_rope_f32(
    mut x: DisjointSlice<f32>,
    cos: &[f32],
    sin: &[f32],
    batch: u32,
    n: u32,
    heads: u32,
    head_dim: u32,
    pix: u32,
    img: u32,
) {
    run(&mut x, cos, sin, batch, n, heads, head_dim, pix, img);
}
