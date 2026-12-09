// SPDX-License-Identifier: AGPL-3.0-or-later
//! The text towers' token side: the embedding gather and the end-of-text pooling.
//!
//! Token ids are `i32`, as the tokenizer hands them over. The gather writes the table row of each
//! id; an id outside `0..vocab` writes zeros, never an out-of-range read (the launch path refuses
//! such ids before anything runs, so the zeros are only a guard of memory safety). The position
//! embedding is added by `attn_addrows`. The pooling takes, per image, the row at the *first
//! position of the largest id*, which is the end-of-text token (the largest id of the vocabulary):
//! the `text.argmax(dim=-1)` of the sources, first maximum on ties.

use cuda_device::{DisjointSlice, kernel, thread};

/// `out[image][token][channel] = table[ids[image][token]][channel]`. One thread per element over a
/// 1-D grid covering `batch * tokens * width` threads; `ids` is `[batch][tokens]`.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn clip_gather_f32(
    ids: &[i32],
    table: &[f32],
    mut out: DisjointSlice<f32>,
    batch: u32,
    tokens: u32,
    width: u32,
    vocab: u32,
    pix: u32,
    img: u32,
) {
    let i = thread::index_1d().get();
    let (tokens, width) = (tokens as usize, width as usize);
    if i >= batch as usize * tokens * width {
        return;
    }
    let (channel, rest) = (i % width, i / width);
    let (token, image) = (rest % tokens, rest / tokens);
    let id = ids[image * tokens + token];
    let value = if id >= 0 && (id as u32) < vocab {
        table[id as usize * width + channel]
    } else {
        0.0
    };
    // SAFETY: the launcher checks `out` covers `batch` images of `tokens` rows of `width`
    // channels at these strides; this thread owns element `at`.
    unsafe {
        *out.as_mut_ptr()
            .add(image * img as usize + token * pix as usize + channel) = value;
    }
}

/// `dst[image][channel] = x[image][eot(image)][channel]`, with `eot` the first position of the
/// largest id of the image's `tokens` ids. One thread per `(image, channel)` over a 1-D grid
/// covering `batch * c` threads; the destination holds one row per image at `dst_img` apart.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn clip_eot_f32(
    ids: &[i32],
    x: &[f32],
    mut dst: DisjointSlice<f32>,
    batch: u32,
    tokens: u32,
    c: u32,
    x_pix: u32,
    x_img: u32,
    dst_img: u32,
) {
    let i = thread::index_1d().get();
    let (tokens, c) = (tokens as usize, c as usize);
    if i >= batch as usize * c {
        return;
    }
    let (channel, image) = (i % c, i / c);
    let mut at = 0usize;
    let mut largest = ids[image * tokens];
    let mut t = 1usize;
    while t < tokens {
        let id = ids[image * tokens + t];
        if id > largest {
            largest = id;
            at = t;
        }
        t += 1;
    }
    // SAFETY: the launcher checks `dst` covers `batch` rows of `c` channels at `dst_img` apart;
    // this thread owns element `(image, channel)`.
    unsafe {
        *dst.as_mut_ptr().add(image * dst_img as usize + channel) =
            x[image * x_img as usize + at * x_pix as usize + channel];
    }
}
