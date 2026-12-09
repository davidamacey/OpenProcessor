// SPDX-License-Identifier: AGPL-3.0-or-later
//! Row tables: the class token and the absolute position embedding of a vision transformer, and
//! the constant query of an attention-pooling head.
//!
//! `addrows` adds a `[rows][c]` table to the first `rows` tokens of every image in place (the
//! patch tokens plus their position embedding); `setrows` writes the table into them (the class
//! token row, which is the class embedding plus the first position row, and the pooling head's
//! query, which does not depend on the image). One thread per element; the table is shared by
//! the images of the batch.

use cuda_device::{DisjointSlice, device, kernel, thread};

use crate::common::Act;

/// `x[image][token][ch] (+)= table[token][ch]` for `token < rows`.
#[device]
fn run<A: Act>(
    x: &mut DisjointSlice<A>,
    table: &[A],
    shape: (u32, u32, u32),
    pix: u32,
    img: u32,
    add: bool,
) {
    let (batch, rows, c) = (shape.0 as usize, shape.1 as usize, shape.2 as usize);
    let i = thread::index_1d().get();
    if i >= batch * rows * c {
        return;
    }
    let (channel, rest) = (i % c, i / c);
    let (token, image) = (rest % rows, rest / rows);
    let at = image * img as usize + token * pix as usize + channel;
    let wanted = table[token * c + channel].load();
    // SAFETY: the launcher checks `x` covers `batch` images of `rows` tokens of `c` channels at
    // these strides; this thread owns element `at`.
    unsafe {
        let slot = x.as_mut_ptr().add(at);
        *slot = A::store(if add { (*slot).load() + wanted } else { wanted });
    }
}

/// Adds a table to the first `rows` tokens of every image, FP16, in place.
#[kernel]
pub fn attn_addrows_f16(
    mut x: DisjointSlice<u16>,
    table: &[u16],
    batch: u32,
    rows: u32,
    c: u32,
    pix: u32,
    img: u32,
) {
    run(&mut x, table, (batch, rows, c), pix, img, true);
}

/// Adds a table to the first `rows` tokens of every image, FP32, in place.
#[kernel]
pub fn attn_addrows_f32(
    mut x: DisjointSlice<f32>,
    table: &[f32],
    batch: u32,
    rows: u32,
    c: u32,
    pix: u32,
    img: u32,
) {
    run(&mut x, table, (batch, rows, c), pix, img, true);
}

/// Writes a table into the first `rows` tokens of every image, FP16.
#[kernel]
pub fn attn_setrows_f16(
    mut x: DisjointSlice<u16>,
    table: &[u16],
    batch: u32,
    rows: u32,
    c: u32,
    pix: u32,
    img: u32,
) {
    run(&mut x, table, (batch, rows, c), pix, img, false);
}

/// Writes a table into the first `rows` tokens of every image, FP32.
#[kernel]
pub fn attn_setrows_f32(
    mut x: DisjointSlice<f32>,
    table: &[f32],
    batch: u32,
    rows: u32,
    c: u32,
    pix: u32,
    img: u32,
) {
    run(&mut x, table, (batch, rows, c), pix, img, false);
}
