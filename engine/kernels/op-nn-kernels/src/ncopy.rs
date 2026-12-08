// SPDX-License-Identifier: AGPL-3.0-or-later
//! The toolchain's smoke kernel (area `ncopy`): one 32-bit word copied per thread.
//!
//! It exists to prove the whole path (cuda-oxide build, PTX and cubin manifests, the generated
//! tier crates and embed module, the host loader) before any model kernel depends on it. Its
//! tolerance class is `exact`: the output must equal the input bit for bit.

use cuda_device::{DisjointSlice, kernel, thread};

/// `dst[i] = src[i]` for `i < n`; one thread per word, any 1-D grid.
///
/// The launcher checks that `src` and `dst` hold at least `n` words.
#[kernel]
pub fn ncopy_u32(src: &[u32], mut dst: DisjointSlice<u32>, n: u32) {
    let i = thread::blockIdx_x() as usize * thread::blockDim_x() as usize
        + thread::threadIdx_x() as usize;
    if i < n as usize {
        // SAFETY: the launcher checks `dst` holds `n` words, and thread `i` is the only writer of
        // word `i`.
        unsafe { *dst.as_mut_ptr().add(i) = src[i] };
    }
}
