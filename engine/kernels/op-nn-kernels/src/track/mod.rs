// SPDX-License-Identifier: AGPL-3.0-or-later
//! The visual tracker's kernels (card P7.4, `gpu_track::dcf`): a discriminative correlation filter
//! in the Fourier domain, FP32 throughout.
//!
//! - [`features`]: crops the search region of every target from an interleaved RGB frame, resamples
//!   it to the feature image and writes the `ColorNames`-style and gradient-orientation channels
//!   times the attention window, as complex samples with a zero imaginary part;
//! - [`fft`]: the radix-2 2-D transform, one shared-memory block per image, for feature images of
//!   16 or 32 samples a side;
//! - [`filter`]: the exponential-moving-average filter update (`train`, a block per target and
//!   channel), the response spectrum of a new patch (`respond`) and the per-channel reliability that
//!   weights the channels (`weights`, a block per target and a warp per channel);
//! - [`peak`]: the sub-pixel position and value of the response maximum.
//!
//! `features` and `respond` are one thread per output element. `fft` and `peak` use a block per
//! image or target, and where a kernel sums a plane (`train`'s mean of `B`, `weights`'
//! reliabilities, `peak`'s arg-max) it adds in a fixed order (strided partial sums, then xor
//! butterflies), so a result never depends on the batch or the grid. No kernel
//! calls libdevice: window, Gaussian, twiddle and colour tables come from the host as parameters.
//! Complex data is interleaved `[re, im]`. Host references and emulations:
//! `gpu_nn::reference::track`; launchers: `gpu_nn::kernels::track`.

pub mod features;
pub mod fft;
pub mod filter;
pub mod peak;
