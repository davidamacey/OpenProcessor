// SPDX-License-Identifier: AGPL-3.0-or-later
//! The visual tracker's kernels (card P7.4, `gpu_track::dcf`): a discriminative correlation filter
//! in the Fourier domain, FP32 throughout.
//!
//! - [`features`]: crops the search region of every target from an interleaved RGB frame, resamples
//!   it to the feature image and writes the `ColorNames`-style and gradient-orientation channels
//!   times the attention window, as complex samples with a zero imaginary part;
//! - [`fft`]: the radix-2 2-D transform, one thread per row or column, for feature images of 16 or
//!   32 samples a side;
//! - [`filter`]: the exponential-moving-average filter update (`train`), the response spectrum of a
//!   new patch (`respond`) and the per-channel reliability that weights the channels (`weights`);
//! - [`peak`]: the sub-pixel position and value of the response maximum.
//!
//! Every kernel is one thread per output element (or per target or channel where it loops over a
//! fixed range in ascending order), so a result never depends on the batch or the grid. No kernel
//! calls libdevice: window, Gaussian, twiddle and colour tables come from the host as parameters.
//! Complex data is interleaved `[re, im]`. Host references and emulations:
//! `gpu_nn::reference::track`; launchers: `gpu_nn::kernels::track`.

pub mod features;
pub mod fft;
pub mod filter;
pub mod peak;
