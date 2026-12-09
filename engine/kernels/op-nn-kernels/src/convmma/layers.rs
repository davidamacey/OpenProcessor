// SPDX-License-Identifier: AGPL-3.0-or-later
//! The FP16 layers around the tensor-core convolution (card P2.3, the FP16 lowering): the first
//! layer from `uint8` pixels, the depthwise convolution, the 5x5 max pool, the upsample by 2, the
//! max-blur pool and the `PReLU` of the face networks (card P4.2) and the two casts to and from the
//! FP32 island of the heads.
//!
//! Storage is FP16 (`u16` bits), arithmetic FP32, one rounding on each store, as every FP16 kernel
//! of the engine. They need no `mma` and no `cp.async`, so the sm_75 variant runs them like the
//! sm_80 one; only the tensor-core entries of this area trap below compute capability 8.0 (the
//! host loads the area at sm_80 and newer). Views are strided NHWC as everywhere: pixel `(y, x)`
//! of image `n` at `n * img + (y * width + x) * pix` once the slice starts at the view's first
//! channel and row. Fixed accumulation order (kernel row, kernel column, input channel), so an
//! element is the same bits at every batch size. Host emulations: `gpu_nn::reference::convmma`.

use cuda_device::{DisjointSlice, kernel, thread};

use crate::common::{
    Act, dw_entry, first_u8_entry, maxblur_entry, maxpool5_entry, prelu_entry, upsample2_entry,
};

first_u8_entry!(convmma_first_u8_f16, u16, u16);
dw_entry!(convmma_dw_f16, u16, u16);
maxpool5_entry!(convmma_maxpool5_f16, u16);
upsample2_entry!(convmma_upsample2_f16, u16);

maxblur_entry!(convmma_maxblur_f16, u16);

prelu_entry!(convmma_prelu_f16, u16);

/// Defines a cast kernel between two storage types: the value is loaded as FP32, stored in the
/// destination type, and `flag[0]` is set to 1 when the stored value is not finite. For FP16 to FP32
/// that is an infinity or NaN that an overflowed layer left behind (a conv sum past 65504 stores as
/// infinity and survives the layers after it); for FP32 to FP16 it is also a finite value past 65504
/// that rounds to infinity. The host reads the flag after the pass and reruns the batch in FP32
/// kernels. Every thread that finds one stores the same word, a benign race on one slot.
macro_rules! cast_entry {
    ($name:ident, $from:ty, $to:ty) => {
        /// A cast of a strided view, one thread per element.
        #[kernel]
        #[expect(
            clippy::too_many_arguments,
            reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
        )]
        pub fn $name(
            src: &[$from],
            mut dst: DisjointSlice<$to>,
            mut flag: DisjointSlice<u32>,
            batch: u32,
            pixels: u32,
            c: u32,
            src_pix: u32,
            src_img: u32,
            dst_pix: u32,
            dst_img: u32,
        ) {
            let i = thread::index_1d().get();
            let (pixels, c) = (pixels as usize, c as usize);
            if i >= batch as usize * pixels * c {
                return;
            }
            let (ch, p, n) = (i % c, (i / c) % pixels, i / (c * pixels));
            let stored = <$to as Act>::store(<$from as Act>::load(
                src[n * src_img as usize + p * src_pix as usize + ch],
            ));
            // SAFETY: `i` is below the element count the launcher sized `dst` for and this
            // thread owns the element; the launcher sized `flag` one slot.
            unsafe {
                *dst.as_mut_ptr()
                    .add(n * dst_img as usize + p * dst_pix as usize + ch) = stored;
                if !<$to as Act>::load(stored).is_finite() {
                    *flag.as_mut_ptr() = 1;
                }
            }
        }
    };
}

cast_entry!(convmma_cast_f16_f32, u16, f32);
cast_entry!(convmma_cast_f32_f16, f32, u16);
