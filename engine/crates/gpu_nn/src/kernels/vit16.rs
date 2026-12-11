//! Launchers of the `vit16` area: scaled dot-product attention on tensor cores for FP16 heads of 64
//! and 32 channels. Host emulation: [`crate::reference::attn`] (the same attention, in FP32 or f64);
//! device code: `engine/kernels/op-nn-kernels/src/vit16/`.
//!
//! The kernels need `mma.sync` and `cp.async` (compute capability 8.0 and newer): [`Vit16::load`]
//! refuses a card whose loaded variant is the `sm_75` one, whose kernels trap, with a typed error;
//! there is no fallback inside the area (the lowering picks the scalar `attn_sdpa_f16` for the
//! shapes this area does not take). Every launcher checks every view against the shape because the
//! kernels index unchecked, and the 16-byte alignment the `cp.async` copies need (strides in
//! multiples of 8 elements; the views' start addresses are the lowering's to check, they are
//! device addresses).

use cudakit::cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudakit::{Error, PtxTier};

use super::attn::{SdpaOperands, check_sdpa_views};
use super::launch::{u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::SdpaShape;

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &["vit16_attn_h64_f16", "vit16_attn_h32_f16"];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "vit16_attn_h64_f16",
        "q: &[u16], k: &[u16], v: &[u16], out: DisjointSlice<u16>, lq: u32, lk: u32, scale: f32, \
         q_pix: u32, q_img: u32, kv_pix: u32, kv_img: u32, o_pix: u32, o_img: u32",
    ),
    (
        "vit16_attn_h32_f16",
        "q: &[u16], k: &[u16], v: &[u16], out: DisjointSlice<u16>, lq: u32, lk: u32, scale: f32, \
         q_pix: u32, q_img: u32, kv_pix: u32, kv_img: u32, o_pix: u32, o_img: u32",
    ),
];

/// Keys per tile of the online softmax: `vit16::KEY_TILE` of the device crate
/// (`tests/kernel_abi.rs` keeps the two equal).
pub const KEY_TILE: usize = 64;
/// Warps per block: `vit16::FLASH_WARPS` of the device crate.
pub const FLASH_WARPS: usize = 4;

/// Dynamic shared memory of a block at head width `head_dim`, in bytes: `vit16::shared_bytes` of
/// the device crate. A block holds its query rows and two double-buffered key and value tiles in
/// rows of `head_dim + 8` halves (the padding keeps the eight rows of one `ldmatrix` in distinct
/// banks); 64-wide heads need 46 080 bytes, below the 48 KiB a launch gets without opting in
/// (CUDA C++ Programming Guide, "Shared Memory").
#[must_use]
pub const fn shared_bytes(head_dim: usize) -> usize {
    (16 * FLASH_WARPS + 4 * KEY_TILE) * (head_dim + 8) * 2
}
const _: () = assert!(shared_bytes(64) <= 48 * 1024);

/// Whether the kernels take attention with heads of `head_dim` channels and this mask: 64 or 32,
/// no causal mask.
#[must_use]
pub const fn fits(head_dim: usize, causal: bool) -> bool {
    matches!(head_dim, 32 | 64) && !causal
}

/// Whether the kernels take an attention of this shape and these strides: a head they are built
/// for, strides that are whole 16-byte rows. The lowering asks; the launcher refuses what it would
/// not take.
#[must_use]
pub fn takes(shape: &SdpaShape, strides: [usize; 6]) -> bool {
    fits(shape.head_dim, shape.causal)
        && shape.lq > 0
        && shape.lk > 0
        && strides.iter().all(|s| s.is_multiple_of(8))
}

/// The `vit16` kernels, loaded for one device.
#[derive(Debug)]
pub struct Vit16 {
    h64: CudaFunction,
    h32: CudaFunction,
}

impl Vit16 {
    /// Loads the `vit16` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device;
    /// [`Error::Unsupported`] when the device runs the `sm_75` variant (no `mma.sync` / `cp.async`
    /// below compute capability 8.0).
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Vit16)?;
        if kernels.tier() == PtxTier::Sm75 {
            return Err(unsupported(
                "vit16",
                "the tensor-core kernels need compute capability 8.0 or newer",
            ));
        }
        Ok(Self {
            h64: kernels.function(ENTRIES[0])?,
            h32: kernels.function(ENTRIES[1])?,
        })
    }

    /// Queues the attention of `shape` over FP16 views on `stream`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for another head width, a causal mask, an empty shape, keys and
    /// values of different layouts or strides that are not multiples of 8; [`Error::BufferLength`]
    /// when a view does not cover the shape; a launch error.
    pub fn attention(
        &self,
        stream: &CudaStream,
        shape: &SdpaShape,
        ops: SdpaOperands<'_, '_, u16>,
    ) -> Result<(), Error> {
        let context = "vit16_attn";
        let SdpaShape {
            batch,
            lq,
            lk,
            heads,
            head_dim,
            scale,
            causal,
        } = *shape;
        if batch == 0 || heads == 0 {
            return Err(unsupported(context, "empty attention shape"));
        }
        let strides = [
            ops.q.layout.pix,
            ops.q.layout.img,
            ops.k.layout.pix,
            ops.k.layout.img,
            ops.out.layout.pix,
            ops.out.layout.img,
        ];
        if !takes(shape, strides) {
            return Err(unsupported(
                context,
                format!(
                    "head width {head_dim} (32 or 64 only), causal {causal}, strides {strides:?} (multiples of 8)"
                ),
            ));
        }
        check_sdpa_views(context, shape, &ops)?;
        let dims = [u32_of(context, lq)?, u32_of(context, lk)?];
        let words = strides
            .iter()
            .map(|s| u32_of(context, *s))
            .collect::<Result<Vec<_>, _>>()?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, lq.div_ceil(16 * FLASH_WARPS))?,
                u32_of(context, heads)?,
                u32_of(context, batch)?,
            ),
            block_dim: (u32_of(context, 32 * FLASH_WARPS)?, 1, 1),
            shared_mem_bytes: u32_of(context, shared_bytes(head_dim))?,
        };
        let lens = [
            ops.q.data.len() as u64,
            ops.k.data.len() as u64,
            ops.v.data.len() as u64,
            ops.out.data.len() as u64,
        ];
        let function = if head_dim == 64 { &self.h64 } else { &self.h32 };
        let mut launch = stream.launch_builder(function);
        launch
            .arg(ops.q.data)
            .arg(&lens[0])
            .arg(ops.k.data)
            .arg(&lens[1])
            .arg(ops.v.data)
            .arg(&lens[2])
            .arg(&mut *ops.out.data)
            .arg(&lens[3])
            .arg(&dims[0])
            .arg(&dims[1])
            .arg(&scale);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernels are `vit16_attn_h*_f16` of `ABI`: four slices (pointer, `u64`
        // length), the `u32` query and key counts, the `f32` scale, then six `u32` strides, in the
        // order pushed; every view was checked against the shape; the grid is `(ceil(lq / 64),
        // heads, batch)` blocks of four warps with `shared_bytes(head_dim)` of dynamic shared
        // memory, each block writing only the output rows and head columns it owns.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
