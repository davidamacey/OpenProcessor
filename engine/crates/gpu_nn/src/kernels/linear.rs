//! The linear layer on cuBLASLt: `dst = src * weight^T (+ dst) + bias` over the tokens of a view,
//! one product per image so that an image's bits do not depend on the batch it travels in.
//!
//! cudakit's `Matmul` is a row-major `m x k` by `k x n` product with a fused epilogue and strides
//! between rows (cudakit 0.3.0, `matmul` module docs; <https://docs.rs/cudakit/0.3.0>). A `PyTorch`
//! `Linear` is `Matmul::linear(rows, outputs, inputs)` (weight stored `[outputs][inputs]` as the
//! `b` operand, transposed) with the `Bias` epilogue; the residual is `beta = 1` over a `c` that
//! already holds it, so the residual of a product is its own destination (cuBLASLt reads and
//! writes the same `c`), and the bias is added after `beta * c`, the order of
//! [`crate::reference::linear`]. FP32 operands in `Math::Fp32` (no TF32 rounding) unless the
//! runner is loaded for TF32 products ([`Linear::load`] with `Math::Tf32`): FP32 storage and
//! accumulation, the operands rounded to TF32's 10-bit mantissa on the tensor cores
//! (`CUBLAS_COMPUTE_32F_FAST_TF32`, cuBLAS 13 docs, `cublasComputeType_t`). TF32 keeps FP32's
//! 8-bit exponent, so a TF32 product overflows only where the FP32 one does: it needs no
//! rerun guard, unlike FP16 activations.
//!
//! The FP16 form ([`Linear::run`] at `u16`) is cudakit's `Operands::F16` with `Output::F16`:
//! `CUDA_R_16F` inputs, output and bias with `CUBLAS_COMPUTE_32F`, so the products accumulate in
//! FP32 and only the stored result is rounded to FP16 (cuBLAS 13 docs, `cublasGemmEx` and
//! `cublasLtMatmul`: the compute type is separate from the data types). cudakit keeps split-K
//! reductions that would sum in the 16-bit output type out of the heuristic's candidates, so the
//! accumulation stays FP32 whatever algorithm is picked. The weight, the bias and the residual a
//! product reads are FP16 too (the bias must be the output's type); a result past 65,504 is an
//! infinity, which the casts of the FP16 program flag.
//!
//! Batch invariance (plan section 9.2, BI-1): the algorithm is part of the plan, chosen once per
//! product key by cuBLASLt's first heuristic result, and the key here is the geometry of one
//! image (`rows`, `n`, `k`, the two row strides), never the batch. A batch is `batch` launches of
//! that one plan on the images' own slices, so an image alone and the same image in a batch run
//! the same kernel on the same bytes. The plans are built when a shape is first seen
//! (`MatmulCache` without tuning: the heuristic's first algorithm, which needs no stream work and
//! so is safe during a graph capture once the shape has been seen; cudakit's `MatmulCache`
//! docs). Persisting the algorithms (`gpu_runtime::PlanStore`) is wired by the engine, which may
//! `insert` plans into [`Linear::plans`].

pub use cudakit::Math;
use cudakit::cudarc::driver::{CudaView, CudaViewMut};
use cudakit::{
    Epilogue, Error, Gpu, Library, Matmul, MatmulCache, MatmulElement, Operands, Output, Scale,
};
use gpu_runtime::gated;

use super::attn::{Operand, Target};
use super::conv::{check_holds, view_len};
use super::launch::{Element, Precision, unsupported};
use crate::shape::LinearShape;

/// The views of a linear launch, in `T` (`f32`, or `u16` FP16 bits).
#[derive(Debug)]
pub struct LinearOperands<'a, 'b, T: Element = f32> {
    /// The input tokens, `shape.k` channels from the view's first channel and row.
    pub src: Operand<'a, T>,
    /// The weight `[n][k]` (`F.linear`'s layout), exactly `n * k` values.
    pub weight: &'a CudaView<'a, T>,
    /// One bias per output, `n` values.
    pub bias: &'a CudaView<'a, T>,
    /// The output, `shape.n` channels; with `accumulate` it also holds the residual.
    pub dst: Target<'a, 'b, T>,
    /// Add the product to what `dst` holds (`beta = 1`) instead of overwriting it.
    pub accumulate: bool,
}

/// The cuBLASLt product of one image's tokens: a `Linear` with the bias epilogue and the two row
/// strides of its views, FP32 operands multiplied at `math`.
#[must_use]
pub fn product(shape: &LinearShape, src_pix: usize, dst_pix: usize, math: Math) -> Matmul {
    Matmul::linear(shape.rows, shape.n, shape.k, Operands::F32(math))
        .with_epilogue(Epilogue::Bias)
        .with_strides(Some(src_pix), None, Some(dst_pix))
}

/// [`product`] for operands of `T`: FP16 operands, output and bias with FP32 accumulation for
/// `u16`, `math` for `f32`.
fn product_of<T: Element>(
    shape: &LinearShape,
    (src_pix, dst_pix): (usize, usize),
    math: Math,
) -> Matmul {
    match T::PRECISION {
        Precision::F32 => product(shape, src_pix, dst_pix, math),
        Precision::F16 => Matmul::linear(shape.rows, shape.n, shape.k, Operands::F16)
            .with_output(Output::F16)
            .with_epilogue(Epilogue::Bias)
            .with_strides(Some(src_pix), None, Some(dst_pix)),
    }
}

/// The linear launcher of one device: its plans, and cuBLASLt prepared on the device.
#[derive(Debug)]
pub struct Linear {
    plans: MatmulCache,
    math: Math,
}

impl Linear {
    /// Prepares cuBLASLt on `gpu` (its handle and workspace allocate here, never during a launch)
    /// for products multiplied at `math`.
    ///
    /// # Errors
    ///
    /// [`Error::LibraryForbidden`] under a driver-only profile, [`Error::LibraryUnavailable`]
    /// when cuBLASLt cannot be loaded.
    pub fn load(gpu: &Gpu, math: Math) -> Result<Self, Error> {
        gated::prepare(gpu, Library::CublasLt)?;
        Ok(Self {
            plans: MatmulCache::new(None),
            math,
        })
    }

    /// The precision the products multiply at.
    #[must_use]
    pub fn math(&self) -> Math {
        self.math
    }

    /// The plans built so far.
    #[must_use]
    pub fn plans(&self) -> &MatmulCache {
        &self.plans
    }

    /// Queues the products of `shape`, one per image, on `gpu`'s stream.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape or a row stride below the channels;
    /// [`Error::BufferLength`] when a view does not cover the shape; cuBLASLt's error, including
    /// a pointer that is not 16-byte aligned ([`cudakit::MATMUL_ALIGNMENT`]).
    pub fn run<T: Element + MatmulElement>(
        &self,
        gpu: &Gpu,
        shape: &LinearShape,
        ops: LinearOperands<'_, '_, T>,
    ) -> Result<(), Error> {
        let context = "linear";
        let LinearShape { batch, rows, k, n } = *shape;
        if batch == 0 || rows == 0 || k == 0 || n == 0 {
            return Err(unsupported(context, "empty shape"));
        }
        let (src, dst) = (ops.src.layout, ops.dst.layout);
        if src.pix < k || dst.pix < n {
            return Err(unsupported(
                context,
                "a row stride below the channels of the view",
            ));
        }
        check_holds(context, view_len(src, batch, rows, k), ops.src.data.len())?;
        check_holds(context, view_len(dst, batch, rows, n), ops.dst.data.len())?;
        // cuBLASLt checks each buffer for exactly its stored matrix.
        let weight = exact(ops.weight, n * k)?;
        let bias = exact(ops.bias, n)?;
        let plan = self
            .plans
            .plan(gpu, product_of::<T>(shape, (src.pix, dst.pix), self.math))?;
        let scale = if ops.accumulate {
            Scale::ACCUMULATE
        } else {
            Scale::OVERWRITE
        };
        let (a_len, c_len) = ((rows - 1) * src.pix + k, (rows - 1) * dst.pix + n);
        for image in 0..batch {
            let (a_at, c_at) = (image * src.img, image * dst.img);
            let a = ops
                .src
                .data
                .try_slice(a_at..a_at + a_len)
                .ok_or_else(|| unsupported(context, "an input image out of range"))?;
            let mut c = slice_mut(ops.dst.data, c_at, c_len)
                .ok_or_else(|| unsupported(context, "an output image out of range"))?;
            gpu.matmul_bias(&plan, scale, &a, &weight, &bias, &mut c)?;
        }
        Ok(())
    }
}

/// The first `len` elements of `view`.
fn exact<'v, T: Element>(view: &'v CudaView<'_, T>, len: usize) -> Result<CudaView<'v, T>, Error> {
    check_holds("linear", len, view.len())?;
    view.try_slice(0..len)
        .ok_or_else(|| unsupported("linear", "a weight view out of range"))
}

fn slice_mut<'v, T: Element>(
    view: &'v mut CudaViewMut<'_, T>,
    at: usize,
    len: usize,
) -> Option<CudaViewMut<'v, T>> {
    view.try_slice_mut(at..at + len)
}
