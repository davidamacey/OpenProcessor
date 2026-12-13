//! The linear layer on cuBLASLt: `dst = src * weight^T (+ dst) + bias` over the tokens of a view,
//! one product over the batch where its bits cannot change, else one per image.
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
//! overflow guard, unlike FP16 activations.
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
//! image (`rows`, `n`, `k`, the two row strides), never the batch. The plans are built when a shape
//! is first seen (`MatmulCache` without tuning: the heuristic's first algorithm, which needs no
//! stream work and so is safe during a graph capture once the shape has been seen; cudakit's
//! `MatmulCache` docs). Persisting the algorithms (`gpu_runtime::PlanStore`) is wired by the
//! engine, which may `insert` plans into [`Linear::plans`].
//!
//! One launch over the batch (plan 12, card F2): when the images' rows follow each other
//! ([`images_are_contiguous`]) and the per-image algorithm does not split the reduction axis
//! ([`fold_refusal`]), a batch is one product of `batch * rows` rows run with that same algorithm
//! (`cublasLtMatmulAlgoCheck` through cudakit's `matmul_plan_with` refuses one that cannot take
//! it). Each output element is then summed inside one tile in K order whatever the row count,
//! so an image alone and the same image in a batch still run the same arithmetic on the same
//! bytes; `tests/gpu/linear.rs` compares the bytes against the per-image launches for every
//! linear shape of the product's models. A batch that cannot fold (a gap between images, a
//! split-K algorithm, a refused check) runs `batch` launches of the per-image plan, and the
//! reason is logged once per product.
//!
//! Docs read: cudakit 0.3.0 `matmul` (`Matmul`, `MatmulCache`, `matmul_plan_with`,
//! `matmul_algo_config`, `AlgoConfig`); cuBLAS 13.10 `cublasLtMatmulAlgoCheck` and
//! `cublasLtMatmulAlgoConfigAttributes_t` (`CUBLASLT_ALGO_CONFIG_SPLITK_NUM`, `cublasLt.h` of the
//! CUDA 13.5 toolkit; the header has no stream-K attribute, so a stream-K algorithm is caught
//! only by the byte test); cuBLAS 13 section 2.1.4 (reproducibility is per toolkit version and
//! architecture, not across row counts).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

pub use cudakit::Math;
use cudakit::cudarc::driver::{CudaView, CudaViewMut};
use cudakit::{
    Epilogue, Error, Gpu, Library, Matmul, MatmulAlgo, MatmulCache, MatmulElement, MatmulPlan,
    Operands, Output, Scale,
};
use gpu_runtime::gated;

use super::attn::{Operand, Target};
use super::conv::{check_holds, view_len};
use super::launch::{Element, Precision, unsupported};
use crate::shape::{Layout, LinearShape};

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

/// Whether the `batch` images of a launch form one matrix: each image's rows follow the last
/// image's rows at the same row stride, for the source and for the destination
/// (`layout.img == rows * layout.pix`). Then image `i`'s first row is row `i * rows` of one
/// `batch * rows` matrix with the same row stride, and one product covers the batch.
#[must_use]
pub fn images_are_contiguous(shape: &LinearShape, src: Layout, dst: Layout) -> bool {
    src.img == shape.rows * src.pix && dst.img == shape.rows * dst.pix
}

/// `per_image` run over `batch` images as one product: the rows of the images stacked, every
/// other part of the key (the row strides, the epilogue, the operand types) unchanged.
#[must_use]
pub fn folded_product(per_image: &Matmul, batch: usize) -> Matmul {
    Matmul::new(
        per_image.m * batch,
        per_image.n,
        per_image.k,
        per_image.operands,
    )
    .transposed(per_image.a_transposed, per_image.b_transposed)
    .with_output(per_image.output)
    .with_epilogue(per_image.epilogue)
    .with_strides(per_image.a_stride, per_image.b_stride, per_image.c_stride)
}

/// Why a per-image algorithm may not be run over the stacked rows, or `None` when it may: only an
/// algorithm that does not split the reduction axis (`CUBLASLT_ALGO_CONFIG_SPLITK_NUM` of 1) sums
/// each output element inside one tile in K order, whatever the row count.
#[must_use]
pub fn fold_refusal(split_k: i64) -> Option<&'static str> {
    (split_k != 1).then_some("the algorithm splits the reduction axis")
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
        Precision::F16 => fp16_product(shape, src_pix, dst_pix).with_epilogue(Epilogue::Bias),
    }
}

/// The FP16 product of [`product_of`] with the epilogue left for the caller to set.
fn fp16_product(shape: &LinearShape, src_pix: usize, dst_pix: usize) -> Matmul {
    Matmul::linear(shape.rows, shape.n, shape.k, Operands::F16)
        .with_output(Output::F16)
        .with_strides(Some(src_pix), None, Some(dst_pix))
}

/// The FP16 product with the bias and then GELU in its epilogue
/// (`CUBLASLT_EPILOGUE_GELU_BIAS`): what [`Linear::run_gelu`] launches.
#[must_use]
pub fn gelu_bias_product(shape: &LinearShape, src_pix: usize, dst_pix: usize) -> Matmul {
    fp16_product(shape, src_pix, dst_pix).with_epilogue(Epilogue::GeluBias)
}

/// The linear launcher of one device: its plans, and cuBLASLt prepared on the device.
#[derive(Debug)]
pub struct Linear {
    plans: MatmulCache,
    math: Math,
    folded: Mutex<HashMap<Matmul, Folded>>,
}

/// What a batched product key resolved to: the per-image algorithm it was resolved for, and the
/// plan that runs it over the stacked rows, or `None` when the images keep their own launches.
#[derive(Debug)]
struct Folded {
    algo: MatmulAlgo,
    plan: Result<Arc<MatmulPlan>, String>,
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
            folded: Mutex::default(),
        })
    }

    /// How many batched products run as one launch over the batch, and why each of the others
    /// keeps a launch per image: what a test or a log line asks to know.
    #[must_use]
    pub fn folds(&self) -> (usize, Vec<String>) {
        let folded = self.folded.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = folded
            .values()
            .filter_map(|f| f.plan.as_ref().err().cloned())
            .collect();
        let count = folded.values().filter(|f| f.plan.is_ok()).count();
        (count, kept)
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

    /// The plan that runs `per_image`'s algorithm over `batch` images' stacked rows, or `None`
    /// when the images keep their own launches (the reason is logged once per product).
    ///
    /// The algorithm is the per-image plan's, never a choice for the larger product, so the
    /// tile, stages and reduction scheme are the ones an image alone runs; with no split-K each
    /// output element is summed inside one tile in K order and the bytes do not depend on how
    /// many rows travel with it (cuBLAS 13 docs, `cublasLtMatmulAlgoConfigAttributes_t`;
    /// `tests/gpu/linear.rs` proves it per shape on a card).
    fn folded_plan(
        &self,
        gpu: &Gpu,
        per_image: &MatmulPlan,
        batch: usize,
    ) -> Result<Option<Arc<MatmulPlan>>, Error> {
        let spec = folded_product(&per_image.spec(), batch);
        let algo = per_image.algo();
        let mut folded = self.folded.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = folded.get(&spec)
            && known.algo == algo
        {
            return Ok(known.plan.as_ref().ok().cloned());
        }
        let plan = match Self::fold_plan(gpu, &spec, algo) {
            Ok(plan) => Ok(Arc::new(plan)),
            Err(FoldError::Refused(why)) => {
                tracing::info!(?spec, %why, "linear: the images of a batch keep one launch each");
                Err(why)
            }
            Err(FoldError::Device(error)) => return Err(error),
        };
        let usable = plan.as_ref().ok().cloned();
        folded.insert(spec, Folded { algo, plan });
        Ok(usable)
    }

    fn fold_plan(gpu: &Gpu, spec: &Matmul, algo: MatmulAlgo) -> Result<MatmulPlan, FoldError> {
        let config = gpu.matmul_algo_config(algo)?;
        if let Some(why) = fold_refusal(config.split_k) {
            return Err(FoldError::Refused(format!("{why} ({config})")));
        }
        // `cublasLtMatmulAlgoCheck` through cudakit: an algorithm that cannot take the larger
        // product is refused here, not at launch.
        match gpu.matmul_plan_with(*spec, algo) {
            Ok(plan) => Ok(plan),
            Err(Error::Unsupported { reason, .. }) => Err(FoldError::Refused(reason)),
            Err(error) => Err(FoldError::Device(error)),
        }
    }

    /// Queues the products of `shape` on `gpu`'s stream: one over the whole batch when its images
    /// fold (module docs), else one per image.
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
        self.launch(gpu, shape, ops, false)
    }

    /// [`Linear::run`] with GELU applied after the bias inside the product's epilogue, in FP16
    /// only. cuBLASLt's GELU is the tanh approximation (cuBLAS 13.5 `cublasLtEpilogue_t`
    /// `CUBLASLT_EPILOGUE_GELU_BIAS`: "apply Bias and then GELU transform"; cudakit 0.3.0
    /// `Epilogue` docs name the tanh form), not the exact erf of [`crate::kernels::gelu::Gelu`], so
    /// a caller takes it only where the model's own bars hold with it.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for FP32 operands or for `accumulate` (the residual would be added
    /// before the GELU); otherwise as [`Linear::run`].
    pub fn run_gelu<T: Element + MatmulElement>(
        &self,
        gpu: &Gpu,
        shape: &LinearShape,
        ops: LinearOperands<'_, '_, T>,
    ) -> Result<(), Error> {
        if T::PRECISION != Precision::F16 {
            return Err(unsupported(
                "linear",
                "a GELU epilogue is the FP16 form only",
            ));
        }
        if ops.accumulate {
            return Err(unsupported(
                "linear",
                "a GELU epilogue cannot follow a residual add",
            ));
        }
        self.launch(gpu, shape, ops, true)
    }

    fn launch<T: Element + MatmulElement>(
        &self,
        gpu: &Gpu,
        shape: &LinearShape,
        ops: LinearOperands<'_, '_, T>,
        gelu: bool,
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
        let spec = if gelu {
            gelu_bias_product(shape, src.pix, dst.pix)
        } else {
            product_of::<T>(shape, (src.pix, dst.pix), self.math)
        };
        let plan = self.plans.plan(gpu, spec)?;
        let scale = if ops.accumulate {
            Scale::ACCUMULATE
        } else {
            Scale::OVERWRITE
        };
        if batch > 1
            && images_are_contiguous(shape, src, dst)
            && let Some(folded) = self.folded_plan(gpu, &plan, batch)?
        {
            let (a_len, c_len) = (
                (batch * rows - 1) * src.pix + k,
                (batch * rows - 1) * dst.pix + n,
            );
            let a = ops
                .src
                .data
                .try_slice(0..a_len)
                .ok_or_else(|| unsupported(context, "the input rows out of range"))?;
            let mut c = slice_mut(ops.dst.data, 0, c_len)
                .ok_or_else(|| unsupported(context, "the output rows out of range"))?;
            return gpu.matmul_bias(&folded, scale, &a, &weight, &bias, &mut c);
        }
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

/// Why a batched plan was not built.
enum FoldError {
    /// The algorithm may not run the stacked rows: the images keep their launches.
    Refused(String),
    /// cuBLASLt or the driver failed: the launch fails.
    Device(Error),
}

impl From<Error> for FoldError {
    fn from(error: Error) -> Self {
        Self::Device(error)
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
