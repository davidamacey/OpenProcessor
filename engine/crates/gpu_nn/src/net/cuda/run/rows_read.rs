//! The compact read of an output buffer (plan 06 K3, lane E3): instead of copying every row of a
//! pass to the host, the rows whose key columns are at or above a floor are gathered on the card
//! by `norm_rows_above_f32` and only those, with their counts, are copied.
//!
//! The face detector's program returns 8,400 cells of 30 floats per image (16,800 anchors); a
//! caller that decodes only the anchors scoring at or above its threshold reads a few hundred
//! rows. A cell holds several anchors, so one launch per key column (the anchors' score columns)
//! gathers the cells any anchor of which is at or above the floor; the host merges the lists.
//!
//! The kernel's contract is kept here: the counts are zeroed on the session's stream first, the
//! launches run on that stream after the replay and before the copy, and one wait ends the read.
//! A row list is a set, in no order. An image with more rows at or above the floor than `cap` in
//! some key is read whole, the way a full read would have: [`ImageRows::Whole`]. An image the FP16
//! casts flagged is not an answer at all ([`CompactRead::images`] holds `None` for it): the caller
//! reruns it in FP32 and reads that rerun whole, as it does for a full read.
//!
//! The copy goes through the session's one pinned block ([`Readback`]), which is large enough: a
//! compact read is smaller than the full read the block was sized for.
//!
//! Docs read: CUDA Driver API, "Memory management" (`cuMemsetD32Async`, `cuMemcpyDtoHAsync`) and
//! "Stream management"; cudarc 0.19.10 `CudaView::transmute` and `CudaStream::memset_zeros`; the
//! `norm_rows_above_f32` contract in `kernels::norm`.

use cudakit::cudarc::driver::{CudaSlice, CudaView};

use super::readback::KeptLayout;
use super::{Bound, CudaRunError, Readback, Runner};
use crate::kernels::norm::RowsShape;

/// What a compact read gathers: the key columns, the floor, the cap and the width of a row.
#[derive(Debug, Clone, PartialEq)]
pub struct RowsReadSpec {
    /// Floats per row of the program's output buffer (`anchors * 15` for the face detector).
    pub width: usize,
    /// The columns compared with `floor`, one launch each; a row is kept when any is at or above it.
    pub keys: Vec<usize>,
    /// A row whose key is at or above this is kept; a NaN key never is.
    pub floor: f32,
    /// The most rows read per image and key; a count above it reads the image whole.
    pub cap: usize,
}

/// The rows of one image a compact read kept.
#[derive(Debug, Clone, PartialEq)]
pub struct KeptRows {
    /// The index of each row in the image's output buffer. A row kept by two keys is listed
    /// twice; the order is the warps' and carries no meaning.
    pub ids: Vec<u32>,
    /// The rows' values, [`RowsReadSpec::width`] floats each, in the order of `ids`.
    pub values: Vec<f32>,
}

/// One image's answer to a compact read.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageRows {
    /// The rows at or above the floor; no row of this image is above the floor but absent.
    Kept(KeptRows),
    /// Every row of the image (a crowd above the cap, or an FP32 rerun).
    Whole(Vec<f32>),
}

/// What one pass answered to a compact read.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactRead {
    /// Each image's rows; `None` for an image whose FP16 casts flagged a value FP16 cannot hold.
    pub images: Vec<Option<ImageRows>>,
    /// The flagged images, by position in the batch.
    pub flagged: Vec<usize>,
}

/// A compact read taken from the block before its crowded images are read whole
/// ([`Bound::take_compact`]).
#[derive(Debug)]
pub(in crate::net::cuda) struct KeptImages {
    /// Each image's kept rows; `None` for a flagged image and for a crowded one, until filled.
    pub images: Vec<Option<ImageRows>>,
    /// The images above the cap in some key, by position.
    pub crowded: Vec<usize>,
    /// The flagged images, by position.
    pub flagged: Vec<usize>,
}

/// The device buffers of a compact read, sized for the session's largest batch.
pub struct RowsRead {
    spec: RowsReadSpec,
    max_batch: usize,
    /// `[key][max_batch]` row counts.
    counts: CudaSlice<u32>,
    /// `[key][max_batch][cap][width + 1]`: each row's index as bits, then its values.
    out: CudaSlice<f32>,
}

impl std::fmt::Debug for RowsRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowsRead")
            .field("spec", &self.spec)
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl RowsRead {
    /// The buffers for `spec` and batches of up to `max_batch` images.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for an empty width, no key, a key outside the row, a cap of 0, a
    /// NaN floor or a batch past the launch limit; [`CudaRunError::Driver`] when an allocation fails.
    pub fn new(
        runner: &Runner,
        spec: RowsReadSpec,
        max_batch: usize,
    ) -> Result<Self, CudaRunError> {
        let bad = spec.width == 0
            || spec.keys.is_empty()
            || spec.keys.iter().any(|k| *k >= spec.width)
            || spec.cap == 0
            || spec.floor.is_nan()
            || max_batch == 0
            || max_batch > crate::kernels::norm::MAX_GRID_Y;
        if bad {
            return Err(CudaRunError::Operands(format!(
                "a compact read of {spec:?} for batches of up to {max_batch}"
            )));
        }
        let keys = spec.keys.len();
        let counts = runner.stream.alloc_zeros::<u32>(keys * max_batch)?;
        let out = runner
            .stream
            .alloc_zeros::<f32>(keys * max_batch * spec.cap * (spec.width + 1))?;
        Ok(Self {
            spec,
            max_batch,
            counts,
            out,
        })
    }

    /// What this read gathers.
    #[must_use]
    pub fn spec(&self) -> &RowsReadSpec {
        &self.spec
    }

    /// The bytes one pass of `batch` images copies to the host: the overflow words, the counts and
    /// the row lists.
    fn bytes(&self, batch: usize, flags: bool) -> usize {
        let keys = self.spec.keys.len();
        let lists = batch * self.spec.cap * (self.spec.width + 1);
        4 * (usize::from(flags) * batch + keys * batch + keys * lists)
    }
}

impl Bound {
    /// Waits for the queued pass of `self` and returns, instead of every row, the rows `rows` was
    /// set to gather. The pass must have been queued on `runner`'s stream already.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] when the output is not whole rows of `rows`' width, the batch is
    /// past what `rows` was sized for, or `readback` is too small; a launcher's or the driver's error.
    pub fn read_compact(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        rows: &mut RowsRead,
    ) -> Result<CompactRead, CudaRunError> {
        self.read_compact_with(runner, readback, rows, self.flag.as_ref())
    }

    /// [`Self::read_compact`] with the overflow words of a buffer the caller owns (the trunk
    /// session's non-finite flags, zeroed and set on this stream) in the same pinned download: one
    /// wait, the kept rows and the flagged images together.
    ///
    /// # Errors
    ///
    /// As [`Self::read_compact`]; also [`CudaRunError::Operands`] for a plan that has casts and so
    /// flags of its own.
    pub(in crate::net::cuda) fn read_compact_flagged(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        rows: &mut RowsRead,
        flags: &CudaSlice<u32>,
    ) -> Result<CompactRead, CudaRunError> {
        if self.flag.is_some() {
            return Err(CudaRunError::Operands(
                "a plan with casts has flags of its own".to_owned(),
            ));
        }
        self.read_compact_with(runner, readback, rows, Some(flags))
    }

    fn read_compact_with(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        rows: &mut RowsRead,
        flags: Option<&CudaSlice<u32>>,
    ) -> Result<CompactRead, CudaRunError> {
        let layout = self.queue_compact(runner, readback, rows, flags)?;
        runner.stream.synchronize()?;
        let kept = self.take_compact(readback, rows, &layout)?;
        self.fill_crowded(runner, readback, kept)
    }

    /// Queues the compact read of the pass queued before it on `runner`'s stream: the counts
    /// zeroed, one gather per key, and the copies of the flags, counts and lists into `readback`.
    /// Nothing is waited for; [`Self::take_compact`] reads the block once the copies are complete.
    ///
    /// # Errors
    ///
    /// As [`Self::read_compact`], less the wait's.
    pub(in crate::net::cuda) fn queue_compact(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        rows: &mut RowsRead,
        flags: Option<&CudaSlice<u32>>,
    ) -> Result<KeptLayout, CudaRunError> {
        let batch = self.plan.batch;
        let spec = &rows.spec;
        let per_image = self.plan.output.len / batch.max(1);
        if batch == 0 || batch > rows.max_batch || !self.compact_fits(rows) {
            return Err(CudaRunError::Operands(format!(
                "an output of {per_image} floats per image of {batch} for rows of {}",
                spec.width
            )));
        }
        let shape = RowsShape {
            batch,
            rows: per_image / spec.width,
            width: spec.width,
        };
        let stride = spec.width + 1;
        let list = batch * spec.cap * stride;
        let whole = self.output_region()?;
        // SAFETY: the output span is `batch * per_image` `f32` values the pass wrote, 4-aligned by
        // the plan (every output span is an f32 span); `transmute` returns `None` when the view
        // is shorter than the length asked.
        #[expect(unsafe_code, reason = "an f32 view of the arena's f32 output span")]
        let src = unsafe { whole.transmute::<f32>(batch * per_image) }.ok_or_else(|| {
            CudaRunError::Operands("the output span is shorter than its rows".into())
        })?;
        runner.stream.memset_zeros(&mut rows.counts)?;
        for (k, &key) in spec.keys.iter().enumerate() {
            let mut counts = rows
                .counts
                .slice_mut(k * rows.max_batch..k * rows.max_batch + batch);
            let first = k * rows.max_batch * spec.cap * stride;
            let mut out = rows.out.slice_mut(first..first + list);
            runner.norm().rows_above(
                &runner.stream,
                &src,
                shape,
                (key, spec.floor, spec.cap),
                &mut out,
                &mut counts,
            )?;
        }
        let counts: Vec<CudaView<'_, u32>> = (0..spec.keys.len())
            .map(|k| {
                rows.counts
                    .slice(k * rows.max_batch..k * rows.max_batch + batch)
            })
            .collect();
        let lists: Vec<CudaView<'_, f32>> = (0..spec.keys.len())
            .map(|k| {
                let first = k * rows.max_batch * spec.cap * stride;
                rows.out.slice(first..first + list)
            })
            .collect();
        readback.queue_kept(runner.stream(), flags, &counts, &lists)
    }

    /// Each image's kept rows from the copies [`Self::queue_compact`] queued, which the caller
    /// has waited for. An image above the cap in some key is named in [`KeptImages::crowded`] and
    /// left `None`, as a flagged one is: its whole rows are read from the arena by
    /// [`Self::fill_crowded`] while it still holds this pass's output.
    ///
    /// # Errors
    ///
    /// [`CudaRunError::Operands`] for a layout larger than the block.
    pub(in crate::net::cuda) fn take_compact(
        &self,
        readback: &mut Readback,
        rows: &RowsRead,
        layout: &KeptLayout,
    ) -> Result<KeptImages, CudaRunError> {
        let batch = self.plan.batch;
        let spec = &rows.spec;
        let stride = spec.width + 1;
        let got = readback.take_kept(layout)?;
        let mut images = Vec::with_capacity(batch);
        let mut crowded = Vec::new();
        for image in 0..batch {
            if got.flagged.contains(&image) {
                images.push(None);
                continue;
            }
            if got.counts.iter().any(|c| c[image] as usize > spec.cap) {
                crowded.push(image);
                images.push(None);
                continue;
            }
            let mut kept = KeptRows {
                ids: Vec::new(),
                values: Vec::new(),
            };
            for (counts, rows_of) in got.counts.iter().zip(&got.lists) {
                for slot in 0..counts[image] as usize {
                    let at = (image * spec.cap + slot) * stride;
                    kept.ids.push(rows_of[at].to_bits());
                    kept.values.extend_from_slice(&rows_of[at + 1..at + stride]);
                }
            }
            images.push(Some(ImageRows::Kept(kept)));
        }
        Ok(KeptImages {
            images,
            crowded,
            flagged: got.flagged,
        })
    }

    /// `kept` with each crowded image read whole from the arena, which must still hold the output
    /// of the pass `kept` was read from (no pass queued after it on the stream).
    ///
    /// # Errors
    ///
    /// The driver's error for a failed copy.
    pub(in crate::net::cuda) fn fill_crowded(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        kept: KeptImages,
    ) -> Result<CompactRead, CudaRunError> {
        let KeptImages {
            mut images,
            crowded,
            flagged,
        } = kept;
        let per_image = self.plan.output.len / self.plan.batch.max(1);
        for image in crowded {
            images[image] = Some(ImageRows::Whole(
                self.read_image(runner, readback, image, per_image)?,
            ));
        }
        Ok(CompactRead { images, flagged })
    }

    /// Every row of `image` of the pass just run (the output stays in the arena until the next
    /// pass).
    fn read_image(
        &self,
        runner: &Runner,
        readback: &mut Readback,
        image: usize,
        per_image: usize,
    ) -> Result<Vec<f32>, CudaRunError> {
        let out = self.plan.output;
        let first = usize::try_from(out.byte).map_err(|_| {
            CudaRunError::Operands("the output is outside the address space".into())
        })? + image * per_image * 4;
        let region = self.arena.buffer.slice(first..first + per_image * 4);
        Ok(readback.download(runner.stream(), None, &region)?.rows)
    }

    /// The overflow words the pass's casts set, one per image; `None` for a pass with no casts.
    pub(in crate::net::cuda) fn flags(&self) -> Option<&CudaSlice<u32>> {
        self.flag.as_ref()
    }

    /// Whether the output is whole rows of `rows`' width, which a compact read needs.
    #[must_use]
    pub fn compact_fits(&self, rows: &RowsRead) -> bool {
        let per_image = self.plan.output.len / self.plan.batch.max(1);
        per_image != 0 && per_image.is_multiple_of(rows.spec.width)
    }

    /// The bytes [`Self::read_compact`] copies for `rows`.
    #[must_use]
    pub fn compact_bytes(&self, rows: &RowsRead) -> usize {
        rows.bytes(self.plan.batch, self.flag.is_some())
    }
}
