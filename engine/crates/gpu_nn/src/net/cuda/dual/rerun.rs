//! The FP32 rerun of the images of an FP16 batch that overflowed (plan 06, lane B2).
//!
//! Only the flagged images run again, eagerly, on the arena the FP16 graphs use: no FP32 graph
//! exists, so none was captured at load and none is captured during traffic. The images are copied
//! on the card from the session's staged input into a small input of their own, so the rows of the
//! other images in the batch keep the FP16 bytes they were given and a video's answer does not
//! depend on its batch-mates. Chunks are as large as the arena allows ([`super::SessionShape`]).

use std::sync::Arc;

use cudakit::cudarc::driver::CudaSlice;
use gpu_runtime::{CudaDevice, ResidentTensor};

use super::{CudaRunError, PrecisionError};
use crate::net::cuda::run::{Bound, DeviceInput, Readback, Runner};
use crate::net::cuda::views::{Alias, alias_buffers};
use crate::shape::SuppressParams;

type Resident = Vec<Arc<ResidentTensor<CudaDevice>>>;

/// The FP32 launches of sizes `1..=k` on the session's arena, and what they read and write.
pub(super) struct Rerun {
    // Field order is drop order: the launches go before the buffers they use, the aliases before
    // the tensors they point into.
    bounds: Vec<Bound>,
    input: DeviceInput,
    aliases: Vec<Alias<u8>>,
    _weights: Resident,
    per_image: usize,
    rows_per_image: usize,
}

impl Rerun {
    /// The rerun of `bounds` (index `images - 1`) with the FP32 `weights` of the session.
    pub(super) fn new(
        runner: &Runner,
        bounds: Vec<Bound>,
        weights: Resident,
    ) -> Result<Self, PrecisionError> {
        let largest = bounds.last().ok_or_else(|| {
            PrecisionError::Batch("an FP16 session reruns at least one image".into())
        })?;
        let per_image = largest.plan().input_bytes / bounds.len();
        let rows_per_image = largest.plan().output.len / bounds.len();
        let input = runner.alloc_input(largest.plan().input_bytes)?;
        let buffers: Vec<_> = weights.iter().map(|t| t.buffer()).collect();
        let aliases = alias_buffers(runner.stream(), &buffers);
        Ok(Self {
            bounds,
            input,
            aliases,
            _weights: weights,
            per_image,
            rows_per_image,
        })
    }

    /// Runs `images` (positions in the batch `source` holds) in FP32 and writes each one's rows
    /// into `rows` (`[batch][rows][c]`) in place of its FP16 ones. `suppression` is the batch's
    /// settings by image (none for a model with no suppression): a chunk runs as a batch of its own,
    /// so each pass writes the settings of the images it holds, in the order it holds them.
    pub(super) fn fill(
        &mut self,
        (runner, source, readback): (&Runner, &DeviceInput, &mut Readback),
        (images, suppression): (&[usize], Option<&[SuppressParams]>),
        rows: &mut [f32],
    ) -> Result<(), CudaRunError> {
        let views: Vec<&CudaSlice<u8>> = self.aliases.iter().map(Alias::slice).collect();
        let step = self.bounds.len();
        for chunk in images.chunks(step) {
            runner.gather_images(source, (chunk, self.per_image), &mut self.input)?;
            if let Some(all) = suppression {
                let chosen = chunk
                    .iter()
                    .map(|image| {
                        all.get(*image).copied().ok_or_else(|| {
                            CudaRunError::Operands(format!(
                                "image {image} has no suppression settings"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                runner.set_suppression(&chosen)?;
            }
            let bound = &mut self.bounds[chunk.len() - 1];
            bound.run(runner, &self.input, &views)?;
            let read = bound.read(runner, readback)?;
            for (j, image) in chunk.iter().enumerate() {
                let (from, to) = (j * self.rows_per_image, image * self.rows_per_image);
                let want = read
                    .rows
                    .get(from..from + self.rows_per_image)
                    .zip(rows.get_mut(to..to + self.rows_per_image))
                    .ok_or_else(|| {
                        CudaRunError::Operands(format!("image {image} outside the batch rows"))
                    })?;
                want.1.copy_from_slice(want.0);
            }
        }
        Ok(())
    }
}
