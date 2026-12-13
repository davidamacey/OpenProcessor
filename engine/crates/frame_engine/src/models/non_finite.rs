//! What a batch whose FP16 pass reached a value that is not finite comes to: the call holding the
//! first flagged image fails alone with the plain reason `fp16_non_finite`, its flagged images are
//! counted in `op_frame_engine_model_fp16_non_finite`, and the runtime runs the other calls of the
//! batch again without it ([`Fault::Refused`]). Never silent, never answered from infinities, and
//! never run again on another precision or a second model (owner decision of 12 Dec: one precision
//! per loaded model). Both executors use it: the `rust` executor's sessions name the images their
//! casts flagged ([`gpu_nn::net::cuda::PrecisionError::NonFinite`]), the TensorRT executor's guard
//! flags its trunk outputs.
//!
//! A batch is several calls (jobs) of a number of images each, in order: an image is mapped to its
//! call by those counts. The refusal names the call by its place in the batch the run was given.

use gpu_nn::net::cuda::{DeviceSource, FP16_NON_FINITE};
use gpu_runtime::{Fault, ModelId};
use prometheus_client::metrics::counter::Counter;

use super::metrics::{ByModel, ModelMetrics};
use super::wired::fault;

/// The images per call of a batch of `batch` images read from `parts` (one part per call, in call
/// order), from the parts' byte counts; `None` when the parts are not whole images.
#[must_use]
pub fn images_per_call(parts: &[DeviceSource], batch: usize) -> Option<Vec<usize>> {
    let total: usize = parts.iter().map(|p| p.bytes).sum();
    if batch == 0 || !total.is_multiple_of(batch) {
        return None;
    }
    let per = total / batch;
    parts
        .iter()
        .map(|p| (per > 0 && p.bytes.is_multiple_of(per)).then(|| p.bytes / per))
        .collect()
}

/// The call (by place in the batch) that holds image `image`, for calls of `images` each.
fn call_of(image: usize, images: &[usize]) -> Option<usize> {
    let mut end = 0;
    images.iter().position(|n| {
        end += n;
        image < end
    })
}

/// The counter of one model's images that failed as not finite in FP16.
#[derive(Clone)]
pub struct NonFinite {
    model: String,
    images: Counter,
}

impl NonFinite {
    /// The counter of `model` in `metrics`.
    #[must_use]
    pub fn of(metrics: &ModelMetrics, model: &ModelId) -> Self {
        let by = ByModel {
            model: model.as_str().to_owned(),
        };
        Self {
            model: model.as_str().to_owned(),
            images: metrics.fp16_non_finite.get_or_create(&by).clone(),
        }
    }

    /// The fault of a run that failed: when `error` names the images an FP16 pass flagged
    /// (`flagged`), the call holding the first is refused with `fp16_non_finite` and its flagged
    /// images are counted; any other error is [`fault`]'s.
    pub fn fault(
        &self,
        error: &dyn std::error::Error,
        flagged: Option<&[usize]>,
        images: &[usize],
    ) -> Fault {
        match flagged {
            Some(flagged) => self.refuse(flagged, images),
            None => fault(error),
        }
    }

    /// The refusal of the call holding the first of `flagged` (images by position in a batch of
    /// calls of `images` each), with that call's flagged images counted. Flagged images that no
    /// call holds fail the whole batch: the counts and the run disagree.
    pub fn refuse(&self, flagged: &[usize], images: &[usize]) -> Fault {
        let Some(job) = flagged.first().and_then(|first| call_of(*first, images)) else {
            return Fault::Failed(format!(
                "{FP16_NON_FINITE}: {}: images {flagged:?} of a batch of calls of {images:?} images",
                self.model
            ));
        };
        let count = flagged
            .iter()
            .filter(|i| call_of(**i, images) == Some(job))
            .count();
        self.images.inc_by(count as u64);
        tracing::warn!(
            model = %self.model,
            images = count,
            "an FP16 pass reached a value that is not finite: the call fails with {FP16_NON_FINITE}"
        );
        Fault::Refused {
            job,
            message: format!(
                "{FP16_NON_FINITE}: {}: {count} image(s) of this call reached a value that is not finite in FP16",
                self.model
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counter() -> (ModelMetrics, NonFinite) {
        let metrics = ModelMetrics::default();
        let counted = NonFinite::of(&metrics, &ModelId::new("yolo"));
        (metrics, counted)
    }

    fn total(metrics: &ModelMetrics) -> u64 {
        metrics
            .fp16_non_finite
            .get_or_create(&ByModel {
                model: "yolo".into(),
            })
            .get()
    }

    #[test]
    fn an_image_is_mapped_to_its_call_by_the_parts_byte_counts() {
        let parts = [
            DeviceSource::new(0, 30),
            DeviceSource::new(100, 10),
            DeviceSource::new(200, 20),
        ];
        let images = images_per_call(&parts, 6).expect("whole images");
        assert_eq!(images, [3, 1, 2]);
        let calls: Vec<_> = (0..7).map(|i| call_of(i, &images)).collect();
        assert_eq!(
            calls,
            [Some(0), Some(0), Some(0), Some(1), Some(2), Some(2), None]
        );
        assert_eq!(images_per_call(&parts, 4), None, "not whole images");
        assert_eq!(images_per_call(&parts, 0), None);
    }

    #[test]
    fn the_call_of_the_first_flagged_image_fails_alone_and_its_images_are_counted() {
        let (metrics, counted) = counter();
        // calls of 3, 1 and 2 images; images 1 and 2 (call 0) and 5 (call 2) flagged
        let refused = counted.refuse(&[1, 2, 5], &[3, 1, 2]);
        match refused {
            Fault::Refused { job, message } => {
                assert_eq!(job, 0);
                assert!(message.starts_with("fp16_non_finite: yolo:"), "{message}");
                assert!(message.contains("2 image(s)"), "{message}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(total(&metrics), 2, "call 0's flagged images");
        // The batch run again without call 0 names image 1 of calls [1, 2]: call 1, one image.
        let again = counted.refuse(&[2], &[1, 2]);
        assert!(matches!(again, Fault::Refused { job: 1, .. }), "{again:?}");
        assert_eq!(total(&metrics), 3, "each flagged image counted once");
    }

    #[test]
    fn a_flagged_image_no_call_holds_fails_the_batch_and_an_other_error_is_not_a_refusal() {
        let (metrics, counted) = counter();
        let lost = counted.refuse(&[9], &[1, 2]);
        assert!(
            matches!(&lost, Fault::Failed(m) if m.starts_with("fp16_non_finite")),
            "{lost:?}"
        );
        assert_eq!(total(&metrics), 0);
        let other = std::io::Error::other("a launch failed");
        assert!(matches!(
            counted.fault(&other, None, &[1]),
            Fault::Failed(m) if m == "a launch failed"
        ));
    }
}
