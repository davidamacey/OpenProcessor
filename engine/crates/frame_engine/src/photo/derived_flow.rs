//! The derived files of one photo inside its flow (`derived` input of the request, section 7 of
//! the interface): the plain crop of each detected object, the variant cuts and the thumbnails
//! are written to the store instead of answered as JPEG bytes, and the photo answers their names
//! (`derived_names`: crops in detection order, then cuts in the order given, then thumbnails),
//! and the photo's ThumbHash placeholder (`thumbhash`, made from the same frame by the rendition
//! job and encoded on the finish pool).
//!
//! The files are made by the jobs the flow already has (the crop and rendition jobs) or, for a
//! variant cut, by [`Device::cut_jpeg`]; the files of one kind are written together once their jobs
//! are collected, at most [`WRITES_PER_PHOTO`] at a time: each write waits for the disk to have it
//! (a sync of the file and of its folder), so one after the other a photo with 40 objects held its
//! place in the engine for 11 s on a RAID of hard disks.
//! A failed write fails the photo with `derived_failed` and the other photos go on.

use std::sync::Arc;

use bytes::Bytes;
use gpu_frame::{Chroma, JobHandle};
use op_storage::keys::DerivedKind;
use tokio::task::JoinSet;

use super::clock::{CROP_COPY, CROP_JPEG, DERIVATIVE_RENDER};
use super::cut::{self, Cut};
use super::derived_files::{
    DerivedRequest, DerivedStore, WriteError, crop_name, rendition_file_name,
};
use super::device::{CutSpec, Device};
use super::rounds::Work;
use super::{PhotoFlow, Stop, engine, job_failed};
use crate::branches::crops::CropJpeg;
use crate::branches::derivatives::{self, Pixels};
use crate::fault::GpuFault;
use crate::pipeline::{Photo, Tensor};
use crate::wire::plan::RenditionSpec;

/// The output that names the files a photo wrote.
pub const DERIVED_NAMES: &str = "derived_names";

/// Files of one photo being written at a time. Syncs that wait together share a journal commit: 214
/// small files of 16 photos took 13 to 24 s one at a time per photo and 1 to 2 s with 16.
const WRITES_PER_PHOTO: usize = 16;

/// The variant cuts in flight, each with the file name it is written under.
pub(super) type CutsInFlight = Vec<(String, JobHandle<Result<CropJpeg, GpuFault>>)>;

/// One photo's derived files while its flow runs.
pub(super) struct DerivedWork {
    store: Arc<DerivedStore>,
    request: Arc<DerivedRequest>,
    /// The normalised boxes the plain crops are named by, in the order of the crop jobs.
    plain: Vec<[f64; 4]>,
    /// The names written so far, by group, in the order the answer lists them.
    crops: Vec<String>,
    cuts: Vec<String>,
    thumbs: Vec<String>,
    /// The placeholder's hash; none when the photo could not give one.
    thumbhash: Option<Vec<u8>>,
}

impl DerivedWork {
    fn new(store: Arc<DerivedStore>, request: DerivedRequest) -> Self {
        Self {
            store,
            request: Arc::new(request),
            plain: Vec::new(),
            crops: Vec::new(),
            cuts: Vec::new(),
            thumbs: Vec::new(),
            thumbhash: None,
        }
    }

    /// The chroma subsampling of the request's thumbnails.
    pub(super) fn chroma(&self) -> Chroma {
        self.request.jpeg.chroma()
    }

    /// Write `files`, at most [`WRITES_PER_PHOTO`] at a time, and answer their names in the order
    /// given; a store failure is the photo's `derived_failed`, and ends the writes under way.
    async fn write(
        &self,
        kind: DerivedKind,
        files: Vec<(String, Bytes)>,
    ) -> Result<Vec<String>, Stop> {
        let names = files.iter().map(|(name, _)| name.clone()).collect();
        let mut waiting = files.into_iter();
        let mut writes = JoinSet::new();
        loop {
            while writes.len() < WRITES_PER_PHOTO
                && let Some((name, bytes)) = waiting.next()
            {
                let (store, request) = (Arc::clone(&self.store), Arc::clone(&self.request));
                writes.spawn(async move { store.write(&request, kind, &name, bytes).await });
            }
            match writes.join_next().await {
                None => return Ok(names),
                Some(Ok(Ok(()))) => {}
                Some(Ok(Err(e @ WriteError::Store(_)))) => {
                    tracing::warn!("{e}");
                    return Err(Stop::Status("derived_failed"));
                }
                Some(Ok(Err(e @ WriteError::Key(_)))) => return Err(engine(e)),
                Some(Err(e)) => return Err(engine(e)),
            }
        }
    }

    /// The answer's `derived_names`, then its `thumbhash` when the photo has one.
    pub fn into_outputs(self) -> Vec<(String, Tensor)> {
        let names = [self.crops, self.cuts, self.thumbs].concat();
        let mut outputs = vec![(
            DERIVED_NAMES.to_owned(),
            Tensor::Bytes(names.into_iter().map(Bytes::from).collect()),
        )];
        outputs.extend(self.thumbhash.map(derivatives::thumbhash_output));
        outputs
    }
}

/// The renditions a photo makes: the request's `derived.renditions` when it carries `derived`,
/// else the plan's `derivatives`.
pub(super) fn rendition_specs(photo: &Photo) -> Vec<RenditionSpec> {
    match &photo.derived {
        Some(d) => d
            .renditions
            .iter()
            .map(|r| RenditionSpec {
                name: r.name.to_owned(),
                side: r.long_side,
                quality: u32::from(d.jpeg.quality(r)),
                format: "jpeg".to_owned(),
            })
            .collect(),
        None => photo.plan.derivatives.clone(),
    }
}

impl<D: Device, B> PhotoFlow<D, B> {
    /// The derived work of `photo`: none without a `derived` input; the engine's store when it
    /// has one (the front already refused the request when it has not).
    pub(super) fn derived_work(&self, photo: &Photo) -> Result<Option<DerivedWork>, Stop> {
        let Some(request) = &photo.derived else {
            return Ok(None);
        };
        let store = self
            .derived
            .clone()
            .ok_or_else(|| engine("derived_store_missing: the engine has no store"))?;
        Ok(Some(DerivedWork::new(store, request.clone())))
    }
}

impl<D: Device> Work<'_, D> {
    /// The boxes the plain crops are named by, once the rectangles round 2 cuts are known.
    pub(super) fn note_plain_boxes(&mut self, photo: &Photo, cut: Option<&Cut>) {
        if let (Some(d), Some(cut)) = (self.derived.as_mut(), cut) {
            d.plain = cut::plain_boxes(photo.boxes.as_deref(), &cut.frame_boxes, self.size);
        }
    }

    /// Start one job per variant cut of the request on the finish pool.
    pub(super) fn start_cuts(&self, frame: &Arc<D::Frame>) -> Result<CutsInFlight, Stop> {
        let Some(d) = &self.derived else {
            return Ok(Vec::new());
        };
        d.request
            .cuts
            .iter()
            .map(|c| {
                let spec = CutSpec {
                    rect: cut::variant_rect(c.bbox, c.pad, self.size),
                    min_side: c.min_side,
                    max_side: c.max_side,
                };
                let name = crop_name(c.bbox, c.pad, c.min_side, c.max_side);
                self.device
                    .cut_jpeg(Arc::clone(frame), spec, &self.cancel)
                    .map(|job| (name, job))
                    .map_err(|e| Stop::Fail(job_failed(CROP_COPY, &e)))
            })
            .collect()
    }

    /// Finish: write each cut under its variant name.
    pub(super) async fn finish_cuts(&mut self, jobs: CutsInFlight) -> Result<(), Stop> {
        let (mut copy, mut encode) = (0.0, 0.0);
        let mut files = Vec::with_capacity(jobs.len());
        for (name, job) in jobs {
            let cut = job
                .wait()
                .await
                .map_err(|e| Stop::Fail(job_failed(CROP_JPEG, &e)))??;
            copy += cut.copy_seconds;
            encode += cut.encode_seconds;
            files.push((name, cut.data));
        }
        self.clock.add(CROP_COPY, copy);
        self.clock.add(CROP_JPEG, encode);
        if let Some(d) = self.derived.as_mut() {
            d.cuts = d.write(DerivedKind::Crops, files).await?;
        }
        Ok(())
    }

    /// Write the plain crops, one per rectangle the crop jobs cut, named by their boxes.
    pub(super) async fn write_crops(&mut self, data: Vec<Bytes>) -> Result<(), Stop> {
        let Some(d) = self.derived.as_mut() else {
            return Ok(());
        };
        if d.plain.len() != data.len() {
            return Err(engine(format!(
                "{} crops for {} boxes",
                data.len(),
                d.plain.len()
            )));
        }
        let names = d.plain.iter().map(|bbox| crop_name(*bbox, 0.0, 0, 0));
        let files = names.zip(data).collect();
        d.crops = d.write(DerivedKind::Crops, files).await?;
        Ok(())
    }

    /// The hash of the placeholder's pixels, encoded on the finish pool; no pixels, or a picture
    /// the encoder refuses, leaves the photo without a `thumbhash`.
    pub(super) async fn encode_placeholder(&mut self, pixels: Option<Pixels>) -> Result<(), Stop> {
        let (Some(pixels), Some(d)) = (pixels, self.derived.as_mut()) else {
            return Ok(());
        };
        let job = self
            .device
            .host(move || derivatives::thumbhash(&pixels), &self.cancel)
            .map_err(|e| Stop::Fail(job_failed(DERIVATIVE_RENDER, &e)))?;
        d.thumbhash = job
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(DERIVATIVE_RENDER, &e)))??;
        Ok(())
    }

    /// Write the thumbnails, in the order the request named them.
    pub(super) async fn write_renditions(&mut self, jpegs: Vec<Bytes>) -> Result<(), Stop> {
        let Some(d) = self.derived.as_mut() else {
            return Ok(());
        };
        if d.request.renditions.len() != jpegs.len() {
            return Err(engine(format!(
                "{} thumbnails for {} renditions",
                jpegs.len(),
                d.request.renditions.len()
            )));
        }
        let names = d.request.renditions.iter().map(rendition_file_name);
        let files = names.zip(jpegs).collect();
        d.thumbs = d.write(DerivedKind::Thumbs, files).await?;
        Ok(())
    }
}
