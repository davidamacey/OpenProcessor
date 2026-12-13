//! One video's shown frames for the device tests that drive the card side by hand: a ring over the
//! card side's memory, and the frame last converted, held until the next.
#![allow(
    dead_code,
    reason = "each test binary uses its own part of this module"
)]

use std::time::Duration;

use frame_engine::video::analyser::FrontCard;
use frame_engine::video::card::{GpuPixels, GpuSlots};
use frame_engine::video::ring::{Lease, Release, Releaser, Ring};
use frame_engine::video::sampling::Geometry;
use frame_engine::video::stage::{BASE_SLOTS, Halt};
use gpu_video::session::DecodedFrame;

use super::detections::Cuda;

/// The ring of one card side and the frame it holds.
#[derive(Default)]
pub struct Shown {
    ring: Option<(Ring<GpuSlots>, Releaser<GpuSlots>)>,
    held: Option<Lease<GpuSlots>>,
}

impl Shown {
    /// The shown frame of `frame` in a slot of the ring, which it holds until the next load; the
    /// one held before goes back with the readers added to it ([`Shown::add_reader`]; its still
    /// reads were host-complete).
    ///
    /// # Errors
    ///
    /// The ring or the card's text.
    pub fn load(
        &mut self,
        pixels: &mut GpuPixels<Cuda>,
        frame: &DecodedFrame,
        geometry: &Geometry,
    ) -> Result<(), String> {
        if let Some(held) = self.held.take() {
            held.release();
        }
        let ring = if let Some((ring, _)) = &self.ring {
            ring
        } else {
            let made = Ring::new(
                pixels.memory(),
                BASE_SLOTS,
                geometry.shown,
                std::sync::Arc::default(),
            )
            .map_err(|e| e.to_string())?;
            &self.ring.insert(made).0
        };
        let halt = Halt::new(Box::new(|| None));
        let mut writing = ring
            .take(geometry.shown, Duration::from_secs(30), &halt)
            .map_err(|e| e.to_string())?;
        // the harness reads the frame (and frees its planes) on the host's schedule: it waits
        let done = pixels
            .convert(frame, geometry, writing.buf_mut())
            .map_err(|e| e.to_string())?;
        if let Some(done) = done {
            done.wait().map_err(|e| e.to_string())?;
        }
        self.held = Some(writing.shown());
        Ok(())
    }

    /// Records how a reader's use of the held frame ends, as the track stage does after a step
    /// (`TrackCard::release_of_step`); the next load's convert waits for it on the card.
    ///
    /// # Panics
    ///
    /// Before the first load.
    pub fn add_reader(&mut self, release: Release<std::sync::Arc<gpu_frame::Event>>) {
        self.held
            .as_mut()
            .expect("a frame was loaded")
            .add_reader(release);
    }

    /// The frame held.
    ///
    /// # Panics
    ///
    /// Before the first load.
    #[must_use]
    pub fn frame(&self) -> &Lease<GpuSlots> {
        self.held.as_ref().expect("a frame was loaded")
    }
}
