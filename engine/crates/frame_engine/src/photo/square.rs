//! The square of one photo (`EnginePlan::square`) through the flow: a slice of the input region that the
//! decode lane writes beside the round-1 inputs, read back to the host on the finish pool, given back,
//! and laid out as rows there.
//!
//! The slice is no model's input, so no call gives it back: this module does, once the copy has landed.
//! Where the read-back fails, is cancelled or has lost its caller, the job drops it.

use bytes::Bytes;

use super::budget::HostShare;
use super::clock::SQUARE;
use super::device::{Device, Write};
use super::rounds::Work;
use super::{Stop, job_failed};
use crate::branches::square::{self, BYTES, Square};

/// The rows of a square with the part of the host budget they hold: both go when the last reader of
/// the pixels is done, the pixels first.
struct Counted {
    rows: Vec<u8>,
    _share: HostShare,
}

impl AsRef<[u8]> for Counted {
    fn as_ref(&self) -> &[u8] {
        &self.rows
    }
}

impl<D: Device> Work<'_, D> {
    /// The slice of the square and what the decode lane writes into it: all of it, so it is not filled
    /// first.
    ///
    /// # Errors
    ///
    /// As [`super::calls::PhotoCalls::stage`].
    pub async fn stage_square(&mut self) -> Result<Write<D::Input>, Stop> {
        let input = self.calls.stage(self.clock, BYTES, SQUARE).await?;
        Ok(Write {
            input,
            fill: None,
            resamples: vec![square::resample(self.size)],
            stage: SQUARE,
        })
    }

    /// The square in `slice`, which the lane has written and waited for; `share` is what the photo holds
    /// of the host budget for it ([`square::HOST_BYTES`]), and falls to the rows' own bytes.
    ///
    /// # Errors
    ///
    /// The read-back or the job that lays the rows out failed or was cancelled: the photo fails.
    pub async fn read_square(&mut self, slice: D::Input, share: HostShare) -> Result<Square, Stop> {
        let failed = |e: &_| Stop::Fail(job_failed(SQUARE, e));
        let reading = self
            .device
            .read_back(slice, BYTES, &self.cancel)
            .map_err(|e| failed(&e))?;
        let read = self.clock.wait(SQUARE, reading.wait()).await;
        let (planes, slice) = read.map_err(|e| failed(&e))??;
        self.calls.give_back(slice, BYTES);
        let lay_out = move || {
            let rows = square::interleave(&planes);
            drop(planes);
            share.shrink_to(BYTES as u64);
            Bytes::from_owner(Counted {
                rows,
                _share: share,
            })
        };
        let laying = self
            .device
            .host(lay_out, &self.cancel)
            .map_err(|e| failed(&e))?;
        let laid = self.clock.wait(SQUARE, laying.wait()).await;
        Ok(Square {
            rgb: laid.map_err(|e| failed(&e))??,
            display: self.photo,
        })
    }
}
