//! The host backend: the kernels' f32 emulation (`gpu_nn::reference::track`) on a host RGB frame.
//!
//! It is the reference the device backend is judged against and what the replay tests run, so the
//! tracker's behaviour on recorded detections needs no GPU.

use std::collections::BTreeMap;

use gpu_nn::reference::track::{
    FeatureShape, FilterState, Frame, constants, features, fft2, peaks, respond, train,
    update_weights,
};

use super::backend::{DcfError, Raw, Request, Update, VisualBackend};
use super::params::{DcfParams, REGULARISATION};

/// An interleaved 8-bit RGB frame in host memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl RgbFrame {
    /// A frame of `width x height` pixels.
    ///
    /// # Errors
    /// [`DcfError::FrameSize`] when `data` is not `3 * width * height` bytes or a side is zero.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, DcfError> {
        let expected = 3 * width * height;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(DcfError::FrameSize {
                width,
                height,
                expected,
                got: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// The interleaved samples, `3 * width * height` bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    fn view(&self) -> Frame<'_> {
        Frame {
            data: &self.data,
            width: self.width,
            height: self.height,
            pitch: 3 * self.width,
        }
    }

    /// Whether a region `[left, top, width, height]` has area inside the frame.
    fn reaches(&self, r: &[f32; 4]) -> bool {
        r[2] > 0.0
            && r[3] > 0.0
            && r.iter().all(|v| v.is_finite())
            && r[0] < self.width as f32
            && r[0] + r[2] > 0.0
            && r[1] < self.height as f32
            && r[1] + r[3] > 0.0
    }
}

/// Filters on the host.
#[derive(Debug)]
pub struct CpuBackend {
    params: DcfParams,
    state: FilterState<f32>,
    slot_of: BTreeMap<u64, usize>,
    free: Vec<usize>,
    consts: Vec<f32>,
}

impl CpuBackend {
    /// A backend with `params.max_targets` filter slots.
    #[must_use]
    pub fn new(params: DcfParams) -> Self {
        let state = FilterState::new(params.max_targets, params.channels(), params.n);
        let free = (0..params.max_targets).rev().collect();
        Self {
            params,
            state,
            slot_of: BTreeMap::new(),
            free,
            consts: constants(),
        }
    }

    /// Targets that hold a filter.
    #[must_use]
    pub fn held(&self) -> usize {
        self.slot_of.len()
    }

    fn spectra(&self, frame: &RgbFrame, regions: &[[f32; 4]]) -> Vec<f32> {
        let shape = FeatureShape {
            targets: regions.len(),
            n: self.params.n,
            use_cn: self.params.use_cn,
            use_hog: self.params.use_hog,
        };
        let boxes: Vec<f32> = regions.iter().flatten().copied().collect();
        let mut x: Vec<f32> = features(
            &frame.view(),
            &boxes,
            (&self.consts, &self.params.window),
            &shape,
        );
        fft2(&mut x, &self.params.twiddles, self.params.n, false);
        x
    }
}

impl VisualBackend for CpuBackend {
    type Frame = RgbFrame;
    type Error = DcfError;

    fn params(&self) -> &DcfParams {
        &self.params
    }

    fn localize(
        &mut self,
        frame: &RgbFrame,
        requests: &[Request],
    ) -> Result<Vec<Option<Raw>>, DcfError> {
        let live: Vec<(usize, usize)> = requests
            .iter()
            .enumerate()
            .filter(|(_, r)| frame.reaches(&r.region))
            .filter_map(|(i, r)| self.slot_of.get(&r.id).map(|&slot| (i, slot)))
            .collect();
        let mut out = vec![None; requests.len()];
        if live.is_empty() {
            return Ok(out);
        }
        let regions: Vec<[f32; 4]> = live.iter().map(|&(i, _)| requests[i].region).collect();
        let slots: Vec<u32> = live.iter().map(|&(_, s)| s as u32).collect();
        let n = self.params.n;
        let x = self.spectra(frame, &regions);
        let mut resp = respond(&self.state, &x, &slots);
        fft2(&mut resp, &self.params.twiddles, n, true);
        let found: Vec<f32> = peaks(&resp, live.len(), n);
        for (k, &(i, _)) in live.iter().enumerate() {
            let map = (0..n * n).map(|p| resp[(k * n * n + p) * 2]).collect();
            out[i] = Some(Raw {
                displacement: (found[4 * k], found[4 * k + 1]),
                peak: found[4 * k + 2],
                map,
            });
        }
        Ok(out)
    }

    fn learn(&mut self, frame: &RgbFrame, updates: &[Update]) -> Result<(), DcfError> {
        let mut batch = Vec::new();
        for u in updates.iter().filter(|u| frame.reaches(&u.region)) {
            let (slot, fresh) = if let Some(&slot) = self.slot_of.get(&u.id) {
                (slot, false)
            } else {
                let slot = self.free.pop().ok_or(DcfError::Capacity {
                    capacity: self.params.max_targets,
                })?;
                self.slot_of.insert(u.id, slot);
                (slot, true)
            };
            batch.push((slot, fresh, u.region));
        }
        if batch.is_empty() {
            return Ok(());
        }
        let regions: Vec<[f32; 4]> = batch.iter().map(|b| b.2).collect();
        let slots: Vec<u32> = batch.iter().map(|b| b.0 as u32).collect();
        let rates: Vec<f32> = batch
            .iter()
            .flat_map(|&(_, fresh, _)| {
                if fresh {
                    [1.0, 1.0]
                } else {
                    [self.params.filter_lr, self.params.channel_weights_lr]
                }
            })
            .collect();
        let x = self.spectra(frame, &regions);
        train(
            &mut self.state,
            (&x, &self.params.desired),
            (&slots, &rates),
            REGULARISATION,
        );
        update_weights(&mut self.state, &x, (&slots, &rates));
        Ok(())
    }

    fn forget(&mut self, ids: &[u64]) {
        for id in ids {
            if let Some(slot) = self.slot_of.remove(id) {
                self.free.push(slot);
            }
        }
    }
}
