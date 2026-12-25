//! The frame budget (`frame_engine/prep_budget.py`, plan 17 sections 2.2 and 2.3): what a photo's
//! frame holds on the card, reserved before it decodes, lowered to [`after_decode_bytes`] once the
//! decode lane is done with it, and released with the frame, through `gpu_frame`'s fair admission.
//! One admission instance bounds both the photos in work (`OP_FRAME_ENGINE_WORKERS`, past the
//! front's in-flight cap) and the bytes (`OP_FRAME_ENGINE_BUDGET_MIB`), waiting at most
//! `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`, less near the request's deadline ([`AdmissionWait`]).

use std::sync::Arc;
use std::time::Duration;

use gpu_frame::{Admission, AdmitError, Permit};
use prometheus_client::metrics::gauge::Gauge;

use crate::admission::{AdmissionWait, FrameBudget, FrameHold, Overload};
use crate::geometry::fit_size;
use crate::jpeg_header::{JpegHeader, oriented_size};
use crate::pyfmt::format_g;

/// Widths of the renditions of `sides` for an oriented frame of `w x h` (`fit_size`).
pub fn rendition_widths(w: u32, h: u32, sides: &[u32]) -> Vec<u32> {
    sides
        .iter()
        .map(|s| {
            let (ow, _) = fit_size(i64::from(w), i64::from(h), i64::from(*s));
            u32::try_from(ow).unwrap_or(u32::MAX)
        })
        .collect()
}

/// The resample scratch: the float32 horizontal pass of every row of the frame at the widest
/// output, 12 bytes each (`rows x width x 12`).
fn scratch_bytes(rows: u32, widths: &[u32]) -> u64 {
    let widest = widths.iter().copied().max().unwrap_or(0);
    u64::from(rows) * u64::from(widest) * 12
}

/// `prep_budget.need_bytes(header, sides)`: the decoded frame, twice while an EXIF tag other than
/// 1 is applied (the oriented copy next to it), or the frame and the largest rendition's resample
/// scratch when that is more. This decides `over_budget`, as in Python.
pub fn need_bytes(h: &JpegHeader, sides: &[u32]) -> u64 {
    let frame = u64::from(h.width) * u64::from(h.height) * 3;
    let held = if h.orientation == 1 { frame } else { 2 * frame };
    let (w, rows) = oriented_size(h);
    held.max(frame + scratch_bytes(rows, &rendition_widths(w, rows, sides)))
}

/// What is reserved: the need, or the frame and the largest resample scratch when that is more
/// (plan 17 section 2.3: `rows x width x 12` bytes, a term the Python budget leaves out for the
/// model inputs). The scratch holds the source rows one output reads, at most every row of the
/// oriented frame, at the widest output written (`widths`, renditions included).
pub fn reserve_bytes(h: &JpegHeader, sides: &[u32], widths: &[u32]) -> u64 {
    let (_, rows) = oriented_size(h);
    let frame = u64::from(h.width) * u64::from(h.height) * 3;
    need_bytes(h, sides).max(frame + scratch_bytes(rows, widths))
}

/// `prep_budget.host_need_bytes(width, height, sides)` for a host-route photo of the header's
/// `(width, height)`: it arrives upright, so the one frame, plus the largest rendition's scratch
/// (Python measures that scratch on the header's size, not the upright one: kept so).
pub fn host_need_bytes((width, height): (u32, u32), sides: &[u32]) -> u64 {
    let frame = u64::from(width) * u64::from(height) * 3;
    frame + scratch_bytes(height, &rendition_widths(width, height, sides))
}

/// The reserve of a host-route frame of the upright `(width, height)`: its `need`, or the frame
/// and the scratch of the widest output written when that is more.
pub fn host_reserve_bytes(need: u64, size: (u32, u32), widths: &[u32]) -> u64 {
    need.max(after_decode_bytes(size, widths))
}

/// What an upright frame of `(width, height)` still needs once its decode is over: the frame, and
/// the resample scratch of the widest output still to be written from it (`widths`).
pub fn after_decode_bytes((width, height): (u32, u32), widths: &[u32]) -> u64 {
    u64::from(width) * u64::from(height) * 3 + scratch_bytes(height, widths)
}

/// How long a refused photo waited, for the overload text: the seconds it was given, and `setting`
/// (`OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`) when the request's deadline gave it less.
fn waited(wait: AdmissionWait, setting: Duration) -> String {
    let given = format_g(wait.allowed.as_secs_f64());
    if wait.allowed < setting {
        format!(
            "{given} s (cut by the request's deadline; OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS is {} s)",
            format_g(setting.as_secs_f64())
        )
    } else {
        format!("{given} s")
    }
}

/// The budget on `gpu_frame`'s admission, keeping the in-use gauge.
pub struct GpuBudget {
    admission: Arc<Admission>,
    in_use: Gauge,
    /// `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`, for the overload text.
    setting: Duration,
}

impl GpuBudget {
    /// A budget of `budget_bytes` of decoded frame for `workers` photos; `wait_seconds` is the
    /// setting a cut wait names in the overload text; `in_use` is the gauge it keeps current.
    pub fn new(workers: u32, budget_bytes: u64, wait_seconds: f64, in_use: Gauge) -> Self {
        Self {
            admission: Arc::new(Admission::new(workers, budget_bytes)),
            in_use,
            setting: Duration::from_secs_f64(wait_seconds),
        }
    }

    /// The whole frame budget, bytes.
    pub fn total_bytes(&self) -> u64 {
        self.admission.budget_bytes()
    }

    /// Bytes of decoded frame reserved now.
    pub fn bytes_in_use(&self) -> u64 {
        self.admission.bytes_in_use()
    }

    /// Worker slots held now.
    #[cfg(test)]
    pub fn workers_in_use(&self) -> u64 {
        self.admission.count_in_use()
    }
}

/// Why the host decode budget gave no permit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostRefusal {
    /// The photo needs more than the whole budget: it can never decode (`over_budget`).
    NeverFits,
    /// The bytes were not free by the deadline: a retryable overload.
    Overload(Overload),
}

/// The host decode budget (`OP_FRAME_ENGINE_HOST_DECODE_MIB`): bytes only, on `gpu_frame`'s fair
/// admission, so every host-route decode reserves its need before its decoder allocates and
/// the decoders together never hold more host memory than the budget.
pub struct HostDecodeBudget {
    admission: Arc<Admission>,
    in_use: Gauge,
    /// `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`, for the overload text.
    setting: Duration,
}

impl HostDecodeBudget {
    /// A budget of `budget_bytes`; `wait_seconds` is the setting a cut wait names in the overload
    /// text; `in_use` is the gauge it keeps current.
    pub fn new(budget_bytes: u64, wait_seconds: f64, in_use: Gauge) -> Self {
        Self {
            // no bound on the count: the bytes alone decide
            admission: Arc::new(Admission::new(u32::MAX, budget_bytes)),
            in_use,
            setting: Duration::from_secs_f64(wait_seconds),
        }
    }

    /// The whole budget, bytes.
    pub fn total_bytes(&self) -> u64 {
        self.admission.budget_bytes()
    }

    /// Bytes reserved now.
    pub fn bytes_in_use(&self) -> u64 {
        self.admission.bytes_in_use()
    }

    /// Reserves `bytes`, waiting no longer than `wait` allows.
    ///
    /// # Errors
    ///
    /// [`HostRefusal::NeverFits`] when `bytes` exceed the whole budget; [`HostRefusal::Overload`]
    /// (cause `budget`, as the frame budget's) when they were not free by the deadline.
    pub async fn admit(&self, bytes: u64, wait: AdmissionWait) -> Result<HostPermit, HostRefusal> {
        let at = tokio::time::Instant::from_std(wait.deadline);
        let permit = self
            .admission
            .admit(1, bytes, at)
            .await
            .map_err(|e| match e {
                AdmitError::NeverFits(_) => HostRefusal::NeverFits,
                AdmitError::Overload(_) => HostRefusal::Overload(Overload {
                    cause: "budget".into(),
                    detail: format!(
                        "{bytes} bytes of host decode memory not free within {}",
                        waited(wait, self.setting)
                    ),
                }),
            })?;
        self.in_use
            .set(i64::try_from(self.admission.bytes_in_use()).unwrap_or(i64::MAX));
        Ok(HostPermit {
            permit: Some(permit),
            admission: Arc::clone(&self.admission),
            in_use: self.in_use.clone(),
        })
    }
}

/// Host decode bytes held until dropped.
pub struct HostPermit {
    permit: Option<Permit>,
    admission: Arc<Admission>,
    in_use: Gauge,
}

impl Drop for HostPermit {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.in_use
            .set(i64::try_from(self.admission.bytes_in_use()).unwrap_or(i64::MAX));
    }
}

/// A worker slot and the frame's bytes, held until dropped (with the frame); the bytes fall once
/// the decode is over ([`FrameHold::shrink_to`]).
pub struct BudgetPermit {
    permit: Option<Permit>,
    admission: Arc<Admission>,
    in_use: Gauge,
}

impl Drop for BudgetPermit {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.in_use
            .set(i64::try_from(self.admission.bytes_in_use()).unwrap_or(i64::MAX));
    }
}

impl FrameHold for BudgetPermit {
    fn shrink_to(&mut self, bytes: u64) {
        if let Some(permit) = &mut self.permit {
            permit.shrink_to(bytes);
        }
        self.in_use
            .set(i64::try_from(self.admission.bytes_in_use()).unwrap_or(i64::MAX));
    }
}

impl FrameBudget for GpuBudget {
    type Permit = BudgetPermit;

    async fn admit(&self, bytes: u64, wait: AdmissionWait) -> Result<BudgetPermit, Overload> {
        let at = tokio::time::Instant::from_std(wait.deadline);
        let permit = self.admission.admit(1, bytes, at).await.map_err(|e| {
            let detail = match e {
                AdmitError::Overload(_) => {
                    format!(
                        "{bytes} bytes not free within {}",
                        waited(wait, self.setting)
                    )
                }
                AdmitError::NeverFits(_) => format!("{bytes} bytes exceed the whole budget"),
            };
            Overload {
                cause: "budget".into(),
                detail,
            }
        })?;
        self.in_use
            .set(i64::try_from(self.admission.bytes_in_use()).unwrap_or(i64::MAX));
        Ok(BudgetPermit {
            permit: Some(permit),
            admission: Arc::clone(&self.admission),
            in_use: self.in_use.clone(),
        })
    }
}
