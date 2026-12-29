//! The frame budget (`frame_engine/prep_budget.py`, plan 17 sections 2.2 and 2.3): what a photo's
//! frame holds on the card, reserved before it decodes, lowered to [`after_decode_bytes`] once the
//! decode lane is done with it, and released with the frame, through `gpu_frame`'s fair admission.
//! One admission instance bounds both the photos in work (`OP_FRAME_ENGINE_WORKERS`, past the
//! front's in-flight cap) and the bytes (`OP_FRAME_ENGINE_BUDGET_MIB`), waiting at most
//! `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`, less near the request's deadline ([`AdmissionWait`]).
//!
//! **The gate.** Each budget is a first come, first served line, and bulk work can fill it with every
//! photo it has in flight. So a photo whose class gives way ([`TurnClass::gives_way`]) first takes its
//! need from a gate of the budget's own size, and only then stands in the budget's line. What a person
//! or a live source asks for goes to the line at once. While bulk work runs alone it holds as much of
//! the gate as of the budget, so all of it that waits, waits at the gate, and the next photo of a person
//! is the first in line. Only while photos of people hold or await a part of the budget does bulk work
//! stand in the line, and at most about as much of it as they took: one photo beside one photo.
//!
//! Nothing is reserved: bulk work alone uses the whole budget, as if there were no gate. That holds
//! because the gate's part of a photo falls and ends with its part of the budget (`GatedPermit`).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use gpu_frame::{Admission, AdmitError, Permit, TurnClass};
use prometheus_client::metrics::gauge::Gauge;
use tokio::time::Instant;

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

/// A budget and the gate in front of it (module docs), both of the same size.
struct GatedAdmission {
    /// What work that gives way passes first.
    gate: Admission,
    /// The budget itself: what every photo in work holds.
    shared: Admission,
}

impl GatedAdmission {
    fn new(max_count: u32, budget_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            gate: Admission::new(max_count, budget_bytes),
            shared: Admission::new(max_count, budget_bytes),
        })
    }

    /// One photo of `bytes`, waiting until `wait` ends at the latest, gate and budget together. A
    /// future dropped in either wait, or refused in the second, holds nothing.
    async fn admit(
        &self,
        bytes: u64,
        wait: AdmissionWait,
        class: TurnClass,
    ) -> Result<GatedPermit, AdmitError> {
        let at = Instant::from_std(wait.deadline);
        let gate = if class.gives_way() {
            Some(self.gate.admit(1, bytes, at).await?)
        } else {
            None
        };
        let shared = self.shared.admit(1, bytes, at).await?;
        Ok(GatedPermit { shared, gate })
    }

    /// Bytes held of the budget now, for the gauge.
    fn in_use(&self) -> i64 {
        i64::try_from(self.shared.bytes_in_use()).unwrap_or(i64::MAX)
    }
}

/// One photo's part of a budget and, for work that gives way, the same part of its gate. The budget's
/// goes back first (fields drop in this order): a bulk photo let through the gate finds the room it was
/// let through for.
struct GatedPermit {
    shared: Permit,
    gate: Option<Permit>,
}

impl GatedPermit {
    /// Falls to `bytes` in both. A gate still holding a photo's decode bytes would hold back the bulk
    /// photos the budget has room for.
    fn shrink_to(&mut self, bytes: u64) {
        self.shared.shrink_to(bytes);
        if let Some(gate) = &mut self.gate {
            gate.shrink_to(bytes);
        }
    }
}

/// The budget on `gpu_frame`'s admission, keeping the in-use gauge.
pub struct GpuBudget {
    admission: Arc<GatedAdmission>,
    in_use: Gauge,
    /// `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`, for the overload text.
    setting: Duration,
}

impl GpuBudget {
    /// A budget of `budget_bytes` of decoded frame for `workers` photos; `wait_seconds` is the
    /// setting a cut wait names in the overload text; `in_use` is the gauge it keeps current.
    pub fn new(workers: u32, budget_bytes: u64, wait_seconds: f64, in_use: Gauge) -> Self {
        Self {
            admission: GatedAdmission::new(workers, budget_bytes),
            in_use,
            setting: Duration::from_secs_f64(wait_seconds),
        }
    }

    /// The whole frame budget, bytes.
    pub fn total_bytes(&self) -> u64 {
        self.admission.shared.budget_bytes()
    }

    /// Bytes of decoded frame reserved now.
    pub fn bytes_in_use(&self) -> u64 {
        self.admission.shared.bytes_in_use()
    }

    /// Bytes and photos held of the gate now.
    #[cfg(test)]
    pub fn gate_in_use(&self) -> (u64, u64) {
        let gate = &self.admission.gate;
        (gate.bytes_in_use(), gate.count_in_use())
    }

    /// Worker slots held now.
    #[cfg(test)]
    pub fn workers_in_use(&self) -> u64 {
        self.admission.shared.count_in_use()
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
    admission: Arc<GatedAdmission>,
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
            admission: GatedAdmission::new(u32::MAX, budget_bytes),
            in_use,
            setting: Duration::from_secs_f64(wait_seconds),
        }
    }

    /// The whole budget, bytes.
    pub fn total_bytes(&self) -> u64 {
        self.admission.shared.budget_bytes()
    }

    /// Bytes reserved now.
    pub fn bytes_in_use(&self) -> u64 {
        self.admission.shared.bytes_in_use()
    }

    /// Bytes and photos held of the gate now.
    #[cfg(test)]
    pub fn gate_in_use(&self) -> (u64, u64) {
        let gate = &self.admission.gate;
        (gate.bytes_in_use(), gate.count_in_use())
    }

    /// Reserves `bytes` for a photo of `class`, waiting no longer than `wait` allows.
    ///
    /// # Errors
    ///
    /// [`HostRefusal::NeverFits`] when `bytes` exceed the whole budget; [`HostRefusal::Overload`]
    /// (cause `budget`, as the frame budget's) when they were not free by the deadline.
    pub async fn admit(
        &self,
        bytes: u64,
        wait: AdmissionWait,
        class: TurnClass,
    ) -> Result<HostPermit, HostRefusal> {
        let permit = self
            .admission
            .admit(bytes, wait, class)
            .await
            .map_err(|e| match e {
                AdmitError::NeverFits(_) => HostRefusal::NeverFits,
                AdmitError::Overload(_) => HostRefusal::Overload(Overload::of_limit(
                    "budget",
                    format!(
                        "{bytes} bytes of host decode memory not free within {}",
                        waited(wait, self.setting)
                    ),
                )),
            })?;
        self.in_use.set(self.admission.in_use());
        Ok(HostPermit {
            permit: Some(permit),
            admission: Arc::clone(&self.admission),
            in_use: self.in_use.clone(),
        })
    }
}

/// Host decode bytes held until dropped.
pub struct HostPermit {
    permit: Option<GatedPermit>,
    admission: Arc<GatedAdmission>,
    in_use: Gauge,
}

impl HostPermit {
    /// Falls to `bytes` and gives the rest back at once; it never grows.
    fn shrink_to(&mut self, bytes: u64) {
        if let Some(permit) = &mut self.permit {
            permit.shrink_to(bytes);
        }
        self.in_use.set(self.admission.in_use());
    }
}

impl Drop for HostPermit {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.in_use.set(self.admission.in_use());
    }
}

/// A photo's one permit of the host budget where two owners need it one after the other: the decode on
/// the lane ([`HostShare::for_decode`]), then the pixels the photo brings back to the host. It is asked
/// for once and for the larger need, so no photo waits for host memory while it holds some.
pub(super) struct HostShare(Arc<Mutex<HostPermit>>);

impl HostShare {
    pub(super) fn new(permit: HostPermit) -> Self {
        Self(Arc::new(Mutex::new(permit)))
    }

    /// Falls to `bytes`, for every owner.
    pub(super) fn shrink_to(&self, bytes: u64) {
        let mut permit = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        permit.shrink_to(bytes);
    }

    /// What the lane holds: when it is dropped, the decode's bytes are free and `keep` stay held.
    pub(super) fn for_decode(&self, keep: u64) -> DecodeShare {
        DecodeShare {
            share: Self(Arc::clone(&self.0)),
            keep,
        }
    }
}

/// The decode's side of a [`HostShare`].
pub(super) struct DecodeShare {
    share: HostShare,
    keep: u64,
}

impl Drop for DecodeShare {
    fn drop(&mut self) {
        self.share.shrink_to(self.keep);
    }
}

/// A worker slot and the frame's bytes, held until dropped (with the frame); the bytes fall once
/// the decode is over ([`FrameHold::shrink_to`]).
pub struct BudgetPermit {
    permit: Option<GatedPermit>,
    admission: Arc<GatedAdmission>,
    in_use: Gauge,
}

impl Drop for BudgetPermit {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.in_use.set(self.admission.in_use());
    }
}

impl FrameHold for BudgetPermit {
    fn shrink_to(&mut self, bytes: u64) {
        if let Some(permit) = &mut self.permit {
            permit.shrink_to(bytes);
        }
        self.in_use.set(self.admission.in_use());
    }
}

impl FrameBudget for GpuBudget {
    type Permit = BudgetPermit;

    async fn admit(
        &self,
        bytes: u64,
        wait: AdmissionWait,
        class: TurnClass,
    ) -> Result<BudgetPermit, Overload> {
        let admitted = self.admission.admit(bytes, wait, class).await;
        let permit = admitted.map_err(|e| {
            let detail = match e {
                AdmitError::Overload(_) => {
                    format!(
                        "{bytes} bytes not free within {}",
                        waited(wait, self.setting)
                    )
                }
                AdmitError::NeverFits(_) => format!("{bytes} bytes exceed the whole budget"),
            };
            Overload::of_limit("budget", detail)
        })?;
        self.in_use.set(self.admission.in_use());
        Ok(BudgetPermit {
            permit: Some(permit),
            admission: Arc::clone(&self.admission),
            in_use: self.in_use.clone(),
        })
    }
}
