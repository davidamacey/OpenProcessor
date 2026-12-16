//! `status`, `decode_route` and `branch_status`: the three outputs every answer carries.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use super::AnswerError;
use crate::plan::{Branch, EnginePlan};

/// `status`: `ok`, or why the photo was not decoded (`photo_statuses` of the contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotoStatus {
    /// Decoded.
    Ok,
    /// The bytes are not an image the engine can read.
    Corrupt,
    /// More pixels than the engine accepts.
    Huge,
    /// More device memory than the engine's budget allows for one photo.
    OverBudget,
    /// The engine's device-memory wait ran out: its load, not the file; a retry later can succeed.
    GpuMemory,
    /// The decoder failed on the photo.
    Decoder,
    /// The photo was decoded but a derived file could not be written to the store; a retry later
    /// can succeed.
    DerivedFailed,
    /// Read by key: no file has the key under the engine's root.
    Missing,
    /// Read by key: the file is not the one the claim was made for (another size, or the same
    /// size and another sampled hash).
    Changed,
    /// Read by key: the claimed size is above the engine's message limit; nothing was read.
    TooLarge,
    /// Read by key: the key resolves outside its root, names no regular file, or the read failed.
    Unreadable,
}

impl PhotoStatus {
    /// Every status, with the name the engine writes.
    pub const ALL: [(Self, &'static str); 11] = [
        (Self::Ok, "ok"),
        (Self::Corrupt, "corrupt"),
        (Self::Huge, "huge"),
        (Self::OverBudget, "over_budget"),
        (Self::GpuMemory, "gpu_memory"),
        (Self::Decoder, "decoder"),
        (Self::DerivedFailed, "derived_failed"),
        (Self::Missing, "missing"),
        (Self::Changed, "changed"),
        (Self::TooLarge, "too_large"),
        (Self::Unreadable, "unreadable"),
    ];

    pub(super) fn parse(text: &str) -> Result<Self, AnswerError> {
        Self::ALL
            .iter()
            .find(|(_, name)| *name == text)
            .map(|(status, _)| *status)
            .ok_or_else(|| AnswerError::UnknownStatus(text.to_owned()))
    }

    /// The name the engine writes.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(status, _)| *status == self)
            .map_or("", |(_, name)| *name)
    }

    /// Whether the status is about the file the engine was told to read, not about the engine or
    /// its decode (the four of a read by key). Asking again does not change it: the caller fixes
    /// its record or its disk, or sends the bytes.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_file_problem(self) -> bool {
        matches!(
            self,
            Self::Missing | Self::Changed | Self::TooLarge | Self::Unreadable
        )
    }

    /// Whether the status is the engine's load and not the file (`_TRANSIENT_REASONS`: the
    /// photo is worth sending again later).
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_transient(self) -> bool {
        self == Self::GpuMemory
    }
}

/// Why the engine decoded a photo on the host (`CPU_REASONS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuReason {
    /// Not a JPEG.
    NotJpeg,
    /// A JPEG of a precision nvJPEG does not take.
    Precision,
    /// A JPEG with a component count nvJPEG does not take.
    Components,
    /// A progressive JPEG.
    Progressive,
    /// A truncated JPEG.
    Truncated,
    /// Too small for the GPU to be worth it.
    Small,
    /// A baseline JPEG larger than the frame cap, decoded reduced on the host.
    OverCap,
    /// A camera RAW, developed by LibRaw on the host (`photo/source.rs` `decide`, from the container).
    Raw,
}

/// `decode_route`: which decoder produced the pixels (`decode_routes` of the contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeRoute {
    /// nvJPEG.
    Gpu,
    /// The host decoder, for this reason.
    Cpu(CpuReason),
    /// Nothing was decoded.
    None,
}

impl DecodeRoute {
    /// Every route, with the name the engine writes.
    pub const ALL: [(Self, &'static str); 10] = [
        (Self::Gpu, "gpu"),
        (Self::Cpu(CpuReason::NotJpeg), "cpu_not_jpeg"),
        (Self::Cpu(CpuReason::Precision), "cpu_precision"),
        (Self::Cpu(CpuReason::Components), "cpu_components"),
        (Self::Cpu(CpuReason::Progressive), "cpu_progressive"),
        (Self::Cpu(CpuReason::Truncated), "cpu_truncated"),
        (Self::Cpu(CpuReason::Small), "cpu_small"),
        (Self::Cpu(CpuReason::OverCap), "cpu_over_cap"),
        (Self::Cpu(CpuReason::Raw), "cpu_raw"),
        (Self::None, "none"),
    ];

    pub(super) fn parse(text: &str) -> Result<Self, AnswerError> {
        Self::ALL
            .iter()
            .find(|(_, name)| *name == text)
            .map(|(route, _)| *route)
            .ok_or_else(|| AnswerError::UnknownDecodeRoute(text.to_owned()))
    }

    /// The name the engine writes and the images document stores.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(route, _)| *route == self)
            .map_or("", |(_, name)| *name)
    }
}

/// An entry of `branch_status`: a branch of the plan, or `derivatives` (a plan field, not a
/// branch, reported under its own name).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BranchName {
    /// A branch of the plan vocabulary.
    Branch(Branch),
    /// The stored renditions.
    Derivatives,
}

impl BranchName {
    fn parse(text: &str) -> Result<Self, AnswerError> {
        if text == "derivatives" {
            return Ok(Self::Derivatives);
        }
        Branch::ALL
            .iter()
            .find(|branch| branch.name() == text)
            .map(|branch| Self::Branch(*branch))
            .ok_or_else(|| AnswerError::UnknownBranch(text.to_owned()))
    }

    /// The name `branch_status` uses.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Branch(branch) => branch.name(),
            Self::Derivatives => "derivatives",
        }
    }
}

/// Why a branch failed (`branch_error_reasons`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchError {
    /// In the plan vocabulary, not built in this engine.
    UnsupportedBranch,
    /// The model call failed.
    ModelError,
    /// A branch this one needs failed.
    DependencyFailed,
    /// The photo was not decoded: nothing ran.
    ImageFailed,
}

impl BranchError {
    /// Every reason, with the name the engine writes.
    pub const ALL: [(Self, &'static str); 4] = [
        (Self::UnsupportedBranch, "unsupported_branch"),
        (Self::ModelError, "model_error"),
        (Self::DependencyFailed, "dependency_failed"),
        (Self::ImageFailed, "image_failed"),
    ];

    /// The name the engine writes.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(reason, _)| *reason == self)
            .map_or("", |(_, name)| *name)
    }
}

/// One branch's state (`branch_states`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchState {
    /// It ran.
    Ok,
    /// It did not run (a condition of the plan was not met).
    NotRun,
    /// It failed.
    Error(BranchError),
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum WireState {
    Ok,
    NotRun,
    Error { reason: String },
}

fn state_of(wire: WireState) -> Result<BranchState, AnswerError> {
    Ok(match wire {
        WireState::Ok => BranchState::Ok,
        WireState::NotRun => BranchState::NotRun,
        WireState::Error { reason } => BranchState::Error(
            BranchError::ALL
                .iter()
                .find(|(_, name)| *name == reason)
                .map(|(error, _)| *error)
                .ok_or_else(|| AnswerError::UnknownBranchState(format!("error: {reason}")))?,
        ),
    })
}

/// `branch_status`: one JSON object, an entry per reported branch.
pub(super) fn parse_states(text: &str) -> Result<BTreeMap<BranchName, BranchState>, AnswerError> {
    let wire: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(text).map_err(|e| AnswerError::BranchStatus(e.to_string()))?;
    let mut states = BTreeMap::new();
    for (name, entry) in wire {
        let state = serde_json::from_value::<WireState>(entry)
            .map_err(|e| AnswerError::UnknownBranchState(format!("{name}: {e}")))?;
        states.insert(BranchName::parse(&name)?, state_of(state)?);
    }
    Ok(states)
}

/// The names `branch_status` must carry for `plan`: its branches, and `derivatives` when it
/// names renditions (`EnginePlan.reported`).
pub(super) fn reported(plan: &EnginePlan) -> BTreeSet<BranchName> {
    let mut names: BTreeSet<BranchName> = plan
        .branches
        .iter()
        .copied()
        .map(BranchName::Branch)
        .collect();
    if plan.has_derivatives() {
        names.insert(BranchName::Derivatives);
    }
    names
}

/// A decoded photo's `branch_status` has exactly one entry per requested branch.
pub(super) fn check_reported(
    states: &BTreeMap<BranchName, BranchState>,
    plan: &EnginePlan,
) -> Result<(), AnswerError> {
    let wanted = reported(plan);
    let got: BTreeSet<BranchName> = states.keys().copied().collect();
    if let Some(name) = wanted.difference(&got).next() {
        return Err(AnswerError::BranchStatus(format!(
            "no entry for {}",
            name.name()
        )));
    }
    if let Some(name) = got.difference(&wanted).next() {
        return Err(AnswerError::BranchStatus(format!(
            "an entry for {}, which the plan did not ask for",
            name.name()
        )));
    }
    Ok(())
}
