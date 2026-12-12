//! The records and enums of the interface: what crosses the boundary, as plain values.
//!
//! They mirror the core's types only where a shell needs the value; the core's own types stay in
//! the core. Each conversion is a `From`, so a field added to the core cannot be forgotten
//! silently (the struct literal stops compiling).

use std::collections::HashMap;

use op_phone_core::backup::{
    CheckSummary as CoreCheck, DescribeSummary as CoreDescribe, Description,
    UploadAnswer as CoreUploadAnswer, UploadRequest as CoreUploadRequest,
    VerifySummary as CoreVerify,
};
use op_phone_core::client::directory::{
    AuthMethod as CoreAuthMethod, AuthStatus as CoreAuthStatus, Library as CoreLibrary,
};
use op_phone_core::client::tus::UploadOutcome;
use op_phone_core::engine::SyncReport;
use op_phone_core::space::DeletionVerdict as CoreVerdict;
use op_phone_core::store::assets::{
    AssetRow, DeletedAsset as CoreDeleted, LocalAsset, ResourceKind as CoreKind,
    SyncSummary as CoreList, UploadRole as CoreRole,
};
use op_phone_core::store::browse::Page;
use op_phone_core::store::failures::{Failure as CoreFailure, FailureStage as CoreStage};
use op_phone_core::store::space::HeldAsset as CoreHeld;
use op_phone_core::store::uploads::DueUpload;
use op_phone_core::store::waiting::{WaitingItem as CoreWaiting, WaitingTotals as CoreTotals};
use op_phone_core::stub::Scenario;
use op_phone_core::wire::{
    DevicePairingPreview, PhoneConfig, PhoneDevice, Platform, SettingValue as CoreSetting,
};

use crate::PhoneError;
use crate::browse_records::HttpHeader;

/// What the stubbed server does (screens and tests).
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum StubScenario {
    /// A library with photos, an album and a member.
    Full,
    /// A library with nothing in it.
    Empty,
    /// Every call refused with a served sentence.
    Refusing,
    /// Every call fails to connect.
    Offline,
}

impl From<StubScenario> for Scenario {
    fn from(scenario: StubScenario) -> Self {
        match scenario {
            StubScenario::Full => Self::Full,
            StubScenario::Empty => Self::Empty,
            StubScenario::Refusing => Self::Refusing,
            StubScenario::Offline => Self::Offline,
        }
    }
}

/// How to open the core against a server.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CoreConfig {
    /// The app's private folder for the database.
    pub data_dir: String,
    /// The system's caches folder for pictures.
    pub cache_dir: String,
    /// The server's public address.
    pub server_url: String,
    /// The library's slug.
    pub library: String,
    /// This device's id (a UUID the app made).
    pub device_id: String,
    /// The device key's secret from the keychain, once connected.
    pub credential: Option<String>,
    /// The picture cache's cap in bytes; `None` takes the server's default once known (and 2 GB
    /// until then).
    pub cache_cap_bytes: Option<u64>,
    /// The base64 SHA-256 of the server certificate's public key that the connect code carried, when
    /// the install signs its certificate with its own authority: the core then trusts exactly that
    /// key and nothing is installed on the phone. `None` uses the system's trust.
    pub server_pin: Option<String>,
}

/// What a sync run did.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SyncSummary {
    /// Lines applied.
    pub lines: u64,
    /// Pages stored.
    pub pages: u32,
    /// Photos the feed withdrew.
    pub withdrawn: u64,
    /// Whether the store was cleared by a reset.
    pub reset: bool,
    /// Cut streams opened again.
    pub resumed: u32,
    /// The horizon the stream completed at.
    pub horizon: Option<String>,
}

impl From<SyncReport> for SyncSummary {
    fn from(r: SyncReport) -> Self {
        Self {
            lines: r.lines,
            pages: r.pages,
            withdrawn: r.withdrawn,
            reset: r.reset,
            resumed: r.resumed,
            horizon: r.horizon,
        }
    }
}

/// What the server told the app about itself.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ServerConfig {
    /// Where uploads go.
    pub upload_base_url: String,
    /// The largest file, in bytes.
    pub upload_max_bytes: u64,
    /// The most items of one check call.
    pub check_max_items: u32,
    /// The most items of one verify call.
    pub verify_max_items: u32,
    /// The feed kinds served.
    pub feed_kinds: Vec<String>,
    /// Marks of one kind in a feed page.
    pub page_size: u32,
    /// The picture cache's default cap in bytes.
    pub cache_cap_default_bytes: u64,
    /// The served sentence of each refusal code.
    pub refusals: HashMap<String, String>,
    /// Whether the server keeps what a phone read in its photos; false: read and send nothing.
    pub hints: bool,
    /// Whether the server takes title drafts from phones; false: draft nothing.
    pub title_drafts: bool,
}

impl From<PhoneConfig> for ServerConfig {
    fn from(c: PhoneConfig) -> Self {
        Self {
            upload_base_url: c.upload_base_url,
            upload_max_bytes: c.upload_max_bytes,
            check_max_items: c.check_max_items,
            verify_max_items: c.verify_max_items,
            feed_kinds: c.feed_kinds,
            page_size: c.page_size,
            cache_cap_default_bytes: c.cache_cap_default_bytes,
            refusals: c.refusals.into_iter().collect(),
            hints: c.hints,
            title_drafts: c.title_drafts,
        }
    }
}

/// One way to sign in, and whether this server offers it now.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AuthMethod {
    /// The served name, such as `Passkey`.
    pub label: String,
    /// The method's word (`password`, `passkey`, `oidc`); shown, never branched on.
    pub method: String,
    /// Whether the server offers it now.
    pub offered: bool,
    /// The served words for a method that is not offered.
    pub reason: Option<String>,
}

impl From<CoreAuthMethod> for AuthMethod {
    fn from(m: CoreAuthMethod) -> Self {
        Self {
            label: m.label,
            method: m.method,
            offered: m.offered,
            reason: m.reason,
        }
    }
}

/// What the server offers at sign-in, before anyone is known.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AuthStatus {
    /// The install owner has not been set up yet.
    pub setup_required: bool,
    /// When `setup_required`: the served sentence naming what to run on the server.
    pub setup_message: Option<String>,
    /// The ways to sign in.
    pub methods: Vec<AuthMethod>,
}

impl From<CoreAuthStatus> for AuthStatus {
    fn from(s: CoreAuthStatus) -> Self {
        Self {
            setup_required: s.setup_required,
            setup_message: s.setup_message,
            methods: s.methods.into_iter().map(Into::into).collect(),
        }
    }
}

/// What a pairing code from the signed-in computer joins, shown before the person confirms.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PairingPreview {
    /// The account's display name, or its email when it has none.
    pub account: String,
    /// The library's display name.
    pub library: String,
    /// The library slug.
    pub project: String,
}

impl From<DevicePairingPreview> for PairingPreview {
    fn from(p: DevicePairingPreview) -> Self {
        Self {
            account: p.account,
            library: p.library,
            project: p.project,
        }
    }
}

/// A library the person may back up into: one they own, may write and may open.
#[derive(Debug, Clone, uniffi::Record)]
pub struct Library {
    /// The library's slug, the name in the server's routes.
    pub slug: String,
    /// The name to show.
    pub display_name: String,
}

impl From<CoreLibrary> for Library {
    fn from(l: CoreLibrary) -> Self {
        Self {
            slug: l.slug,
            display_name: l.display_name,
        }
    }
}

/// Which PhotoKit resource of an asset a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum ResourceKind {
    /// The original still.
    Photo,
    /// The original video.
    Video,
    /// The clip of a Live Photo.
    PairedVideo,
    /// The rendered edit of a photo.
    FullSizePhoto,
    /// The rendered edit of a video.
    FullSizeVideo,
    /// The edit recipe.
    AdjustmentData,
    /// The RAW of a RAW+JPEG pair.
    AlternatePhoto,
}

impl From<ResourceKind> for CoreKind {
    fn from(kind: ResourceKind) -> Self {
        match kind {
            ResourceKind::Photo => Self::Photo,
            ResourceKind::Video => Self::Video,
            ResourceKind::PairedVideo => Self::PairedVideo,
            ResourceKind::FullSizePhoto => Self::FullSizePhoto,
            ResourceKind::FullSizeVideo => Self::FullSizeVideo,
            ResourceKind::AdjustmentData => Self::AdjustmentData,
            ResourceKind::AlternatePhoto => Self::AlternatePhoto,
        }
    }
}

impl From<CoreKind> for ResourceKind {
    fn from(kind: CoreKind) -> Self {
        match kind {
            CoreKind::Photo => Self::Photo,
            CoreKind::Video => Self::Video,
            CoreKind::PairedVideo => Self::PairedVideo,
            CoreKind::FullSizePhoto => Self::FullSizePhoto,
            CoreKind::FullSizeVideo => Self::FullSizeVideo,
            CoreKind::AdjustmentData => Self::AdjustmentData,
            CoreKind::AlternatePhoto => Self::AlternatePhoto,
        }
    }
}

/// What an upload is to its photo (`OP-Role`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum UploadRole {
    /// A photo of its own.
    Original,
    /// The rendered edit.
    Edited,
    /// The edit recipe.
    Recipe,
    /// The Live Photo clip.
    Motion,
}

impl From<CoreRole> for UploadRole {
    fn from(role: CoreRole) -> Self {
        match role {
            CoreRole::Original => Self::Original,
            CoreRole::Edited => Self::Edited,
            CoreRole::Recipe => Self::Recipe,
            CoreRole::Motion => Self::Motion,
        }
    }
}

/// One resource the shell lists from PhotoKit.
#[derive(Debug, Clone, uniffi::Record)]
pub struct LocalResource {
    /// The stable opaque reference (the SHA-256 of the PhotoKit identifier).
    pub local_ref: String,
    /// Which resource of the asset.
    pub kind: ResourceKind,
    /// Modification time, milliseconds since the epoch.
    pub modified_ms: i64,
    /// Size in bytes, when the platform says (PhotoKit gives none before iOS 27); the size the hash
    /// read is recorded either way.
    pub size: Option<u64>,
    /// Creation time, milliseconds since the epoch.
    pub created_ms: i64,
    /// The name the platform gives the resource (PhotoKit: `PHAssetResource.originalFilename`),
    /// sent with its upload as `OP-Name`.
    #[uniffi(default = None)]
    pub original_name: Option<String>,
}

impl From<LocalResource> for LocalAsset {
    fn from(r: LocalResource) -> Self {
        Self {
            key: op_phone_core::store::assets::AssetKey {
                local_ref: r.local_ref,
                kind: r.kind.into(),
            },
            modified_ms: r.modified_ms,
            size: r.size,
            created_ms: r.created_ms,
            original_name: r.original_name,
        }
    }
}

impl From<AssetRow> for LocalResource {
    fn from(row: AssetRow) -> Self {
        Self {
            local_ref: row.key.local_ref,
            kind: row.key.kind.into(),
            modified_ms: row.modified_ms,
            size: row.size,
            created_ms: row.created_ms,
            original_name: row.original_name,
        }
    }
}

/// An original the phone no longer has and the server holds: the shell may offer to remove the
/// server's copy from the person's library view, or acts on `verified` ones in its own review.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct DeletedAsset {
    /// The asset's reference.
    pub local_ref: String,
    /// The id the server holds it under.
    pub image_id: String,
    /// When the phone was found to have deleted it, milliseconds since the epoch.
    pub deleted_at_ms: i64,
    /// Whether the server's copy was verified byte for byte.
    pub verified: bool,
}

impl From<CoreDeleted> for DeletedAsset {
    fn from(asset: CoreDeleted) -> Self {
        Self {
            local_ref: asset.local_ref,
            image_id: asset.image_id,
            deleted_at_ms: asset.deleted_at_ms,
            verified: asset.verified,
        }
    }
}

/// A page of deleted assets; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct DeletedPage {
    /// The assets, oldest deletion first.
    pub items: Vec<DeletedAsset>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<CoreDeleted>> for DeletedPage {
    fn from(page: Page<CoreDeleted>) -> Self {
        Self {
            items: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// An asset of the phone that a list names: freeing up space, or what the server deleted.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct HeldAsset {
    /// The asset's reference.
    pub local_ref: String,
    /// The bytes of its resources.
    pub size_bytes: u64,
    /// When the asset was created, milliseconds since the epoch.
    pub created_ms: i64,
}

impl From<CoreHeld> for HeldAsset {
    fn from(asset: CoreHeld) -> Self {
        Self {
            local_ref: asset.local_ref,
            size_bytes: asset.size_bytes,
            created_ms: asset.created_ms,
        }
    }
}

/// A page of assets; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct HeldPage {
    /// The assets, oldest first.
    pub items: Vec<HeldAsset>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<CoreHeld>> for HeldPage {
    fn from(page: Page<CoreHeld>) -> Self {
        Self {
            items: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// What proving a batch of assets found: the ones that may be deleted from the phone.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct DeletionVerdict {
    /// The assets whose every resource the server holds byte for byte, in the order asked.
    pub offered: Vec<HeldAsset>,
    /// Assets asked about that are not offered.
    pub refused: u32,
    /// Resources queued for upload again because the server held other bytes or lost its copy.
    pub requeued: u32,
}

impl From<CoreVerdict> for DeletionVerdict {
    fn from(verdict: CoreVerdict) -> Self {
        Self {
            offered: verdict.offered.into_iter().map(Into::into).collect(),
            refused: verdict.refused,
            requeued: verdict.requeued,
        }
    }
}

/// The creation request of the shell's own upload session.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct UploadRequest {
    /// The upload service's address.
    pub url: String,
    /// The HTTP method.
    pub method: String,
    /// The headers to send: the upload's fields and the bearer.
    pub headers: Vec<HttpHeader>,
}

impl From<CoreUploadRequest> for UploadRequest {
    fn from(request: CoreUploadRequest) -> Self {
        Self {
            url: request.url,
            method: request.method.to_owned(),
            headers: request
                .headers
                .into_iter()
                .map(|(name, value)| HttpHeader { name, value })
                .collect(),
        }
    }
}

/// What the core made of a finished upload's answer.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum UploadAnswer {
    /// The server took the file; it is uploaded under this id.
    Accepted {
        /// The id the server filed it under.
        image_id: String,
        /// What the server did: `ingested`, `duplicate`, `member` or `orphan`.
        result: String,
    },
    /// The server refused the file.
    Refused {
        /// The served error code.
        code: String,
        /// The served sentence, when there is one.
        sentence: Option<String>,
        /// Seconds since the epoch at which it may be tried again.
        retry_at: i64,
    },
    /// The server failed; try again later.
    Retry {
        /// Seconds since the epoch at which it may be tried again.
        retry_at: i64,
    },
}

impl From<CoreUploadAnswer> for UploadAnswer {
    fn from(answer: CoreUploadAnswer) -> Self {
        match answer {
            CoreUploadAnswer::Accepted { image_id, result } => Self::Accepted { image_id, result },
            CoreUploadAnswer::Refused {
                code,
                sentence,
                retry_at,
            } => Self::Refused {
                code,
                sentence,
                retry_at,
            },
            CoreUploadAnswer::Retry { retry_at } => Self::Retry { retry_at },
        }
    }
}

/// Where a failing resource failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FailureStage {
    /// The shell could not export the resource to a file.
    Export,
    /// The upload failed or was refused.
    Upload,
}

/// One resource that keeps failing, with why.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct BackupFailure {
    /// The asset's reference.
    pub local_ref: String,
    /// Which resource of the asset.
    pub kind: ResourceKind,
    /// Where it failed.
    pub stage: FailureStage,
    /// Why: the shell's own code for an export, `offline`, `server` or the server's refusal code.
    pub code: String,
    /// The words to show: the shell's own for an export failure, the server's served message for a
    /// refusal; `None` for `offline` and `server`, whose words are the shell's chrome.
    pub sentence: Option<String>,
    /// How many times it failed.
    pub attempts: u32,
    /// Seconds since the epoch before which it is not tried again.
    pub retry_at: i64,
}

impl From<CoreFailure> for BackupFailure {
    fn from(failure: CoreFailure) -> Self {
        Self {
            local_ref: failure.local_ref,
            kind: failure.kind.into(),
            stage: match failure.stage {
                CoreStage::Export => FailureStage::Export,
                CoreStage::Upload => FailureStage::Upload,
            },
            code: failure.code,
            sentence: failure.sentence,
            attempts: failure.attempts,
            retry_at: failure.retry_at,
        }
    }
}

/// A page of failures; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FailurePage {
    /// The failures, by asset reference.
    pub items: Vec<BackupFailure>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<CoreFailure>> for FailurePage {
    fn from(page: Page<CoreFailure>) -> Self {
        Self {
            items: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// What is left to back up, from the local queue (no server needed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct WaitingTotals {
    /// Resources left.
    pub count: u64,
    /// The sum of the sizes that are known.
    pub bytes: u64,
    /// Resources whose size is not known yet; the total is then "at least".
    pub unsized_count: u64,
}

impl From<CoreTotals> for WaitingTotals {
    fn from(totals: CoreTotals) -> Self {
        Self {
            count: totals.count,
            bytes: totals.bytes,
            unsized_count: totals.unsized_count,
        }
    }
}

/// One resource left to back up.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct WaitingItem {
    /// The asset's reference.
    pub local_ref: String,
    /// Which resource of the asset.
    pub kind: ResourceKind,
    /// Creation time, milliseconds since the epoch.
    pub created_ms: i64,
    /// Size in bytes, when known.
    pub size: Option<u64>,
}

impl From<CoreWaiting> for WaitingItem {
    fn from(item: CoreWaiting) -> Self {
        Self {
            local_ref: item.local_ref,
            kind: item.kind.into(),
            created_ms: item.created_ms,
            size: item.size,
        }
    }
}

/// A page of what is left to back up; pass `next` as `after` to read the page after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct WaitingPage {
    /// The resources, by asset reference.
    pub items: Vec<WaitingItem>,
    /// The cursor of the next page; `None` on the last page.
    pub next: Option<String>,
}

impl From<Page<CoreWaiting>> for WaitingPage {
    fn from(page: Page<CoreWaiting>) -> Self {
        Self {
            items: page.items.into_iter().map(Into::into).collect(),
            next: page.next,
        }
    }
}

/// What listing the resources changed.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct ListSummary {
    /// Resources not seen before.
    pub added: u64,
    /// Resources whose date or size changed.
    pub changed: u64,
    /// Resources already known.
    pub unchanged: u64,
}

impl From<CoreList> for ListSummary {
    fn from(s: CoreList) -> Self {
        Self {
            added: s.added as u64,
            changed: s.changed as u64,
            unchanged: s.unchanged as u64,
        }
    }
}

/// What reading an exported file found.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FileHashes {
    /// The id the server will give the photo.
    pub image_id: String,
    /// The SHA-256 of the whole file, in hex.
    pub sha256: String,
    /// The file's size.
    pub size: u64,
}

/// A check pass.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct CheckSummary {
    /// Resources asked about.
    pub asked: u64,
    /// The library says it holds them (a plan, never a proof).
    pub present: u64,
    /// The library lacks them: queued for upload.
    pub absent: u64,
}

impl From<CoreCheck> for CheckSummary {
    fn from(s: CoreCheck) -> Self {
        Self {
            asked: s.asked,
            present: s.present,
            absent: s.absent,
        }
    }
}

/// A verify pass.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct VerifySummary {
    /// Resources asked about.
    pub asked: u64,
    /// Verified byte for byte: the only ones the app may offer to delete.
    pub kept: u64,
    /// Queued for upload again.
    pub requeued: u64,
    /// Declined by the server on purpose; their state is kept.
    pub not_stored: u64,
}

impl From<CoreVerify> for VerifySummary {
    fn from(s: CoreVerify) -> Self {
        Self {
            asked: s.asked,
            kept: s.kept,
            requeued: s.requeued,
            not_stored: s.not_stored,
        }
    }
}

/// One resource of the upload queue.
#[derive(Debug, Clone, uniffi::Record)]
pub struct UploadKey {
    /// The resource's reference.
    pub local_ref: String,
    /// Which resource.
    pub kind: ResourceKind,
}

impl From<UploadKey> for op_phone_core::store::assets::AssetKey {
    fn from(k: UploadKey) -> Self {
        Self {
            local_ref: k.local_ref,
            kind: k.kind.into(),
        }
    }
}

/// An upload that may start now.
#[derive(Debug, Clone, uniffi::Record)]
pub struct UploadPlan {
    /// The resource's reference.
    pub local_ref: String,
    /// Which resource.
    pub kind: ResourceKind,
    /// Its role (`OP-Role`).
    pub role: UploadRole,
    /// Size in bytes.
    pub size: u64,
    /// The image id the core computed.
    pub image_id: String,
    /// The SHA-256 in hex (`OP-Sha256`).
    pub sha256: String,
    /// For a member, its original's image id (`OP-Of`).
    pub of_image_id: Option<String>,
    /// How many times it failed before.
    pub attempts: u32,
}

impl From<DueUpload> for UploadPlan {
    fn from(d: DueUpload) -> Self {
        Self {
            local_ref: d.key.local_ref,
            kind: d.key.kind.into(),
            role: d.role.into(),
            size: d.size,
            image_id: d.image_id,
            sha256: d.sha256,
            of_image_id: d.of_image_id,
            attempts: d.attempts,
        }
    }
}

/// The server's answer to a finished tus upload.
#[derive(Debug, Clone, uniffi::Record)]
pub struct UploadResult {
    /// The image id the server filed it under.
    pub image_id: String,
    /// What it did: `ingested`, `duplicate`, `member` or `orphan`.
    pub result: String,
}

impl From<UploadOutcome> for UploadResult {
    fn from(o: UploadOutcome) -> Self {
        Self {
            image_id: o.image_id,
            result: o.result,
        }
    }
}

/// What PhotoKit knows of a photo that is now on the server.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AssetDescription {
    /// The asset's reference.
    pub local_ref: String,
    /// Wall-clock capture time, ISO date-time without zone.
    pub taken_local: Option<String>,
    /// The UTC offset of that time in minutes.
    pub offset_minutes: Option<i32>,
    /// The instant in UTC with `Z`.
    pub taken_utc: Option<String>,
    /// Latitude.
    pub latitude: Option<f64>,
    /// Longitude.
    pub longitude: Option<f64>,
    /// Altitude in metres.
    pub altitude_m: Option<f64>,
    /// Whether it is a favourite.
    pub favourite: Option<bool>,
    /// The names of its albums on the phone.
    pub albums: Vec<String>,
    /// The caption.
    pub caption: Option<String>,
}

impl From<AssetDescription> for Description {
    fn from(d: AssetDescription) -> Self {
        Self {
            local_ref: d.local_ref,
            taken_local: d.taken_local,
            offset_minutes: d.offset_minutes,
            taken_utc: d.taken_utc,
            latitude: d.latitude,
            longitude: d.longitude,
            altitude_m: d.altitude_m,
            favourite: d.favourite,
            albums: d.albums,
            caption: d.caption,
        }
    }
}

/// What the descriptions did.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DescribeSummary {
    /// Photos written.
    pub written: u32,
    /// Photos already up to date.
    pub unchanged: u32,
    /// Photos where the person's change on the server stands.
    pub kept_person_change: u32,
    /// Photos refused.
    pub refused: u32,
    /// Photos not yet on the server.
    pub skipped: u32,
    /// The served sentences of the refusals.
    pub refusals: Vec<String>,
}

impl From<CoreDescribe> for DescribeSummary {
    fn from(s: CoreDescribe) -> Self {
        Self {
            written: s.written,
            unchanged: s.unchanged,
            kept_person_change: s.kept_person_change,
            refused: s.refused,
            skipped: s.skipped,
            refusals: s.refusals,
        }
    }
}

/// The platform of this device.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum DevicePlatform {
    /// An iPhone.
    Ios,
    /// An Android phone.
    Android,
}

impl From<DevicePlatform> for Platform {
    fn from(p: DevicePlatform) -> Self {
        match p {
            DevicePlatform::Ios => Self::Ios,
            DevicePlatform::Android => Self::Android,
        }
    }
}

/// One switch the app reports.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum SettingValue {
    /// On or off.
    Flag {
        /// The value.
        value: bool,
    },
    /// A number.
    Number {
        /// The value.
        value: i64,
    },
    /// A short word.
    Word {
        /// The value.
        value: String,
    },
}

impl From<SettingValue> for CoreSetting {
    fn from(s: SettingValue) -> Self {
        match s {
            SettingValue::Flag { value } => Self::Flag(value),
            SettingValue::Number { value } => Self::Number(value),
            SettingValue::Word { value } => Self::Word(value),
        }
    }
}

/// What the app knows about itself for the device report; the counts come from the store.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DeviceInfo {
    /// The device's name.
    pub name: String,
    /// The platform.
    pub platform: DevicePlatform,
    /// The operating system's version.
    pub os_version: String,
    /// The app's version.
    pub app_version: String,
    /// When the last run finished (UTC).
    pub last_backup_at: Option<String>,
    /// The last error, at most 500 characters.
    pub last_error: Option<String>,
    /// The switches.
    pub settings: HashMap<String, SettingValue>,
}

/// How this device stands, as the server says it.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DeviceStatus {
    /// The state word (`backed_up`, `waiting`, `failing`, `not_seen`).
    pub state: String,
    /// The served words of the state.
    pub state_label: String,
    /// Resources verified on the server.
    pub backed_up: u32,
    /// Resources still to upload.
    pub waiting: u32,
    /// Resources whose upload keeps failing.
    pub failed: u32,
}

impl From<PhoneDevice> for DeviceStatus {
    fn from(d: PhoneDevice) -> Self {
        Self {
            state: d.state,
            state_label: d.state_label,
            backed_up: d.backed_up,
            waiting: d.waiting,
            failed: d.failed,
        }
    }
}

/// Counts of this device's backup, from the local store.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct BackupStatus {
    /// Verified byte for byte.
    pub backed_up: u64,
    /// On their way.
    pub waiting: u64,
    /// Failing uploads.
    pub failed: u64,
}

/// Which picture of a photo.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum PictureKind {
    /// The grid's picture.
    Thumbnail,
    /// The viewer's picture.
    Preview,
}

pub(crate) fn failed(message: impl Into<String>) -> PhoneError {
    PhoneError::Failed {
        message: message.into(),
    }
}
