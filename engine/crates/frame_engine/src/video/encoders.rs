//! The appearance encoders of a tracker profile (plan 14 sections 4.3 and 4.7): what a served
//! encoder takes and gives, the check of a group's tracker file against it, and the crops of a
//! frame's detections for it.
//!
//! An encoder is a model of the repository named by a group of the profile. Its facts come from
//! the files the engine serves it from: `config.pbtxt` (the input `[3, height, width]` and the
//! output width), and the newest version's `model.json` (the architecture, which says how its
//! pixels are normalised and, for a PE tower, which shape buckets it has). The group's tracker file
//! restates the same facts in NVIDIA's `ReID` keys (`reidFeatureSize`, `inferDims`, `colorFormat`,
//! `offsets`, `netScaleFactor`); a file that disagrees with the served model is refused, naming
//! both values, because the engine would otherwise feed the model something it was not built for.
//!
//! A crop is cut the way the group's `crop` says (`gpu_track::profile::Crop`):
//!
//! - `box_rule`: the photo path's crop of the same encoder ([`crate::branches::embed::crop_plan`]:
//!   the PE tower letterboxes the box into its square, MobileCLIP centre-crops it), so a track's
//!   feature is made by the method of a photo's box vector; for a face group, the `ArcFace` warp of
//!   the face's five landmarks ([`crate::branches::faces::align::warp_params`]);
//! - `letterbox`: the box fitted into the input with its aspect kept, centred on the fill;
//! - `squash`: the box stretched to the input;
//! - `rect { height, width }`: the box stretched to that rectangular input, accepted only when the
//!   served model's input is that rectangle and, for a PE tower, its spec lists the bucket.

use std::path::Path;

use gpu_track::config::{ColorFormat, InputOrder, TrackerConfig};
use gpu_track::profile::{Crop, FACE_CLASS, Group, Profile};

use super::models::latest_version;
use super::vectors::{TrackVectors, VectorRule, VectorSource};
use crate::branches::InputSpec;
use crate::branches::embed::{self, INPUT};
use crate::branches::faces::align;
use crate::branches::faces::warp::FaceWarps;
use crate::geometry::{GeometryError, letterbox_rect};
use crate::kernels::{Filter, Resample};
use crate::models::reid::ReidManifest;
use crate::wire::plan::CropEmbedSpec;

/// The padding value of a crop's letterbox: the grey the photo path's crop encoders are fed.
const CROP_FILL: u8 = 128;
/// The most crops one encoder call carries: the model server's own batch bound for a video's
/// call, so one call's input stays a slot of the shared region.
const MAX_ROWS: usize = 32;
/// The relative difference under which two normalisation scales are the same value (the tracker
/// file writes `0.0078431373` for `1 / 127.5`).
const SCALE_TOLERANCE: f32 = 1e-3;

/// Which family an encoder is, which says how it takes its crops and what it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderKind {
    /// The PE-Core image tower, served at one shape bucket.
    Pe,
    /// The MobileCLIP image tower.
    MobileClip,
    /// A dedicated `ReID` network.
    Reid,
    /// The `ArcFace` recogniser: takes aligned faces only.
    ArcFace,
}

impl EncoderKind {
    /// The family of a `model.json` architecture; `None` for a model that is no appearance encoder.
    fn of_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            "pe" => Some(Self::Pe),
            "mobileclip" => Some(Self::MobileClip),
            "reid" => Some(Self::Reid),
            "iresnet" => Some(Self::ArcFace),
            _ => None,
        }
    }

    /// The output the encoder answers with.
    #[must_use]
    pub fn output(self) -> &'static str {
        match self {
            Self::Pe | Self::MobileClip => embed::OUTPUT,
            Self::Reid => crate::models::reid::OUTPUT,
            Self::ArcFace => crate::branches::faces::OUTPUT,
        }
    }

    /// [`Self::output`] as the call lists it.
    #[must_use]
    pub fn outputs(self) -> &'static [&'static str] {
        match self {
            Self::Pe | Self::MobileClip => &[embed::OUTPUT],
            Self::Reid => &[crate::models::reid::OUTPUT],
            Self::ArcFace => &[crate::branches::faces::OUTPUT],
        }
    }
}

/// A model's input normalisation per channel: the offsets, then the scales ([`EncoderFacts`]).
pub type Normalisation = ([f32; 3], [f32; 3]);

/// What a served encoder takes and gives.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderFacts {
    /// The family.
    pub kind: EncoderKind,
    /// `(height, width)` of the input the model is served at.
    pub input: (u32, u32),
    /// The width of its output.
    pub feature_size: usize,
    /// The model's batch bound.
    pub max_batch: u32,
    /// What the model's graph subtracts from each channel of a 0 to 255 pixel, and what it
    /// multiplies the shifted channel by (`255 * mean` and `1 / (255 * std)` of a `ReID`
    /// manifest): what the tracker file's `offsets` and `netScaleFactor` must state.
    pub normalisation: Normalisation,
    /// A PE tower's shape buckets, `(height, width)`; empty for the other families.
    pub buckets: Vec<(u32, u32)>,
}

fn to_u32(v: usize, what: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("{what} {v} is out of range"))
}

/// The facts of the encoder `name` of the repository at `root`.
///
/// # Errors
///
/// The text naming the model and what is missing or not an appearance encoder: no config or
/// manifest, a model of another family, an input that is not `[3, height, width]` or an output
/// that is not one vector.
pub fn read_facts(root: &Path, name: &str) -> Result<EncoderFacts, String> {
    let at = |what: String| format!("encoder {name}: {what}");
    let folder = latest_version(root, name).map_err(|e| at(e.to_string()))?;
    let manifest_path = folder.join("model.json");
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| at(format!("{}: {e}", manifest_path.display())))?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| at(e.to_string()))?;
    let architecture = json
        .get("architecture")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| at("model.json names no architecture".into()))?;
    let kind = EncoderKind::of_architecture(architecture).ok_or_else(|| {
        at(format!(
            "architecture {architecture:?} is not an appearance encoder (pe, mobileclip, reid or iresnet)"
        ))
    })?;
    let mut facts = served_shape(root, name, kind).map_err(at)?;
    match kind {
        EncoderKind::Pe => {
            let manifest =
                vit_rs::manifest::Manifest::read(&folder).map_err(|e| at(e.to_string()))?;
            let spec =
                vit_rs::arch::PeSpec::from_manifest(&manifest).map_err(|e| at(e.to_string()))?;
            facts.buckets = spec
                .buckets
                .iter()
                .map(|&(h, w)| Ok((to_u32(h, "bucket height")?, to_u32(w, "bucket width")?)))
                .collect::<Result<_, String>>()
                .map_err(at)?;
        }
        EncoderKind::MobileClip => facts.normalisation = ([0.0; 3], [1.0 / 255.0; 3]),
        EncoderKind::Reid => {
            let manifest = ReidManifest::parse(&text).map_err(|e| at(e.to_string()))?;
            let (mean, std) = manifest.normalisation();
            facts.normalisation = (mean.map(|m| m * 255.0), std.map(|s| 1.0 / (255.0 * s)));
        }
        EncoderKind::ArcFace => {
            let manifest =
                faces_rs::manifest::Manifest::read(&folder).map_err(|e| at(e.to_string()))?;
            let spec = faces_rs::arcface::ArcfaceSpec::from_manifest(&manifest)
                .map_err(|e| at(e.to_string()))?;
            facts.normalisation = (
                [spec.normalize.mean as f32; 3],
                [(1.0 / spec.normalize.std) as f32; 3],
            );
        }
    }
    Ok(facts)
}

/// The facts the model's `config.pbtxt` gives: its input, output width and batch bound, with the
/// normalisation of a PE tower (the family the other kinds replace).
fn served_shape(root: &Path, name: &str, kind: EncoderKind) -> Result<EncoderFacts, String> {
    let config_path = root.join(name).join("config.pbtxt");
    let config_text = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let config = crate::repository::config::parse(&config_text)
        .and_then(|c| c.tensor_model())
        .map_err(|e| format!("config.pbtxt: {e}"))?;
    let ([input], [output]) = (&config.inputs[..], &config.outputs[..]) else {
        return Err("an encoder has one input and one output".into());
    };
    // the engine writes every crop into `images` as UINT8 rows and reads the family's output
    if input.name != INPUT || input.datatype != InputSpec::DATATYPE {
        return Err(format!(
            "input {} of type {} is not {INPUT} of type {}",
            input.name,
            input.datatype,
            InputSpec::DATATYPE
        ));
    }
    if output.name != kind.output() {
        return Err(format!(
            "output {} is not {}, which a {kind:?} encoder answers with",
            output.name,
            kind.output()
        ));
    }
    if config.max_batch_size == 0 {
        return Err("max_batch_size 0: the engine sends a batch of crops".into());
    }
    let [3, height, width] = input.shape[..] else {
        return Err(format!("input {:?} is not [3, height, width]", input.shape));
    };
    let [width_out] = output.shape[..] else {
        return Err(format!("output {:?} is not one vector", output.shape));
    };
    let positive = |v: i64, what: &str| {
        usize::try_from(v)
            .ok()
            .filter(|v| *v > 0)
            .ok_or_else(|| format!("{what} {v} is not positive"))
    };
    let (height, width) = (
        positive(height, "input height")?,
        positive(width, "input width")?,
    );
    Ok(EncoderFacts {
        kind,
        input: (
            to_u32(height, "input height")?,
            to_u32(width, "input width")?,
        ),
        feature_size: positive(width_out, "output width")?,
        max_batch: u32::try_from(config.max_batch_size).unwrap_or(1),
        normalisation: ([127.5; 3], [1.0 / 127.5; 3]),
        buckets: Vec::new(),
    })
}

/// The encoders of a profile's groups, one entry per group in the profile's order, and the library's
/// crop encoder the track vectors are made in (plan 14 section 4.8).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrackEncoders {
    groups: Vec<Option<GroupEncoder>>,
    crop: Option<GroupEncoder>,
}

impl TrackEncoders {
    /// The encoders of a profile's groups, one entry per group in the profile's order, and no crop
    /// encoder.
    #[must_use]
    pub fn new(groups: Vec<Option<GroupEncoder>>) -> Self {
        Self { groups, crop: None }
    }

    /// The same encoders with `crop` as the crop encoder of the track vectors.
    #[must_use]
    pub fn with_crop(mut self, crop: Option<GroupEncoder>) -> Self {
        self.crop = crop;
        self
    }

    /// The encoder of group `index` of the profile, when it has one.
    #[must_use]
    pub fn of(&self, index: usize) -> Option<&GroupEncoder> {
        self.groups.get(index).and_then(Option::as_ref)
    }

    /// The crop encoder the track vectors are made in, when the profile names one.
    #[must_use]
    pub fn crop(&self) -> Option<&GroupEncoder> {
        self.crop.as_ref()
    }

    /// Whether any group has an encoder.
    #[must_use]
    pub fn any(&self) -> bool {
        self.groups.iter().any(Option::is_some)
    }

    /// The names of the encoder models, the crop encoder included, once each, in the profile's
    /// order.
    #[must_use]
    pub fn models(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for encoder in self.groups.iter().flatten().chain(&self.crop) {
            if !names.contains(&encoder.model.as_str()) {
                names.push(&encoder.model);
            }
        }
        names
    }

    /// How the tracks of `group`, number `index` of the profile, get their vector: from the
    /// tracker's gallery when the group's encoder is the crop encoder cut by the box rule (its
    /// features are the search features), else from a crop of the track made by the crop encoder.
    /// `None` for a group with no encoder, no feature output or the faces' own, and for a profile
    /// with no crop encoder: a track's vector is only ever in the crop encoder's space.
    #[must_use]
    pub fn vector_rule(&self, index: usize, group: &Group) -> Option<VectorRule> {
        let encoder = self.of(index)?;
        let crop = self.crop.as_ref()?;
        if is_face_group(group) || !group.tracker.reid.output_tensor {
            return None;
        }
        let source = if encoder.model == crop.model && encoder.cut == Cut::BoxRule {
            VectorSource::Gallery
        } else {
            VectorSource::CropEncoder
        };
        Some(VectorRule {
            source,
            model: crop.model.clone(),
        })
    }

    /// The vector rule of each class a video can have a track of, by class name: the labels of its
    /// detector through the profile's groups. A face never has a track vector.
    ///
    /// # Errors
    ///
    /// The text of the refusal when the profile cannot be resolved against the labels.
    pub fn track_vectors(
        &self,
        profile: &Profile,
        labels: &[String],
    ) -> Result<TrackVectors, String> {
        let resolution = profile.resolve(labels).map_err(|e| e.to_string())?;
        let groups = profile.groups();
        Ok(TrackVectors::new(
            labels
                .iter()
                .zip(&resolution.label_groups)
                .filter_map(|(label, &index)| {
                    self.vector_rule(index, groups.get(index)?)
                        .map(|rule| (label.clone(), rule))
                }),
        ))
    }
}

/// The library's crop encoder, checked against the served model: a PE tower or a MobileCLIP tower
/// with a square input, cut by the photo path's box rule so a track's vector is made as a photo's
/// box vector is.
///
/// # Errors
///
/// The text naming `crop_encoder` and the model when it is not in the repository, not an encoder of
/// those families or has no square input.
pub fn plan_crop_encoder(root: &Path, model: &str) -> Result<GroupEncoder, String> {
    let refuse = |why: String| format!("crop_encoder `{model}`: {why}");
    let facts = read_facts(root, model).map_err(refuse)?;
    let (height, width) = facts.input;
    if !matches!(facts.kind, EncoderKind::Pe | EncoderKind::MobileClip) || height != width {
        return Err(refuse(format!(
            "the crop encoder is a PE or MobileCLIP image tower with a square input, and this is {:?} at {height}x{width}",
            facts.kind
        )));
    }
    Ok(GroupEncoder {
        model: model.to_owned(),
        kind: facts.kind,
        cut: Cut::BoxRule,
        input: facts.input,
        feature_size: facts.feature_size,
        batch: (facts.max_batch as usize).clamp(1, MAX_ROWS),
    })
}

/// Every group of `profile` checked against the encoders of the repository at `root`.
///
/// # Errors
///
/// The text naming the group and what is refused ([`check_reid_switch`], [`read_facts`],
/// [`plan_group`]).
pub fn plan_profile(profile: &Profile, root: &Path) -> Result<TrackEncoders, String> {
    let mut planned = Vec::with_capacity(profile.groups().len());
    for group in profile.groups() {
        check_reid_switch(group)?;
        planned.push(match &group.reid {
            None => None,
            Some(model) => {
                let facts = read_facts(root, model).map_err(|e| refusal(group, e))?;
                Some(plan_group(group, &facts)?)
            }
        });
    }
    let crop = profile
        .crop_encoder()
        .map(|model| plan_crop_encoder(root, model))
        .transpose()?;
    Ok(TrackEncoders::new(planned).with_crop(crop))
}

/// How a group's detections are cut for its encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    /// The photo path's crop for the encoder.
    BoxRule,
    /// The box fitted into the input, aspect kept.
    Letterbox,
    /// The box stretched to the input (`squash`, or a `rect` the model's input is).
    Stretch,
    /// The `ArcFace` warp of the face's landmarks.
    FaceWarp,
}

/// A group's encoder, checked against the served model.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupEncoder {
    /// The model's name.
    pub model: String,
    /// Its family.
    pub kind: EncoderKind,
    /// How a detection is cut for it.
    pub cut: Cut,
    /// `(height, width)` of its input.
    pub input: (u32, u32),
    /// The width of its output.
    pub feature_size: usize,
    /// Crops to a call.
    pub batch: usize,
}

fn refusal(group: &Group, reason: impl std::fmt::Display) -> String {
    format!("group `{}`: {reason}", group.name)
}

/// Whether a group is the faces' own: it names the face class.
#[must_use]
pub fn is_face_group(group: &Group) -> bool {
    group.classes.iter().any(|c| c == FACE_CLASS)
}

/// The group's `ReID` keys against the served model, and the cut its `crop` asks for.
///
/// # Errors
///
/// The text naming the group and the disagreement, both values: `reidType` against the encoder,
/// `reidFeatureSize`, `inferDims`, `inputOrder`, `colorFormat`, `offsets` or `netScaleFactor`
/// against the model, a crop the model has no input or bucket for.
pub fn plan_group(group: &Group, facts: &EncoderFacts) -> Result<GroupEncoder, String> {
    let model = group
        .reid
        .clone()
        .ok_or_else(|| refusal(group, "no encoder is named"))?;
    let cut = cut_of(group, &model, facts)?;
    check_keys(group, &group.tracker, &model, facts)?;
    Ok(GroupEncoder {
        model,
        kind: facts.kind,
        cut,
        input: facts.input,
        feature_size: facts.feature_size,
        batch: (facts.max_batch as usize).clamp(1, MAX_ROWS),
    })
}

/// A group names an encoder exactly when its tracker file turns the appearance feature on.
///
/// # Errors
///
/// The text naming the group when the two disagree.
pub fn check_reid_switch(group: &Group) -> Result<(), String> {
    match (group.reid.as_deref(), group.tracker.reid.reid_type.is_on()) {
        (Some(model), false) => Err(refusal(
            group,
            format!(
                "it names the encoder `{model}` and its tracker file's reidType is 0 (no appearance feature)"
            ),
        )),
        (None, true) => Err(refusal(
            group,
            "its tracker file's reidType asks for an appearance feature and the group names no encoder",
        )),
        _ => Ok(()),
    }
}

fn check_keys(
    group: &Group,
    tracker: &TrackerConfig,
    model: &str,
    facts: &EncoderFacts,
) -> Result<(), String> {
    let reid = &tracker.reid;
    let served = |what: &str, file: String, model_has: String| {
        refusal(
            group,
            format!(
                "the tracker file says {what} {file}, and the served model `{model}` has {model_has}"
            ),
        )
    };
    if reid.feature_size != facts.feature_size {
        return Err(served(
            "reidFeatureSize",
            reid.feature_size.to_string(),
            facts.feature_size.to_string(),
        ));
    }
    let (h, w) = facts.input;
    let (want, order) = match reid.input_order {
        InputOrder::Nchw => ([3, h, w], "0 (NCHW)"),
        InputOrder::Nhwc => ([h, w, 3], "1 (NHWC)"),
    };
    if reid.infer_dims != want {
        return Err(refusal(
            group,
            format!(
                "the tracker file says inferDims {:?} with inputOrder {order}, and the served model `{model}` takes {want:?} in that order",
                reid.infer_dims
            ),
        ));
    }
    if reid.color_format != ColorFormat::Rgb {
        return Err(served(
            "colorFormat",
            "1 (BGR)".into(),
            "RGB crops (the engine writes RGB)".into(),
        ));
    }
    let (offsets, scales) = facts.normalisation;
    let offsets_differ = reid
        .offsets
        .iter()
        .zip(offsets)
        .any(|(a, b)| (a - b).abs() > 1e-3);
    if offsets_differ {
        return Err(served(
            "offsets",
            format!("{:?}", reid.offsets),
            format!("{offsets:?}"),
        ));
    }
    let [scale, rest @ ..] = scales;
    if rest
        .iter()
        .any(|s| (s - scale).abs() > SCALE_TOLERANCE * scale)
    {
        return Err(served(
            "netScaleFactor",
            format!("{} (one value for every channel)", reid.net_scale_factor),
            format!("a scale per channel, {scales:?}"),
        ));
    }
    if (reid.net_scale_factor - scale).abs() > SCALE_TOLERANCE * scale {
        return Err(served(
            "netScaleFactor",
            reid.net_scale_factor.to_string(),
            scale.to_string(),
        ));
    }
    Ok(())
}

fn cut_of(group: &Group, model: &str, facts: &EncoderFacts) -> Result<Cut, String> {
    let face = is_face_group(group);
    if face != (facts.kind == EncoderKind::ArcFace) {
        return Err(refusal(
            group,
            format!(
                "a face group is cut by the warp of its landmarks and takes the face recogniser, and `{model}` is {}",
                if face { "not one" } else { "one" }
            ),
        ));
    }
    let (h, w) = facts.input;
    match group.crop {
        Crop::BoxRule if face => Ok(Cut::FaceWarp),
        Crop::BoxRule => match facts.kind {
            EncoderKind::Pe | EncoderKind::MobileClip if h == w => Ok(Cut::BoxRule),
            EncoderKind::Pe | EncoderKind::MobileClip => Err(refusal(
                group,
                format!(
                    "crop box_rule is the photo path's square crop, and `{model}` takes {h}x{w}; name crop letterbox, squash or rect"
                ),
            )),
            _ => Err(refusal(
                group,
                format!(
                    "crop box_rule is the photo path's crop of the library's crop encoder, and `{model}` is a dedicated ReID network; name crop letterbox, squash or rect"
                ),
            )),
        },
        _ if face => Err(refusal(
            group,
            "a face group's crop is box_rule (the warp of its landmarks)",
        )),
        Crop::Letterbox => Ok(Cut::Letterbox),
        Crop::Squash => Ok(Cut::Stretch),
        Crop::Rect { height, width } => {
            if (height, width) != (h, w) {
                return Err(refusal(
                    group,
                    format!("crop rect {height}x{width}, and `{model}` is served at {h}x{w}"),
                ));
            }
            if facts.kind == EncoderKind::Pe && !facts.buckets.contains(&(height, width)) {
                return Err(refusal(
                    group,
                    format!(
                        "crop rect {height}x{width}: `{model}` has no such bucket (its buckets are {:?})",
                        facts.buckets
                    ),
                ));
            }
            Ok(Cut::Stretch)
        }
    }
}

/// How one encoder call's input is written.
#[derive(Debug, Clone, PartialEq)]
pub enum CallCut {
    /// One resample of the frame per crop.
    Resamples(Vec<Resample>),
    /// The face warp of every crop.
    Warps(FaceWarps),
}

/// One encoder call: its input and how the input is written from the frame.
#[derive(Debug, Clone, PartialEq)]
pub struct CropCall {
    /// The input tensor.
    pub input: InputSpec,
    /// The value of every byte of the input no resample writes.
    pub fill: u8,
    /// How the input is written.
    pub cut: CallCut,
}

/// A detection to embed: its index in the frame's detections and what its crop is cut from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Subject {
    /// Index in the frame's detections.
    pub detection: usize,
    /// The detection's rectangle in frame pixels, `x1, y1, x2, y2` (the photo path's rectangle).
    pub rect: [i64; 4],
    /// The face's five landmarks in frame pixels, for a face.
    pub landmarks: Option<[f32; 10]>,
}

/// The calls of a frame for one group, and which detection each row of them is.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Crops {
    /// The encoder calls, in row order.
    pub calls: Vec<CropCall>,
    /// The detection each row of the calls' answers belongs to, in call order.
    pub rows: Vec<usize>,
}

impl GroupEncoder {
    /// The crops of `subjects` for this encoder, in calls of its batch. A face the warp cannot
    /// place (landmarks without a usable transform) has no row.
    ///
    /// # Errors
    ///
    /// The text of a degenerate rectangle, or a face with no landmarks or non-finite ones.
    pub fn crops(&self, subjects: &[Subject]) -> Result<Crops, String> {
        match self.cut {
            Cut::FaceWarp => self.warps(subjects),
            Cut::BoxRule => self.photo_crops(subjects),
            Cut::Letterbox | Cut::Stretch => self.fitted(subjects),
        }
    }

    fn photo_crops(&self, subjects: &[Subject]) -> Result<Crops, String> {
        let spec = CropEmbedSpec {
            model: self.model.clone(),
            size: self.input.0,
            batch: u32::try_from(self.batch).unwrap_or(1),
            crop_recipe: match self.kind {
                EncoderKind::MobileClip => "center_crop_bilinear",
                _ => "letterbox",
            }
            .to_owned(),
            fill: u32::from(CROP_FILL),
        };
        let rects: Vec<[i64; 4]> = subjects.iter().map(|s| s.rect).collect();
        let plan =
            embed::crop_plan(&spec, &[None], &rects, None, &[]).map_err(|e| e.to_string())?;
        Ok(Crops {
            calls: plan
                .chunks
                .into_iter()
                .map(|chunk| CropCall {
                    input: chunk.input,
                    fill: chunk.fill,
                    cut: CallCut::Resamples(chunk.resamples),
                })
                .collect(),
            rows: subjects.iter().map(|s| s.detection).collect(),
        })
    }

    fn fitted(&self, subjects: &[Subject]) -> Result<Crops, String> {
        let (h, w) = (i64::from(self.input.0), i64::from(self.input.1));
        let keep_aspect = self.cut == Cut::Letterbox;
        let mut calls = Vec::new();
        for group in subjects.chunks(self.batch) {
            let resamples = group
                .iter()
                .enumerate()
                .map(|(k, s)| fit(&s.rect, k, (w, h), keep_aspect))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            calls.push(CropCall {
                input: InputSpec {
                    name: INPUT,
                    shape: [group.len() as i64, 3, h, w],
                },
                fill: CROP_FILL,
                cut: CallCut::Resamples(resamples),
            });
        }
        Ok(Crops {
            calls,
            rows: subjects.iter().map(|s| s.detection).collect(),
        })
    }

    fn warps(&self, subjects: &[Subject]) -> Result<Crops, String> {
        let mut usable = Vec::new();
        for s in subjects {
            let landmarks = s
                .landmarks
                .ok_or_else(|| format!("detection {} is a face with no landmarks", s.detection))?;
            let warp = align::warp_params(&landmarks)?;
            if warp.ok {
                usable.push((s.detection, warp));
            }
        }
        let side = align::ARCFACE_SIZE as i64;
        let calls = usable
            .chunks(self.batch)
            .map(|group| CropCall {
                input: InputSpec {
                    name: INPUT,
                    shape: [group.len() as i64, 3, side, side],
                },
                fill: 0,
                cut: CallCut::Warps(FaceWarps {
                    inv: group.iter().map(|(_, w)| w.inv).collect(),
                    taps: group.iter().map(|(_, w)| w.taps).collect(),
                    size: align::ARCFACE_SIZE as u32,
                }),
            })
            .collect();
        Ok(Crops {
            calls,
            rows: usable.iter().map(|(d, _)| *d).collect(),
        })
    }
}

/// The resample of the `k`-th rectangle of a call into an input of `w x h`: stretched over all of
/// it, or fitted with its aspect kept and centred.
fn fit(
    rect: &[i64; 4],
    k: usize,
    (w, h): (i64, i64),
    keep_aspect: bool,
) -> Result<Resample, GeometryError> {
    let [x1, y1, x2, y2] = *rect;
    let (rw, rh) = (x2 - x1, y2 - y1);
    let canvas = usize::try_from(3 * w * h).map_err(|_| GeometryError::EmptyWindow)?;
    let (size, offset) = if keep_aspect {
        let g = letterbox_rect(rw, rh, w, h)?;
        (
            [g.new_w, g.new_h],
            usize::try_from(g.top * w + g.left).map_err(|_| GeometryError::EmptyWindow)?,
        )
    } else {
        if rw <= 0 || rh <= 0 {
            return Err(GeometryError::DegenerateSize { w: rw, h: rh });
        }
        ([w, h], 0)
    };
    Ok(Resample {
        roi: [x1, y1, rw, rh],
        size,
        window: [0, 0, size[0], size[1]],
        dst_offset: k * canvas + offset,
        plane: w * h,
        row_stride: w,
        filter: Filter::Antialias,
    })
}

#[cfg(test)]
mod tests;
