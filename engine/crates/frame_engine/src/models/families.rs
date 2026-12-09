//! Which family serves a repository model, and the load of it (card P2.4): the
//! [`Families`] of the native runtime.
//!
//! A model's family comes from the `architecture` its `model.json` names, never from its name (a
//! promoted model has any name). `OP_FRAME_ENGINE_NATIVE_FAMILIES` chooses which families run in
//! process while they are gated; a model of another family answers
//! [`FamilyError::NotNative`] and stays with the model server. The sessions the families run on
//! come from a [`Sessions`]: the card's device sessions in the engine, anything else in a test.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use gpu_runtime::{
    DeviceBackend, EvictingGovernor, LoadContext, LoadError, ModelBuilder, ModelId, ModelRegistry,
    RegistryError,
};
use ppocr_rs::buckets::Shape;

use super::clip::{ClipBuilder, IMAGE_OUTPUT, TextForward, TextRun};
use super::faces::FacesBuilder;
use super::identity_text::IdentityTextBuilder;
use super::ocr::OcrBuilder;
use super::pe::{self, PeBuilder};
use super::rows::{
    EmbedForward, OcrDetForward, OcrRecForward, PlateForward, RowsRun, ScrfdForward,
};
use super::wired::{Forward, Open, Wiring};
use super::yolo::{DetectRun, YoloBuilder, YoloForward};
use crate::repository::{Families, FamilyError, LoadRequest, ServingConfig};

/// A family of models that can run in the engine's process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Family {
    /// The YOLO box detectors.
    Yolo,
    /// The PE-Core image encoder.
    Pe,
    /// The MobileCLIP image tower and the text towers.
    Clip,
    /// The plate reader.
    Plate,
    /// SCRFD and ArcFace.
    Faces,
    /// The PP-OCR detector and recogniser.
    Ocr,
}

impl Family {
    /// Every family, in the order the setting lists them.
    pub const ALL: [Self; 6] = [
        Self::Yolo,
        Self::Pe,
        Self::Clip,
        Self::Plate,
        Self::Faces,
        Self::Ocr,
    ];

    /// The name the setting uses.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Yolo => "yolo",
            Self::Pe => "pe",
            Self::Clip => "clip",
            Self::Plate => "plate",
            Self::Faces => "faces",
            Self::Ocr => "ocr",
        }
    }

    /// The family named `name`, if there is one.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The family of a `model.json` architecture, if a family serves it.
    #[must_use]
    pub fn of_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            a if a.starts_with("yolo") => Some(Self::Yolo),
            "pe" => Some(Self::Pe),
            "mobileclip" | "clip_text" => Some(Self::Clip),
            "cct" => Some(Self::Plate),
            "scrfd" | "iresnet" => Some(Self::Faces),
            "ppocr_det" | "ppocr_rec" => Some(Self::Ocr),
            _ => None,
        }
    }
}

/// Where a model's files are and how large a batch its session serves.
#[derive(Debug, Clone)]
pub struct Folder {
    /// `<repository>/<name>/<version>`.
    pub dir: PathBuf,
    /// The batcher's `max_batch`.
    pub max_batch: usize,
}

/// The sessions the families run on, opened while a model loads (weights through `ctx.weights`).
pub trait Sessions<D: DeviceBackend>: Send + Sync + 'static {
    /// A box detector.
    ///
    /// # Errors
    ///
    /// The load refusal: a weight, a budget, a kernel area not built.
    fn yolo(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &yolors::manifest::Manifest,
    ) -> Result<Box<dyn DetectRun>, LoadError>;

    /// The PE encoder (every bucket of its spec).
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn pe(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError>;

    /// The MobileCLIP image tower.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn clip_image(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError>;

    /// A text tower.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn clip_text(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn TextRun>, LoadError>;

    /// The plate reader.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn plate(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError>;

    /// SCRFD or ArcFace.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn faces(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError>;

    /// The OCR detector or recogniser at `shapes`.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn ocr(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &ppocr_rs::manifest::Manifest,
        shapes: &[ppocr_rs::buckets::Shape],
    ) -> Result<Box<dyn RowsRun>, LoadError>;
}

/// The native runtime's families over a [`Sessions`].
pub struct NativeFamilies<D: DeviceBackend> {
    sessions: Arc<dyn Sessions<D>>,
    governor: Arc<EvictingGovernor>,
    enabled: BTreeSet<Family>,
    ocr_shapes: Vec<Shape>,
}

impl<D: DeviceBackend> NativeFamilies<D> {
    /// The families `enabled` over `sessions`; the OCR networks are lowered at `ocr_shapes` (the
    /// detector's shapes are `Shape::Det`, the recogniser's `Shape::Rec`).
    pub fn new(
        sessions: Arc<dyn Sessions<D>>,
        governor: Arc<EvictingGovernor>,
        enabled: impl IntoIterator<Item = Family>,
        ocr_shapes: Vec<Shape>,
    ) -> Self {
        Self {
            sessions,
            governor,
            enabled: enabled.into_iter().collect(),
            ocr_shapes,
        }
    }

    /// Whether `family` runs in process.
    #[must_use]
    pub fn serves(&self, family: Family) -> bool {
        self.enabled.contains(&family)
    }
}

/// A model that cannot be built is refused like a load that failed.
fn refused(name: &str, why: impl std::fmt::Display) -> FamilyError {
    FamilyError::Registry(RegistryError::Load {
        model: ModelId::new(name),
        source: Box::new(LoadError::Failed(why.to_string())),
    })
}

/// A forward pass opened by `make` once the load has leased the session's arena.
fn open<D: DeviceBackend>(
    make: impl Fn(&LoadContext<'_, D>) -> Result<Box<dyn Forward>, LoadError> + Send + Sync + 'static,
) -> Open<D> {
    Arc::new(make)
}

/// One model being loaded: what its repository folder says and where it goes.
struct Job<'a, D: DeviceBackend> {
    name: &'a str,
    text: String,
    architecture: String,
    at: Folder,
    batcher: gpu_sched::BatcherConfig,
    config: &'a ServingConfig,
    sessions: Arc<dyn Sessions<D>>,
    governor: Arc<EvictingGovernor>,
    registry: &'a ModelRegistry<D>,
}

impl<D: DeviceBackend> Job<'_, D> {
    fn wiring(&self, open: Open<D>) -> Wiring<D> {
        Wiring {
            governor: Arc::clone(&self.governor),
            max_batch: self.batcher.max_batch,
            open,
        }
    }

    /// Load `builder` into the registry, or say why it could not be built.
    fn finish<B: ModelBuilder<D>, E: std::fmt::Display>(
        self,
        builder: Result<B, E>,
    ) -> Result<(), FamilyError> {
        let builder = builder.map_err(|e| refused(self.name, e))?;
        self.registry
            .load(&ModelId::new(self.name), builder, self.batcher)
            .map_err(FamilyError::Registry)
    }

    fn vit(&self) -> Result<vit_rs::manifest::Manifest, FamilyError> {
        vit_rs::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))
    }

    fn yolo(self) -> Result<(), FamilyError> {
        let manifest =
            yolors::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))?;
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        let open = open(move |ctx| Ok(Box::new(YoloForward::new(sessions.yolo(ctx, &at, &m)?))));
        let builder = YoloBuilder::new(&manifest, self.wiring(open));
        self.finish(builder)
    }

    fn pe(self) -> Result<(), FamilyError> {
        let manifest = self.vit()?;
        let size = self
            .config
            .proto()
            .input
            .first()
            .and_then(|i| i.dims.get(1).copied())
            .and_then(|d| usize::try_from(d).ok())
            .ok_or_else(|| refused(self.name, "config.pbtxt names no input size"))?;
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        let open = open(move |ctx| {
            Ok(Box::new(EmbedForward::new(
                sessions.pe(ctx, &at, &m)?,
                pe::OUTPUT,
            )))
        });
        let builder = PeBuilder::new(&manifest, size, self.wiring(open));
        self.finish(builder)
    }

    fn clip(self) -> Result<(), FamilyError> {
        let manifest = self.vit()?;
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        let make: Open<D> = if self.architecture == "mobileclip" {
            open(move |ctx| {
                Ok(Box::new(EmbedForward::new(
                    sessions.clip_image(ctx, &at, &m)?,
                    IMAGE_OUTPUT,
                )))
            })
        } else {
            let spec = vit_rs::text::TextSpec::from_manifest(&manifest)
                .map_err(|e| refused(self.name, e))?;
            open(move |ctx| {
                Ok(Box::new(TextForward::new(
                    sessions.clip_text(ctx, &at, &m)?,
                    spec.context_length,
                )))
            })
        };
        let builder = ClipBuilder::new(&manifest, self.wiring(make));
        self.finish(builder)
    }

    fn plate(self) -> Result<(), FamilyError> {
        let manifest = self.vit()?;
        let spec =
            vit_rs::cct::CctSpec::from_manifest(&manifest).map_err(|e| refused(self.name, e))?;
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        let open = open(move |ctx| {
            Ok(Box::new(PlateForward::new(
                sessions.plate(ctx, &at, &m)?,
                spec.classes,
            )))
        });
        let builder = IdentityTextBuilder::new(&manifest, self.wiring(open));
        self.finish(builder)
    }

    fn faces(self) -> Result<(), FamilyError> {
        let manifest =
            faces_rs::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))?;
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        let make: Open<D> = if self.architecture == "scrfd" {
            let spec = faces_rs::scrfd::ScrfdSpec::from_manifest(&manifest)
                .map_err(|e| refused(self.name, e))?;
            let hw = match manifest.input_shape.as_slice() {
                [3, h, w] => (*h, *w),
                other => return Err(refused(self.name, format!("input_shape {other:?}"))),
            };
            open(move |ctx| {
                Ok(Box::new(ScrfdForward::new(
                    sessions.faces(ctx, &at, &m)?,
                    spec.clone(),
                    hw,
                )))
            })
        } else {
            open(move |ctx| {
                Ok(Box::new(EmbedForward::new(
                    sessions.faces(ctx, &at, &m)?,
                    "output",
                )))
            })
        };
        let builder = FacesBuilder::new(&manifest, self.wiring(make));
        self.finish(builder)
    }

    fn ocr(self, ocr_shapes: &[Shape]) -> Result<(), FamilyError> {
        let manifest =
            ppocr_rs::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))?;
        let detector = self.architecture == "ppocr_det";
        let shapes: Vec<Shape> = ocr_shapes
            .iter()
            .copied()
            .filter(|s| matches!(s, Shape::Det { .. }) == detector)
            .collect();
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        let kept = shapes.clone();
        let make: Open<D> = if detector {
            open(move |ctx| {
                Ok(Box::new(OcrDetForward::new(
                    sessions.ocr(ctx, &at, &m, &kept)?,
                )))
            })
        } else {
            let spec =
                ppocr_rs::RecSpec::from_manifest(&manifest).map_err(|e| refused(self.name, e))?;
            let classes = (spec.classes, spec.padded_classes());
            open(move |ctx| {
                Ok(Box::new(OcrRecForward::new(
                    sessions.ocr(ctx, &at, &m, &kept)?,
                    classes,
                )))
            })
        };
        let builder = OcrBuilder::new(&manifest, &shapes, self.wiring(make));
        self.finish(builder)
    }
}

impl<D> Families<D> for NativeFamilies<D>
where
    D: DeviceBackend,
    D::Buffer: Sync,
{
    fn load(
        &self,
        registry: &ModelRegistry<D>,
        request: LoadRequest<'_>,
    ) -> Result<(), FamilyError> {
        let LoadRequest {
            name,
            version_dir,
            config,
            batcher,
        } = request;
        let text = fs::read_to_string(version_dir.join("model.json"))
            .map_err(|e| refused(name, format!("{}/model.json: {e}", version_dir.display())))?;
        let architecture = serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|v| v.get("architecture")?.as_str().map(str::to_owned))
            .ok_or_else(|| refused(name, "model.json names no architecture"))?;
        let family = Family::of_architecture(&architecture)
            .filter(|f| self.enabled.contains(f))
            .ok_or(FamilyError::NotNative)?;
        let job = Job {
            name,
            text,
            architecture,
            at: Folder {
                dir: version_dir.to_owned(),
                max_batch: batcher.max_batch as usize,
            },
            batcher,
            config,
            sessions: Arc::clone(&self.sessions),
            governor: Arc::clone(&self.governor),
            registry,
        };
        match family {
            Family::Yolo => job.yolo(),
            Family::Pe => job.pe(),
            Family::Clip => job.clip(),
            Family::Plate => job.plate(),
            Family::Faces => job.faces(),
            Family::Ocr => job.ocr(&self.ocr_shapes),
        }
    }
}
