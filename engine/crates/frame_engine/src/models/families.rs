//! Which family serves a repository model, and the load of it (card P2.4): the
//! [`Families`] of the native runtime.
//!
//! A model's family comes from the `architecture` its `model.json` names, never from its name (a
//! promoted model has any name). Every family runs in process; a model whose architecture no
//! family serves answers [`FamilyError::NotNative`]. The sessions the families run on come from a
//! [`Sessions`]: the card's device sessions in the engine, anything else in a test.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use gpu_nn::net::fp16::Precision;
use gpu_runtime::{
    DeviceBackend, EvictingGovernor, LoadContext, LoadError, Model, ModelBuilder, ModelId,
    ModelRegistry, RegistryError,
};
use ppocr_rs::buckets::Shape;

use super::clip::{ClipBuilder, IMAGE_OUTPUT, TextForward, TextRun};
use super::executor::{FixedLease, Placement};
use super::faces::{self, FacesBuilder};
use super::floors::DetectorFloors;
use super::job::{InferJob, ShapeKey};
use super::metrics::{Metered, ModelMetrics};
use super::ocr::OcrBuilder;
use super::pe::{self, PeBuilder};
use super::plate_reader::PlateReaderBuilder;
use super::reid::{self, ReidManifest};
use super::rows::{
    BlendshapeForward, EmbedForward, LandmarkForward, OcrDetForward, OcrRecForward, PlateForward,
    Reduction, RowsRun, ScrfdForward, SlotValues,
};
use super::rows_precision::RowsNet;
use super::trt::embed::{self, RowsPlacement, Serving, TrtRowsPlacement};
use super::trt::ocr as trt_ocr;
use super::wired::{Forward, Open, WiredBuilder, Wiring};
use super::yolo::{DetectRun, RowKind, YoloBuilder, YoloForward, planned_shapes};
use crate::geometry::DetShape;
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
    /// SCRFD, ArcFace and the face landmarker's two models.
    Faces,
    /// The PP-OCR detector and recogniser.
    Ocr,
    /// A dedicated `ReID` network served from its ONNX file on the TensorRT executor only.
    Reid,
}

impl Family {
    /// Every family, in the order of [`Self::name`]'s settings list.
    pub const ALL: [Self; 7] = [
        Self::Yolo,
        Self::Faces,
        Self::Pe,
        Self::Clip,
        Self::Ocr,
        Self::Plate,
        Self::Reid,
    ];

    /// The family's name in the settings and in `engine.json`: `yolo`, `faces`, `pe`, `clip`,
    /// `ocr`, `plate`, `reid`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Yolo => "yolo",
            Self::Faces => "faces",
            Self::Pe => "pe",
            Self::Clip => "clip",
            Self::Ocr => "ocr",
            Self::Plate => "plate",
            Self::Reid => "reid",
        }
    }

    /// The family a settings name names.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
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
            "scrfd" | "iresnet" | "facemesh_v2" | "blendshape_v2" => Some(Self::Faces),
            "ppocr_det" | "ppocr_rec" => Some(Self::Ocr),
            "reid" => Some(Self::Reid),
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
    /// The precision the box detectors' sessions are built at: their arena lease is planned for it.
    fn yolo_precision(&self) -> Precision;

    /// The precision the face networks' sessions are built at: their arena lease is planned for it.
    fn faces_precision(&self) -> Precision;

    /// The precision the `rust` executor builds the session of the one-network family `net` at (the
    /// image encoders and the plate reader): their arena lease is planned for it.
    ///
    /// # Errors
    ///
    /// The refusal of a precision the card cannot run (a named `fp16` below compute capability 8.0).
    fn rows_precision(&self, net: RowsNet) -> Result<Precision, LoadError>;

    /// A box detector, served at each of `shapes` (`(height, width)`) from one arena: the manifest's
    /// own size, and with the rect set the two rectangles of [`DetShape`].
    ///
    /// # Errors
    ///
    /// The load refusal: a weight, a budget, a kernel area not built.
    fn yolo(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &yolors::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn DetectRun>, LoadError>;

    /// The executor box detector `name` (the folder `at`, the network `spec`, served at `shapes`)
    /// loads on, decided once per load and before its arena is leased from `governor` (plan 09
    /// section 4.4).
    /// Sessions with one executor place every detector on it.
    ///
    /// # Errors
    ///
    /// The refusal of a detector set to an executor that cannot run it.
    fn place_yolo(
        &self,
        name: &str,
        at: &Folder,
        spec: &yolors::arch::Spec,
        shapes: &[(usize, usize)],
        governor: &Arc<EvictingGovernor>,
    ) -> Result<Placement, LoadError> {
        let _ = (name, at, spec, shapes, governor);
        Ok(Placement::rust())
    }

    /// [`Self::yolo`] on the executor `placement` chose.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn yolo_on(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &yolors::manifest::Manifest,
        shapes: &[(usize, usize)],
        placement: &Placement,
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        let _ = placement;
        self.yolo(ctx, at, manifest, shapes)
    }

    /// The executor face network `name` (the folder `at`, the manifest `manifest`, served at
    /// `shapes`) loads on, decided once per load and before its arena is leased from `governor`
    /// (plan 09 section 4.4). Sessions with one executor place every network on it.
    ///
    /// # Errors
    ///
    /// The refusal of a network set to an executor that cannot run it.
    fn place_faces(
        &self,
        name: &str,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
        governor: &Arc<EvictingGovernor>,
    ) -> Result<Placement, LoadError> {
        let _ = (name, at, manifest, shapes, governor);
        Ok(Placement::rust())
    }

    /// [`Self::faces`] on the executor `placement` chose.
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn faces_on(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
        placement: &Placement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let _ = placement;
        self.faces(ctx, at, manifest, shapes)
    }

    /// The executor a one-output network (an encoder, a PP-OCR network, the line reader: `serving`
    /// says which rows, the profiles of its engine and the inputs made at load) loads on, decided once per load and before
    /// its arena is leased from `governor` (plan 09 section 4.4). Sessions with one executor place
    /// every network on it.
    ///
    /// # Errors
    ///
    /// The refusal of a network set to an executor that cannot run it.
    fn place_rows(
        &self,
        family: Family,
        name: &str,
        at: &Folder,
        serving: &Serving,
        governor: &Arc<EvictingGovernor>,
    ) -> Result<RowsPlacement, LoadError> {
        let _ = (family, name, at, serving, governor);
        Ok(RowsPlacement::rust())
    }

    /// A one-output network on the TensorRT engine `placement` names.
    ///
    /// # Errors
    ///
    /// The load refusal; or that these sessions have no TensorRT executor.
    fn trt_rows(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        placement: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let _ = (ctx, at, placement);
        Err(LoadError::Failed(
            "these sessions have no TensorRT executor".to_owned(),
        ))
    }

    /// Records the executor a one-output network loaded on (the log and the gauge of its model).
    fn record_rows(&self, id: &ModelId, placement: &RowsPlacement) {
        let _ = (id, placement);
    }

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

    /// SCRFD or ArcFace, served at each of `shapes` (`(height, width)`; the recogniser at one).
    ///
    /// # Errors
    ///
    /// As [`Self::yolo`].
    fn faces(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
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
    ocr_shapes: Vec<Shape>,
    rect_shapes: bool,
    metrics: ModelMetrics,
    floors: Arc<DetectorFloors>,
}

impl<D: DeviceBackend> NativeFamilies<D> {
    /// Every family over `sessions`; the OCR networks are lowered at `ocr_shapes` (the
    /// detector's shapes are `Shape::Det`, the recogniser's `Shape::Rec`). Every model they load
    /// records its batches, rows and waits in `metrics`.
    pub fn new(
        sessions: Arc<dyn Sessions<D>>,
        governor: Arc<EvictingGovernor>,
        ocr_shapes: Vec<Shape>,
        metrics: ModelMetrics,
    ) -> Self {
        Self {
            sessions,
            governor,
            ocr_shapes,
            rect_shapes: false,
            metrics,
            floors: Arc::default(),
        }
    }

    /// Record the floor of every detector these families load in `floors` (the table the engine's
    /// [`super::InProcess`] answers callers from), for as long as the detector stays loaded.
    #[must_use]
    pub fn with_floors(mut self, floors: Arc<DetectorFloors>) -> Self {
        self.floors = floors;
        self
    }

    /// Serve every box detector and the face detector at the fixed shape set of video
    /// ([`DetShape::ALL`]) instead of the one shape the model was converted at: all lowered and
    /// captured when the model loads, in one arena planned for the largest, so nothing is built
    /// while a video runs. Off until the video path asks for it.
    #[must_use]
    pub fn with_rect_shapes(mut self, on: bool) -> Self {
        self.rect_shapes = on;
        self
    }
}

/// The shapes a detector converted at `own` (`(height, width)`) is served at: with `rect` and a
/// square `own`, the three of [`DetShape::ALL`], the square first; else just `own`.
pub(crate) fn detector_shapes(own: (usize, usize), rect: bool) -> Vec<(usize, usize)> {
    if rect && own.0 == own.1 {
        DetShape::ALL.iter().map(|s| s.hw(own.0)).collect()
    } else {
        vec![own]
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
    metrics: ModelMetrics,
    rect_shapes: bool,
    floors: Arc<DetectorFloors>,
}

impl<D: DeviceBackend> Job<'_, D> {
    fn wiring(&self, open: Open<D>) -> Wiring<D> {
        Wiring {
            governor: Arc::clone(&self.governor),
            max_batch: self.batcher.max_batch,
            open,
        }
    }

    /// Load `builder` into the registry, metered, or say why it could not be built.
    fn finish<B, E: std::fmt::Display>(self, builder: Result<B, E>) -> Result<(), FamilyError>
    where
        B: ModelBuilder<D>,
        B::Model: Model<D, Job = InferJob, Key = ShapeKey>,
    {
        let builder = builder.map_err(|e| refused(self.name, e))?;
        let metered = Metered::new(builder, self.name, self.metrics.clone());
        self.registry
            .load(&ModelId::new(self.name), metered, self.batcher)
            .map_err(FamilyError::Registry)
    }

    /// The executor of a one-output network of `family` and the shapes it serves.
    fn rows_placement(
        &self,
        family: Family,
        ocr_buckets: &[Shape],
    ) -> Result<RowsPlacement, FamilyError> {
        let serving = embed::serving(family, &self.architecture, self.config, ocr_buckets)
            .map_err(|e| refused(self.name, e))?
            .ok_or_else(|| refused(self.name, "the TensorRT executor serves no engine of it"))?;
        self.sessions
            .place_rows(family, self.name, &self.at, &serving, &self.governor)
            .map_err(|e| refused(self.name, e))
    }

    /// Refuses a TensorRT engine whose rows are not as wide as the model says its answers are.
    fn expect_channels(&self, placement: &RowsPlacement, want: usize) -> Result<(), FamilyError> {
        match &placement.trt {
            Some(p) if p.tails.channels() != want => Err(refused(
                self.name,
                format!(
                    "the engine's rows have {} channels, the model's answer has {want}",
                    p.tails.channels()
                ),
            )),
            _ => Ok(()),
        }
    }

    fn vit(&self) -> Result<vit_rs::manifest::Manifest, FamilyError> {
        vit_rs::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))
    }

    fn yolo(self) -> Result<(), FamilyError> {
        let manifest =
            yolors::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))?;
        let own = manifest.input_hw().map_err(|e| refused(self.name, e))?;
        let spec =
            yolors::arch::Spec::from_manifest(&manifest).map_err(|e| refused(self.name, e))?;
        let shapes = planned_shapes(spec.task, own, self.rect_shapes);
        // what the rows hold (key points of a pose network, a classifier's probabilities), decided
        // once from the network itself
        let kind = RowKind::of(&spec, own).map_err(|e| refused(self.name, e))?;
        let placement = self
            .sessions
            .place_yolo(self.name, &self.at, &spec, &shapes, &self.governor)
            .map_err(|e| refused(self.name, e))?;
        let lease = placement.lease();
        let (sessions, at, m, set) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest,
            shapes.clone(),
        );
        let open = open(move |ctx| {
            Ok(Box::new(YoloForward::of(
                sessions.yolo_on(ctx, &at, &m, &set, &placement)?,
                kind,
            )))
        });
        let wiring = self.wiring(open);
        if let Some(bytes) = lease {
            // the TensorRT session's lease, planned from its engine's record
            return self.finish(Ok::<_, String>(WiredBuilder::with_plan(
                FixedLease(bytes),
                wiring,
            )));
        }
        let builder =
            YoloBuilder::with_shapes(&spec, wiring, self.sessions.yolo_precision(), &shapes);
        self.finish(builder)
    }

    fn pe(self) -> Result<(), FamilyError> {
        let manifest = self.vit()?;
        let input = self.config.proto().input.first();
        let side = |at: usize| {
            input
                .and_then(|i| i.dims.get(at).copied())
                .and_then(|d| usize::try_from(d).ok())
        };
        let hw = side(1)
            .zip(side(2))
            .ok_or_else(|| refused(self.name, "config.pbtxt names no input size"))?;
        let placement = self.rows_placement(Family::Pe, &[])?;
        let spec =
            vit_rs::arch::PeSpec::from_manifest(&manifest).map_err(|e| refused(self.name, e))?;
        self.expect_channels(&placement, spec.output_dim)?;
        let (sessions, at, m, placed) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
            placement.clone(),
        );
        let open = open(move |ctx| {
            let run = match &placed.trt {
                Some(p) => sessions.trt_rows(ctx, &at, p)?,
                None => sessions.pe(ctx, &at, &m)?,
            };
            sessions.record_rows(ctx.id, &placed);
            Ok(Box::new(EmbedForward::new(run, pe::OUTPUT)))
        });
        let wiring = self.wiring(open);
        if let Some(bytes) = placement.lease() {
            return self.finish(Ok::<_, String>(WiredBuilder::with_plan(
                FixedLease(bytes),
                wiring,
            )));
        }
        let precision = self
            .sessions
            .rows_precision(RowsNet::Pe)
            .map_err(|e| refused(self.name, e))?;
        let builder = PeBuilder::new(&manifest, hw, wiring, precision);
        self.finish(builder)
    }

    /// A dedicated `ReID` network: only a current TensorRT engine serves it (there is no `rust`
    /// form of an arbitrary graph), so a load without one is refused.
    fn reid(self) -> Result<(), FamilyError> {
        let manifest = ReidManifest::parse(&self.text).map_err(|e| refused(self.name, e))?;
        let placement = self.rows_placement(Family::Reid, &[])?;
        let Some(trt) = placement.trt.clone() else {
            return Err(refused(
                self.name,
                "a reid model runs on the TensorRT executor only and has no current engine",
            ));
        };
        let (h, w) = manifest.input_hw();
        if let Some(wrong) = self
            .config
            .proto()
            .input
            .first()
            .filter(|i| i.dims != [3, h as i64, w as i64])
        {
            return Err(refused(
                self.name,
                format!(
                    "config.pbtxt names an input of {:?}, the manifest says [3, {h}, {w}]",
                    wrong.dims
                ),
            ));
        }
        self.expect_channels(&placement, manifest.output_dim())?;
        let (sessions, at, placed) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            placement.clone(),
        );
        let open = open(move |ctx| {
            let run = sessions.trt_rows(ctx, &at, &trt)?;
            sessions.record_rows(ctx.id, &placed);
            Ok(Box::new(EmbedForward::new(run, reid::OUTPUT)))
        });
        let wiring = self.wiring(open);
        let lease = placement
            .lease()
            .ok_or_else(|| refused(self.name, "the engine plans no lease"))?;
        self.finish(Ok::<_, String>(WiredBuilder::with_plan(
            FixedLease(lease),
            wiring,
        )))
    }

    fn clip(self) -> Result<(), FamilyError> {
        let manifest = self.vit()?;
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        if self.architecture != "mobileclip" {
            let spec = vit_rs::text::TextSpec::from_manifest(&manifest)
                .map_err(|e| refused(self.name, e))?;
            let make: Open<D> = open(move |ctx| {
                Ok(Box::new(TextForward::new(
                    sessions.clip_text(ctx, &at, &m)?,
                    spec.context_length,
                )))
            });
            let builder = ClipBuilder::new(&manifest, self.wiring(make), Precision::Fp32);
            return self.finish(builder);
        }
        let placement = self.rows_placement(Family::Clip, &[])?;
        let spec = vit_rs::mobileclip::MciSpec::from_manifest(&manifest)
            .map_err(|e| refused(self.name, e))?;
        self.expect_channels(&placement, spec.output_dim)?;
        let placed = placement.clone();
        let make: Open<D> = open(move |ctx| {
            let run = match &placed.trt {
                Some(p) => sessions.trt_rows(ctx, &at, p)?,
                None => sessions.clip_image(ctx, &at, &m)?,
            };
            sessions.record_rows(ctx.id, &placed);
            Ok(Box::new(EmbedForward::new(run, IMAGE_OUTPUT)))
        });
        let wiring = self.wiring(make);
        if let Some(bytes) = placement.lease() {
            return self.finish(Ok::<_, String>(WiredBuilder::with_plan(
                FixedLease(bytes),
                wiring,
            )));
        }
        let precision = self
            .sessions
            .rows_precision(RowsNet::ClipImage)
            .map_err(|e| refused(self.name, e))?;
        let builder = ClipBuilder::new(&manifest, wiring, precision);
        self.finish(builder)
    }

    fn plate(self) -> Result<(), FamilyError> {
        let manifest = self.vit()?;
        let spec =
            vit_rs::cct::CctSpec::from_manifest(&manifest).map_err(|e| refused(self.name, e))?;
        let placement = self.rows_placement(Family::Plate, &[])?;
        self.expect_channels(&placement, spec.classes)?;
        let (sessions, at, m, placed) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
            placement.clone(),
        );
        let open = open(move |ctx| {
            let (run, values) = match &placed.trt {
                Some(p) => (sessions.trt_rows(ctx, &at, p)?, SlotValues::Probabilities),
                None => (sessions.plate(ctx, &at, &m)?, SlotValues::Logits),
            };
            sessions.record_rows(ctx.id, &placed);
            Ok(Box::new(PlateForward::new(run, spec.classes, values)))
        });
        let wiring = self.wiring(open);
        if let Some(bytes) = placement.lease() {
            return self.finish(Ok::<_, String>(WiredBuilder::with_plan(
                FixedLease(bytes),
                wiring,
            )));
        }
        let precision = self
            .sessions
            .rows_precision(RowsNet::Plate)
            .map_err(|e| refused(self.name, e))?;
        let builder = PlateReaderBuilder::new(&manifest, wiring, precision);
        self.finish(builder)
    }

    fn faces(self) -> Result<(), FamilyError> {
        let manifest =
            faces_rs::manifest::Manifest::parse(&self.text).map_err(|e| refused(self.name, e))?;
        let own = faces::manifest_hw(&manifest).map_err(|e| refused(self.name, e))?;
        let detector = self.architecture == "scrfd";
        let shapes = detector_shapes(own, self.rect_shapes && detector);
        let placement = self
            .sessions
            .place_faces(self.name, &self.at, &manifest, &shapes, &self.governor)
            .map_err(|e| refused(self.name, e))?;
        let lease = placement.lease();
        let make = self.faces_forward(&manifest, shapes.clone(), placement)?;
        let wiring = self.wiring(make);
        if let Some(bytes) = lease {
            // the TensorRT session's lease, planned from its engine's record
            return self.finish(Ok::<_, String>(WiredBuilder::with_plan(
                FixedLease(bytes),
                wiring,
            )));
        }
        let builder =
            FacesBuilder::with_shapes(&manifest, wiring, self.sessions.faces_precision(), &shapes);
        self.finish(builder)
    }

    /// What opens the session of the face network of `manifest`: its forward pass.
    fn faces_forward(
        &self,
        manifest: &faces_rs::manifest::Manifest,
        shapes: Vec<(usize, usize)>,
        placement: Placement,
    ) -> Result<Open<D>, FamilyError> {
        let (sessions, at, m) = (
            Arc::clone(&self.sessions),
            self.at.clone(),
            manifest.clone(),
        );
        Ok(match self.architecture.as_str() {
            "scrfd" => {
                let spec = faces_rs::scrfd::ScrfdSpec::from_manifest(manifest)
                    .map_err(|e| refused(self.name, e))?;
                let floors = Arc::clone(&self.floors);
                open(move |ctx| {
                    let offer = floors.offer(ctx.id.as_str(), m.decode_score_floor);
                    Ok(Box::new(
                        ScrfdForward::new(
                            sessions.faces_on(ctx, &at, &m, &shapes, &placement)?,
                            spec.clone(),
                        )
                        .offering(offer),
                    ))
                })
            }
            "facemesh_v2" => open(move |ctx| {
                Ok(Box::new(LandmarkForward::new(
                    sessions.faces_on(ctx, &at, &m, &shapes, &placement)?,
                )))
            }),
            "blendshape_v2" => {
                let names = faces_rs::blendshape::BlendshapeSpec::from_manifest(manifest)
                    .map_err(|e| refused(self.name, e))?
                    .names;
                Reduction::of(&names).map_err(|e| refused(self.name, e))?;
                open(move |ctx| {
                    let run = sessions.faces_on(ctx, &at, &m, &shapes, &placement)?;
                    let forward = BlendshapeForward::new(run, &names).map_err(LoadError::Failed)?;
                    Ok(Box::new(forward))
                })
            }
            _ => open(move |ctx| {
                Ok(Box::new(EmbedForward::new(
                    sessions.faces_on(ctx, &at, &m, &shapes, &placement)?,
                    "output",
                )))
            }),
        })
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
        let placement = self.rows_placement(Family::Ocr, ocr_shapes)?;
        let placed = placement.clone();
        let make: Open<D> = if detector {
            open(move |ctx| {
                let forward: Box<dyn Forward> = match &placed.trt {
                    Some(p) => Box::new(trt_ocr::det_forward(sessions.trt_rows(ctx, &at, p)?)),
                    None => Box::new(OcrDetForward::new(sessions.ocr(ctx, &at, &m, &kept)?)),
                };
                sessions.record_rows(ctx.id, &placed);
                Ok(forward)
            })
        } else {
            let spec =
                ppocr_rs::RecSpec::from_manifest(&manifest).map_err(|e| refused(self.name, e))?;
            self.expect_channels(&placement, spec.classes)?;
            let classes = spec.classes;
            open(move |ctx| {
                let forward: Box<dyn Forward> = match &placed.trt {
                    Some(p) => Box::new(trt_ocr::rec_forward(
                        sessions.trt_rows(ctx, &at, p)?,
                        classes,
                    )),
                    None => Box::new(OcrRecForward::new(
                        sessions.ocr(ctx, &at, &m, &kept)?,
                        classes,
                    )),
                };
                sessions.record_rows(ctx.id, &placed);
                Ok(forward)
            })
        };
        let wiring = self.wiring(make);
        if let Some(bytes) = placement.lease() {
            return self.finish(Ok::<_, String>(WiredBuilder::with_plan(
                FixedLease(bytes),
                wiring,
            )));
        }
        let builder = OcrBuilder::new(&manifest, &shapes, wiring);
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
        let family = Family::of_architecture(&architecture).ok_or(FamilyError::NotNative)?;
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
            metrics: self.metrics.clone(),
            rect_shapes: self.rect_shapes,
            floors: Arc::clone(&self.floors),
        };
        match family {
            Family::Yolo => job.yolo(),
            Family::Pe => job.pe(),
            Family::Clip => job.clip(),
            Family::Plate => job.plate(),
            Family::Faces => job.faces(),
            Family::Ocr => job.ocr(&self.ocr_shapes),
            Family::Reid => job.reid(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_detector_is_served_at_the_set_only_when_asked_and_only_from_a_square() {
        assert_eq!(
            detector_shapes((640, 640), true),
            [(640, 640), (384, 640), (640, 384)]
        );
        assert_eq!(detector_shapes((640, 640), false), [(640, 640)]);
        assert_eq!(detector_shapes((384, 640), true), [(384, 640)]);
    }
}
