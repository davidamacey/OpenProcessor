"""Frame engine protocol, version 1: the tensor names and the request plan, shared by the engine
and the API (docs/design/v070_rebuild/13_backend_speed_plan.md, D1 "Engine protocol, version 1").

One request per image over KServe v2 ``ModelInfer`` to the model ``frame_engine``. Inputs:
``image`` (the encoded file, one BYTES element), ``plan`` (one JSON string, see :class:`EnginePlan`)
the optional ``boxes`` (stored ``bbox_norm`` rows, FP64 ``[n, 4]``: the caller supplies the
detections and the detector is not called; FP64 because the stored values are Python floats and
the rectangle each one cuts must not move by a rounded pixel) and the optional ``derived``
(:class:`DerivedSpec`: the engine writes the photo's crops and thumbnails to the store and answers
their names, ``derived_names``). Outputs: ``status``,
``decode_route`` and ``branch_status`` always, ``size`` and ``frame`` once the image decoded, then
each branch's tensors (:data:`BRANCH_OUTPUTS`).

``frame`` (INT32 ``[1]``, 1 to 8) is the EXIF orientation the engine applied to make the pixels
that the boxes, sizes and crops of the answer are in, and the frame a claim is matched in. A JPEG
answers its header's orientation (1 when the tag is absent or not 1 to 8); on the host route
(``cpu_<reason>``) the tag its decode read (EXIF, else XMP) and applied, 1 when there is none or
it is outside 1 to 8, since the pixels are then in stored order. A ``none`` route answers no
``frame``, as it answers no ``size``.

``branch_status`` is one JSON string, an object with exactly one entry per requested branch (and
``derivatives`` when the plan names renditions): ``{"status": "ok" | "not_run"}`` or
``{"status": "error", "reason": "<reason>"}``. Reasons: ``unsupported_branch`` (in the plan
vocabulary, not built in this engine), ``model_error`` (the model call failed),
``dependency_failed`` (a branch this one needs failed), ``image_failed`` (``status`` is not
``ok``: nothing ran).

The branch names are :data:`src.domain.processing_plan.BRANCHES`; the engine runs the subset in
:data:`ENGINE_BRANCHES`. ``derivatives`` is a plan field, not a branch, and is reported in
``branch_status`` under its own name. Pure rules and JSON, standard library only, so the engine
image carries this module without the API.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from src.domain import derived_keys, frame_engine_line_reader as reader_spec
from src.domain.decode_route import GPU
from src.domain.frame_engine_branch_status import (
    BranchState,
    decode_branch_status,
    encode_branch_status,
)
from src.domain.frame_engine_detectors import MAX_DETECTORS, ExtraDetectorSpec, RegionDetectorSpec
from src.domain.frame_engine_faces import MAX_FACE_REGIONS, FaceSpec, Region, face_regions
from src.domain.frame_engine_suppression import parse_suppression
from src.domain.image_geometry import CROP_FILL
from src.domain.processing_plan import BRANCHES, CONDITIONAL, Branch
from src.domain.suppression import SuppressionSettings


if TYPE_CHECKING:
    from collections.abc import Mapping

MODEL_NAME = 'frame_engine'
PROTOCOL_VERSION = 1

# Inputs
IMAGE = 'image'
SOURCE = 'source'
PLAN = 'plan'
BOXES = 'boxes'
#: The optional input that asks for the photo's derived files to be written; the engine answers
#: their names as ``derived_names`` and leaves out ``crop_jpegs`` and ``derivative_jpegs``.
DERIVED = 'derived'

# Outputs, with their KServe datatypes
STATUS = 'status'
DECODE_ROUTE = 'decode_route'
FRAME = 'frame'
BRANCH_STATUS = 'branch_status'
SIZE = 'size'
DET_BOXES = 'det_boxes'
DET_SCORES = 'det_scores'
DET_CLASSES = 'det_classes'
#: Per kept box, the index of the detector that gave it (0 is the main one).
DET_SOURCE = 'det_source'
LETTERBOX = 'letterbox'
#: One ``[scale, pad_w, pad_h]`` row per detector of the plan, in plan order (row 0 equals
#: ``letterbox``); a detector that failed has a zero row.
DET_LETTERBOX = 'det_letterbox'
#: A JSON list ``[{"detector": 2, "error": "<text>"}]`` of the later detectors that failed; ``[]``
#: when none did.
DETECTOR_ERRORS = 'detector_errors'
WHOLE_EMBEDDING = 'whole_embedding'
CROP_EMBEDDINGS = 'crop_embeddings'
CROP_EMBEDDED = 'crop_embedded'
BLUR_SUMS = 'blur_sums'
CROP_JPEGS = 'crop_jpegs'
FACE_BOXES = 'face_boxes'
FACE_SCORES = 'face_scores'
FACE_LANDMARKS = 'face_landmarks'
FACE_BLUR_SUMS = 'face_blur_sums'
FACE_OVERFLOW = 'face_overflow'
FACE_EMBEDDINGS = 'face_embeddings'
FACE_EMBEDDED = 'face_embedded'
OCR_QUADS = 'ocr_quads'
OCR_TEXTS = 'ocr_texts'
OCR_SCORES = 'ocr_scores'
OCR_CHAR_MIN = 'ocr_char_min'
OCR_DET_SCORES = 'ocr_det_scores'
OCR_OVERFLOW = 'ocr_overflow'
REGION_BOXES = 'region_boxes'
REGION_SCORES = 'region_scores'
REGION_CLASSES = 'region_classes'
REGION_COUNTS = 'region_counts'
DERIVATIVE_JPEGS = 'derivative_jpegs'
DERIVED_NAMES = 'derived_names'
#: One element: the photo's ThumbHash placeholder (at most 100 bytes), made from the frame the
#: engine holds and answered only with ``derived``; left out when the photo cannot give one.
THUMBHASH = 'thumbhash'
#: INT64 ``[1, 5]`` of the branch ``signals``: pixels, Laplacian sum, Laplacian sum of squares, dark
#: count (grey <= 5) and bright count (grey >= 250) of the photo's picture at a long edge of at
#: most 1024 px (run R5's definitions, the grey of ``lap_sums``). The reader reduces it: sharpness =
#: ``(n * squares - sum^2) / n^2`` (0.0 under 2 pixels on a side, as R5's ``laplacian_variance``);
#: low = dark / n; high = bright / n; exposure = ``max(low, high)``, so ``exposure > 0.25`` is R5's
#: "exposure bad".
QUALITY_SUMS = 'quality_sums'
#: INT64 ``[2, 12]`` of the branch ``signals``: the pixels of the same picture in each class, the eleven
#: basic colours in :data:`src.domain.colours.PALETTE` order and then unnamed; row 0 is the whole picture,
#: row 1 its centre box. The reader keeps up to three colours (``pick_colours``).
COLOUR_COUNTS = 'colour_counts'

INPUT_DATATYPES: Mapping[str, str] = {
    IMAGE: 'BYTES',
    PLAN: 'BYTES',
    BOXES: 'FP64',
    DERIVED: 'BYTES',
}
#: The inputs a request may leave out (``source`` is the extension's, ``read_by_key``).
OPTIONAL_INPUTS = frozenset({BOXES, DERIVED})
OUTPUT_DATATYPES: Mapping[str, str] = {
    STATUS: 'BYTES',
    DECODE_ROUTE: 'BYTES',
    BRANCH_STATUS: 'BYTES',
    SIZE: 'INT32',
    FRAME: 'INT32',
    DET_BOXES: 'FP32',
    DET_SCORES: 'FP32',
    DET_CLASSES: 'INT32',
    DET_SOURCE: 'INT32',
    LETTERBOX: 'FP64',
    DET_LETTERBOX: 'FP64',
    DETECTOR_ERRORS: 'BYTES',
    WHOLE_EMBEDDING: 'FP32',
    CROP_EMBEDDINGS: 'FP32',
    CROP_EMBEDDED: 'BOOL',
    BLUR_SUMS: 'INT64',
    CROP_JPEGS: 'BYTES',
    FACE_BOXES: 'FP32',
    FACE_SCORES: 'FP32',
    FACE_LANDMARKS: 'FP32',
    FACE_BLUR_SUMS: 'INT64',
    FACE_OVERFLOW: 'INT32',
    FACE_EMBEDDINGS: 'FP32',
    FACE_EMBEDDED: 'BOOL',
    OCR_QUADS: 'FP32',
    OCR_TEXTS: 'BYTES',
    OCR_SCORES: 'FP32',
    OCR_CHAR_MIN: 'FP32',
    OCR_DET_SCORES: 'FP32',
    OCR_OVERFLOW: 'INT32',
    REGION_BOXES: 'FP64',
    REGION_SCORES: 'FP64',
    REGION_CLASSES: 'INT32',
    REGION_COUNTS: 'INT32',
    DERIVATIVE_JPEGS: 'BYTES',
    DERIVED_NAMES: 'BYTES',
    THUMBHASH: 'BYTES',
    QUALITY_SUMS: 'INT64',
    COLOUR_COUNTS: 'INT64',
}

#: ``status``: ``ok`` or one of :data:`src.domain.decode_route.PREP_STATUSES`.
STATUS_OK = 'ok'
#: ``status`` of a photo whose derived files could not be written to the store: the answer is a
#: normal one, and a retry later can succeed.
STATUS_DERIVED_FAILED = 'derived_failed'
#: The faults of the ``derived`` input, in the order the engine checks them; each is a gRPC
#: ``INVALID_ARGUMENT`` with the details ``<fault>: <subject>``. ``derived_write_failed`` is not an
#: answer: it is what the engine logs and counts when a write fails (the status is
#: :data:`STATUS_DERIVED_FAILED`).
DERIVED_FAULTS = (
    'bad_derived_json',
    'bad_derived_field',
    'bad_key',
    'derived_store_missing',
    'derived_write_failed',
)
#: What the engine's gRPC front puts in front of the details of an ``INTERNAL`` it raised itself
#: (the photo's own failure). An ``INTERNAL`` without it was made by the transport or the gRPC
#: library (a reset or removed stream, a flow-control violation): the call may be sent again.
ENGINE_ERROR_PREFIX = 'frame engine: '

#: ``decode_route``: ``gpu`` (nvJPEG produced the pixels), ``cpu_<reason>`` (the engine decoded on
#: the host an image nvJPEG does not take; ``reason`` is one of
#: :data:`src.domain.decode_route.CPU_REASONS`) or ``none`` (nothing was decoded).
DECODED_GPU = GPU
DECODED_NONE = 'none'

EngineBranch = Literal[
    'detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'ocr', 'region', 'signals'
]
ENGINE_BRANCHES: tuple[EngineBranch, ...] = cast(
    'tuple[EngineBranch, ...]',
    tuple(b for b in BRANCHES if b != 'near_duplicates'),
)
#: Branches this engine runs; the others in the plan vocabulary answer ``unsupported_branch``.
BUILT_BRANCHES: frozenset[str] = frozenset(
    {'detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'derivatives', 'ocr', 'region',
     'signals'}
)  # fmt: skip
DERIVATIVES = 'derivatives'

BRANCH_OUTPUTS: Mapping[str, tuple[str, ...]] = {
    # boxes of every detector, the main one's first, each in the letterboxed input pixels of its own
    # detector (``det_source`` names it, ``det_letterbox`` has its letterbox); ``detector_errors``
    # names the later detectors that failed. A one-detector plan answers them too.
    'detect': (
        DET_BOXES,
        DET_SCORES,
        DET_CLASSES,
        LETTERBOX,
        BLUR_SUMS,
        DET_SOURCE,
        DET_LETTERBOX,
        DETECTOR_ERRORS,
    ),
    'embed_frame': (WHOLE_EMBEDDING,),
    'embed_crops': (CROP_EMBEDDINGS, CROP_EMBEDDED),
    # boxes [n, 4] and landmarks [n, 10] (five x, y) in source pixels of the oriented frame, best
    # score first; blur sums [n, 3] as ``blur_sums``; overflow [1]: faces past ``max_faces``
    'faces': (FACE_BOXES, FACE_SCORES, FACE_LANDMARKS, FACE_BLUR_SUMS, FACE_OVERFLOW),
    # vectors [m, dim] of the faces marked in ``face_embedded`` [n] (a degenerate landmark set is not)
    'face_embed': (FACE_EMBEDDINGS, FACE_EMBEDDED),
    # One row per text line, in reading order: ``ocr_quads`` [n, 8] (x, y of the top-left,
    # top-right, bottom-right, bottom-left corner, pixels of the oriented frame), ``ocr_texts`` [n],
    # ``ocr_scores`` [n] (mean probability of the decoded characters), ``ocr_char_min`` [n] (the
    # lowest), ``ocr_det_scores`` [n] (the detector's mean map value in the box); ``ocr_overflow``
    # [1]: lines past ``max_lines`` that were detected and dropped (the lowest detector scores).
    'ocr': (OCR_QUADS, OCR_TEXTS, OCR_SCORES, OCR_CHAR_MIN, OCR_DET_SCORES, OCR_OVERFLOW),
    # the detector run inside each given box (the request input ``boxes``): rows of 4 normalised to
    # the given box, a score and a class each, and how many rows each given box has
    'region': (REGION_BOXES, REGION_SCORES, REGION_CLASSES, REGION_COUNTS),
    # the quality picture's five sums, then its colour counts, one row each
    'signals': (QUALITY_SUMS, COLOUR_COUNTS),
}
CROPS_OUTPUTS: tuple[str, ...] = (CROP_JPEGS,)
#: The frame's blur row, then one per given box in input order (``detect::blur_sums``), answered by
#: a plan that cuts crops from the request's ``boxes`` (it runs ``embed_crops`` or has ``crops:
#: inline``, and not ``detect``, whose answer already holds ``blur_sums``).
BOXES_CROPS_OUTPUTS: tuple[str, ...] = (BLUR_SUMS,)

CropsMode = Literal['inline', 'none']
#: ``whole_frame``: shorter side to ``size``, centre crop, antialiased bilinear (Pillow ``BILINEAR``):
#: ``scripts/bench/pe_preprocess.whole_frame_rgb_from_image`` is the Python copy. ``whole_frame_bilinear``: the same cut with
#: OpenCV's plain bilinear (``Filter::Bilinear``), MobileCLIP's rule (``mobileclip2_s2`` in
#: ``examples/embedding/catalog.tsv``).
FRAME_RECIPES = ('whole_frame', 'whole_frame_bilinear')
#: ``letterbox``: the crop rectangle, the whole box scaled to fit the square (aspect kept; antialiased
#: when the box is larger than the square, plain bilinear when smaller), the rest of the square ``fill``:
#: ``src.domain.image_geometry.letterbox_geometry`` is the geometry and the rule beside it the
#: resample on every path (the engine's kernels and the bench copy ``scripts/bench/pe_preprocess.py``).
#: ``center_crop_bilinear``: the box cut to its shorter side, the centred square scaled to ``size``
#: with plain bilinear, no fill (MobileCLIP's rule; the engine holds it, ``branches/embed.rs``).
CROP_RECIPES = ('letterbox', 'center_crop_bilinear')

UNSUPPORTED_BRANCH = 'unsupported_branch'
MODEL_ERROR = 'model_error'
DEPENDENCY_FAILED = 'dependency_failed'
IMAGE_FAILED = 'image_failed'
PlanFault = Literal[
    'bad_json',
    'bad_version',
    'unknown_field',
    'missing_field',
    'bad_field',
    'empty_plan',
    'unknown_branch',
    'duplicate_branch',
    'missing_dependency',
    'condition_on_unconditional',
    'boxes_with_detect',
    'unused_boxes',
    'too_many_detectors',
    'region_detector_needs_boxes',
]

_TOP_FIELDS = frozenset(
    {
        'version',
        'branches',
        'detector',
        'embed',
        'crop_embed',
        'embed_classes',
        'if_detected',
        'faces',
        'ocr',
        'crops',
        DERIVATIVES,
        'more_detectors',
        'region_detector',
    }
)


RENDITION_FORMATS = ('jpeg',)
RENDITION_SIDE_RANGE = (16, 4096)
DEFAULT_RENDITION_QUALITY = 85


@dataclass(frozen=True)
class RenditionSpec:
    """One stored rendition: the long side fits ``side`` (Pillow ``thumbnail``, never enlarged)."""

    name: str
    side: int
    quality: int = DEFAULT_RENDITION_QUALITY
    format: str = RENDITION_FORMATS[0]

    def to_json(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'side': self.side,
            'quality': self.quality,
            'format': self.format,
        }


@dataclass(frozen=True)
class CutSpec:
    """One crop of the ``derived`` input's ``cuts``: a normalised box (``x1, y1, x2, y2``, each 0
    to 1) with the three numbers of its file name (:func:`src.domain.derived_keys.variant`)."""

    box: tuple[float, float, float, float]
    pad: float = 0.0
    min_side: int = 0
    max_side: int = 0

    def __post_init__(self) -> None:
        derived_keys.check_cut(self.pad, self.min_side, self.max_side)
        x1, y1, x2, y2 = self.box
        if not all(0 <= v <= 1 for v in self.box) or x1 >= x2 or y1 >= y2:
            raise ValueError(f'a cut box is normalized with x1 < x2 and y1 < y2, got {self.box!r}')

    def to_json(self) -> dict[str, Any]:
        return {
            'box': list(self.box),
            'max_side': self.max_side,
            'min_side': self.min_side,
            'pad': float(self.pad),
        }

    @property
    def name(self) -> str:
        return derived_keys.crop_name(self.box, self.pad, self.min_side, self.max_side)


@dataclass(frozen=True)
class DerivedSpec:
    """The ``derived`` input: which derived files of one photo the engine writes to the store.

    ``crops`` writes the plain crop of each detected object, ``cuts`` one variant crop each, and
    ``renditions`` the named thumbnails (:data:`src.domain.derived_keys.RENDITIONS`) in the JPEG settings
    of ``jpeg_class`` (:data:`src.domain.derived_keys.JPEG_CLASSES`: a photo's, or a video poster's).
    """

    project_key: int
    image_id: str
    crops: bool = False
    cuts: tuple[CutSpec, ...] = ()
    renditions: tuple[str, ...] = ()
    jpeg_class: str = derived_keys.PHOTO_JPEG

    def __post_init__(self) -> None:
        derived_keys.derived_dir(self.project_key)
        derived_keys.check_image_id(self.image_id)
        for name in self.renditions:
            derived_keys.rendition(name)
        derived_keys.check_jpeg_class(self.jpeg_class)

    def to_json(self) -> str:
        return json.dumps(
            {
                'crops': self.crops,
                'cuts': [c.to_json() for c in self.cuts],
                'dir': derived_keys.derived_dir(self.project_key),
                'image_id': self.image_id,
                'jpeg_class': self.jpeg_class,
                'renditions': list(self.renditions),
            },
            sort_keys=True,
        )


class EnginePlanError(ValueError):
    """A plan the engine refuses as a whole (gRPC ``INVALID_ARGUMENT``)."""

    def __init__(self, fault: PlanFault, detail: str = '') -> None:
        self.fault = fault
        self.detail = detail
        super().__init__(f'{fault}: {detail}' if detail else fault)


@dataclass(frozen=True)
class DetectorSpec:
    """A fused end-to-end detector (``output0`` rows ``x1, y1, x2, y2, score, class``)."""

    model: str
    input_size: int
    letterbox_fill: int
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)


@dataclass(frozen=True)
class EmbedSpec:
    """The whole-frame encoder: one square of the frame per photo."""

    model: str
    size: int
    frame_recipe: str = FRAME_RECIPES[0]


@dataclass(frozen=True)
class CropEmbedSpec:
    """The crop encoder, a model of its own (its own size, preprocessing and vector space): one
    ``size`` square per box, called in chunks of ``batch``. ``fill`` is the pad of the letterbox."""

    model: str
    size: int
    batch: int
    crop_recipe: str = CROP_RECIPES[0]
    fill: int = CROP_FILL


@dataclass(frozen=True)
class OcrSpec:
    """The ``ocr`` branch: a detector build (uint8 BGR ``x``, normalisation in the graph, map
    ``fetch_name_0``) and a recogniser build (uint8 BGR ``x``, arg-max in the graph, ``indices`` and
    ``scores``), by model name.

    The detector reads the frame resized as PaddleX ``DetResizeForTest`` does: ``det_limit`` ``min``
    raises the shorter side to ``det_side`` (never shrinks), ``max`` caps the longer side at
    ``det_side`` (never enlarges); both end at ``det_max_side`` and a multiple of 32.
    ``det_antialias`` filters the shrink (the reference's ``cv2.resize`` does not). ``thresh``,
    ``box_thresh`` and ``unclip_ratio`` are the DB post-process's. Lines are recognised in batches of
    ``batch`` by PaddleOCR's recipe, each line sampled ``taps`` x ``taps`` times per recogniser pixel
    at most (1 reads the pixel centre, as ``cv2.resize`` does); at most ``max_lines`` are kept.

    With ``line_reader`` only that model is called (the other two names stay required).
    """

    detector: str
    recogniser: str
    batch: int
    max_lines: int
    det_side: int
    det_limit: str
    det_max_side: int
    det_antialias: bool
    thresh: float
    box_thresh: float
    unclip_ratio: float
    taps: int
    line_reader: reader_spec.LineReaderSpec | None = None


@dataclass(frozen=True)
class EnginePlan:
    branches: tuple[EngineBranch, ...]
    detector: DetectorSpec | None = None
    embed: EmbedSpec | None = None
    crop_embed: CropEmbedSpec | None = None
    #: Detector class ids that get a crop vector; ``None`` means every detection.
    embed_classes: frozenset[int] | None = None
    crops: CropsMode = 'none'
    if_detected: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    faces: FaceSpec | None = None
    ocr: OcrSpec | None = None
    derivatives: tuple[RenditionSpec, ...] = ()
    #: The detectors after the main one, in answer order (1 to ``MAX_DETECTORS - 1``, or none).
    more_detectors: tuple[ExtraDetectorSpec, ...] = ()
    region_detector: RegionDetectorSpec | None = None

    def runs(self, branch: str) -> bool:
        return branch in self.branches

    def reported(self) -> tuple[str, ...]:
        """The names ``branch_status`` carries for this plan, one entry each."""
        return (*self.branches, DERIVATIVES) if self.derivatives else self.branches

    def to_json(self) -> str:
        body: dict[str, Any] = {
            'version': PROTOCOL_VERSION,
            'branches': list(self.branches),
            'crops': self.crops,
        }
        if self.detector is not None:
            d = self.detector
            body['detector'] = {
                'model': d.model,
                'input_size': d.input_size,
                'letterbox_fill': d.letterbox_fill,
                **({'suppression': d.suppression.to_json()} if not d.suppression.is_empty else {}),
            }
        if self.embed is not None:
            e = self.embed
            body['embed'] = {
                'model': e.model,
                'size': e.size,
                'frame_recipe': e.frame_recipe,
            }
        if self.crop_embed is not None:
            c = self.crop_embed
            body['crop_embed'] = {
                'model': c.model,
                'size': c.size,
                'batch': c.batch,
                'crop_recipe': c.crop_recipe,
                'fill': c.fill,
            }
        if self.embed_classes is not None:
            body['embed_classes'] = sorted(self.embed_classes)
        if self.if_detected:
            body['if_detected'] = {k: list(v) for k, v in self.if_detected.items()}
        if self.faces is not None:
            f = self.faces
            body['faces'] = {
                'detector': f.detector,
                'input_size': f.input_size,
                'recogniser': f.recogniser,
                'batch': f.batch,
                'score_min': f.score_min,
                'nms': f.nms,
                'max_faces': f.max_faces,
                'coarse': f.coarse,
                'tile_side': f.tile_side,
                'overlap': f.overlap,
            }
            if f.regions:
                body['faces']['regions'] = [list(r) for r in f.regions]
        if self.ocr is not None:
            body['ocr'] = {k: v for k, v in asdict(self.ocr).items() if v is not None}
        if self.derivatives:
            body[DERIVATIVES] = [r.to_json() for r in self.derivatives]
        if self.more_detectors:
            body['more_detectors'] = [e.to_json() for e in self.more_detectors]
        if self.region_detector is not None:
            body['region_detector'] = self.region_detector.to_json()
        return json.dumps(body, sort_keys=True)


def _obj(raw: Any, name: str, keys: frozenset[str]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise EnginePlanError('bad_field', name)
    extra = set(raw) - keys
    if extra:
        raise EnginePlanError('unknown_field', f'{name}.{sorted(extra)[0]}')
    return raw


def _int(raw: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not lo <= raw <= hi:
        raise EnginePlanError('bad_field', name)
    return raw


def _float(raw: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not lo <= raw <= hi:
        raise EnginePlanError('bad_field', name)
    return float(raw)


def _str(raw: Any, name: str, choices: tuple[str, ...] | None = None) -> str:
    if not isinstance(raw, str) or not raw or (choices is not None and raw not in choices):
        raise EnginePlanError('bad_field', name)
    return raw


def _need(body: dict[str, Any], key: str, name: str) -> Any:
    if key not in body:
        raise EnginePlanError('missing_field', name)
    return body[key]


def _renditions(raw: list[Any]) -> tuple[RenditionSpec, ...]:
    specs: list[RenditionSpec] = []
    for i, entry in enumerate(raw):
        where = f'{DERIVATIVES}[{i}]'
        r = _obj(entry, where, frozenset({'name', 'side', 'quality', 'format'}))
        name = _str(_need(r, 'name', f'{where}.name'), f'{where}.name')
        if name in {s.name for s in specs}:
            raise EnginePlanError('bad_field', f'{where}.name')
        specs.append(
            RenditionSpec(
                name=name,
                side=_int(
                    _need(r, 'side', f'{where}.side'), f'{where}.side', *RENDITION_SIDE_RANGE
                ),
                quality=_int(
                    r.get('quality', DEFAULT_RENDITION_QUALITY), f'{where}.quality', 1, 100
                ),
                format=_str(
                    r.get('format', RENDITION_FORMATS[0]), f'{where}.format', RENDITION_FORMATS
                ),
            )
        )
    return tuple(specs)


def _detector(raw: Any) -> DetectorSpec:
    d = _obj(raw, 'detector', frozenset({'model', 'input_size', 'letterbox_fill', 'suppression'}))
    return DetectorSpec(
        model=_str(_need(d, 'model', 'detector.model'), 'detector.model'),
        input_size=_int(
            _need(d, 'input_size', 'detector.input_size'), 'detector.input_size', 32, 4096
        ),
        letterbox_fill=_int(
            _need(d, 'letterbox_fill', 'detector.letterbox_fill'), 'detector.letterbox_fill', 0, 255
        ),
        suppression=_suppression(d, 'detector'),
    )


_EXTRA_FIELDS = frozenset({'model', 'input_size', 'letterbox_fill', 'embed_classes', 'suppression'})
_REGION_FIELDS = frozenset(
    {'model', 'input_size', 'letterbox_fill', 'confidence_floor', 'suppression'}
)


def _suppression(d: dict[str, Any], where: str) -> SuppressionSettings:
    if 'suppression' not in d:
        return SuppressionSettings()
    return parse_suppression(d['suppression'], where, EnginePlanError)


def _detector_fields(d: dict[str, Any], where: str) -> tuple[str, int, int]:
    """The three fields a later or a region detector shares, checked in the order they are written."""
    return (
        _str(_need(d, 'model', f'{where}.model'), f'{where}.model'),
        _int(_need(d, 'input_size', f'{where}.input_size'), f'{where}.input_size', 32, 4096),
        _int(
            _need(d, 'letterbox_fill', f'{where}.letterbox_fill'),
            f'{where}.letterbox_fill',
            0,
            255,
        ),
    )


def _more_detectors(raw: Any) -> tuple[ExtraDetectorSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise EnginePlanError('bad_field', 'more_detectors')
    if len(raw) > MAX_DETECTORS - 1:
        raise EnginePlanError('too_many_detectors', 'more_detectors')
    specs: list[ExtraDetectorSpec] = []
    for i, entry in enumerate(raw):
        where = f'more_detectors[{i}]'
        e = _obj(entry, where, _EXTRA_FIELDS)
        model, size, fill = _detector_fields(e, where)
        classes = e.get('embed_classes')
        specs.append(
            ExtraDetectorSpec(
                model=model,
                input_size=size,
                letterbox_fill=fill,
                embed_classes=(
                    None
                    if classes is None
                    else frozenset(_class_ids(classes, f'{where}.embed_classes'))
                ),
                suppression=_suppression(e, where),
            )
        )
    return tuple(specs)


def _region_detector(raw: Any) -> RegionDetectorSpec:
    r = _obj(raw, 'region_detector', _REGION_FIELDS)
    model, size, fill = _detector_fields(r, 'region_detector')
    floor = _float(
        _need(r, 'confidence_floor', 'region_detector.confidence_floor'),
        'region_detector.confidence_floor',
        0.0,
        1.0,
    )
    return RegionDetectorSpec(model, size, fill, floor, _suppression(r, 'region_detector'))


def _embed(raw: Any) -> EmbedSpec:
    e = _obj(raw, 'embed', frozenset({'model', 'size', 'frame_recipe'}))
    return EmbedSpec(
        model=_str(_need(e, 'model', 'embed.model'), 'embed.model'),
        size=_int(_need(e, 'size', 'embed.size'), 'embed.size', 16, 4096),
        frame_recipe=_str(
            e.get('frame_recipe', FRAME_RECIPES[0]), 'embed.frame_recipe', FRAME_RECIPES
        ),
    )


def _crop_embed(raw: Any) -> CropEmbedSpec:
    c = _obj(raw, 'crop_embed', frozenset({'model', 'size', 'batch', 'crop_recipe', 'fill'}))
    return CropEmbedSpec(
        model=_str(_need(c, 'model', 'crop_embed.model'), 'crop_embed.model'),
        size=_int(_need(c, 'size', 'crop_embed.size'), 'crop_embed.size', 16, 4096),
        batch=_int(_need(c, 'batch', 'crop_embed.batch'), 'crop_embed.batch', 1, 1024),
        crop_recipe=_str(
            c.get('crop_recipe', CROP_RECIPES[0]), 'crop_embed.crop_recipe', CROP_RECIPES
        ),
        fill=_int(c.get('fill', CROP_FILL), 'crop_embed.fill', 0, 255),
    )


_FACE_FIELDS = frozenset(
    {'detector', 'input_size', 'recogniser', 'batch', 'score_min', 'nms', 'max_faces', 'coarse',
     'tile_side', 'overlap', 'regions'}
)  # fmt: skip


def _regions(raw: Any) -> tuple[Region, ...]:
    regions = face_regions(raw)
    if regions is None:
        raise EnginePlanError('bad_field', 'faces.regions')
    return regions


def _faces(raw: Any) -> FaceSpec:
    f = _obj(raw, 'faces', _FACE_FIELDS)
    net = _int(_need(f, 'input_size', 'faces.input_size'), 'faces.input_size', 32, 4096)
    if net % 32:
        raise EnginePlanError('bad_field', 'faces.input_size')
    coarse = _int(f.get('coarse', 0), 'faces.coarse', 0, net)
    if coarse and coarse < 32:
        raise EnginePlanError('bad_field', 'faces.coarse')
    return FaceSpec(
        detector=_str(_need(f, 'detector', 'faces.detector'), 'faces.detector'),
        input_size=net,
        recogniser=_str(_need(f, 'recogniser', 'faces.recogniser'), 'faces.recogniser'),
        batch=_int(_need(f, 'batch', 'faces.batch'), 'faces.batch', 1, 1024),
        score_min=_float(_need(f, 'score_min', 'faces.score_min'), 'faces.score_min', 0.0, 1.0),
        nms=_float(_need(f, 'nms', 'faces.nms'), 'faces.nms', 0.0, 1.0),
        max_faces=_int(_need(f, 'max_faces', 'faces.max_faces'), 'faces.max_faces', 1, 100_000),
        coarse=coarse,
        tile_side=_int(f.get('tile_side', 0), 'faces.tile_side', 0, 65_535),
        overlap=_int(f.get('overlap', 0), 'faces.overlap', 0, net - 1),
        regions=_regions(f.get('regions', [])),
    )


_OCR_FIELDS = frozenset(
    {'detector', 'recogniser', 'batch', 'max_lines', 'det_side', 'det_limit', 'det_max_side',
     'det_antialias', 'thresh', 'box_thresh', 'unclip_ratio', 'taps', 'line_reader'}
)  # fmt: skip
DET_LIMITS = ('min', 'max')
# The limits of the two engines' optimisation profiles (the committed OCR configs under models/;
# a test pins them): a plan the wire accepts is a call the engines accept.
OCR_MAX_BATCH = 16
OCR_MAX_DET_SIDE = 1920


def _line_reader(raw: Any) -> reader_spec.LineReaderSpec:
    try:
        return reader_spec.parse_line_reader(raw)
    except reader_spec.LineReaderFieldError as exc:
        raise EnginePlanError(exc.fault, exc.detail) from None


def _ocr(raw: Any) -> OcrSpec:
    o = _obj(raw, 'ocr', _OCR_FIELDS)
    antialias = o.get('det_antialias', False)
    if not isinstance(antialias, bool):
        raise EnginePlanError('bad_field', 'ocr.det_antialias')
    return OcrSpec(
        detector=_str(_need(o, 'detector', 'ocr.detector'), 'ocr.detector'),
        recogniser=_str(_need(o, 'recogniser', 'ocr.recogniser'), 'ocr.recogniser'),
        batch=_int(_need(o, 'batch', 'ocr.batch'), 'ocr.batch', 1, OCR_MAX_BATCH),
        max_lines=_int(_need(o, 'max_lines', 'ocr.max_lines'), 'ocr.max_lines', 1, 10_000),
        det_side=_int(_need(o, 'det_side', 'ocr.det_side'), 'ocr.det_side', 32, 4096),
        det_limit=_str(o.get('det_limit', 'max'), 'ocr.det_limit', DET_LIMITS),
        det_max_side=_int(
            o.get('det_max_side', OCR_MAX_DET_SIDE), 'ocr.det_max_side', 32, OCR_MAX_DET_SIDE
        ),
        det_antialias=antialias,
        thresh=_float(o.get('thresh', 0.2), 'ocr.thresh', 0.0, 1.0),
        box_thresh=_float(o.get('box_thresh', 0.45), 'ocr.box_thresh', 0.0, 1.0),
        unclip_ratio=_float(o.get('unclip_ratio', 1.4), 'ocr.unclip_ratio', 0.0, 10.0),
        taps=_int(o.get('taps', 1), 'ocr.taps', 1, 8),
        line_reader=_line_reader(o['line_reader']) if 'line_reader' in o else None,
    )


def _class_ids(raw: Any, name: str) -> tuple[int, ...]:
    if not isinstance(raw, list):
        raise EnginePlanError('bad_field', name)
    return tuple(_int(v, name, 0, 1_000_000) for v in raw)


def _branches(raw: Any, *, work: bool) -> tuple[EngineBranch, ...]:
    """``work`` is true when the request has something to make without a model: ``derived`` cuts or
    thumbnails, or renditions in the plan itself."""
    if not isinstance(raw, list):
        raise EnginePlanError('bad_field', 'branches')
    if not raw and not work:
        raise EnginePlanError('empty_plan')
    for name in raw:
        if name not in ENGINE_BRANCHES:
            raise EnginePlanError('unknown_branch', str(name))
    if len(set(raw)) != len(raw):
        raise EnginePlanError('duplicate_branch', next(n for n in raw if raw.count(n) > 1))
    return tuple(b for b in ENGINE_BRANCHES if b in raw)


def _check_settings(
    plan: EnginePlan, branch: str, settings: object, *, field: str | None = None
) -> None:
    """A branch's settings object comes with the branch and only with it."""
    name = field or branch
    if plan.runs(branch) and settings is None:
        raise EnginePlanError('missing_field', name)
    if settings is not None and not plan.runs(branch):
        raise EnginePlanError('bad_field', name)


def _check_detectors(plan: EnginePlan) -> None:
    """The later detectors come with ``detect``, each model is served once, and a plan with no
    branch (valid with ``derived`` work or plan renditions only) holds no detector settings."""
    if plan.more_detectors and not plan.runs('detect'):
        raise EnginePlanError('bad_field', 'more_detectors')
    seen = {plan.detector.model} if plan.detector is not None else set()
    for i, extra in enumerate(plan.more_detectors):
        if extra.model in seen:
            raise EnginePlanError('bad_field', f'more_detectors[{i}].model')
        seen.add(extra.model)
        if extra.embed_classes is not None and not plan.runs('embed_crops'):
            raise EnginePlanError('bad_field', f'more_detectors[{i}].embed_classes')
    if not plan.branches and plan.detector is not None:
        raise EnginePlanError('bad_field', 'detector')


def _check_dependencies(plan: EnginePlan, *, has_boxes: bool) -> None:
    runs = plan.runs
    if has_boxes and runs('detect'):
        raise EnginePlanError('boxes_with_detect')
    if runs('region') and not has_boxes:
        raise EnginePlanError('region_detector_needs_boxes')
    if has_boxes and not (runs('embed_crops') or runs('region') or plan.crops == 'inline'):
        raise EnginePlanError('unused_boxes')
    rects = runs('detect') or has_boxes
    if runs('embed_crops') and not rects:
        raise EnginePlanError('missing_dependency', 'detect')
    if plan.crops == 'inline' and not rects:
        raise EnginePlanError('missing_dependency', 'detect')
    if runs('face_embed') and not runs('faces'):
        raise EnginePlanError('missing_dependency', 'faces')
    _check_settings(plan, 'faces', plan.faces)
    _check_settings(plan, 'ocr', plan.ocr)
    if runs('detect') and plan.detector is None:
        raise EnginePlanError('missing_field', 'detector')
    _check_settings(plan, 'embed_frame', plan.embed, field='embed')
    _check_settings(plan, 'embed_crops', plan.crop_embed, field='crop_embed')
    _check_settings(plan, 'region', plan.region_detector, field='region_detector')
    _check_detectors(plan)
    if plan.embed_classes is not None and (not runs('embed_crops') or has_boxes):
        raise EnginePlanError('bad_field', 'embed_classes')
    for name in plan.if_detected:
        if name not in CONDITIONAL or not runs(name):
            raise EnginePlanError('condition_on_unconditional', name)
        if not runs('detect'):
            raise EnginePlanError('missing_dependency', 'detect')


def _reject_constant(name: str) -> NoReturn:
    """``NaN``, ``Infinity`` and ``-Infinity`` are no JSON (RFC 8259 section 6); Python's parser
    takes them unless told not to, and a plan parser in another language must not have to."""
    raise ValueError(f'{name} is not a JSON value')


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object whose names are unique (RFC 8259 section 4 says duplicates make the
    receivers' behaviour unpredictable; Python keeps the last, other parsers the first)."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate key {key!r}')
        out[key] = value
    return out


def _is_protocol_version(value: Any) -> bool:
    """The integer ``1``: not ``true`` or ``1.0``, which Python's ``==`` also takes for it."""
    return isinstance(value, int) and not isinstance(value, bool) and value == PROTOCOL_VERSION


def parse_plan(text: str | bytes, *, has_boxes: bool, derived_work: bool = False) -> EnginePlan:
    """The plan in ``text`` exactly as written, or :class:`EnginePlanError`.

    ``has_boxes`` says whether the request carries the ``boxes`` input: stored boxes stand in for
    the detector and so exclude ``detect``. ``derived_work`` says whether its ``derived`` input
    asks for cuts or thumbnails (:attr:`DerivedSpec.cuts` or :attr:`DerivedSpec.renditions`): only then, or when the plan itself
    names ``derivatives``, is a plan with no branch valid; the engine decodes the photo, writes or
    renders, and makes no model call.
    """
    try:
        body = json.loads(
            text, parse_constant=_reject_constant, object_pairs_hook=_object_without_duplicates
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise EnginePlanError('bad_json', str(exc)) from exc
    body = _obj(body, 'plan', _TOP_FIELDS)
    if not _is_protocol_version(body.get('version')):
        raise EnginePlanError('bad_version', repr(body.get('version')))
    raw_renditions = body.get(DERIVATIVES)
    branches = _branches(
        _need(body, 'branches', 'branches'),
        work=derived_work or (isinstance(raw_renditions, list) and bool(raw_renditions)),
    )
    crops = _str(body.get('crops', 'none'), 'crops', ('inline', 'none'))
    raw_classes = body.get('embed_classes')
    raw_cond = body.get('if_detected', {})
    if not isinstance(raw_cond, dict):
        raise EnginePlanError('bad_field', 'if_detected')
    derivatives = body.get(DERIVATIVES, [])
    if not isinstance(derivatives, list):
        raise EnginePlanError('bad_field', DERIVATIVES)
    plan = EnginePlan(
        branches=branches,
        detector=_detector(body['detector']) if 'detector' in body else None,
        embed=_embed(body['embed']) if 'embed' in body else None,
        crop_embed=_crop_embed(body['crop_embed']) if 'crop_embed' in body else None,
        embed_classes=(
            None if raw_classes is None else frozenset(_class_ids(raw_classes, 'embed_classes'))
        ),
        crops=cast('CropsMode', crops),
        if_detected={str(k): _class_ids(v, f'if_detected.{k}') for k, v in raw_cond.items()},
        faces=_faces(body['faces']) if 'faces' in body else None,
        ocr=_ocr(body['ocr']) if 'ocr' in body else None,
        derivatives=_renditions(derivatives),
        more_detectors=_more_detectors(body['more_detectors']) if 'more_detectors' in body else (),
        region_detector=(
            _region_detector(body['region_detector']) if 'region_detector' in body else None
        ),
    )
    _check_dependencies(plan, has_boxes=has_boxes)
    return plan


def expected_outputs(plan: EnginePlan, *, derived: bool = False) -> tuple[str, ...]:
    """The branch tensors an ``ok`` answer to ``plan`` carries, besides the four always present.

    A request with ``derived`` has its crops and thumbnails written to the store, so the answer
    leaves out ``crop_jpegs`` and ``derivative_jpegs`` and adds ``derived_names`` and, when the
    photo could give one, ``thumbhash``.
    """
    names: list[str] = []
    for branch in plan.branches:
        names.extend(BRANCH_OUTPUTS.get(branch, ()))
    if not plan.runs('detect') and (plan.runs('embed_crops') or plan.crops == 'inline'):
        names.extend(BOXES_CROPS_OUTPUTS)
    if plan.crops == 'inline' and not derived:
        names.extend(CROPS_OUTPUTS)
    if plan.derivatives and not derived:
        names.append(DERIVATIVE_JPEGS)
    if derived:
        names.extend((DERIVED_NAMES, THUMBHASH))
    return tuple(names)


__all__ = [
    'BOXES_CROPS_OUTPUTS',
    'BUILT_BRANCHES',
    'DERIVED_FAULTS',
    'ENGINE_BRANCHES',
    'ENGINE_ERROR_PREFIX',
    'MAX_DETECTORS',
    'MAX_FACE_REGIONS',
    'MODEL_NAME',
    'PROTOCOL_VERSION',
    'Branch',
    'BranchState',
    'CropEmbedSpec',
    'CutSpec',
    'DerivedSpec',
    'DetectorSpec',
    'EmbedSpec',
    'EnginePlan',
    'EnginePlanError',
    'ExtraDetectorSpec',
    'FaceSpec',
    'OcrSpec',
    'RegionDetectorSpec',
    'RenditionSpec',
    'decode_branch_status',
    'encode_branch_status',
    'expected_outputs',
    'parse_plan',
]
