"""The core routes' pictures go to the frame engine: one call per photo, mapped to today's answers.

``/detect``, ``/faces``, ``/embed``, ``/ocr``, ``/analyze``, the ``/search`` routes that take a query
picture, ``POST /models/{name}/test`` and the core ``/ingest`` routes send the client's bytes (or a
file the engine reads by its key) to the engine once and read the products back. Nothing here decodes
a picture. The plan of every call is built by :func:`engine_plan` from the branch vocabulary of
:mod:`src.domain.processing_plan`; the frame and crop encoders of the core routes come from
:func:`src.services.core_encoder.install_encoder` (``OP_CORE_ENCODER``); a library caller passes its
own encoder (``encoder=``, :mod:`src.services.library.encoder_choice`).

Mapping, engine output to the answer field (the engine's tensors are in
:mod:`src.domain.frame_engine_outputs`, ``BRANCH_OUTPUTS``):

* detections ``x1 y1 x2 y2``: ``det_boxes`` (letterbox pixels) through ``letterbox`` (scale, pad)
  and ``size`` to normalized corners; ``confidence``: ``det_scores``; ``class``: ``det_classes``;
  ``class_name``: the model's own labels (:mod:`src.utils.class_names`).
* image ``width`` / ``height``: ``size``.
* faces ``box`` and ``landmarks``: ``face_boxes`` and ``face_landmarks`` (source pixels) divided by
  ``size``; ``score``: ``face_scores``; ``quality``: computed from the box and ``size`` (the rule of
  the old face client: area, edge margin, aspect); ``sharpness``: the Laplacian variance from
  ``face_blur_sums`` (:func:`src.domain.quality_signals.face_sharpness`); face vectors: ``face_embeddings`` (the faces
  ``face_embedded`` marks, L2-normalized).
* OCR ``boxes``: ``ocr_quads`` (pixels); ``boxes_normalized``: their axis-aligned bounds over
  ``size``; ``texts``: ``ocr_texts``; ``det_scores``: ``ocr_det_scores``; ``rec_scores``:
  ``ocr_scores``; ``rec_errors``: always ``None`` per line (a recogniser failure fails the branch:
  it is the route's 502, never one null line).
* frame vector: ``whole_embedding``; crop vectors: ``crop_embeddings`` (a row per box, the order of
  the detections or of the ``boxes`` input), each L2-normalized and checked against the encoder's
  width.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from src.clients import frame_engine
from src.clients.engine_control import CardClaimedError
from src.clients.model_residency import call_reloading, ensure_loaded
from src.config.engine_client import queue_class_scope
from src.config.faces import faces_enabled
from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import PhotoFile
from src.domain.decode_route import UNREADABLE_PICTURE_STATUSES
from src.domain.frame_engine_line_reader import LineReaderSpec
from src.domain.processing_plan import (
    BRANCHES,
    Branch,
    PlanRequest,
    ResolvedPlan,
    RouteKey,
    resolve,
    unmet_need,
)
from src.domain.raw_formats import PREVIEW_UNREADABLE
from src.domain.suppression import TOPK_DEFAULT_CONF, SuppressionSettings
from src.services.core_encoder import CoreEncoder, EncoderUse, install_encoder
from src.services.curation.raw_preview import (
    UNAVAILABLE,
    DecodeInput,
    RawPreviewError,
    decode_input,
    full_decode,
    is_raw_candidate_file,
)
from src.services.engine_conditions import condition_ids
from src.services.engine_faces import FACE_CONFIDENCE, face_result, face_spec
from src.services.models import residency
from src.services.models.model_control import ModelControlService
from src.services.near_duplicates.candidates import unit_rows
from src.utils.affine import format_detections, inverse_letterbox_coords
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.clients.model_pool import AsyncModelPool
    from src.clients.model_residency import MayLoad

logger = logging.getLogger(__name__)

Photo = bytes | PhotoFile
Target = Literal['frame', 'crop']

#: The pad value of a letterboxed detector input (Ultralytics' grey) and the engine's chunk of crops.
DETECTOR_FILL = 114
CROP_BATCH = 32
#: The detector size a model with a dynamic or absent ``images`` shape runs at (the size a fused
#: detector is exported at by default).
DEFAULT_DETECTOR_SIZE = 640
OCR_MAX_LINES = 128
OCR_DET_SIDE = 736
#: The line reader of the ``ocr`` branch (``export/plate_reader_source.py``, whose own copy of
#: the numbers a test keeps equal to these): the served model, its input and its character classes.
LINE_READER_MODEL = 'plate_reader'
LINE_READER_HEIGHT = 64
LINE_READER_WIDTH = 128
LINE_READER_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'
LINE_READER_PAD = '_'
#: How long a detector's input size read from the frame engine is trusted.
DETECTOR_SIZE_TTL_S = 30.0
OCR_DETECTOR = ServedModels.OCR_DET_MODEL
OCR_RECOGNISER = ServedModels.OCR_REC_MODEL
#: Engine statuses that mean the engine is busy, not that the photo is bad.
_BUSY = frozenset({'gpu_memory'})
#: Engine statuses that mean the photo is larger than the engine takes.
_TOO_LARGE = frozenset({'huge', 'over_budget'})


@dataclass(frozen=True)
class _Served:
    """What a loaded model's frame engine config says that the plan needs."""

    input_size: int
    """A detector's square ``images`` size (:data:`DEFAULT_DETECTOR_SIZE` when dynamic or absent)."""
    max_batch: int
    """The most rows one call may carry (a model that does not batch is 1)."""


_served: dict[str, tuple[float, _Served]] = {}


class ImageRejectedError(ValueError):
    """The engine could not decode the picture (``corrupt``, ``decoder``) or refused its size
    (``huge``, ``over_budget``): the caller's picture, not an outage. A ``ValueError`` so the
    routes' existing 400 for a bad picture catches it."""

    def __init__(self, status: str, detail: str | None = None) -> None:
        self.status = status
        self.too_large = status in _TOO_LARGE
        what = 'larger than the engine accepts' if self.too_large else 'not a decodable image'
        text = f'Failed to decode image: {what} ({status})'
        super().__init__(text if detail is None else f'{text}: {detail}')


def width_mismatch(target: Target, got: int, want: int, encoder: str) -> Exception:
    """The 502 ``encoder_width_mismatch``: the engine answered vectors of another width than the
    deployment's encoder (never stored)."""
    from src.core.exceptions import RequestRejectedError  # src.core imports this package

    return RequestRejectedError(
        502,
        {
            'code': 'encoder_width_mismatch',
            'message': (
                f'the engine returned {got}-wide {target} vectors but encoder {encoder} '
                f'is {want} wide (OP_CORE_ENCODER)'
            ),
        },
    )


@dataclass(frozen=True)
class Engine:
    """One photo's answer with its image size."""

    answer: frame_engine.EngineAnswer
    width: int
    height: int

    @property
    def outputs(self) -> dict[str, Any]:
        return self.answer.outputs

    def branch_error(self, branch: str) -> str | None:
        """Why ``branch`` did not run, ``None`` when it ran (or was not asked)."""
        state = self.answer.branches.get(branch)
        if state is None or state[0] == 'ok':
            return None
        return state[1] or state[0]

    def not_run(self, branch: str) -> bool:
        """True when the engine skipped ``branch`` because its ``if_detected`` condition did not hold."""
        state = self.answer.branches.get(branch)
        return state is not None and state[0] == 'not_run'

    def require(self, *branches: str) -> None:
        """Raise when a requested branch failed: a failed stage is never an empty result."""
        for branch in branches:
            if (why := self.branch_error(branch)) is not None:
                logger.warning('engine_branch_failed', extra={'branch': branch, 'why': why})
                raise UpstreamError('frame_engine', f'{branch}_failed')


# --- the plan ----------------------------------------------------------------------------------


def _use(target: Target, encoder: CoreEncoder | None = None) -> EncoderUse:
    """The ``target`` encoder of ``encoder``; ``None`` is the core routes' (the install's)."""
    enc = install_encoder() if encoder is None else encoder
    return enc.frame if target == 'frame' else enc.crop


def embed_spec_of(use: EncoderUse) -> wire.EmbedSpec:
    """The whole-frame encoder spec of an encoder use."""
    return wire.EmbedSpec(model=use.model, size=use.size, frame_recipe=use.recipe)


def crop_spec_of(use: EncoderUse) -> wire.CropEmbedSpec:
    """The crop encoder spec of an encoder use."""
    return wire.CropEmbedSpec(
        model=use.model, size=use.size, batch=CROP_BATCH, crop_recipe=use.recipe, fill=use.fill
    )


def ocr_spec() -> wire.OcrSpec:
    """The text branch at PaddleX's ``DetResizeForTest`` (the documented engine plan, docs/OCR.md)."""
    return wire.OcrSpec(
        detector=OCR_DETECTOR,
        recogniser=OCR_RECOGNISER,
        batch=wire.OCR_MAX_BATCH,
        max_lines=OCR_MAX_LINES,
        det_side=OCR_DET_SIDE,
        det_limit='min',
        det_max_side=wire.OCR_MAX_DET_SIDE,
        det_antialias=False,
        thresh=0.2,
        box_thresh=0.45,
        unclip_ratio=1.4,
        taps=1,
    )


def line_reader_spec(model: str) -> LineReaderSpec:
    """The line reader ``model`` (a model of the plate text group) with its input size and classes."""
    return LineReaderSpec(
        model=model,
        height=LINE_READER_HEIGHT,
        width=LINE_READER_WIDTH,
        alphabet=LINE_READER_ALPHABET,
        pad_char=LINE_READER_PAD,
    )


def engine_plan(
    branches: Sequence[Branch],
    *,
    detector: wire.DetectorSpec | None = None,
    face_confidence: float = FACE_CONFIDENCE,
    face_regions: Sequence[Sequence[float]] = (),
    has_boxes: bool = False,
    crop_embed: wire.CropEmbedSpec | None = None,
    encoder: CoreEncoder | None = None,
    pose: wire.PoseSpec | None = None,
    if_detected: Mapping[str, tuple[int, ...]] | None = None,
) -> wire.EnginePlan:
    """The plan for ``branches`` (names of :data:`src.domain.processing_plan.BRANCHES`), each with the
    spec this deployment runs it at. The frame and crop encoders are ``encoder``'s (a library's own),
    the core routes' when ``None``; ``crop_embed`` overrides the crop spec (the search by picture
    passes the bound project's); ``pose`` is the key-point model of the ``pose`` branch
    (:func:`pose_spec`); ``if_detected`` maps a conditional branch to the detector class ids it waits
    for (:func:`~src.services.engine_conditions.condition_ids`).

    Raises:
        ValueError: a branch the engine does not build, a missing dependency (``embed_crops``
            needs ``detect`` or ``pose`` unless the call carries ``boxes``), ``detect`` with no detector or
            ``pose`` with no pose spec.
    """
    chosen = [b for b in BRANCHES if b in branches]
    for branch in chosen:
        needed = unmet_need(branch, chosen)
        if needed is not None and not (has_boxes and needed == 'detect'):
            raise ValueError(f'branch {branch} needs {needed}')
    if 'detect' in chosen and detector is None:
        raise ValueError('the detect branch needs a detector spec')
    if 'pose' in chosen and pose is None:
        raise ValueError('the pose branch needs a pose spec')
    engine_branches: tuple[wire.EngineBranch, ...] = tuple(
        b for b in wire.ENGINE_BRANCHES if b in chosen
    )
    if len(engine_branches) != len(chosen):
        raise ValueError(f'the engine does not run {sorted(set(chosen) - set(engine_branches))}')
    return wire.EnginePlan(
        branches=engine_branches,
        detector=detector,
        embed=embed_spec_of(_use('frame', encoder)) if 'embed_frame' in chosen else None,
        crop_embed=(crop_embed or crop_spec_of(_use('crop', encoder)))
        if 'embed_crops' in chosen
        else None,
        faces=face_spec(face_confidence, face_regions) if 'faces' in chosen else None,
        ocr=ocr_spec() if 'ocr' in chosen else None,
        pose=pose if 'pose' in chosen else None,
        if_detected=dict(if_detected or {}),
    )


def plan_models(plan: wire.EnginePlan) -> tuple[str, ...]:
    """Every model a plan calls, for the load before the call and the reload after an idle unload."""
    names: list[str] = []
    if plan.detector is not None:
        names.append(plan.detector.model)
    names += [extra.model for extra in plan.more_detectors]
    if plan.embed is not None:
        names.append(plan.embed.model)
    if plan.crop_embed is not None:
        names.append(plan.crop_embed.model)
    if plan.region_detector is not None:
        names.append(plan.region_detector.model)
    if plan.pose is not None:
        names.append(plan.pose.model)
    if plan.crop_classify is not None:
        names.append(plan.crop_classify.model)
    if plan.faces is not None:
        names += [plan.faces.detector, plan.faces.recogniser]
    if plan.expressions is not None:
        names += [plan.expressions.landmarker, plan.expressions.blendshapes]
    if plan.ocr is not None:
        reader = plan.ocr.line_reader
        names += [reader.model] if reader else [plan.ocr.detector, plan.ocr.recogniser]
    return tuple(dict.fromkeys(names))


async def detector_spec(
    model_name: str, suppression: SuppressionSettings | None = None
) -> wire.DetectorSpec:
    """``model_name`` at the square input size it was exported at (read from the engine, kept for
    :data:`DETECTOR_SIZE_TTL_S`; a dynamic or absent shape is :data:`DEFAULT_DETECTOR_SIZE`), asking
    the engine for ``suppression`` (``None``: the model's own).

    Raises:
        UpstreamError: the engine cannot say what the model's input is.
    """
    served = await served_input(model_name)
    return wire.DetectorSpec(
        model_name, served.input_size, DETECTOR_FILL, suppression or SuppressionSettings()
    )


async def pose_spec(
    suppression: SuppressionSettings | None = None, *, may_load: MayLoad | None = None
) -> wire.PoseSpec:
    """The key-point model (``OP_POSE_MODEL``) at the square input size it serves, read as
    :func:`detector_spec` reads a detector's, asking the engine for ``suppression`` (``None``: the default floor
    of a head that keeps its top rows, which the pose model has). The model is outside the preload, so it is
    loaded first; ``may_load`` is asked before that.

    Raises:
        UpstreamError: the engine cannot say what the model's input is, or ``may_load`` held the load back.
    """
    model = ServedModels.POSE_MODEL
    try:
        served = await served_input(model, may_load)
    except CardClaimedError as exc:
        raise UpstreamError('frame_engine', 'engine_unavailable') from exc
    return wire.PoseSpec(
        model,
        served.input_size,
        DETECTOR_FILL,
        suppression or SuppressionSettings(conf=TOPK_DEFAULT_CONF),
    )


async def served_input(model_name: str, may_load: MayLoad | None = None) -> _Served:
    """What the engine serves of ``model_name`` (loaded first when it loads on demand), kept for
    :data:`DETECTOR_SIZE_TTL_S`."""
    served = _kept(model_name)
    if served is None:
        await ensure_loaded(model_name, make_room=residency.make_room, may_load=may_load)
        served = await _read_served(model_name)
    return served


def _kept(model_name: str) -> _Served | None:
    held = _served.get(model_name)
    return held[1] if held is not None and held[0] > time.monotonic() else None


async def _read_served(model_name: str) -> _Served:
    """Read ``model_name``'s config from the engine and keep it for :data:`DETECTOR_SIZE_TTL_S`."""
    config = await ModelControlService().get_model_config(model_name)
    if config is None:
        raise UpstreamError('frame_engine', 'model_config_unavailable')
    size = DEFAULT_DETECTOR_SIZE
    for tensor in config.get('input', []):
        if tensor.get('name') == 'images':
            dims = [int(d) for d in tensor.get('dims', [])]
            if len(dims) >= 3 and dims[-2] > 0:
                size = dims[-2]
    served = _Served(size, max(1, int(config.get('max_batch_size', 0))))
    _served[model_name] = (time.monotonic() + DETECTOR_SIZE_TTL_S, served)
    return served


def forget_detector_size(model_name: str) -> None:
    """Drop the kept input size and max batch of ``model_name``: this process just loaded,
    unloaded or reloaded it, so the next call reads what the frame engine now serves. Other processes keep
    theirs until :data:`DETECTOR_SIZE_TTL_S` ends."""
    _served.pop(model_name, None)


async def model_max_batch(model_name: str) -> int:
    """The ``max_batch_size`` of the loaded ``model_name`` (a model that does not batch is 1): the
    most rows one call to it may carry, whatever the GPU profile the deployment's configs were
    tuned to. Kept for :data:`DETECTOR_SIZE_TTL_S`.

    Raises:
        UpstreamError: the engine cannot say what the model's limit is.
    """
    served = _kept(model_name) or await _read_served(model_name)
    return served.max_batch


async def fit_batches(plan: wire.EnginePlan) -> wire.EnginePlan:
    """``plan`` with the calls of its face recogniser, crop encoder and classifier cut to each model's own
    ``max_batch_size``.

    The engine sends a photo's faces (and boxes) in calls of ``faces.batch`` (``crop_embed.batch``)
    and the frame engine refuses a call above the model's limit, which would fail ``face_embed``
    (``embed_crops``) and leave every face of a crowd photo without a vector. A smaller limit
    shrinks the calls; everything still goes out.

    Raises:
        UpstreamError: the engine cannot say what a model's limit is.
    """
    changes: dict[str, Any] = {}
    if (faces := plan.faces) is not None:
        limit = await model_max_batch(faces.recogniser)
        if faces.batch > limit:
            changes['faces'] = dataclasses.replace(faces, batch=limit)
    if (crops := plan.crop_embed) is not None:
        limit = await model_max_batch(crops.model)
        if crops.batch > limit:
            changes['crop_embed'] = dataclasses.replace(crops, batch=limit)
    if (classify := plan.crop_classify) is not None:
        limit = await model_max_batch(classify.model)
        if classify.batch > limit:
            changes['crop_classify'] = dataclasses.replace(classify, batch=limit)
    return dataclasses.replace(plan, **changes) if changes else plan


async def default_detector() -> wire.DetectorSpec:
    """The deployment's default detector (``YOLO_MODEL``) as the engine runs it."""
    return await detector_spec(ServedModels.YOLO_MODEL)


# --- the call ----------------------------------------------------------------------------------


def _engine_outage(exc: Exception) -> bool:
    """An engine call that failed for a reason a model loaded afterwards could fix: not an overload
    (it ends with the caller's budget) and not a verdict on the photo."""
    return isinstance(exc, frame_engine.EngineCallError) and not (
        exc.overloaded or exc.refused or exc.budget_spent
    )


def _branch_failed(answer: frame_engine.EngineAnswer) -> bool:
    """The photo was decoded and a branch failed: the frame engine refuses a call to an unloaded model with
    ``NOT_FOUND`` (``has no available versions``), which the engine reports as that branch's failure."""
    return answer.status == wire.STATUS_OK and any(
        state != 'ok' for state, _ in answer.branches.values()
    )


def _call_failed(outcome: Any) -> bool:
    return _engine_outage(outcome) if isinstance(outcome, Exception) else _branch_failed(outcome)


async def process_reloading(
    pool: AsyncModelPool,
    photo: Photo,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    derived: wire.DerivedSpec | None = None,
    *,
    deadline_s: float | None = None,
    for_person: bool = False,
) -> frame_engine.EngineAnswer:
    """:func:`frame_engine.process`, with one more try after an idle unload.

    A model of the plan that the idle unload took between the
    readiness check and the engine's call makes the call fail (an unavailable engine, or a failed
    branch). The plan's models are then checked, the missing one is loaded, and the call runs once
    more; a second failure is the call's failure. Raises what :func:`frame_engine.process` raises, also when a
    job holds the card and the model may not come back yet: the photo can be sent again later.
    """
    extra = () if derived is None else (derived,)
    try:
        return await call_reloading(
            plan_models(plan),
            lambda: frame_engine.process(pool, photo, plan, boxes, *extra, deadline_s=deadline_s),
            errors=(frame_engine.EngineCallError,),
            failed=_call_failed,
            keep=plan_models(plan),
            make_room=residency.make_room,
            may_load=residency.load_rule(for_person=for_person),
        )
    except CardClaimedError as exc:
        raise frame_engine.EngineCallError(str(exc), overloaded=False, code='UNAVAILABLE') from exc


async def process_decoded(
    pool: AsyncModelPool,
    original: Photo,
    decoded: DecodeInput,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    derived: wire.DerivedSpec | None = None,
    *,
    deadline_s: float | None = None,
    for_person: bool = False,
) -> tuple[frame_engine.EngineAnswer, DecodeInput]:
    """:func:`process_reloading` for what :func:`decode_input` decided, with the one retry a damaged preview gets:
    when the engine cannot read the JPEG inside a camera RAW (a Leaf ``.MOS`` preview), the same call is sent once
    more with the RAW itself, reason ``preview_unreadable``. The input the answer came from is returned with it."""
    answer = await process_reloading(
        pool, decoded.photo, plan, boxes, derived, deadline_s=deadline_s, for_person=for_person
    )
    if (
        answer.status in UNREADABLE_PICTURE_STATUSES
        and decoded.is_preview
        and is_raw_candidate_file(original)
    ):
        decoded = full_decode(original, PREVIEW_UNREADABLE, decoded.preview_size, decoded.full_size)
        answer = await process_reloading(
            pool, original, plan, boxes, derived, deadline_s=deadline_s, for_person=for_person
        )
    return answer, decoded


#: The engine budget of a request a person waits on (the routes below and the route services that
#: call :func:`run`); a worker's call keeps :func:`run`'s long default.
REQUEST_DEADLINE_S = frame_engine.SYNC_DEADLINE_SECONDS


async def run(
    photo: Photo,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    *,
    pool: AsyncModelPool | None = None,
    deadline_s: float = frame_engine.DEADLINE_SECONDS,
    for_person: bool = False,
) -> Engine:
    """One engine call for ``photo`` (the client's bytes, or a file the engine reads by its key).

    ``deadline_s`` is the caller's whole budget for the call: a worker keeps the long default, a
    route a person waits on passes :data:`~src.clients.frame_engine.SYNC_DEADLINE_SECONDS`. ``for_person``
    lets the call load its models while a job holds the card (:mod:`src.services.models.card_claim`).

    Raises:
        EngineUnavailableError: the engine is down, or busy past its deadline (the app answers
            503 with ``Retry-After``), or a job holds the card.
        EngineControlError: the engine refused to load a model of the plan (the card is full).
        ImageRejectedError: the engine could not decode the picture, or refused its size.
    """
    from src.core.exceptions import EngineUnavailableError  # src.core imports this package

    if pool is None:
        from src.app.resources import get_frame_engine_pool

        pool = get_frame_engine_pool()
    await residency.prepare_for_call(plan_models(plan), for_person=for_person)
    plan = await fit_batches(plan)
    try:
        decoded = await decode_input(photo)
    except RawPreviewError as exc:
        if exc.kind == UNAVAILABLE:
            raise EngineUnavailableError(exc.detail) from exc
        raise ImageRejectedError(exc.kind, exc.detail) from exc
    try:
        answer, _decoded = await process_decoded(
            pool, photo, decoded, plan, boxes, deadline_s=deadline_s, for_person=for_person
        )
    except frame_engine.EngineCallError as exc:
        logger.warning(
            'frame_engine_call_failed', extra={'overloaded': exc.overloaded, 'code': exc.code}
        )
        msg = 'the image engine did not answer' + (' (busy)' if exc.overloaded else '')
        raise EngineUnavailableError(msg, stage_timeout=exc.stage_timeout) from exc
    if answer.status in _BUSY:
        raise EngineUnavailableError(f'the image engine is out of device memory ({answer.status})')
    if answer.status != wire.STATUS_OK:
        raise ImageRejectedError(answer.status)
    width, height = (int(v) for v in answer.outputs[engine_out.SIZE])
    return Engine(answer, width, height)


async def run_for_person(
    photo: Photo, plan: wire.EnginePlan, boxes: np.ndarray | None = None
) -> Engine:
    """A :func:`run` a person waits on: refused (409 ``model_disabled``) before anything loads when a model of
    ``plan`` is turned off. A worker's calls are gated by its job's stages instead."""
    residency.refuse_off(plan_models(plan), await residency.turned_off())
    with queue_class_scope('interactive'):
        return await run(photo, plan, boxes, deadline_s=REQUEST_DEADLINE_S, for_person=True)


# --- the products ------------------------------------------------------------------------------


def _vectors(
    out: dict[str, Any], name: str, target: Target, encoder: CoreEncoder | None = None
) -> np.ndarray:
    """The L2-normalized ``[n, dim]`` vectors of output ``name``, checked against the encoder's width.

    Raises:
        RequestRejectedError: 502 ``encoder_width_mismatch``, the width is not the encoder's.
    """
    raw = np.asarray(out[name], np.float32)
    use = _use(target, encoder)
    dim = raw.shape[-1] if raw.ndim >= 2 else raw.size
    if raw.size and dim != use.width:
        raise width_mismatch(target, int(dim), use.width, use.space)
    return unit_rows(raw.reshape(-1, use.width)) if raw.size else raw.reshape(0, use.width)


def frame_vector(eng: Engine, encoder: CoreEncoder | None = None) -> np.ndarray:
    """The whole-frame vector, L2-normalized, as wide as ``encoder``'s (the core routes' when
    ``None``)."""
    eng.require('embed_frame')
    vector: np.ndarray = _vectors(eng.outputs, engine_out.WHOLE_EMBEDDING, 'frame', encoder)[0]
    return vector


def crop_vectors(eng: Engine) -> np.ndarray:
    """One L2-normalized crop vector per row the engine embedded (a row per box)."""
    eng.require('embed_crops')
    return _vectors(eng.outputs, engine_out.CROP_EMBEDDINGS, 'crop')


def encoder_space(target: Target) -> str:
    """The ``encoder`` field of an answer: the ``space`` of the vectors of ``target``."""
    return _use(target).space


def detection_result(eng: Engine, *, with_crops: bool = False) -> dict[str, Any]:
    """The detections as the old detector client gave them: ``num_dets``, letterbox-pixel ``boxes``,
    ``scores``, ``classes``, ``box_frame``, ``orig_shape`` (height, width), ``scale``, ``padding``
    and the ``normalized_boxes`` (plus ``box_embeddings`` with ``with_crops``)."""
    eng.require('detect')
    out = eng.outputs
    boxes = np.asarray(out[engine_out.DET_BOXES], np.float64).reshape(-1, 4)
    scale, pad_w, pad_h = (float(v) for v in out[engine_out.LETTERBOX])
    shape = (eng.height, eng.width)
    result: dict[str, Any] = {
        'num_dets': int(boxes.shape[0]),
        'boxes': boxes,
        'scores': np.asarray(out[engine_out.DET_SCORES], np.float32).reshape(-1),
        'classes': np.asarray(out[engine_out.DET_CLASSES], np.int32).reshape(-1),
        'box_frame': 'pixels',
        'orig_shape': shape,
        'scale': scale,
        'padding': (pad_w, pad_h),
        'normalized_boxes': inverse_letterbox_coords(
            boxes, shape, scale, (pad_w, pad_h), 'pixels'
        ).astype(np.float32)
        if len(boxes)
        else np.empty((0, 4), np.float32),
    }
    if with_crops:
        result['box_embeddings'] = (
            crop_vectors(eng) if len(boxes) else np.empty((0, _use('crop').width), np.float32)
        )
    return result


def detections(eng: Engine, model_name: str) -> list[dict[str, Any]]:
    """The formatted detections (normalized ``x1 y1 x2 y2``, ``confidence``, ``class``,
    ``class_name``) in the order of the engine's rows."""
    return format_detections(detection_result(eng), model_name=model_name)


def _text(value: Any) -> str:
    return value.decode('utf-8', 'replace') if isinstance(value, bytes) else str(value)


def ocr_result(
    eng: Engine, *, filter_by_score: bool, min_det_score: float, min_rec_score: float
) -> dict[str, Any]:
    """The text lines as the old OCR service gave them (``status`` ``success``; a failed
    recogniser raises: see the module docstring), filtered by the two scores when asked."""
    eng.require('ocr')
    out = eng.outputs
    quads = np.asarray(out[engine_out.OCR_QUADS], np.float32).reshape(-1, 8)
    texts = [_text(t) for t in np.asarray(out[engine_out.OCR_TEXTS]).reshape(-1)]
    det = np.asarray(out[engine_out.OCR_DET_SCORES], np.float32).reshape(-1)
    rec = np.asarray(out[engine_out.OCR_SCORES], np.float32).reshape(-1)
    keep = [
        i
        for i in range(len(texts))
        if not filter_by_score or (det[i] >= min_det_score and rec[i] >= min_rec_score)
    ]
    w, h = eng.width, eng.height
    xs, ys = quads[:, 0::2], quads[:, 1::2]
    bounds = np.stack([xs.min(1) / w, ys.min(1) / h, xs.max(1) / w, ys.max(1) / h], axis=1)
    return {
        'status': 'success',
        'texts': [texts[i] for i in keep],
        'boxes': [quads[i].tolist() for i in keep],
        'boxes_normalized': [bounds[i].tolist() for i in keep],
        'det_scores': [float(det[i]) for i in keep],
        'rec_scores': [float(rec[i]) for i in keep],
        'rec_errors': [None] * len(keep),
        'num_texts': len(keep),
        'image_size': [h, w],
    }


def ocr_failure_result(error: str, kind: Literal['input', 'inference']) -> dict[str, Any]:
    """An OCR result that failed: ``error`` is not "no text found" (``kind`` says whose fault)."""
    return {
        'status': 'error',
        'texts': [],
        'boxes': [],
        'boxes_normalized': [],
        'det_scores': [],
        'rec_scores': [],
        'rec_errors': [],
        'num_texts': 0,
        'image_size': [0, 0],
        'error': error,
        'error_kind': kind,
    }


# --- one function per route family -------------------------------------------------------------


def build_response(
    detections_: list[dict[str, Any]], image_shape: tuple[int, int], model_name: str
) -> dict[str, Any]:
    """The ``/detect`` body: detections, counts, the image's (height, width) and the model."""
    return {
        'detections': detections_,
        'num_detections': len(detections_),
        'status': 'success',
        'image': {'height': image_shape[0], 'width': image_shape[1]},
        'model': {'name': model_name, 'backend': 'frame_engine'},
    }


async def detect(
    data: Photo, model_name: str | None = None, suppression: SuppressionSettings | None = None
) -> dict[str, Any]:
    """``/detect``, ``/detect/batch`` and ``POST /models/{name}/test``: the detector alone, with
    ``suppression`` for its floor, overlap threshold, class rule and row limit (``None``: the model's
    own). The engine applies them; the rows that come back are the answer."""
    model = model_name or ServedModels.YOLO_MODEL
    plan = engine_plan(['detect'], detector=await detector_spec(model, suppression))
    eng = await run_for_person(data, plan)
    return build_response(detections(eng, model), (eng.height, eng.width), model)


async def detect_faces(
    data: Photo,
    confidence: float = FACE_CONFIDENCE,
    *,
    embed: bool = True,
    regions: Sequence[Sequence[float]] = (),
) -> dict[str, Any]:
    """``/faces/*`` and the face searches: faces with landmarks and quality, and (``embed``) one
    ArcFace vector each. With ``regions`` (normalized boxes a person drew) the engine also looks
    inside each box and adds its template face; every face then names its ``region`` (the index
    of the box whose template face it is, ``None`` for a detected face).

    Raises:
        RequestRejectedError: 400, the engine cannot decode the picture.
        UpstreamError: the face branch failed (503, reason ``faces_failed``).
    """
    from src.core.exceptions import RequestRejectedError  # src.core imports this package

    branches: list[Branch] = ['faces', 'face_embed'] if embed else ['faces']
    try:
        plan = engine_plan(branches, face_confidence=confidence, face_regions=regions)
        eng = await run_for_person(data, plan)
    except ImageRejectedError as exc:
        raise RequestRejectedError(400, 'Failed to decode image') from exc
    result = face_result(eng, embedded=embed, regions=len(regions))
    faces = [
        {
            'box': result['face_boxes'][i],
            'landmarks': result['face_landmarks'][i],
            'score': result['face_scores'][i],
            'quality': result['face_quality'][i],
        }
        for i in range(result['num_faces'])
    ]
    if regions:
        for face, region in zip(faces, result['face_regions'], strict=True):
            face['region'] = None if region < 0 else region
    return {
        'status': 'success',
        'num_faces': result['num_faces'],
        'faces': faces,
        'embeddings': result.get('face_embeddings', []),
        'orig_shape': result['orig_shape'],
    }


async def encode_image(data: Photo, *, use_cache: bool = True) -> np.ndarray:
    """``/embed/image``, ``/embed/batch`` and ``/search/image``: the whole-frame vector."""
    import hashlib

    from src.utils.cache import get_image_cache

    cache = get_image_cache()
    key = None
    if use_cache and isinstance(data, bytes):
        key = f'{_use("frame").space}:{hashlib.sha256(data).hexdigest()}'
        cached = cache.get(key)
        if cached is not None:
            return cached
    eng = await run_for_person(data, engine_plan(['embed_frame']))
    vector = frame_vector(eng)
    if key is not None:
        cache.set(key, vector)
    return vector


async def embed_boxes(data: Photo, boxes: Sequence[Sequence[float]]) -> np.ndarray:
    """``/embed/boxes``: one crop vector per normalized box, in order."""
    rows = np.asarray(boxes, np.float64).reshape(-1, 4)
    eng = await run_for_person(data, engine_plan(['embed_crops'], has_boxes=True), rows)
    vectors = crop_vectors(eng)
    if len(vectors) != len(rows):
        raise UpstreamError('frame_engine', 'embed_crops_failed')
    return vectors


async def extract_text(
    data: Photo,
    *,
    filter_by_score: bool = True,
    min_det_score: float = 0.5,
    min_rec_score: float = 0.8,
) -> dict[str, Any]:
    """``/ocr`` and ``/search/ocr``: the text lines. A picture the engine cannot read is an
    ``error`` result of kind ``input`` (the route's 422), a failed text branch one of kind
    ``inference`` (502); an engine that cannot be reached raises (503)."""
    try:
        eng = await run_for_person(data, engine_plan(['ocr']))
        return ocr_result(
            eng,
            filter_by_score=filter_by_score,
            min_det_score=min_det_score,
            min_rec_score=min_rec_score,
        )
    except ImageRejectedError as exc:
        return ocr_failure_result(str(exc), 'input')
    except UpstreamError:
        return ocr_failure_result('OCR inference failed', 'inference')


async def check_plan(route: RouteKey, requested: PlanRequest | None) -> ResolvedPlan:
    """The plan ``route`` runs for ``requested`` (``None``: its default), with its ``if_detected``
    names checked against the default detector: what a route verifies once before it runs images.

    Raises:
        PlanError: the branches are not a plan of ``route``.
        UnknownClassError: a condition names a class the detector does not have.
    """
    resolved = resolve(route, requested, faces_enabled=faces_enabled())
    if resolved.if_detected:
        condition_ids((await default_detector()).model, resolved.if_detected)
    return resolved


@dataclass(frozen=True)
class CoreProducts:
    """What one engine call gave for ``/analyze``: each part is ``None`` when its branch was not in
    the plan, was skipped or failed. ``plan`` is what was asked; ``skipped`` holds the branches whose
    ``if_detected`` condition did not hold (not a failure); ``failed`` maps each failed branch to its
    reason: one failed branch never drops the others."""

    width: int
    height: int
    plan: ResolvedPlan
    detection: dict[str, Any] | None = None
    frame: np.ndarray | None = None
    faces: dict[str, Any] | None = None
    ocr: dict[str, Any] | None = None
    failed: Mapping[str, str] = dataclasses.field(default_factory=dict)
    skipped: frozenset[str] = frozenset()
    engine_ms: float = 0.0


def _attempt[T](failed: dict[str, str], branch: str, make: Callable[[], T]) -> T | None:
    """``make()``, or ``None`` with the reason in ``failed[branch]`` when the engine reported the
    branch failed."""
    try:
        return make()
    except UpstreamError as exc:
        failed[branch] = exc.reason
        return None


def _faces_and_vectors(
    eng: Engine, failed: dict[str, str], *, embed: bool
) -> dict[str, Any] | None:
    """The faces, with their vectors when ``face_embed`` ran: a failed vector branch leaves the
    faces, a failed ``faces`` branch fails both."""
    try:
        return face_result(eng, embedded=embed)
    except UpstreamError as exc:
        if exc.reason == 'face_embed_failed':
            failed['face_embed'] = exc.reason
            return _attempt(failed, 'faces', lambda: face_result(eng, embedded=False))
        failed['faces'] = exc.reason
        if embed:
            failed['face_embed'] = exc.reason
        return None


async def core_products(
    photo: Photo,
    route: RouteKey,
    requested: PlanRequest | None,
    *,
    face_confidence: float = FACE_CONFIDENCE,
    ocr_filter: tuple[float, float] = (0.5, 0.8),
) -> CoreProducts:
    """One engine call for ``/analyze`` (``analyze``, ``analyze_batch``) running exactly the branches of
    ``requested`` (``None``: the route's default), planned by :func:`src.domain.processing_plan.resolve`
    (so a route cannot ask for a branch it may not run) with no branch added.

    Args:
        photo: the client's bytes, or a file the engine reads by its key.
        ocr_filter: ``(min_det_score, min_rec_score)`` the text lines must reach.

    Raises:
        PlanError: the branches are not a plan of ``route``.
        UnknownClassError: a condition names a class the detector does not have.
        RequestRejectedError: 502 when every branch of the plan failed.
        EngineUnavailableError: the engine is down or busy (503).
        ImageRejectedError: the engine cannot decode the picture.
    """
    from src.core.exceptions import RequestRejectedError  # src.core imports this package

    resolved = resolve(route, requested, faces_enabled=faces_enabled())
    runs = resolved.runs
    detector = await default_detector() if runs('detect') else None
    plan = engine_plan(
        resolved.branches,
        detector=detector,
        face_confidence=face_confidence,
        if_detected=condition_ids(detector.model, resolved.if_detected)
        if detector is not None
        else None,
    )
    started = time.perf_counter()
    eng = await run_for_person(photo, plan)
    engine_ms = (time.perf_counter() - started) * 1000
    failed: dict[str, str] = {}
    skipped = {branch for branch in resolved.branches if eng.not_run(branch)}
    if 'faces' in skipped and runs('face_embed'):
        skipped.add('face_embed')

    def ran(branch: Branch) -> bool:
        return runs(branch) and branch not in skipped

    detection = _attempt(failed, 'detect', lambda: detection_result(eng)) if ran('detect') else None
    if ran('embed_crops'):
        if detection is None:
            failed['embed_crops'] = 'detect_failed'
        elif not detection['num_dets']:
            detection['box_embeddings'] = np.empty((0, _use('crop').width), np.float32)
        elif (crops := _attempt(failed, 'embed_crops', lambda: crop_vectors(eng))) is not None:
            detection['box_embeddings'] = crops
    vector = (
        _attempt(failed, 'embed_frame', lambda: frame_vector(eng)) if ran('embed_frame') else None
    )
    faces_out = _faces_and_vectors(eng, failed, embed=ran('face_embed')) if ran('faces') else None
    ocr_out = (
        _attempt(
            failed,
            'ocr',
            lambda: ocr_result(
                eng,
                filter_by_score=True,
                min_det_score=ocr_filter[0],
                min_rec_score=ocr_filter[1],
            ),
        )
        if ran('ocr')
        else None
    )
    if failed and len(failed) + len(skipped) == len(resolved.branches):
        raise RequestRejectedError(
            502, {'error': 'all_branches_failed', 'branches': dict(sorted(failed.items()))}
        )
    return CoreProducts(
        eng.width,
        eng.height,
        resolved,
        detection,
        vector,
        faces_out,
        ocr_out,
        failed,
        frozenset(skipped),
        engine_ms,
    )
