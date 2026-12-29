"""The frame engine as ingest's decoder (#217): decode once on the GPU, derive every input there.

Every photo of a curation ingest goes to the frame engine (``engine/crates/frame_engine/``, the ``frame-engine``
service) by its file's key, with one plan: the engine reads the file, decodes it once (nvJPEG for a baseline JPEG, a CPU decode
inside the engine for every other image), runs the detector on the letterbox, embeds the
whole-frame square and every detection's square with PE, computes the blur sums and encodes the
crop JPEGs; only boxes, vectors, sums and JPEGs come back (:mod:`src.clients.frame_engine`, one
request per image with a plan naming the profile's detector and the PE encoder). The API turns the
detector rows into items with :meth:`WholeImageDetector.decode_primary_row` of the detector that
gave each box and reads every other per-image product from the returned :class:`GpuDecodeFrame`. It
never decodes the photo. The plan carries the main detector and the later ones; every detector keeps all
of its own boxes (:mod:`src.services.curation.ingest_detector_items`).

There is no fallback to API-side decoding: a photo the engine cannot answer ends as a value,
:class:`EngineFailure`, and the ingest maps it to an error kind (:func:`engine_failure_kind`):
``engine_unavailable`` for an engine that is down, not ready or still overloaded after its
deadline, ``decode_failed`` for a file the engine cannot read, ``detector_infer`` for a branch
that errored or a photo the engine refused with its own ``INTERNAL`` / ``INVALID_ARGUMENT`` (a
repeat gives the same answer, so the photo fails at once; gRPC status codes,
https://grpc.io/docs/guides/status-codes/). A service with no engine client, or a main detector whose letterbox fill is not one grey, is
refused (:func:`require_engine_stage`); each photo's route
(:mod:`src.domain.decode_route`) is stored on its images document as ``decode_route``.

The engine's readiness verdict is kept per detector shape per process for ``READY_TTL_S`` seconds
and dropped on the first call that fails after its retries, so a warm worker sees an engine that
died later and one that came back.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients import frame_engine
from src.clients.engine_control import EngineControlError
from src.clients.pe_encoder import (
    PE_CROP_MODEL,
    PE_CROP_SIZE,
    PE_IMAGE_MODEL,
    PE_SIZE,
    _l2_normalize,
)
from src.config.engine_client import queue_class_scope
from src.config.faces import FRAME_ENGINE_FACE_MODELS
from src.config.ingest_profiles import model_class_name
from src.config.project_context import current_project_key
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.decode_route import UNREADABLE_PICTURE_STATUSES
from src.domain.derived_keys import RENDITIONS, rendition_file_name
from src.domain.quality_signals import exposure_shares
from src.domain.raw_formats import PREVIEW_UNREADABLE
from src.domain.suppression import SuppressionSettings
from src.services.curation import raw_preview
from src.services.curation.detector_vocabulary import detector_labels
from src.services.curation.ingest_classify_items import ClassifyOrigin, classify_origin
from src.services.curation.ingest_detector_items import decode_detector_answer
from src.services.curation.ingest_library import (
    LIBRARY_BRANCHES,
    LibraryAnswer,
    is_library,
    library_answer,
)
from src.services.curation.ingest_model_branches import (
    StageSpecs,
    box_branches,
    box_model_items,
    check_stage_specs,
    classify_items,
    cuts_crops,
)
from src.services.curation.ingest_models import (
    ERROR_KIND_DECODE_FAILED,
    ERROR_KIND_DETECTOR_INFER,
    ERROR_KIND_ENGINE_UNAVAILABLE,
    ERROR_KIND_NOT_A_RAW,
    ERROR_KIND_TOO_LARGE,
    ERROR_KIND_UNDECODABLE_PICTURE,
    DetectorError,
)
from src.services.curation.ingest_workspace_faces import WORKSPACE_FACE_BRANCHES, workspace_answer
from src.services.curation.ops_metrics import count_decode_route, count_engine_probe
from src.services.curation.raw_preview import (
    DecodeInput,
    RawPreviewError,
    decode_input,
    is_raw_candidate_file,
)
from src.services.detection.crop_quality import variance_from_sums
from src.services.engine_classify import classify_spec
from src.services.engine_faces import FACE_CONFIDENCE, expression_spec, face_spec
from src.services.engine_inference import (
    crop_spec_of,
    embed_spec_of,
    fit_batches,
    ocr_spec,
    pose_spec,
    process_decoded,
)
from src.services.engine_obb import obb_spec
from src.services.library.people.face_switch import faces_on
from src.services.models import card_claim, model_wait
from src.utils.class_names import normalize_class_name
from src.utils.retry import MODEL_CALL_ERRORS
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from src.config import DetectionProfile
    from src.domain.content_ref import PhotoFile
    from src.services.core_encoder import CoreEncoder
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_box_models import BoxModelOrigin
    from src.services.curation.ingest_recipe import IngestRecipe
    from src.services.curation.item_doc import DetectedItem


logger = get_logger(__name__)

#: Squares per encoder call inside the engine (the PE engine's max batch, as the prep model used).
PE_BATCH = 32
#: The answer when the engine stayed overloaded through the client's deadline: the status the
#: engine gives when its device-memory wait ran out.
OVERLOADED = 'gpu_memory'
#: The call itself failed (engine down, a transport error).
CALL_FAILED = 'call_failed'
#: The engine answered ``ok`` for the photo but a requested branch errored.
BRANCH_FAILED = 'branch_failed'
#: The thumbnail every ingested photo gets at ingest.
GRID_RENDITION = RENDITIONS[0].name
#: The large preview, rendered at ingest only for a project whose choice runs ``previews``.
PREVIEW_RENDITION = RENDITIONS[-1].name
#: The engine could not write the photo's derived files (its status of the same name): a store
#: problem a retry later can get past.
DERIVED_FAILED = wire.STATUS_DERIVED_FAILED
#: The engine decoded the photo but answered no valid ``frame``: the photo's row cannot say which
#: frame its boxes are in, so it is refused (never filled from EXIF).
NO_FRAME = 'no_frame'
#: How long a positive readiness verdict is trusted.
READY_TTL_S = 5.0

#: What a photo the engine refuses for its size says in words: a retry cannot change any of them, so
#: the photo fails alone and the person sees why and what can change. ``huge`` is past the engine's
#: ceiling (2^30 pixels, or a JPEG side over 65,500 pixels); a photo over
#: ``OP_FRAME_ENGINE_MAX_MEGAPIXELS`` but within it is decoded reduced, not refused. ``over_budget``
#: is more than ``OP_FRAME_ENGINE_BUDGET_MIB`` (device) or ``OP_FRAME_ENGINE_HOST_DECODE_MIB``
#: (host) can hold for one photo; ``too_large`` is a file above ``OP_FRAME_ENGINE_MAX_MESSAGE_MIB``.
_SIZE_REFUSALS = {
    'huge': 'it is larger than any photo the engine decodes: over 1,073 megapixels, or a JPEG side '
    'over 65,500 pixels; resize or split it',
    'over_budget': "it needs more memory to decode than the engine's budget holds for one photo; "
    'raise OP_FRAME_ENGINE_BUDGET_MIB or OP_FRAME_ENGINE_HOST_DECODE_MIB',
    'too_large': 'the file is larger than the engine reads (OP_FRAME_ENGINE_MAX_MESSAGE_MIB); '
    'raise it or shrink the file',
}
#: Engine statuses that are the engine's load, not the file: a retry later can succeed.
_TRANSIENT_REASONS = frozenset({OVERLOADED, CALL_FAILED, DERIVED_FAILED})
#: The statuses of :data:`_SIZE_REFUSALS`: a photo the engine will not take for its size, not a damaged one.
_SIZE_REFUSAL_STATUSES = frozenset(_SIZE_REFUSALS)


@dataclass
class GpuDecodeFrame:
    """One photo's products from the engine; per-detection rows are indexed by the item objects
    :func:`run_engine_stage` built (``det_of``)."""

    width: int
    height: int
    whole_embedding: np.ndarray | None
    """The frame vector; ``None`` when the recipe runs no ``embed_frame``."""
    crop_embeddings: np.ndarray | None
    blur_sums: np.ndarray
    exposure_sums: np.ndarray
    """``box_exposure``: ``[pixels, dark, bright]`` in the rows of ``blur_sums``."""
    det_of: dict[int, int] = field(default_factory=dict)
    embedded: np.ndarray | None = None
    """Per detection, whether the engine embedded its crop (a plan with ``embed_classes`` skips
    the other classes); ``crop_embeddings`` has a row per detection either way."""
    frame: int | None = None
    """The EXIF orientation (1 to 8) the engine applied to produce the pixels the boxes are in:
    the ``photos.frame`` of a new photo. ``None`` for an answer about boxes of a stored photo."""
    storage_key: str | None = None
    """The key the engine read the photo by (:class:`~src.domain.content_ref.PhotoFile`): the
    ``photos.storage_key`` of a new photo."""
    full_size: tuple[int, int] | None = None
    """The upright size a full decode of the photo yields, when the engine decoded something smaller: the JPEG
    inside a camera RAW that served as its picture. Boxes and vectors are in the answered ``width`` x ``height``
    (their normalised values hold for both pictures); the photo row stores this size, so zoom, print and export
    ask the RAW for full-resolution pixels (:attr:`photo_size`)."""
    grid_key: str | None = None
    """The grid thumbnail's file name when the engine answered it among ``derived_names``."""
    thumbhash: bytes | None = None
    """The photo's ThumbHash placeholder when the engine answered one; ``None`` when it could not
    make one (the photo is stored without it)."""
    library: LibraryAnswer | None = None
    """The faces and text of a photo of a library project; ``None`` for a workspace project."""

    @property
    def photo_size(self) -> tuple[int, int]:
        """The ``(width, height)`` the photo row stores: the RAW's full size when the engine decoded its preview."""
        return self.full_size or (self.width, self.height)

    def _row(self, item: DetectedItem) -> int:
        return self.det_of[id(item)]

    def full_var(self) -> float | None:
        """The whole frame's Laplacian variance; ``None`` when the plan cut no crops (no ``detect`` and no
        ``pose``: the engine counts no pixel for the frame then, and nothing in the photo needs the number)."""
        n, total, squares = (int(v) for v in self.blur_sums[0])
        return variance_from_sums(n, total, squares) if n > 0 else None

    def box_var(self, item: DetectedItem) -> float | None:
        n, total, squares = (int(v) for v in self.blur_sums[1 + self._row(item)])
        return variance_from_sums(n, total, squares) if n > 0 else None

    def box_exposure(self, item: DetectedItem) -> tuple[float, float] | None:
        """The ``(dark, bright)`` shares of the item's box; ``None`` when the engine counted no pixel in it."""
        pixels, dark, bright = (int(v) for v in self.exposure_sums[1 + self._row(item)])
        return exposure_shares(pixels, dark, bright)

    def crop_embedding(self, item: DetectedItem) -> np.ndarray | None:
        if self.crop_embeddings is None:
            return None
        row = self._row(item)
        if self.embedded is not None and not self.embedded[row]:
            return None
        typed: np.ndarray | None = self.crop_embeddings[row]
        return typed


@dataclass(frozen=True)
class EngineStaged:
    """A photo the engine answered: its products, its items, and the route its pixels took."""

    frame: GpuDecodeFrame
    items: list[DetectedItem]
    decode_route: str
    detector_errors: list[DetectorError] = field(default_factory=list)
    """The later detectors that failed, the others' boxes stand."""
    box_model_items: list[DetectedItem] = field(default_factory=list)
    """The items of the models of a branch of their own, in each answer's order, after the detectors' boxes in the
    engine's crop list; ingest puts them through the detect filter with the detectors' items."""
    box_models: tuple[BoxModelOrigin, ...] = ()
    """The models of a branch of their own that ran on this photo (their items' box origins)."""
    classify: ClassifyOrigin | None = None
    """The classifier that answered this photo's boxes (each item holds its own answer); ``None`` when the plan had
    no ``classify_crops``."""


@dataclass(frozen=True)
class EngineFailure:
    """The engine gave no usable answer for one photo: ``reason`` is :data:`OVERLOADED`,
    :data:`CALL_FAILED`, :data:`BRANCH_FAILED` or a status of
    :data:`src.domain.decode_route.PREP_STATUSES`; ``detail`` says it in words."""

    reason: str
    detail: str
    stage_timeout: str | None = None
    """``stage=engine cause=... attempts=N waited_s=...`` when the caller's budget ended the call."""


#: A camera RAW's refusals by the front, as the ingest error kinds they are. A RAW with no usable picture inside is
#: no refusal: the RAW itself is decoded (:func:`decode_input`).
_RAW_REFUSAL_KINDS = {raw_preview.NOT_A_RAW: ERROR_KIND_NOT_A_RAW}


def _raw_failure(error: RawPreviewError) -> EngineFailure:
    """A RAW that gave no picture as a failure of its photo: a refusal keeps its kind as the reason, a
    front that could not answer is the transient :data:`CALL_FAILED`, a file that cannot be read the
    photo's own decode failure."""
    if error.kind in _RAW_REFUSAL_KINDS:
        return EngineFailure(_RAW_REFUSAL_KINDS[error.kind], error.detail)
    if error.kind == raw_preview.UNAVAILABLE:
        return EngineFailure(CALL_FAILED, error.detail)
    return EngineFailure(ERROR_KIND_DECODE_FAILED, error.detail)


def _undecodable(original: PhotoFile, decoded: DecodeInput, status: str) -> EngineFailure:
    """The engine could not read the picture of a RAW candidate: the RAW's embedded JPEG and then the RAW itself
    (:func:`call_engine` retries once), the RAW decoded in full from the start, or the file itself (a TIFF). Named by
    file, never guessed; the parity harness checks the claim with a second decoder."""
    if decoded.reason == PREVIEW_UNREADABLE:
        what = 'the JPEG inside this RAW, nor the RAW itself'
    elif decoded.is_full_decode:
        what = 'this RAW'
    else:
        what = 'this file'
    return EngineFailure(
        ERROR_KIND_UNDECODABLE_PICTURE,
        f'{original.key}: the engine could not decode {what} ({status})',
    )


def engine_failure_kind(failure: EngineFailure) -> str:
    """The ingest error kind of an engine failure: transient when a retry later can succeed, ``too_large``
    for a photo the engine refuses for its size, ``decode_failed`` for one it cannot read."""
    if failure.reason in _TRANSIENT_REASONS:
        return ERROR_KIND_ENGINE_UNAVAILABLE
    if failure.reason in {*_RAW_REFUSAL_KINDS.values(), ERROR_KIND_UNDECODABLE_PICTURE}:
        return failure.reason
    if failure.reason in _SIZE_REFUSAL_STATUSES:
        return ERROR_KIND_TOO_LARGE
    if failure.reason == BRANCH_FAILED:
        return ERROR_KIND_DETECTOR_INFER
    return ERROR_KIND_DECODE_FAILED


#: What a readiness probe can raise besides the model client errors: a pool not initialized.
_PROBE_ERRORS: tuple[type[Exception], ...] = (*MODEL_CALL_ERRORS, RuntimeError)
#: How long an ingest request waits for the engine to load its models before it answers 503 with ``Retry-After``
#: (``engine_unavailable``): a small model loads in a second or two and needs no resend, but one queued behind others
#: takes longer than the 60 s after which a client gives up. A job that meets the refusal waits for the load itself
#: (``src.services.models.model_wait``).
MODEL_LOAD_WAIT_S = frame_engine.SYNC_DEADLINE_SECONDS
NOT_READY = 'the image engine is not ready; retry later'
_READY: dict[tuple[tuple[str, int, int], ...], float] = {}


class LaterDetectorFillError(ValueError):
    """A later detector's letterbox fill is not one grey: the engine fills its canvas with one
    value, and there is no host stage to fall back to."""


def _workspace_only(what: str) -> None:
    """A library's encoder spec needs the library's encoder: never the workspace PE by default."""
    if is_library():
        msg = f'the {what} of a library needs its encoder (encoder_choice.project_encoder())'
        raise ValueError(msg)


def embed_spec(encoder: CoreEncoder | None) -> wire.EmbedSpec:
    """The frame encoder of the bound project: ``encoder`` is a library's
    (:func:`~src.services.library.encoder_choice.project_encoder`); ``None`` is a workspace's, PE at
    its own 336 input, the centre square of the photo.

    Raises:
        ValueError: ``None`` for a library (fail closed: never the workspace encoder for one).
    """
    if encoder is not None:
        return embed_spec_of(encoder.frame)
    _workspace_only('frame encoder')
    return wire.EmbedSpec(model=PE_IMAGE_MODEL, size=PE_SIZE)


def crop_embed_spec(encoder: CoreEncoder | None) -> wire.CropEmbedSpec:
    """The crop encoder of the bound project: ``encoder`` is a library's; ``None`` is a workspace's,
    a model of its own (:data:`~src.clients.pe_encoder.PE_CROP_MODEL`) at its own input size, each box
    letterboxed whole. The crop vector space is its space, not the frame's.

    Raises:
        ValueError: ``None`` for a library.
    """
    if encoder is not None:
        return crop_spec_of(encoder.crop)
    _workspace_only('crop encoder')
    return wire.CropEmbedSpec(model=PE_CROP_MODEL, size=PE_CROP_SIZE, batch=PE_BATCH)


def detector_spec(service: CurationIngestService) -> wire.DetectorSpec | None:
    """The profile's detector as the engine runs it; ``None`` when the letterbox fill is not one
    grey (the engine fills the canvas with one value)."""
    p = service.profile
    if len(set(p.letterbox_fill)) != 1:
        return None
    return wire.DetectorSpec(
        p.detector_model,
        p.input_size,
        p.letterbox_fill[0],
        service.suppression.get(p.detector_model, SuppressionSettings()),
    )


def later_detector_specs(
    service: CurationIngestService, *, embed_crops: bool
) -> tuple[wire.ExtraDetectorSpec, ...]:
    """The detectors after the main one as the engine runs them, one per later profile. With
    ``embed_crops`` each carries its own class ids that get a crop vector (by class name).

    Raises:
        LaterDetectorFillError: a later profile's letterbox fill is not one grey.
    """
    specs = []
    for profile in service.later_profiles:
        if len(set(profile.letterbox_fill)) != 1:
            raise LaterDetectorFillError(
                f'the later detector {profile.detector_model!r} has the letterbox fill '
                f'{profile.letterbox_fill}; the engine fills its canvas with one gray'
            )
        specs.append(
            wire.ExtraDetectorSpec(
                model=profile.detector_model,
                input_size=profile.input_size,
                letterbox_fill=profile.letterbox_fill[0],
                suppression=service.suppression.get(profile.detector_model, SuppressionSettings()),
                embed_classes=_embed_class_ids(service, profile) if embed_crops else None,
            )
        )
    return tuple(specs)


def require_engine_stage(service: CurationIngestService) -> None:
    """Refuse unless the service has an engine client and the main detector's letterbox fill is
    one grey: the engine stage is the only stage there is.

    Raises:
        EngineUnavailableError: no engine client, or a letterbox fill that is not one grey (the
            request answers 503 ``engine_unavailable`` with ``Retry-After``).
    """
    if service.frame_engine is None:
        msg = 'the image engine is not configured'
        raise EngineUnavailableError(msg)
    if detector_spec(service) is None:
        logger.warning('ingest_engine_fill_not_uniform', fill=service.profile.letterbox_fill)
        msg = f'the main detector has the letterbox fill {service.profile.letterbox_fill}; the engine fills its canvas with one gray'
        raise EngineUnavailableError(msg)


async def engine_ready(service: CurationIngestService) -> bool:
    """:func:`require_ready_engine` as a yes or no."""
    try:
        await require_ready_engine(service)
    except EngineUnavailableError:
        return False
    return True


async def require_ready_engine(service: CurationIngestService) -> None:
    """Refuse unless the engine can take photos now: it is ready and the detector and PE encoder (for a
    library with faces on, also the two face models) are loaded in the frame engine (explicit model control:
    they are loaded here when they are not), so a model that is still loading after
    :data:`MODEL_LOAD_WAIT_S` refuses the batch (503 with ``Retry-After``; the engine goes on loading
    it) and is never stored as a failed face row. A ready
    verdict is kept per detector shape per process for :data:`READY_TTL_S` seconds; a failed probe
    is not kept, and a failed engine call drops the verdicts (:func:`call_engine`).

    Raises:
        EngineUnavailableError: it cannot; ``load_failure`` is set when a model did not load, which is not a
            model that is still loading.
    """
    det = detector_spec(service)
    if det is None or service.frame_engine is None:
        raise EngineUnavailableError(NOT_READY)
    specs: tuple[wire.DetectorSpec | wire.ExtraDetectorSpec, ...] = (
        det,
        *later_detector_specs(service, embed_crops=False),
    )
    key = tuple((spec.model, spec.input_size, spec.letterbox_fill) for spec in specs)
    face_models = (
        sorted(FRAME_ENGINE_FACE_MODELS)
        if is_library() and faces_on(service.recipe.library_values)
        else []
    )
    key += tuple((model, 0, 0) for model in face_models)
    verdict = _READY.get(key)
    if verdict is not None and time.monotonic() - verdict < READY_TTL_S:
        return
    readiness = await frame_engine.probe_ready(service.frame_engine)
    count_engine_probe(readiness.outcome)
    if readiness.outcome == frame_engine.PROBE_NOT_READY:
        logger.warning('ingest_engine_not_ready')
    elif readiness.outcome == frame_engine.PROBE_UNDELIVERED:
        logger.warning(
            'ingest_engine_probe_undelivered',
            attempts=readiness.attempts,
            code=readiness.code,
            error=readiness.error,
        )
    elif readiness.outcome == frame_engine.PROBE_RECOVERED:
        logger.info('ingest_engine_probe_recovered', attempts=readiness.attempts)
    if not readiness.ready:
        _READY.pop(key, None)
        raise EngineUnavailableError(NOT_READY)
    try:
        wanted = [*(model for model, _size, _fill in key), *service.recipe.models]
        missing = [m for m in wanted if not await service.model_pool.is_model_ready(m)]
        if missing:
            async with asyncio.timeout(MODEL_LOAD_WAIT_S):
                await service.load_models(missing, keep=wanted)
    except TimeoutError as exc:
        logger.warning('ingest_models_still_loading', missing=missing, waited_s=MODEL_LOAD_WAIT_S)
        _READY.pop(key, None)
        raise EngineUnavailableError(NOT_READY) from exc
    except _PROBE_ERRORS as exc:
        logger.warning('ingest_engine_unavailable', error=str(exc))
        _READY.pop(key, None)
        failure = exc.load_failure if isinstance(exc, EngineControlError) else None
        raise EngineUnavailableError(
            NOT_READY if failure is None else failure.sentence(), load_failure=failure
        ) from exc
    _READY[key] = time.monotonic()


def _call_failure(exc: frame_engine.EngineCallError, caller: str) -> EngineFailure:
    """Why one engine call gave no answer, logged once; a refused photo keeps the engine marked
    ready, any other failure makes the next batch ask the engine again."""
    if not exc.refused:  # a refused photo says nothing of the engine's health
        _READY.clear()
    logger.warning(
        'frame_engine_call_failed',
        caller=caller,
        overloaded=exc.overloaded,
        code=exc.code,
        attempts=exc.attempts,
        error=str(exc),
    )
    if exc.refused:
        return EngineFailure(BRANCH_FAILED, str(exc))
    reason = OVERLOADED if exc.overloaded else CALL_FAILED
    if (stage_timeout := exc.stage_timeout) is None:
        return EngineFailure(reason, str(exc))
    return EngineFailure(
        reason, f'the image engine did not answer in time: {stage_timeout}', stage_timeout
    )


@dataclass(frozen=True)
class EngineCall:
    """One :func:`call_engine_decoded`: the answer or why not, and what the engine was given."""

    outcome: frame_engine.EngineAnswer | EngineFailure
    decoded: DecodeInput | None
    """What :func:`decode_input` decided for the photo; ``None`` when it refused the photo."""


async def call_engine_decoded(
    pool: Any,
    photo: bytes | PhotoFile,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    *,
    caller: str,
    derived: wire.DerivedSpec | None = None,
    tolerate: frozenset[str] = frozenset(),
    deadline_s: float | None = None,
) -> EngineCall:
    """:func:`call_engine`, and with the answer what the engine was given: a caller that stores the photo needs
    the RAW's full size (:attr:`DecodeInput.full_size`), which the preview's own answer does not hold."""
    original = photo
    try:
        decoded = await decode_input(original, derived)
    except RawPreviewError as exc:
        return EngineCall(_raw_failure(exc), None)
    try:
        plan = await fit_batches(plan)
    except (
        UpstreamError
    ) as exc:  # sending a batch the frame engine may refuse would lose the photo's vectors
        logger.warning('model_batch_limit_unreadable', caller=caller, error=str(exc))
        return EngineCall(EngineFailure(CALL_FAILED, str(exc)), decoded)
    try:
        answer, decoded = await process_decoded(
            pool, original, decoded, plan, boxes, derived, deadline_s=deadline_s
        )
    except frame_engine.EngineCallError as exc:
        return EngineCall(_call_failure(exc, caller), decoded)
    if answer.status != wire.STATUS_OK:
        if answer.status in UNREADABLE_PICTURE_STATUSES and is_raw_candidate_file(original):
            return EngineCall(_undecodable(original, decoded, answer.status), decoded)
        why = _SIZE_REFUSALS.get(answer.status)
        detail = f'the engine could not read the image: {answer.status}'
        failure = EngineFailure(answer.status, f'{detail} ({why})' if why else detail)
        return EngineCall(failure, decoded)
    if any(state != 'ok' and name not in tolerate for name, (state, _) in answer.branches.items()):
        logger.warning('frame_engine_branch_failed', caller=caller, branches=answer.branches)
        failure = EngineFailure(BRANCH_FAILED, f'an engine branch failed: {answer.branches}')
        return EngineCall(failure, decoded)
    return EngineCall(answer, decoded)


async def call_engine(
    pool: Any,
    photo: bytes | PhotoFile,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    *,
    caller: str,
    derived: wire.DerivedSpec | None = None,
    tolerate: frozenset[str] = frozenset(),
    deadline_s: float | None = None,
) -> frame_engine.EngineAnswer | EngineFailure:
    """One frame-engine request for ``photo`` (encoded bytes, or a file the engine reads by its
    key): the answer when the image was decoded and every branch ran, else why not. With
    ``derived`` the engine also writes that photo's crops and thumbnails to the store, and
    :func:`decode_input` reads its cuts to decide whether a camera RAW's embedded JPEG holds the pixels
    they need. A branch named in ``tolerate`` may fail: the caller reads its state from the answer.
    ``deadline_s`` is the caller's whole budget for the engine (:func:`frame_engine.process`); a worker leaves it."""
    called = await call_engine_decoded(
        pool,
        photo,
        plan,
        boxes,
        caller=caller,
        derived=derived,
        tolerate=tolerate,
        deadline_s=deadline_s,
    )
    return called.outcome


async def call_frame_engine(
    pool: Any,
    photo: bytes | PhotoFile,
    plan: wire.EnginePlan,
    boxes: np.ndarray | None = None,
    *,
    caller: str,
) -> frame_engine.EngineAnswer | str:
    """:func:`call_engine` for the callers that skip the photo on a failure (the region embed
    stage): the answer, else the reason as a string."""
    out = await call_engine(pool, photo, plan, boxes, caller=caller)
    if isinstance(out, EngineFailure):
        return CALL_FAILED if out.reason == BRANCH_FAILED else out.reason
    return out


def _embed_class_ids(
    service: CurationIngestService, profile: DetectionProfile
) -> frozenset[int] | None:
    """The class ids of ``profile``'s detector whose crops can be embedded at all: the labels that pass the detect
    filter's class lists and, for the embedding mode ``selected``, its class list (class identity by NAME;
    the ids are only the engine's addressing). ``None`` when no list restricts the classes, or the
    detector has no label names to match them with."""
    policy = service.policy
    keep: set[str] | None = None
    for names in (
        policy.detect.classes,
        policy.embedding.classes if policy.embedding.mode == 'selected' else None,
    ):
        if names:
            wanted = {normalize_class_name(n) for n in names}
            keep = wanted if keep is None else keep & wanted
    drop = {normalize_class_name(n) for n in policy.detect.exclude_classes}
    if keep is None and not drop:
        return None
    labels = detector_labels(profile)
    if not labels:
        return None
    ids = set()
    for class_id in range(max(label.class_id for label in labels) + 1):
        slug = normalize_class_name(model_class_name(profile, class_id) or str(class_id))
        if (keep is None or slug in keep) and slug not in drop:
            ids.add(class_id)
    return frozenset(ids)


async def _stage_specs(recipe: IngestRecipe) -> StageSpecs:
    """The specs of the stages ``recipe`` runs, each model loaded first.

    Raises:
        UpstreamError: a model is not served now.
    """
    may_load = card_claim.may_load
    return StageSpecs(
        await pose_spec(may_load=may_load) if recipe.runs('pose') else None,
        await obb_spec(may_load=may_load) if recipe.runs('obb') else None,
        await classify_spec(may_load=may_load) if recipe.runs('classify_crops') else None,
    )


def ingest_engine_plan(
    service: CurationIngestService,
    *,
    library: bool = False,
    pose: wire.PoseSpec | None = None,
    obb: wire.ObbSpec | None = None,
    classify: wire.CropClassifySpec | None = None,
) -> wire.EnginePlan:
    """The one plan every photo of an ingest carries: exactly the branches the recipe's processing
    choice runs. The crop vectors are also left out when no class can be embedded (the policy's
    class lists). A workspace that runs ``face_traits`` adds ``faces`` and ``expressions`` (no ``face_embed``). A ``library`` adds the faces with their vectors (unless faces are off) and, when the choice runs
    ``expressions``, the blink and smile scores of those faces, the whole-photo text, each with the spec the public routes run it at, and the ``signals`` branch (the
    photo's sharpness and exposure; an engine built before the branch refuses the plan:
    ``unknown_branch``). The branch list may be empty: the photo is then stored with its thumbnail and
    metadata only, and no detector is needed. ``pose`` is the spec of the pose model
    (:func:`~src.services.engine_inference.pose_spec`), required exactly when the choice runs ``pose``: its people
    come after the detector's boxes in the engine's crop list (alone in it when the choice runs no ``detect``), so they
    get their crops and vectors in the same decode. ``obb`` is the rotated-box model's spec
    (:func:`~src.services.engine_obb.obb_spec`), required exactly when the choice runs ``obb``: the upright bounds of
    its boxes come last in that crop list. ``classify`` is the classifier's spec
    (:func:`~src.services.engine_classify.classify_spec`), required exactly when the choice runs ``classify``: it
    answers every box of that crop list.

    Raises:
        ValueError: the choice runs ``pose``, ``obb`` or ``classify`` and no spec was given, or a spec was given and
            it does not."""
    recipe = service.recipe
    check_stage_specs(recipe, StageSpecs(pose, obb, classify))
    branches: list[wire.EngineBranch] = []
    detect = recipe.runs('detect')
    det = detector_spec(service) if detect else None
    if detect:
        if det is None:
            raise RuntimeError(
                'the engine plan needs a one-grey letterbox fill (engine_stage_applies)'
            )
        branches.append('detect')
    branches += box_branches(recipe)
    if recipe.runs('embed_frame'):
        branches.append('embed_frame')
    embed_classes = None
    crop_embed = None
    crops = cuts_crops(recipe)
    if crops and recipe.runs('embed_crops'):
        branches.append('embed_crops')
        crop_embed = recipe.crop_embed
        embed_classes = _embed_class_ids(service, service.profile) if detect else None
    if classify is not None:
        branches.append('classify_crops')
    faces = ocr = expressions = None
    if recipe.runs_face_traits():
        # a workspace's faces answer its filters: where they are and how eyes and smiles read, never an identity vector
        branches += ['faces', 'expressions']
        faces = face_spec(FACE_CONFIDENCE)
        expressions = expression_spec()
    if library:
        if recipe.runs_faces():
            branches += ['faces', 'face_embed']
            faces = face_spec(FACE_CONFIDENCE)
            if recipe.runs('expressions'):
                branches.append('expressions')
                expressions = expression_spec()
        if recipe.runs_text():
            branches.append('ocr')
            ocr = ocr_spec()
        if recipe.runs('signals'):
            branches.append('signals')
    return wire.EnginePlan(
        branches=tuple(branches),
        detector=det,
        embed=recipe.embed if 'embed_frame' in branches else None,
        crop_embed=crop_embed,
        embed_classes=embed_classes,
        crops='inline' if crops else 'none',
        faces=faces,
        expressions=expressions,
        ocr=ocr,
        pose=pose,
        obb=obb,
        crop_classify=classify,
        more_detectors=later_detector_specs(service, embed_crops=crop_embed is not None)
        if detect
        else (),
    )


def crop_rows(out: dict[str, Any], n: int) -> tuple[np.ndarray, np.ndarray | None]:
    """The normalized crop vectors with one row per detection, and which rows the engine embedded.
    The engine answers only the picked rows (``crop_embedded`` marks them); the others are zero
    rows no reader may use. The width is the crop encoder's own (the answer says it)."""
    vectors = np.asarray(out[engine_out.CROP_EMBEDDINGS], np.float32)
    dim = vectors.shape[-1] if vectors.ndim == 2 else 0
    picked = _l2_normalize(vectors.reshape(-1, dim)) if dim else vectors.reshape(0, 0)
    mask = out.get(engine_out.CROP_EMBEDDED)
    if mask is None:
        return picked, None
    flags = np.asarray(mask, np.bool_).reshape(-1)
    rows = np.zeros((n, dim), np.float32)
    rows[flags] = picked
    return rows, flags


def ingest_derived_spec(image_id: str, *, previews: bool, crops: bool) -> wire.DerivedSpec:
    """The derived files an ingest has the engine write for one photo: the grid thumbnail, the large
    preview when the choice runs ``previews`` (else it is rendered on first view), and the plain crop
    of every detected object when ``detect`` runs."""
    return wire.DerivedSpec(
        project_key=current_project_key(),
        image_id=image_id,
        crops=crops,
        renditions=(GRID_RENDITION, PREVIEW_RENDITION) if previews else (GRID_RENDITION,),
    )


async def run_engine_stage(
    service: CurationIngestService,
    photo: PhotoFile,
    image_id: str,
    *,
    deadline_s: float | None = None,
) -> EngineStaged | EngineFailure:
    """The engine's products and the detected items for one photo, which the engine reads by its
    key, or why it has none. The engine writes the photo's crops and grid thumbnail to the store
    (``image_id`` names them). ``deadline_s`` is the request's budget for the engine call."""
    library = is_library()
    try:
        specs = await _stage_specs(service.recipe)
    except UpstreamError as exc:  # the model is not served now: a later try can find it
        return EngineFailure(CALL_FAILED, str(exc))
    with queue_class_scope('bulk'):  # an ingest call, in the API too
        called = await call_engine_decoded(
            service.frame_engine,
            photo,
            ingest_engine_plan(
                service, library=library, pose=specs.pose, obb=specs.obb, classify=specs.classify
            ),
            caller='ingest',
            derived=ingest_derived_spec(
                image_id,
                previews=service.recipe.stage('previews'),
                crops=cuts_crops(service.recipe),
            ),
            tolerate=LIBRARY_BRANCHES
            if library
            else WORKSPACE_FACE_BRANCHES
            if service.recipe.runs_face_traits()
            else frozenset(),
            deadline_s=deadline_s,
        )
    answer = called.outcome
    if isinstance(answer, EngineFailure):
        return answer
    # only a preview is smaller than the photo: a RAW decoded in full answers its own size
    decoded = called.decoded
    preview_full_size = decoded.full_size if decoded is not None and decoded.is_preview else None
    if (library or service.recipe.runs_face_traits()) and (
        outage := await face_outage(answer)
    ) is not None:
        return outage
    plan_has_crops = engine_out.CROP_EMBEDDINGS in answer.outputs
    out = answer.outputs
    width, height = (int(v) for v in out[engine_out.SIZE])
    frame_code = answered_frame(out)
    if frame_code is None:
        return EngineFailure(NO_FRAME, 'the engine answered no orientation frame (1 to 8)')
    detect = 'detect' in answer.branches
    cut_crops = cuts_crops(service.recipe)
    detectors = (service.detector, *service.later_detectors)
    items, errors = decode_detector_answer(out, detectors) if detect else ([], [])
    n_boxes = out[engine_out.DET_BOXES].reshape(-1, 4).shape[0] if detect else 0
    try:
        own, origins = box_model_items(out, specs, width, height, det_source=len(detectors))
        classify_items(out, specs.classify, [*items, *own], n_boxes + len(own))
    except ValueError as exc:
        return EngineFailure(BRANCH_FAILED, str(exc))
    n = n_boxes + len(own)
    whole = out.get(engine_out.WHOLE_EMBEDDING)
    crops, embedded = crop_rows(out, n) if plan_has_crops and n else (None, None)
    frame = GpuDecodeFrame(
        width=width,
        height=height,
        whole_embedding=None if whole is None else _l2_normalize(whole.astype(np.float32)),
        crop_embeddings=crops,
        blur_sums=out[engine_out.BLUR_SUMS].reshape(-1, 3)
        if cut_crops
        else np.zeros((1 + n, 3), np.int64),
        exposure_sums=out[engine_out.BOX_EXPOSURE].reshape(-1, 3)
        if cut_crops
        else np.zeros((1 + n, 3), np.int64),
        det_of={id(item): i for i, item in enumerate([*items, *own])},
        embedded=embedded,
        frame=frame_code,
        storage_key=photo.key,
        full_size=preview_full_size,
        grid_key=_grid_name(out),
        thumbhash=_thumbhash(out),
        library=library_answer(
            answer,
            width,
            height,
            faces_on=service.recipe.runs_faces(),
            text_on=service.recipe.runs_text(),
            faces_pending=service.recipe.defers_faces(),
            text_pending=service.recipe.defers_text(),
            signals_on=service.recipe.runs('signals'),
            expressions_on=service.recipe.runs('expressions'),
        )
        if library
        else workspace_answer(answer, width, height)
        if service.recipe.runs_face_traits()
        else None,
    )
    return EngineStaged(
        frame,
        items,
        answer.decode_route,
        errors,
        own,
        origins,
        classify_origin(specs.classify) if specs.classify is not None else None,
    )


async def face_outage(answer: frame_engine.EngineAnswer) -> EngineFailure | None:
    """A failed face branch while the models are still loading (or the frame engine is unreachable) is an
    outage, not a verdict on the photo: the photo is refused as ``engine_unavailable`` and
    retried, so no ``failed`` face row is stored for it. A failed branch on a ready server stays
    the branch's own failure."""
    if not any(answer.branches.get(b, ('ok', ''))[0] != 'ok' for b in ('faces', 'face_embed')):
        return None
    state = await model_wait.read_models_state()
    if state.all_ready:
        return None
    return EngineFailure(CALL_FAILED, state.summary())


def _grid_name(out: dict[str, Any]) -> str | None:
    """The grid thumbnail's name when the engine says it wrote it."""
    name = rendition_file_name(GRID_RENDITION)
    written = {bytes(n).decode() for n in out.get(engine_out.DERIVED_NAMES, [])}
    return name if name in written else None


def _thumbhash(out: dict[str, Any]) -> bytes | None:
    """The placeholder's bytes when the engine answered one."""
    items = out.get(engine_out.THUMBHASH)
    return bytes(items[0]) if items is not None and len(items) else None


def answered_frame(out: dict[str, Any]) -> int | None:
    """The answer's ``frame`` when it is one value from 1 to 8, else ``None``."""
    value = out.get(engine_out.FRAME)
    if value is None or np.asarray(value).size != 1:
        return None
    code = int(np.asarray(value).reshape(-1)[0])
    return code if 1 <= code <= 8 else None


def count_route(route: str) -> None:
    count_decode_route(route, 'ingest')
