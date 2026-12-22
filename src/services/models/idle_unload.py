"""Idle unload: free the GPU memory of a base model nobody has called for a while.

Under ``OP_MODEL_ON_DEMAND=true`` a model Triton did not preload loads when a client is about to call
it (``src/clients/model_residency.py``), so a footprint with a small card can keep fewer models resident.
This is the other half, the one Immich's ``MACHINE_LEARNING_MODEL_TTL`` is for the model server: a model
that has been idle for ``OP_MODEL_IDLE_UNLOAD_S`` is unloaded through the model control API of the server that serves it
(Triton ``POST /v2/repository/models/<name>/unload``, "Model Management" in Triton's user guide; the frame engine's
``RepositoryModelUnload`` for a native family, ``src/clients/model_server.py``), and the next
call loads it again.

**It acts only on an explicit allow-list** (:data:`BASE_MODELS`, the models the installer exports), never on
"every model that is READY and not preloaded". A promoted project model and a region-detector model that a
person trained are not on it, so they are never unloaded here, whatever their state; the models of
``OP_MODEL_PRELOAD`` are never unloaded either.

**Idle has two clocks.** Triton's statistics extension reports ``last_inference`` per model, but a model that
was loaded and never called reports none. So a "loaded since" marker is kept: the first pass that sees an
allow-list model READY records the time and the model's ``inference_count``, and the idle time of a model is
``now - max(last_inference, loaded_since)``. A model is unloaded only when that is past the limit and its
``inference_count`` is the one the previous pass recorded (the quiet check: a model that served a call since
the last pass is kept). The marker is rewritten only when an entry is new, removed or its count changed.

The Triton client and the marker store are injected, so the pass is a function of what they answer. An
unload that fails is not hidden: the pass finishes the other models, keeps the marker of the one that failed
and raises :class:`IdleUnloadError` with every failure.

**Claim actions (the home GPU sequencer).** On ``tiny`` and ``small`` a GPU job (train, probe, bake-off, render)
shares the one card with Triton, so while a claim runs :func:`serve_claims` takes every allow-list model off it,
the preloaded ones too, except what the claim needs (the models of a promoted project are not on the list and are
never touched). When the claims end it loads the preload list again; a model that was not preloaded comes back on
the next call, as after an idle unload. The caller (``src/services/periodic/home_sequencer.py``) holds the
queues, records the confirmation and takes the advisory lock; this module only talks to Triton.

**Make room.** When the card refuses a load, :func:`make_room` unloads the least recently used model that has
been idle for :data:`EVICT_IDLE_FLOOR_S` by the engine's own ``last_inference`` (the last answered call, or the
load when none was answered since). It reads the engine and nothing else: no marker, no database, no lock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from src.config.faces import (
    FRAME_ENGINE_FACE_BLENDSHAPES,
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_LANDMARKER,
    FRAME_ENGINE_FACE_RECOGNISER,
)
from src.config.settings import TritonModelConfig
from src.core.logging import get_logger
from src.core.metrics import OP_MODEL_EVICTIONS_TOTAL


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

logger = get_logger(__name__)

#: A model used, or loaded, less than this long ago is never unloaded to make room, so two callers cannot
#: take each other's fresh load off the card.
EVICT_IDLE_FLOOR_S = 30.0

#: The base models of ``scripts/lib/model_groups.sh`` (groups yolo, mobileclip, faces, ocr, pe, pose and the two
#: plate groups, ``plate_detector`` and ``plate_text``). A test keeps the two lists equal, less the models a frame-engine
#: service loads itself (``model_setup_service_loaded_models``: the video detector, which the service loads once, at its start). The plate
#: detector is a region detector too: a model that an active region profile names is not unloaded
#: (``run_pass(protected=...)``).
BASE_MODELS: frozenset[str] = frozenset(
    {
        'plate_detector',
        'plate_reader',
        TritonModelConfig.POSE_MODEL,
        'yolov11_small_trt_end2end',
        TritonModelConfig.CLIP_IMAGE_MODEL,
        TritonModelConfig.CLIP_TEXT_MODEL,
        TritonModelConfig.FACE_DETECT_MODEL,
        TritonModelConfig.ARCFACE_MODEL,
        FRAME_ENGINE_FACE_DETECTOR,
        FRAME_ENGINE_FACE_RECOGNISER,
        FRAME_ENGINE_FACE_LANDMARKER,
        FRAME_ENGINE_FACE_BLENDSHAPES,
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
        TritonModelConfig.PE_IMAGE_MODEL,
        TritonModelConfig.PE_CROP_MODEL,
        TritonModelConfig.PE_TEXT_MODEL,
    }
)


class IdleUnloadError(RuntimeError):
    """One or more unloads failed; ``failures`` maps each model to the server's answer."""

    def __init__(self, failures: Mapping[str, str]) -> None:
        self.failures = dict(failures)
        super().__init__(
            'idle unload failed for ' + '; '.join(f'{m}: {why}' for m, why in self.failures.items())
        )


class ModelUnloadError(RuntimeError):
    """The model server refused or failed one unload."""


class ModelLoadError(RuntimeError):
    """The model server refused or failed one load."""


class ClaimActionError(RuntimeError):
    """One or more unloads or loads of a claim pass failed; ``failures`` maps each model to the answer."""

    def __init__(self, failures: Mapping[str, str]) -> None:
        self.failures = dict(failures)
        super().__init__(
            'claim pass failed for ' + '; '.join(f'{m}: {why}' for m, why in self.failures.items())
        )


@dataclass(frozen=True)
class ModelUse:
    """What Triton's statistics say of one model: the count of successful inferences and the time of the
    last one in milliseconds since the epoch (0 for a model that never served one)."""

    inference_count: int
    last_inference_ms: int


@dataclass(frozen=True)
class Marker:
    """One READY allow-list model: when a pass first saw it and the ``inference_count`` of the last pass."""

    since: float
    count: int

    def to_json(self) -> dict[str, float | int]:
        return {'since': self.since, 'count': self.count}


def markers_from_json(raw: Any) -> dict[str, Marker]:
    """The markers of the stored document (``deployment_settings('triton_model_residency')``); an entry that
    does not parse is dropped, so the model starts a new idle period (a wrong marker could only unload a model
    early, never keep one for ever)."""
    markers: dict[str, Marker] = {}
    for name, entry in raw.items() if isinstance(raw, dict) else ():
        try:
            markers[str(name)] = Marker(float(entry['since']), int(entry['count']))
        except (KeyError, TypeError, ValueError):
            continue
    return markers


def use_from_statistics(payload: Mapping[str, Any]) -> ModelUse:
    """The use of a model from the statistics extension's answer (``model_stats``: one entry per version;
    ``last_inference`` and ``inference_count`` are unsigned 64-bit, which JSON may carry as strings)."""
    count = 0
    last = 0
    for entry in payload.get('model_stats') or ():
        count += int(entry.get('inference_count') or 0)
        last = max(last, int(entry.get('last_inference') or 0))
    return ModelUse(count, last)


class ResidencyTriton(Protocol):
    async def ready_models(self) -> frozenset[str]:
        """The names with a READY version, from the repository index."""
        ...

    async def model_use(self, name: str) -> ModelUse: ...

    async def unload(self, name: str) -> None:
        """Raises :class:`ModelUnloadError` when the server does not unload the model."""
        ...


class MarkerStore(Protocol):
    async def read(self) -> dict[str, Marker]: ...

    async def write(self, markers: dict[str, Marker]) -> None: ...


@dataclass
class PassReport:
    unloaded: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[str]]:
        return {'unloaded': self.unloaded, 'kept': self.kept}


async def run_pass(
    triton: ResidencyTriton,
    store: MarkerStore,
    *,
    preloaded: Collection[str],
    idle_s: float,
    now: float,
    allow: Collection[str] = BASE_MODELS,
    protected: Collection[str] = (),
) -> PassReport:
    """One idle-unload pass: unload the allow-list models that are READY, not preloaded, not protected, idle
    past ``idle_s`` and quiet since the last pass. ``protected`` is what an active region profile names.

    Raises:
        IdleUnloadError: an unload failed (the others were done and the markers are stored).
        UpstreamError: Triton cannot be asked; nothing was unloaded and nothing stored.
    """
    held = set(preloaded) | set(protected)
    candidates = sorted((await triton.ready_models() & set(allow)) - held)
    marks = await store.read()
    fresh: dict[str, Marker] = {}
    report = PassReport()
    failures: dict[str, str] = {}
    for name in candidates:
        use = await triton.model_use(name)
        mark = marks.get(name)
        if mark is None:
            fresh[name] = Marker(now, use.inference_count)
        elif use.inference_count != mark.count:
            fresh[name] = Marker(mark.since, use.inference_count)
        elif now - max(use.last_inference_ms / 1000.0, mark.since) < idle_s:
            fresh[name] = mark
        else:
            try:
                await triton.unload(name)
            except ModelUnloadError as exc:
                failures[name] = str(exc)
                fresh[name] = mark
                continue
            report.unloaded.append(name)
            continue
        report.kept.append(name)
    if fresh != marks:
        await store.write(fresh)
    if failures:
        raise IdleUnloadError(failures)
    return report


class SequencedTriton(ResidencyTriton, Protocol):
    async def load(self, name: str) -> None:
        """Raises :class:`ModelLoadError` when the server does not load the model."""
        ...


@dataclass
class ClaimReport:
    """What a claim pass did. ``off`` is the models the sequencer still holds off the card (for the record)."""

    unloaded: list[str] = field(default_factory=list)
    loaded: list[str] = field(default_factory=list)
    off: tuple[str, ...] = ()
    failures: dict[str, str] = field(default_factory=dict)

    @property
    def confirmed(self) -> bool:
        """Every model the claims do not need is off the card (a failed unload leaves one on it)."""
        return not self.failures

    def as_dict(self) -> dict[str, list[str]]:
        return {'unloaded': self.unloaded, 'loaded': self.loaded}


async def serve_claims(
    triton: SequencedTriton,
    *,
    claimed: bool,
    preloaded: Collection[str],
    off: Collection[str],
    needed: Collection[str] = (),
    allow: Collection[str] = BASE_MODELS,
) -> ClaimReport:
    """One claim pass: with ``claimed`` take the allow-list models the claims do not need off the card; without
    it put back the models the sequencer took that the preload list names.

    ``off`` is what the previous pass recorded. No claim kind calls a base model today, so ``needed`` is empty
    for every caller; it is the seam for the first one that does.

    Raises:
        UpstreamError: Triton cannot be asked; nothing was done.
    """
    ready = await triton.ready_models()
    report = ClaimReport()
    still_off = set(off)
    if claimed:
        for name in sorted((ready & set(allow)) - set(needed)):
            try:
                await triton.unload(name)
            except ModelUnloadError as exc:
                report.failures[name] = str(exc)
                continue
            report.unloaded.append(name)
            still_off.add(name)
    else:
        for name in sorted(still_off):
            if name in ready:
                still_off.discard(name)
            elif name not in preloaded:
                still_off.discard(name)  # not preloaded: the next call loads it
            else:
                try:
                    await triton.load(name)
                except ModelLoadError as exc:
                    report.failures[name] = str(exc)
                    continue
                report.loaded.append(name)
                still_off.discard(name)
    report.off = tuple(sorted(still_off))
    return report


class RoomControl(Protocol):
    """What making room asks of the engine: :class:`~src.clients.engine_control.EngineControl`, or
    :class:`~src.clients.engine_control.SyncEngineControl` on the sync path."""

    async def index(self) -> list[dict[str, str]]: ...

    async def statistics(self, name: str) -> dict[str, Any]: ...

    async def unload(self, name: str) -> None:
        """Raises :class:`~src.clients.engine_control.EngineControlError` when the engine refuses."""
        ...


async def make_room(
    control: RoomControl,
    wanted: str,
    keep: Collection[str],
    candidates: Collection[str],
    *,
    now: float,
) -> list[str]:
    """Unload one model so that ``wanted`` can be loaded: of the ``candidates`` that are READY, not in
    ``keep`` and idle for :data:`EVICT_IDLE_FLOOR_S`, the least recently used. The names it unloaded, an
    empty list when none is left to take. A model the engine will not unload because a call holds it
    (``FAILED_PRECONDITION``) is passed over for the next one.

    Raises:
        EngineControlError: the engine cannot be asked, or an unload failed for another reason.
    """
    from src.clients.engine_control import EngineControlError

    ready = {row['name'] for row in await control.index() if row['state'] == 'READY'}
    idle: list[tuple[int, str]] = []
    for name in (ready & set(candidates)) - set(keep) - {wanted}:
        last_ms = use_from_statistics(await control.statistics(name)).last_inference_ms
        if now - last_ms / 1000.0 >= EVICT_IDLE_FLOOR_S:
            idle.append((last_ms, name))
    for _last_ms, name in sorted(idle):
        try:
            await control.unload(name)
        except EngineControlError as exc:
            if 'FAILED_PRECONDITION' not in exc.status:
                raise
            logger.info('model_in_use_not_evicted', model=name, wanted=wanted)
            continue
        OP_MODEL_EVICTIONS_TOTAL.labels(model=name).inc()
        logger.info('model_evicted', model=name, wanted=wanted)
        return [name]
    return []
