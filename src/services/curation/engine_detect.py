"""A stored photo through the frame engine by its key: detect it, size it, and score given boxes.

The dataset import and the ``detect`` reprocess scope used to open the file in the API. Now each
asks the engine, which reads the file by its key (``INTERFACE.md`` section 5):

* :func:`detect_file`: the project's detectors (the main one and the later ones) over the photo (a plan with the ``detect``
  branch only) and the project's detect filter.
* :func:`size_of_file`: the oriented size of the photo, for an import that runs no detector
  (a plan with no branch, which the engine accepts for the grid thumbnail it then writes).
* :func:`frame_for_items`: one call in stored-boxes mode that answers, for the boxes about to be
  indexed, the crop vectors, the blur sums and the crop files, and the whole-frame vector for a
  new image. The result is the :class:`~src.services.curation.ingest_gpu_decode.GpuDecodeFrame`
  that :func:`~src.services.curation.ingest_index.prepare_image` reads.

A photo the engine cannot answer is a ``ValueError`` (the file, or a branch, failed: the caller
reports that photo) or an ``EngineUnavailableError`` (the engine is down, not ready or overloaded:
a retry later can succeed). Nothing falls back to decoding in the API.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from src.clients import photo_path, photo_path_answers, photo_path_errors, photo_path_keys
from src.clients.pe_encoder import _l2_normalize
from src.clients.storage.roots import RootNotConfiguredError
from src.config.project_context import current_project_key
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import PhotoFile
from src.services.curation.ingest_detector_items import decode_detector_answer
from src.services.curation.ingest_gpu_decode import (
    GRID_RENDITION,
    EngineFailure,
    GpuDecodeFrame,
    answered_frame,
    call_engine,
    crop_rows,
    detector_spec,
    engine_failure_kind,
    later_detector_specs,
    require_ready_engine,
)
from src.services.curation.ingest_items import DetectResult
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE, IngestResult
from src.services.curation.ingest_obb_items import obb_items, obb_origin
from src.services.curation.ingest_pose_items import pose_items, pose_origin
from src.services.detection.geometry import bbox_norm
from src.services.engine_inference import pose_spec
from src.services.engine_obb import obb_spec
from src.services.models import card_claim
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_box_models import BoxModelOrigin
    from src.services.curation.ingest_index import ImageContext
    from src.services.curation.item_doc import DetectedItem

logger = get_logger(__name__)


@dataclass
class FileDetection(DetectResult):
    """:class:`DetectResult` plus what the engine said about the photo: its oriented size and the
    route its pixels took."""

    width: int = 0
    height: int = 0
    decode_route: str = ''


@dataclass
class FileBoxes:
    """The people the pose model found in a photo, as items after the detectors' (``det_source`` 1), with the
    model that found them, the photo's oriented size, the route its pixels took and the products of their boxes
    from the same decode (crop vectors when the choice runs ``embed_crops``, blur sums; the crop files are written)."""

    items: list[DetectedItem]
    origin: BoxModelOrigin
    width: int
    height: int
    decode_route: str
    frame: GpuDecodeFrame


@dataclass(frozen=True)
class FileSize:
    """The oriented size of a photo, as the engine decoded it."""

    width: int
    height: int
    decode_route: str


async def photo_file_for_path(path: str, *, dimensions: bool = False) -> PhotoFile | None:
    """The stored photo at ``path`` as the Rust front describes it (see :func:`photo_file_for_key`);
    ``None`` when the path is unservable or its file is gone (the caller reports the photo as
    unreadable, as an unreadable file always was)."""
    try:
        key = await asyncio.to_thread(photo_path_keys.file_key, path)
    except (photo_path_keys.UnservablePathError, RootNotConfiguredError) as exc:
        logger.warning('photo_file_unreadable', path=path, error=str(exc))
        return None
    return await photo_file_for_key(key, dimensions=dimensions)


async def photo_file_for_key(key: str, *, dimensions: bool = False) -> PhotoFile | None:
    """The stored photo ``key`` as the Rust front describes it (key, size and hashes; with
    ``dimensions`` also the oriented size of its header, which :func:`oriented_size` reads, at the
    cost of one ExifTool read), for the engine to read by its key; ``None`` when its file is gone.
    A front that is down raises :class:`~src.clients.photo_path_errors.PhotoPathUnavailableError`: nothing
    is known about the photo."""
    front = photo_path.get_photo_path_client()
    [answer] = await (
        front.fingerprint([key], dimensions=True) if dimensions else front.fingerprint([key])
    )
    if isinstance(answer, photo_path_errors.PhotoPathError):
        logger.warning('photo_file_unreadable', key=key, error=f'{answer.kind}: {answer.detail}')
        return None
    return PhotoFile(key, answer)


def oriented_size(file: PhotoFile) -> tuple[int, int]:
    """The oriented ``(width, height)`` the front read from the header of ``file`` (the
    fingerprint :func:`photo_file_for_path` holds).

    Raises:
        ValueError: the front gave no readable size.
    """
    content = file.content
    if (
        not isinstance(content, photo_path_answers.Fingerprint)
        or min(content.width, content.height) < 1
    ):
        raise ValueError(f'the photo front gave no size for {file.key}')
    return content.width, content.height


def _raise_failure(failure: EngineFailure) -> NoReturn:
    if engine_failure_kind(failure) == ERROR_KIND_ENGINE_UNAVAILABLE:
        raise EngineUnavailableError(failure.detail)
    raise ValueError(failure.detail)


async def detect_file(service: CurationIngestService, file: PhotoFile) -> FileDetection:
    """The project's detector over the photo ``file`` and the detect filter, class names resolved.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now.
        ValueError: the engine cannot read the photo or its detector failed.
    """
    await require_ready_engine(service)
    det = detector_spec(service)
    assert det is not None  # require_ready_engine refuses without one
    plan = wire.EnginePlan(
        branches=('detect',),
        detector=det,
        more_detectors=later_detector_specs(service, embed_crops=False),
    )
    answer = await call_engine(service.frame_engine, file, plan, caller='detect_file')
    if isinstance(answer, EngineFailure):
        _raise_failure(answer)
    out = answer.outputs
    width, height = (int(v) for v in out[engine_out.SIZE])
    detectors = (service.detector, *service.later_detectors)
    items, errors = decode_detector_answer(out, detectors)
    result = await service.filter_detections(items, width, height, errors)
    return FileDetection(
        result.items,
        result.detector_errors,
        result.n_filtered,
        width,
        height,
        answer.decode_route,
    )


async def pose_file(service: CurationIngestService, file: PhotoFile, image_id: str) -> FileBoxes:
    """The people of the photo ``file``, class resolved by name, with their crops, crop vectors and blur sums
    from the same decode.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now, or does not serve the pose model.
        ValueError: the engine cannot read the photo, its pose branch failed or it answered the wrong number of rows.
    """
    await require_ready_engine(service)
    try:
        spec = await pose_spec(may_load=card_claim.may_load)
    except UpstreamError as exc:
        raise EngineUnavailableError(str(exc)) from exc
    return await _box_model_file(
        service, file, image_id, _box_model_plan(service, 'pose', pose=spec),
        partial(pose_items, spec=spec), pose_origin(spec), caller='pose_file',
    )  # fmt: skip


async def obb_file(service: CurationIngestService, file: PhotoFile, image_id: str) -> FileBoxes:
    """The rotated boxes of the photo ``file``, class resolved by name, with their crops (the upright bounds), crop
    vectors and blur sums from the same decode.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now, or does not serve the rotated-box model.
        ValueError: the engine cannot read the photo, its obb branch failed or it answered the wrong number of rows.
    """
    await require_ready_engine(service)
    try:
        spec = await obb_spec(may_load=card_claim.may_load)
    except UpstreamError as exc:
        raise EngineUnavailableError(str(exc)) from exc
    return await _box_model_file(
        service, file, image_id, _box_model_plan(service, 'obb', obb=spec),
        partial(obb_items, spec=spec), obb_origin(spec), caller='obb_file',
    )  # fmt: skip


def _box_model_plan(
    service: CurationIngestService,
    branch: wire.EngineBranch,
    *,
    pose: wire.PoseSpec | None = None,
    obb: wire.ObbSpec | None = None,
) -> wire.EnginePlan:
    """One box model's plan: its branch, the crop vectors when the choice runs ``embed_crops``, and the crops."""
    recipe = service.recipe
    embed = recipe.runs('embed_crops')
    return wire.EnginePlan(
        branches=(branch, 'embed_crops') if embed else (branch,),
        crop_embed=recipe.crop_embed if embed else None,
        crops='inline',
        pose=pose,
        obb=obb,
    )


async def _box_model_file(
    service: CurationIngestService,
    file: PhotoFile,
    image_id: str,
    plan: wire.EnginePlan,
    read: Callable[..., list[DetectedItem]],
    origin: BoxModelOrigin,
    *,
    caller: str,
) -> FileBoxes:
    """The one engine call of a box model on a stored photo, the engine writing each box's crop file under
    ``image_id``; ``read`` turns the model's outputs into items."""
    derived = wire.DerivedSpec(project_key=current_project_key(), image_id=image_id, crops=True)
    answer = await call_engine(service.frame_engine, file, plan, caller=caller, derived=derived)
    if isinstance(answer, EngineFailure):
        _raise_failure(answer)
    out = answer.outputs
    width, height = (int(v) for v in out[engine_out.SIZE])
    det_source = 1 + len(service.later_detectors)
    items = read(out, width=width, height=height, det_source=det_source)
    frame = _box_frame(out, items, width=width, height=height, key=file.key)
    # the frame names a box's crop row by the item itself, so the filter may drop any of them
    result = await service.filter_detections(items, width, height)
    return FileBoxes(result.items, origin, width, height, answer.decode_route, frame)


def _box_frame(
    out: dict[str, Any], items: Sequence[DetectedItem], *, width: int, height: int, key: str
) -> GpuDecodeFrame:
    """The products of a box model's boxes in the engine's answer (rows in the order of ``items``)."""
    blur = np.asarray(out[engine_out.BLUR_SUMS]).reshape(-1, 3)
    exposure = np.asarray(out[engine_out.BOX_EXPOSURE]).reshape(-1, 3)
    vectors, embedded = (
        crop_rows(out, len(items)) if engine_out.CROP_EMBEDDINGS in out and items else (None, None)
    )
    if blur.shape[0] != len(items) + 1 or exposure.shape[0] != blur.shape[0]:
        raise ValueError(f'the engine answered the wrong number of rows for {len(items)} boxes')
    return GpuDecodeFrame(
        width=width,
        height=height,
        whole_embedding=np.zeros(0, np.float32),
        crop_embeddings=vectors,
        blur_sums=blur,
        exposure_sums=exposure,
        det_of={id(item): i for i, item in enumerate(items)},
        embedded=embedded,
        frame=answered_frame(out),
        storage_key=key,
    )


async def size_of_file(service: CurationIngestService, file: PhotoFile, image_id: str) -> FileSize:
    """The oriented size of ``file``. The engine also writes the photo's grid thumbnail under
    ``image_id`` (the one derived file an image always has).

    Raises:
        EngineUnavailableError: the engine cannot take the photo now.
        ValueError: the engine cannot read the photo.
    """
    await require_ready_engine(service)
    derived = wire.DerivedSpec(
        project_key=current_project_key(), image_id=image_id, renditions=(GRID_RENDITION,)
    )
    answer = await call_engine(
        service.frame_engine,
        file,
        wire.EnginePlan(branches=()),
        caller='size_of_file',
        derived=derived,
    )
    if isinstance(answer, EngineFailure):
        _raise_failure(answer)
    width, height = (int(v) for v in answer.outputs[engine_out.SIZE])
    return FileSize(width, height, answer.decode_route)


async def reprocess_context(
    service: CurationIngestService,
    image_id: str,
    path: str,
    file: PhotoFile,
    source: str,
    *,
    width: int,
    height: int,
    decode_route: str = '',
) -> ImageContext:
    """The context of the stored image ``image_id`` for re-indexing its items, from the photo's
    size as the engine or the front gave it (no frame: the boxes about to be indexed get theirs
    from :func:`frame_for_items`). ``decode_route`` is the route the engine decoded it by, when the
    caller has an engine answer; an image that already has a doc keeps the route it stored.

    Raises:
        ValueError: the photo cannot be identified.
    """
    identity = await service.identify(file.content, path, None, adopt_existing=True)
    if isinstance(identity, IngestResult):
        raise ValueError(identity.error or 'image could not be read')
    ctx = service.context_for(
        identity,
        file.content,
        path,
        source,
        width=width,
        height=height,
        decode_route=decode_route,
    )
    # Dedup may resolve the content to a different image doc with the same bytes; a reprocess is
    # for the requested one.
    ctx.image_id = image_id
    ctx.image_path = path
    ctx.created = False
    return ctx


def _frame_plan(service: CurationIngestService, *, whole_frame: bool) -> wire.EnginePlan:
    """The stored-boxes plan: the crop vectors when the choice runs ``embed_crops``, and the
    whole-frame vector for a new image when it runs ``embed_frame``. With neither the plan names no
    branch: the engine still writes the box crops and answers their blur."""
    recipe = service.recipe
    frame = whole_frame and recipe.runs('embed_frame')
    crops = recipe.runs('embed_crops')
    branches: list[wire.EngineBranch] = []
    if frame:
        branches.append('embed_frame')
    if crops:
        branches.append('embed_crops')
    return wire.EnginePlan(
        branches=tuple(branches),
        embed=recipe.embed if frame else None,
        crop_embed=recipe.crop_embed if crops else None,
        crops='inline',
    )


async def frame_for_items(
    service: CurationIngestService,
    file: PhotoFile,
    items: Sequence[DetectedItem],
    *,
    width: int,
    height: int,
    image_id: str,
    whole_frame: bool,
) -> GpuDecodeFrame:
    """The products of ``items``' boxes (pixels of the ``width`` x ``height`` frame) for
    :func:`~src.services.curation.ingest_index.prepare_image`: crop vectors, blur sums, and the
    whole-frame vector when ``whole_frame`` (a new image). The engine also writes the crop file of
    each box under ``image_id``.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now.
        ValueError: the engine cannot read the photo, or answered the wrong number of rows.
    """
    boxes = np.asarray([bbox_norm(i.bbox_pixel, width, height) for i in items], np.float64)
    plan = _frame_plan(service, whole_frame=whole_frame)
    derived = (
        wire.DerivedSpec(project_key=current_project_key(), image_id=image_id, crops=True)
        if len(items)
        else None
    )
    answer = await call_engine(
        service.frame_engine,
        file,
        plan,
        boxes.reshape(-1, 4),
        caller='frame_for_items',
        derived=derived,
    )
    if isinstance(answer, EngineFailure):
        _raise_failure(answer)
    out = answer.outputs
    blur = np.asarray(out[engine_out.BLUR_SUMS]).reshape(-1, 3)
    exposure = np.asarray(out[engine_out.BOX_EXPOSURE]).reshape(-1, 3)
    vectors = out.get(engine_out.CROP_EMBEDDINGS)
    crops = None if vectors is None else _l2_normalize(np.asarray(vectors, np.float32))
    if (
        blur.shape[0] != len(items) + 1
        or exposure.shape[0] != blur.shape[0]
        or (crops is not None and crops.shape[0] != len(items))
    ):
        raise ValueError(f'the engine answered the wrong number of rows for {len(items)} boxes')
    whole = out.get(engine_out.WHOLE_EMBEDDING)
    return GpuDecodeFrame(
        width=width,
        height=height,
        whole_embedding=_l2_normalize(np.asarray(whole, np.float32))
        if whole is not None
        else np.zeros(0, np.float32),
        crop_embeddings=crops,
        blur_sums=blur,
        exposure_sums=exposure,
        det_of={id(item): i for i, item in enumerate(items)},
        frame=answered_frame(out),
        storage_key=file.key,
    )


__all__ = [
    'FileBoxes',
    'FileDetection',
    'FileSize',
    'detect_file',
    'frame_for_items',
    'obb_file',
    'oriented_size',
    'photo_file_for_key',
    'photo_file_for_path',
    'pose_file',
    'reprocess_context',
    'size_of_file',
]
