"""What a detector suppresses with: the model file's recipe, the user's stored changes, a request's values.

The recipe is the ``spec.postprocess`` record of the model's ``model.json`` (``export/weights/yolo_spec.py``):
``nms`` carries ``conf``, ``iou``, ``agnostic`` and ``max_det``; ``topk`` (YOLO26's one-to-one head) keeps its
top ``max_det`` rows with no suppression. The user's changes are rows of ``model_suppression_settings``
(``src/db/repos/model_suppression.py``). A request's own values win over both.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from src.config.model_repo import model_repo_dir
from src.core.logging import get_logger
from src.db.repos import model_suppression as repo
from src.db.session import async_session_factory, deployment_tx
from src.domain.suppression import MAX_DET, TOPK_DEFAULT_CONF, SuppressionSettings, refuse_unusable
from src.schemas.model_suppression import ModelSuppression, SuppressionValues
from src.services.models.model_folder import MANIFEST_FILE, existing_versions
from src.services.models.model_repository import checked_model_name, resolve_load_dir


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession


logger = get_logger(__name__)


class ModelHeadError(LookupError):
    """The model has no manifest this service can read, or is not a box detector. ``code`` is the wire code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelHead:
    """How a detector's rows are made, from its manifest."""

    has_nms: bool
    defaults: SuppressionSettings
    """Every field set: the recipe (a head with no suppression has no ``iou`` or ``agnostic``)."""
    input_size: int | None = None
    """The side of the square input the manifest names (``input_shape`` ``[3, S, S]``), ``None`` when it names none."""


def _latest_manifest(model_name: str) -> Path:
    try:
        name = checked_model_name(model_name)
    except ValueError as exc:
        raise ModelHeadError('model_not_found', str(exc)) from exc
    directory = resolve_load_dir(model_repo_dir(), name)
    versions = existing_versions(directory) if directory is not None else []
    if directory is None or not versions:
        raise ModelHeadError('model_not_found', f'{name!r} is not in the model repository')
    manifest = directory / str(max(versions)) / MANIFEST_FILE
    if not manifest.is_file():
        raise ModelHeadError(
            'model_not_native',
            f'{name!r} has no {MANIFEST_FILE}; it is not a model the engine serves',
        )
    return manifest


def parse_head(model_name: str, document: dict[str, Any]) -> ModelHead:
    """The head of the manifest ``document``.

    Raises:
        ModelHeadError: the model is not a box detector, or its recipe is not one this service knows.
    """
    task = document.get('task', 'detect')
    if task != 'detect':
        raise ModelHeadError(
            'not_a_box_detector',
            f'{model_name!r} is a {task} model; suppression settings are for box detectors',
        )
    post = (document.get('spec') or {}).get('postprocess') or {}
    kind = post.get('kind')
    max_det = int(post.get('max_det', MAX_DET))
    shape = document.get('input_shape') or []
    size = int(shape[1]) if len(shape) == 3 and shape[1] == shape[2] else None
    if kind == 'nms':
        return ModelHead(
            True,
            SuppressionSettings(
                conf=float(post['conf']),
                iou=float(post['iou']),
                agnostic=bool(post['agnostic']),
                max_det=max_det,
            ),
            size,
        )
    if kind == 'topk':
        return ModelHead(False, SuppressionSettings(conf=TOPK_DEFAULT_CONF, max_det=max_det), size)
    raise ModelHeadError('model_not_native', f'{model_name!r} records the postprocess {kind!r}')


@lru_cache(maxsize=256)
def _parsed_head(model_name: str, manifest: Path, _stamp: tuple[int, int]) -> ModelHead:
    """The parsed head of one version's manifest. ``_stamp`` (modification time and size) is part of the key:
    a version folder is never edited in place, but a model deleted and uploaded again starts at version 1
    with a new file, and every worker process must see that without being told. A refusal is not cached."""
    return parse_head(model_name, json.loads(manifest.read_text(encoding='utf-8')))


def _read_head(model_name: str) -> ModelHead:
    manifest = _latest_manifest(model_name)
    status = manifest.stat()
    # stat before the read: a file replaced between the two is read again at its next stamp
    return _parsed_head(model_name, manifest, (status.st_mtime_ns, status.st_size))


async def head_of(model_name: str) -> ModelHead:
    """``model_name``'s head. The latest version's manifest is read and parsed once per file (a ``stat`` and a
    directory listing per call, on a thread off the event loop), not once per request."""
    return await asyncio.to_thread(_read_head, model_name)


def _values(settings: SuppressionSettings) -> SuppressionValues:
    return SuppressionValues(
        conf=settings.conf, iou=settings.iou, agnostic=settings.agnostic, max_det=settings.max_det
    )


def _settings(values: SuppressionValues) -> SuppressionSettings:
    return SuppressionSettings(
        conf=values.conf, iou=values.iou, agnostic=values.agnostic, max_det=values.max_det
    )


async def stored(session: AsyncSession, models: Sequence[str]) -> dict[str, SuppressionSettings]:
    """The user's stored settings of each of ``models`` that has any."""
    async with deployment_tx(session, 'model suppression settings read'):
        return await repo.read_many(session, list(dict.fromkeys(models)))


async def describe(session: AsyncSession, model_name: str) -> ModelSuppression:
    """The recipe, the stored changes and what a request that gives nothing runs with.

    Raises:
        ModelHeadError: see :func:`parse_head`.
    """
    head = await head_of(model_name)
    mine = (await stored(session, [model_name])).get(model_name, SuppressionSettings())
    return ModelSuppression(
        model_name=model_name,
        has_nms=head.has_nms,
        defaults=_values(head.defaults),
        settings=_values(mine),
        effective=_values(mine.over(head.defaults)),
    )


async def replace(
    session: AsyncSession, model_name: str, values: SuppressionValues
) -> ModelSuppression:
    """Store ``values`` as the model's settings, whole; all-null removes them. Returns :func:`describe`.

    Raises:
        ModelHeadError: see :func:`parse_head`.
        SuppressionRefusedError: ``iou`` or ``agnostic`` for a head with no suppression.
    """
    head = await head_of(model_name)
    wanted = _settings(values)
    refuse_unusable(wanted, model=model_name, has_nms=head.has_nms)
    async with deployment_tx(session, 'model suppression settings write'):
        await repo.write(session, model_name, wanted)
    return await describe(session, model_name)


async def stored_for(models: Sequence[str]) -> dict[str, SuppressionSettings]:
    """:func:`stored` on a session of its own, for a job that has none."""
    async with async_session_factory()() as session:
        return await stored(session, models)


async def for_plan(
    models: Sequence[str], *, floor: float | None = None
) -> dict[str, SuppressionSettings]:
    """What the plan of a job (an ingest, a dataset import, the region stage) asks the engine for, per model:
    :func:`over_heads` of the stored settings, the same values ``/detect`` runs with.

    Raises:
        SuppressionRefusedError: see :func:`over_heads`.
    """
    return await over_heads(models, await stored_for(models), floor=floor)


async def over_heads(
    models: Sequence[str],
    found: Mapping[str, SuppressionSettings],
    *,
    floor: float | None = None,
) -> dict[str, SuppressionSettings]:
    """The settings ``found`` holds for each of ``models``, over the model's own (:attr:`ModelHead.defaults`: a
    head with no suppression has a default floor, so its near-zero rows are not all stored). ``floor`` is the
    floor of the caller's own profile, which such a head takes in place of the default. A model whose head cannot
    be read gets the same floor under what is stored, and an error in the log: without one, a head that keeps its
    top rows would store them all. That the model is not served is the engine's refusal to name, not this one's.

    The stored settings are held against the head here, when the plan is built: a model that was replaced by one
    with no suppression (a YOLO26 where a YOLO11 was) must not send its old ``iou`` to an engine that refuses
    it on every photo.

    Raises:
        SuppressionRefusedError: stored ``iou`` or ``agnostic`` for a model whose head has no suppression.
    """
    out: dict[str, SuppressionSettings] = {}
    for model in filter(None, dict.fromkeys(models)):
        mine = found.get(model, SuppressionSettings())
        try:
            head = await head_of(model)
        except ModelHeadError as exc:
            out[model] = mine.over(
                SuppressionSettings(conf=TOPK_DEFAULT_CONF if floor is None else floor)
            )
            logger.error(
                'detector_head_unread',
                model=model,
                code=exc.code,
                error=str(exc),
                floor=out[model].conf,
            )
            continue
        refuse_unusable(mine, model=model, has_nms=head.has_nms)
        own = SuppressionSettings(conf=None if head.has_nms else floor).over(head.defaults)
        out[model] = mine.over(own)
    return out


async def for_request(
    session: AsyncSession, model_name: str, request: SuppressionSettings
) -> SuppressionSettings:
    """What a detection of ``model_name`` asks the engine for: the request's own values, else the stored
    ones, else the model's (a head with no suppression has a default floor, so its rows are not all returned).

    Raises:
        ModelHeadError: see :func:`parse_head`.
        SuppressionRefusedError: ``iou`` or ``agnostic`` for a head with no suppression.
    """
    head = await head_of(model_name)
    refuse_unusable(request, model=model_name, has_nms=head.has_nms)
    mine = (await stored(session, [model_name])).get(model_name, SuppressionSettings())
    return request.over(mine).over(head.defaults)
