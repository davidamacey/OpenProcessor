"""The ``classify`` reprocess scope: run the classifier on the stored boxes of the photos that wait for it.

A photo stored while the project's choice had ``classify`` off (or by an import, or one that gained boxes in a
re-run) has the ledger row ``classifier`` ``skipped`` for ``stage_off`` or ``pending``
(:mod:`src.domain.staged_analysis`). Each is sent to the frame engine by its stored key with its items' stored boxes
and one branch (``classify_crops``: the engine decodes the photo once; nothing decodes here), each answer is written
as the classifier's opinion of its item (:func:`~src.services.curation.ingest_classify_items.classifier_opinion`) and
the items are folded again. No item is made, moved or removed, and a person's decision outranks the opinion. Items
that only the open-vocabulary pass found are not classified.

A photo whose row stopped waiting meanwhile is counted ``already_done``; one whose boxes changed while the engine
read it stays waiting (``changed``). An engine that is down is not a fact about the photo: the pass raises
:class:`~src.core.exceptions.EngineUnavailableError` and every row stays as it was.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from src.config.project_context import current_project_id
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.repos.pending_analysis import waiting_among
from src.db.repos.photo_locks import lock_photos
from src.db.repos.rerun_reads import items_to_classify
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.domain import frame_engine_wire as wire
from src.domain.staged_analysis import LEDGER_KIND
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.ingest_classify_items import (
    classifications,
    classifier_opinion,
    classify_origin,
)
from src.services.curation.ingest_gpu_decode import (
    EngineFailure,
    call_engine,
    engine_failure_kind,
    require_ready_engine,
)
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE
from src.services.curation.ingest_policy import registry_name_index
from src.services.curation.reprocess_analysis import waiting_photos
from src.services.engine_classify import classify_spec
from src.services.models import card_claim
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.rerun_reads import ItemBox, StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.item_doc import Classification
    from src.services.curation.reprocess_models import ReprocessScopeResult

logger = get_logger(__name__)

_SCOPE: Final = 'classify'


async def _spec(service: CurationIngestService) -> wire.CropClassifySpec:
    await require_ready_engine(service)
    try:
        return await classify_spec(may_load=card_claim.may_load)
    except UpstreamError as exc:
        raise EngineUnavailableError(str(exc)) from exc


async def _boxes_of(photos: Sequence[StoredPhoto]) -> dict[int, list[ItemBox]]:
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        return await items_to_classify(session, [p.photo_key for p in photos])


async def _read(
    service: CurationIngestService,
    spec: wire.CropClassifySpec,
    photo: StoredPhoto,
    items: Sequence[ItemBox],
) -> list[Classification | None]:
    """The classifier's answer for the stored boxes of one photo, in their order.

    Raises:
        EngineUnavailableError: the engine cannot take the photo now.
        ValueError: the photo is not readable, its classify branch failed or the answer is not one of these boxes.
    """
    file = await photo_file_for_key(photo.storage_key)
    if file is None:
        raise ValueError(f'the stored photo is not readable: {photo.storage_key!r}')
    boxes = np.asarray([box for _, box in items], np.float64).reshape(-1, 4)
    answer = await call_engine(
        service.frame_engine,
        file,
        wire.EnginePlan(branches=('classify_crops',), crop_classify=spec),
        boxes,
        caller='reprocess_classify',
    )
    if isinstance(answer, EngineFailure):
        if engine_failure_kind(answer) == ERROR_KIND_ENGINE_UNAVAILABLE:
            raise EngineUnavailableError(answer.detail)
        raise ValueError(answer.detail)
    return classifications(answer.outputs, spec, len(items))


async def _write(
    service: CurationIngestService,
    spec: wire.CropClassifySpec,
    sent: dict[int, list[ItemBox]],
    answers: dict[int, list[Classification | None]],
    unread: Sequence[int],
    res: ReprocessScopeResult,
) -> None:
    """One transaction: under the photos' locks, drop the photos that stopped waiting or were erased, write the
    opinions of the items whose boxes are still the ones sent, fold them and write the ledger rows."""
    project = current_project_id()
    kind = LEDGER_KIND[_SCOPE]
    names = registry_name_index(service.registry)
    asked = {*answers, *unread}
    async with async_session_factory()() as session, project_tx(session, project):
        held = set(await lock_photos(session, asked))
        waiting = await waiting_among(session, project, kind, sorted(held))
        res.add_count('already_done', len(held) - len(waiting))
        res.not_found += len(asked) - len(held)
        origin = classify_origin(spec)
        analyser = await get_or_create_analyser(
            session, kind='classifier', name=origin.model, version='', params=origin.params
        )
        now = await items_to_classify(session, sorted(waiting))
        rows: list[dict[str, object]] = []
        ledger = [
            LedgerEntry(k, kind, analyser, 'failed', 'engine_error') for k in unread if k in waiting
        ]
        for key, found in answers.items():
            if key not in waiting:
                continue
            items = sent.get(key, [])
            if now.get(key, []) != items:
                res.add_count('changed', 1)
                continue
            rows += [
                {'item_key': item_key, **classifier_opinion(answered, analyser, names)}
                for (item_key, _), answered in zip(items, found, strict=True)
                if answered is not None
            ]
            ledger.append(LedgerEntry(key, kind, analyser, 'done'))
            res.queued += 1
        if rows:
            await apply(
                session,
                project,
                results=[ResultWrite('class_opinions', rows)],
                item_keys=[int(str(r['item_key'])) for r in rows],
                context=await fold_context(session, project),
            )
            res.add_count('classified', len(rows))
        await record_ledger(session, project, ledger)


async def classify_chunk(
    service: CurationIngestService, photos: Sequence[StoredPhoto], res: ReprocessScopeResult
) -> None:
    """Run the scope over a chunk of stored photos, accumulating into ``res``; only the photos whose ledger row
    still waits are read.

    Raises:
        EngineUnavailableError: the engine cannot take photos now; no row was written for the chunk's photos.
    """
    waiting = await waiting_photos(_SCOPE, photos)
    res.add_count('already_done', len(photos) - len(waiting))
    if not waiting:
        return
    spec = await _spec(service)
    sent = await _boxes_of(waiting)
    answers: dict[int, list[Classification | None]] = {}
    unread: list[int] = []
    for photo in waiting:
        items = sent.get(photo.photo_key, [])
        if not items:  # nothing to classify: the photo is done
            answers[photo.photo_key] = []
            continue
        try:
            answers[photo.photo_key] = await _read(service, spec, photo, items)
        except EngineUnavailableError:
            raise
        except (ValueError, UpstreamError) as exc:
            logger.warning('reprocess_classify_failed', image_id=photo.image_id, error=str(exc))
            res.failed += 1
            unread.append(photo.photo_key)
    await _write(service, spec, sent, answers, unread, res)


__all__ = ['classify_chunk']
