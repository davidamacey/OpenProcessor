"""The detection worker's region writer: one transaction per project on the record.

A batch of finished tasks is written by one call order, written once here: lock the items and drop a
result computed against a status the item has left; ``prepare_region_write`` replaces each item's machine
boxes (ids kept by overlap, ``region_seq`` +1); ``apply`` upserts the item-level results and folds the
items; ``box_keys_of_items`` and ``replace_box_vectors`` store the boxes' vectors. No lock check is made
here: a person's box is a claim, the fold puts claims above machine results, so a worker write never
overwrites it (15a R5).
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from typing import TYPE_CHECKING, Any

import httpx

from scripts.curation.worker.state import region_outcome, stamp_outcome, tasks_by_project
from src.config.project_context import current_project_id, project_api_base
from src.config.region_state import NO_PROFILE_ANALYSER
from src.core.logging import get_logger
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.items import item_keys_by_crop_id, lock_items
from src.db.repos.region_results import (
    NewBox,
    RegionItemResult,
    RegionPrepared,
    current_statuses,
    prepare_region_write,
)
from src.db.repos.region_text import finish_run, open_run
from src.db.repos.rerun_writes import held_out_among
from src.db.repos.results import ResultWrite
from src.db.repos.text_search import replace_item_lines
from src.db.repos.vectors import box_keys_of_items, replace_box_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.item_text import ITEM_TEXT_LINES_FIELD
from src.domain.region_boxes import RegionBox, derive_status
from src.domain.region_text import TEXT_TIERS, ocr_reading_row, text_tier
from src.domain.text_consensus import TEXT_SOURCE_LINE_READER, TEXT_SOURCE_OCR, TEXT_SOURCE_VLM
from src.services.accounts import service_keys
from src.services.curation.plate_text_mode import (
    admitted_readings,
    project_mode,
    region_text_marked,
    text_admitted,
)
from src.services.curation.vlm_rows import assist_analyser_key, vlm_analyser_key
from src.services.curation.wire import region_event_payload
from src.services.detection.profile_registry import get_active_region_profile
from src.services.detection.region_text import ocr_reader
from src.services.detection.region_text_read import companion_ocr_row
from src.services.embedding_spaces.encoder_guard import require_encoder_for
from src.services.near_duplicates import pending as near_dup_pending
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from scripts.curation.worker.state import _ItemTask
    from src.config.detection_profile import DetectionProfile
    from src.config.plate_text import PlateTextMode


logger = get_logger('curation_worker')

_ITEM_TEXT_READER = ('text_reader', 'ocr', '1')


def _current_config_stamp() -> tuple[str | None, int | None, str | None]:
    """``(profile_name, profile_revision, pack_stamp)`` for whatever
    project is currently bound -- called from inside ``_bulk_update``'s
    ``with bind_project(...):`` block, so this resolves the *task's own*
    project's config store, never a
    process-wide default. ``profile_revision`` is ``None`` for an
    env/file-registered profile never activated through the store."""
    from src.services.config_store import get_config_store
    from src.services.detection.profile_registry import get_active_region_profile

    profile = get_active_region_profile()
    if profile is None:
        return None, None, None
    profile_revision: int | None = None
    try:
        ref = get_config_store().current.active_profile
    except Exception:  # pragma: no cover - config_store always importable
        ref = None
    if isinstance(ref, tuple) and ref[0] == profile.name:
        profile_revision = ref[1]

    pack_stamp: str | None = None
    try:
        from src.services.labeling.vlm_prompts import active_prompt_pack, prompt_pack_stamp

        pack_stamp = prompt_pack_stamp(active_prompt_pack())
    except Exception as exc:  # pragma: no cover - defensive, never blocks a region write
        logger.warning('vlm_prompt_pack_stamp_failed', error=str(exc))

    return profile.name, profile_revision, pack_stamp


async def _bulk_update(tasks: list[_ItemTask]) -> tuple[int, int]:
    """Group ``tasks`` by their own project and write each group in one transaction, issued while
    bound to that project (projects_plan.md §5.1). A task without a project is a producer bug and
    raises instead of being written unbound.
    """
    from src.config.project_context import bind_project

    if not tasks:
        return 0, 0
    n_written = 0
    n_skipped = 0
    for project, group in tasks_by_project(tasks):
        with bind_project(project):
            w, s = await _bulk_update_one_project(group)
        n_written += w
        n_skipped += s
    return n_written, n_skipped


def _box_texts(box: RegionBox, task: _ItemTask, run_id: uuid.UUID | None) -> list[dict[str, Any]]:
    """The readings of a box as ``box_texts`` rows without ``analyser_id`` (``analyser`` names it): one
    per reader that answered, the OCR reader's and the VLM's (a ``pair`` profile's two OCR-family
    readers, the line reader's and PP-OCR's, each its own row), each with its confidence tier and the
    ``region_pass`` run that read it. The chosen text, its source and the choice are the fold's, not
    stored here."""
    chosen = {
        'text_raw': box.text_raw,
        'text_frame': box.text_frame,
        'confidence': box.text_confidence,
        'conf_char_min': box.text_conf_char_min,
    }
    none = dict.fromkeys(chosen)
    ocr_text = box.text_ocr or (box.text if box.text_source == TEXT_SOURCE_OCR else None)
    vlm_text = box.text_vlm or (box.text if box.text_source == TEXT_SOURCE_VLM else None)
    rows: list[dict[str, Any]] = []
    if box.text_source == TEXT_SOURCE_LINE_READER:
        rows.append(
            ocr_reading_row(
                row_reader='line_reader',
                text=box.text or '',
                text_raw=box.text_raw,
                text_frame=box.text_frame,
                confidence=box.text_confidence,
                conf_char_min=box.text_conf_char_min,
                tier=_tier(box, box.text, chosen=True),
                reader=box.text_reader or 'line_reader',
                reader_version=box.text_reader_version or '1',
                run_id=run_id,
            )
        )
        profile = get_active_region_profile()
        if box.text_ocr and profile is not None:
            rows.append(companion_ocr_row(profile, box.text_ocr, run_id))
    elif ocr_text is not None:
        chosen_ocr = box.text_source == TEXT_SOURCE_OCR
        rows.append(
            ocr_reading_row(
                row_reader='ocr',
                text=ocr_text,
                text_raw=box.text_raw if chosen_ocr else None,
                text_frame=box.text_frame if chosen_ocr else None,
                confidence=box.text_confidence if chosen_ocr else None,
                conf_char_min=box.text_conf_char_min if chosen_ocr else None,
                tier=_tier(box, ocr_text, chosen=chosen_ocr),
                reader=box.text_reader or 'ocr',
                reader_version=box.text_reader_version or '1',
                run_id=run_id,
            )
        )
    if vlm_text is not None or box.text_vlm_invalid is not None:
        mine = chosen if box.text_source == TEXT_SOURCE_VLM else none
        model = task.vlm_identity.model if task.vlm_identity is not None else None
        rows.append(
            {
                'reader': 'vlm',
                'text': vlm_text,
                'invalid': box.text_vlm_invalid,
                **mine,
                'tier': _tier(box, vlm_text, chosen=box.text_source == TEXT_SOURCE_VLM),
                'run_id': run_id,
                'analyser': (
                    'vlm',
                    model or box.text_reader or 'vlm',
                    box.text_reader_version or '1',
                ),
            }
        )
    return rows


def _tier(box: RegionBox, text: str | None, *, chosen: bool) -> str:
    """The tier of one stored reading: the box's own for the reading the box shows (the stage set it
    from the profile's cut), and for the other reader's, which has no per-character probability, a
    reading that is partial or none."""
    if chosen and box.text_tier is not None:
        return box.text_tier
    return text_tier(text, box.text_conf_char_min if chosen else None, 0.0)


def _final_boxes(task: _ItemTask) -> list[RegionBox]:
    """The machine boxes the item keeps after this pass. A re-verification names the boxes it judged;
    the stored boxes it did not judge stay, with their ids (a fresh detection replaces them all)."""
    pending = list(task.pending_boxes or [])
    if not task.reverify:
        return pending
    judged = {b.box_id for b in pending}
    return [*(b for b in task.stored_boxes if b.box_id not in judged), *pending]


def _plain(value: Any) -> str:
    """A status as stored: an enum member is its value (``str()`` of one is its name)."""
    return str(getattr(value, 'value', value))


def _timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


@dataclass(frozen=True)
class _TextGate:
    """What may be stored of the readings of one write: none while the library's effective mode is
    ``off`` for a profile that marks its regions as plate text, and the ``region_pass`` run the
    readings of this write belong to."""

    mode: PlateTextMode
    marked: bool
    run_id: uuid.UUID | None = None

    def admit(self, readings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return admitted_readings(self.mode, readings, marked=self.marked)


def _pass_counts(boxes: Sequence[RegionBox]) -> dict[str, int]:
    """Codes and counts of the readings of a pass; never a reading."""
    by_tier = Counter(b.text_tier for b in boxes if b.text_tier is not None)
    return {'boxes_read': sum(by_tier.values()), **{t: by_tier[t] for t in TEXT_TIERS}}


async def _record_pass(
    project: uuid.UUID, profile: DetectionProfile, counts: Mapping[str, int]
) -> uuid.UUID:
    """One finished ``region_pass`` run for this write, in a transaction of its own: the run is open
    only for the moment it takes to record it, so a second worker of the project never waits on the
    unique open pass while this one writes."""
    reader = ocr_reader(profile)
    async with async_session_factory()() as session, project_tx(session, project):
        run_id = await open_run(
            session,
            project,
            trigger='region_pass',
            reader=reader.name,
            reader_version=reader.version,
            created_by='curation-detection-worker',
        )
        await finish_run(session, project, run_id, counts)
    return run_id


async def _text_gate(
    session: AsyncSession, project: uuid.UUID, boxes: Sequence[RegionBox]
) -> _TextGate:
    profile = get_active_region_profile()
    gate = _TextGate(
        await project_mode(session, project), await region_text_marked(session, project)
    )
    counts = _pass_counts(boxes)
    admitted = text_admitted(gate.mode, marked=gate.marked)
    if profile is None or not counts['boxes_read'] or not admitted:
        return gate
    return replace(gate, run_id=await _record_pass(project, profile, counts))


class _Analysers:
    """The analyser ids of one transaction, one lookup per distinct (kind, name, version)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._ids: dict[tuple[str, str, str], int] = {}

    async def get(self, key: tuple[str, str, str], params: Mapping[str, Any] | None = None) -> int:
        if key not in self._ids:
            kind, name, version = key
            self._ids[key] = await get_or_create_analyser(
                self._session,
                kind=kind,
                name=name,
                version=version,
                params=params or {},
                config_ref=params,
            )
        return self._ids[key]


async def _vlm_answers(
    task: _ItemTask, item_key: int, analysers: _Analysers, pack_stamp: str | None
) -> list[ResultWrite]:
    """The combined call's class opinion and assist answer of this task, as result rows."""
    writes: list[ResultWrite] = []
    if task.opinion_row is not None:
        identity = task.vlm_identity
        key, params = vlm_analyser_key(
            identity.model if identity is not None else 'vlm',
            pack_stamp,
            identity.endpoint_ref if identity is not None else '',
        )
        analyser = await analysers.get(key, params)
        writes.append(
            ResultWrite(
                'class_opinions',
                [{'item_key': item_key, 'analyser_id': analyser, **task.opinion_row}],
            )
        )
    if task.assist_row is not None and task.assist_meta is not None:
        key, params = assist_analyser_key(task.assist_meta)
        analyser = await analysers.get(key, params)
        writes.append(
            ResultWrite(
                'assist_answers',
                [{'item_key': item_key, 'analyser_id': analyser, **task.assist_row}],
            )
        )
    return writes


async def _item_result(
    task: _ItemTask,
    item_key: int,
    analysers: _Analysers,
    region_analyser: int,
    boxes: Sequence[RegionBox],
    pack_stamp: str | None,
    gate: _TextGate,
) -> tuple[RegionItemResult | None, list[ResultWrite]]:
    """What one task writes: its boxes and results (``RegionItemResult``) when it decided a box list,
    else only the item-level rows (a status-only write replaces no box)."""
    outcome = region_outcome(task.update_doc)
    if task.pending_boxes is not None:
        if task.pending_status is not None:
            status = task.pending_status
        elif task.pending_empty_status is not None:
            status = derive_status(boxes, empty_status=task.pending_empty_status)
        else:
            raise ValueError('a box-list write needs a status or an empty-list status')
        outcome['status'] = status
        stamp_outcome(
            task.update_doc, status=status, count=sum(b.state == 'accepted' for b in boxes)
        )
    chain = list(task.detection_trace) or list(outcome.get('detector_chain') or [])
    row = {
        'item_key': item_key,
        'analyser_id': region_analyser,
        'status': _plain(outcome['status']),
        'reason': outcome.get('reason'),
        'verified': outcome.get('verified'),
        'verified_at': _timestamp(outcome.get('verified_at')),
        'verifier': outcome.get('verifier'),
        'verifier_version': outcome.get('verifier_version'),
        'auto_confirmed': outcome.get('auto_confirmed'),
        'visible': outcome.get('visible'),
        'skip_verify': outcome.get('skip_verify'),
        'gate_skip': outcome.get('gate_skip'),
        'detector_chain': chain,
        'set_complete': None,
        # The poll's "spent" rule (a write after an assist job started) reads it.
        'detected_at': datetime.now(UTC),
    }
    results = [ResultWrite('item_region_results', [row])]
    results += await _vlm_answers(task, item_key, analysers, pack_stamp)
    if task.pending_boxes is None:
        return None, results
    new_boxes = []
    for box in boxes:
        measure = task.box_quality.get(box.box_id)
        texts = []
        for reading in gate.admit(_box_texts(box, task, gate.run_id)):
            analyser = await analysers.get(reading.pop('analyser'))
            texts.append({'analyser_id': analyser, **reading})
        new_boxes.append(
            NewBox(
                bbox=box.bbox_norm,
                state=box.state,
                score=box.score,
                detector=box.detector,
                detector_version=box.detector_version,
                source=box.source,
                confidence=box.confidence,
                rejection_reason=box.rejection_reason,
                texts=texts,
                sharpness=None if measure is None else measure.sharpness,
                exposure_dark=None if measure is None else measure.dark,
                exposure_bright=None if measure is None else measure.bright,
            )
        )
    return RegionItemResult(item_key, region_analyser, new_boxes, results), []


def _merge_writes(*groups: Sequence[ResultWrite]) -> list[ResultWrite]:
    by_table: dict[str, list[Mapping[str, Any]]] = {}
    for group in groups:
        for write in group:
            by_table.setdefault(write.table, []).extend(write.rows)
    return [ResultWrite(table, rows) for table, rows in by_table.items()]


async def _live_tasks(
    session: AsyncSession, project: uuid.UUID, tasks: Sequence[_ItemTask]
) -> dict[int, _ItemTask]:
    """The tasks whose item still exists and still has the status the task was fetched with, by item
    key, read under the item locks. A result for another status was computed against a state the item
    has left (an earlier pass or a duplicate consumer wrote it): writing it would re-stamp the item."""
    keys = await item_keys_by_crop_id(session, project, [t.crop_id for t in tasks])
    locked = set(await lock_items(session, sorted(keys.values())))
    statuses = await current_statuses(session, sorted(locked))
    live: dict[int, _ItemTask] = {}
    for t in tasks:
        key = keys.get(t.crop_id)
        if key in locked and statuses[key] == (
            _plain(t.region_status) if t.region_status else None
        ):
            live[key] = t
        else:
            logger.info(
                'region_write_stale_skip', crop_id=t.crop_id, fetched_status=t.region_status
            )
    return live


async def _without_held_answers(
    session: AsyncSession, live: Mapping[int, _ItemTask]
) -> dict[int, _ItemTask]:
    """``live`` with no class answer for an item in the frozen test holdout (read under the item locks). A
    task reads the holdout before the VLM call, so a person may have frozen the item since: an answer written
    now would replace the one the item was frozen with. The region result is written either way."""
    held = await held_out_among(session, sorted(live))
    return {k: replace(t, opinion_row=None) if k in held else t for k, t in live.items()}


async def _store_vectors(
    session: AsyncSession,
    project: uuid.UUID,
    live: Mapping[int, _ItemTask],
    boxes: Mapping[int, Sequence[RegionBox]],
    box_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Store the vectors this pass computed for its accepted boxes in the project's primary box space,
    keyed onto the ids the write gave the boxes. A project with no such space stores none."""
    ids_by_item: dict[int, list[str]] = defaultdict(list)
    for row in box_rows:
        ids_by_item[row['item_key']].append(row['box_id'])
    wanted: dict[tuple[int, str], Sequence[float]] = {}
    for key, task in live.items():
        for box, box_id in zip(boxes.get(key, ()), ids_by_item[key], strict=True):
            vector = task.box_vectors.get(box.box_id)
            if vector is not None and box.state == 'accepted':
                wanted[(key, box_id)] = vector
    if not wanted:
        return
    space = await get_primary_space(session, project, Target.BOX)
    if space is None:
        logger.error('region_box_embeddings_refused', error='no box space', n=len(wanted))
        return
    box_keys = await box_keys_of_items(session, {k for k, _ in wanted})
    await replace_box_vectors(
        session,
        project,
        space.space_key,
        [(box_keys[k], v) for k, v in wanted.items() if k in box_keys],
    )


async def _store_item_lines(
    session: AsyncSession,
    project: uuid.UUID,
    live: Mapping[int, _ItemTask],
    analysers: _Analysers,
) -> None:
    """Replace the item-crop OCR lines (and their word copy) of the items this pass read; an item
    whose read failed (no ``item_text_update``) keeps what it had."""
    lines = {
        key: list(task.item_text_update.get(ITEM_TEXT_LINES_FIELD) or [])
        for key, task in live.items()
        if task.item_text_update
    }
    if lines:
        reader = await analysers.get(_ITEM_TEXT_READER)
        await replace_item_lines(session, project, reader, lines)


async def _bulk_update_one_project(tasks: list[_ItemTask]) -> tuple[int, int]:
    """One transaction for the tasks of one (already-bound) project.

    Returns ``(n_written, n_skipped)``: ``n_skipped`` counts tasks with nothing to write and tasks
    dropped as stale or deleted.
    """
    eligible = [t for t in tasks if t.update_doc or t.pending_boxes is not None]
    if not eligible:
        return 0, len(tasks)
    project = current_project_id()
    profile_name, profile_revision, pack_stamp = _current_config_stamp()
    # Marked before the write: a skipped (stale) task only costs one idempotent rescore.
    await near_dup_pending.enqueue_pending_bound(
        'item', [t.crop_id for t in eligible if t.pending_boxes is not None], 'boxes_changed'
    )
    vectors_ok = any(t.box_vectors for t in eligible)
    if vectors_ok:
        try:
            await require_encoder_for(Target.BOX)
        except EmbeddingSpaceError as exc:
            # The vectors were made by the crop encoder; this project's box space is another model's.
            # They are written nowhere (the boxes themselves land); the refusal says what to do.
            logger.error('region_box_embeddings_refused', error=exc.detail)
            vectors_ok = False
    async with async_session_factory()() as session, project_tx(session, project):
        live = await _live_tasks(session, project, eligible)
        if not live:
            return 0, len(tasks)
        live = await _without_held_answers(session, live)
        analysers = _Analysers(session)
        region_analyser = await analysers.get(
            ('region_stage', profile_name or NO_PROFILE_ANALYSER, str(profile_revision or 0)),
            {'profile': profile_name, 'revision': profile_revision, 'pack': pack_stamp},
        )
        items: list[RegionItemResult] = []
        loose: list[ResultWrite] = []
        boxes: dict[int, list[RegionBox]] = {}
        finals = {key: _final_boxes(task) for key, task in live.items()}
        gate = await _text_gate(session, project, [b for kept in finals.values() for b in kept])
        for key, task in live.items():
            kept = finals[key]
            item, results = await _item_result(
                task, key, analysers, region_analyser, kept, pack_stamp, gate
            )
            loose += results
            if item is not None:
                items.append(item)
                boxes[key] = kept
        prepared = (
            await prepare_region_write(session, items) if items else RegionPrepared([], [], ())
        )
        await apply(
            session,
            project,
            results=_merge_writes(prepared.writes, loose),
            item_keys=sorted(live),
            context=await fold_context(session, project),
        )
        await _store_item_lines(session, project, live, analysers)
        if vectors_ok:
            rows = next((w.rows for w in prepared.writes if w.table == 'region_boxes'), [])
            await _store_vectors(session, project, live, boxes, rows)
    written = list(live.values())
    await _publish_region_events(written)
    return len(written), len(tasks) - len(written)


# Task #92 — module-level lazy client for the publish endpoint. Reused
# across calls so we don't tear down the connection pool every batch.
# S-3: fall back to whatever env var already names the API base — the
# detection worker's own OP_API_BASE_URL/OP_API (used elsewhere for the
# same host:port) is a zero-config default instead of requiring a
# fourth, worker-specific env var just for this.
_EVENT_API_URL = (
    os.environ.get('OP_EVENT_API_URL')
    or os.environ.get('OP_API_BASE_URL')
    or os.environ.get('OP_API')
    or ''
).rstrip('/')


@cache
def event_client() -> httpx.AsyncClient | None:
    """The one client of the publish route, carrying the worker's service key (``events.publish``), made
    on first use (``functools.cache``). ``None`` when the key file is missing or wrong: the route would
    refuse every event, so none is sent, and the reason is logged once (events are advisory; the
    worker's own work goes on)."""
    try:
        headers = service_keys.authorization_header()
    except service_keys.ServiceKeyUnavailableError as exc:
        logger.error('event_publish_disabled_no_service_key', error=str(exc))
        return None
    return httpx.AsyncClient(timeout=2.0, headers=headers)


async def _publish_region_events(written: list[_ItemTask]) -> None:
    """Fire one ``crop.region_verified`` event per written crop.

    Disabled when ``OP_EVENT_API_URL`` is unset (e.g. test harness or
    pre-task-92 deployments) or when the worker has no service key. Never raises.
    """
    if not _EVENT_API_URL or not written:
        return
    client = event_client()
    if client is None:
        return
    url = f'{_EVENT_API_URL}{project_api_base()}/events/publish'
    for t in written:
        outcome = region_outcome(t.update_doc or {})
        region_status = outcome.get('status')
        if not region_status:
            continue
        body = region_event_payload(
            t.crop_id, region_status=region_status, region_count=outcome.get('count')
        )
        try:
            await client.post(url, json=body, timeout=2.0)
        except httpx.HTTPError as exc:  # advisory event: a missed one never fails the worker
            logger.warning('region_event_publish_failed', crop_id=t.crop_id, error=str(exc))


# =============================================================================
# Sentinel + main loop
# =============================================================================
