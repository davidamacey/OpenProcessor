"""A stand-in for the record under the detection worker: it polls and writes the way the repositories do.

The worker's database calls are replaced one by one (the poll, the item locks, the statuses, the box
replacement, ``apply``, the vectors), and every row the writer hands to ``apply`` is kept per item, so a
test asserts on the rows the record would hold (``item_region_results``, ``region_boxes``,
``box_texts``, ``class_opinions``), never on a document. The box ids are planned by the real pure rule
(:func:`src.db.repos.region_results.plan_box_ids`) and the rows are built by the repository's own row
builder. The SQL itself is covered by ``tests/db/test_region_writes.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from scripts.curation.worker import bulk_writer, cascade
from src.config import RegionStatus
from src.db.repos.region_results import PendingRegionItem, RegionPrepared, _writes, plan_box_ids
from src.domain.region_boxes import RegionBox, read_boxes
from src.services.curation.plate_text_mode import marks_plate_text


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pytest

    from src.db.repos.region_results import RegionItemResult
    from src.db.repos.results import ResultWrite


PROJECT = uuid.uuid4()
PENDING = {
    RegionStatus.PENDING_DETECTION.value,
    RegionStatus.PENDING_VERIFICATION.value,
}


@dataclass
class ItemWrite:
    """What one ``apply`` call stored for one item: its rows by table."""

    crop_id: str
    item_key: int
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def result(self) -> dict[str, Any]:
        """The item's ``item_region_results`` row."""
        (row,) = self.rows['item_region_results']
        return row

    @property
    def status(self) -> str:
        return str(self.result['status'])

    @property
    def boxes(self) -> list[dict[str, Any]]:
        """The ``region_boxes`` rows, each with its ``box_texts`` rows under ``texts``."""
        texts = self.rows.get('box_texts', [])
        return [
            {**box, 'texts': [t for t in texts if t['box_id'] == box['box_id']]}
            for box in self.rows.get('region_boxes', [])
        ]

    def table(self, name: str) -> list[dict[str, Any]]:
        return self.rows.get(name, [])


@dataclass
class _Stored:
    key: int
    crop_id: str
    doc: Mapping[str, Any]
    status: str | None
    box_seq: int = 0
    region_seq: int = 0
    written_at: int | None = None
    boxes: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class _AssistJob:
    """A non-terminal assist job: its params' ``verify`` and its ``job_items`` (crop ids)."""

    verify: str
    crop_ids: frozenset[str]
    started_at: int


class RecordStandIn:
    """The record of a few items, seeded from item documents (their status, class, box and boxes)."""

    def __init__(self, seeds: Mapping[str, Mapping[str, Any]]) -> None:
        self._items: dict[int, _Stored] = {}
        for n, (crop_id, doc) in enumerate(seeds.items(), start=1):
            stored = _Stored(
                n,
                crop_id,
                doc,
                doc.get('region_status'),
                box_seq=int(doc.get('region_box_seq') or 0),
            )
            for box in read_boxes(dict(doc)):
                stored.boxes[box.box_id] = _box_row(box)
            self._items[n] = stored
        self.held = {c for c, doc in seeds.items() if doc.get('test_holdout')}
        self.calls: list[str] = []
        self.writes: list[ItemWrite] = []
        self.prepared: list[RegionItemResult] = []
        self.vectors: list[tuple[str, str, Sequence[float]]] = []
        self.analysers: dict[int, tuple[str, str, str]] = {}
        self.analyser_params: dict[int, dict[str, Any]] = {}
        self.analyser_refs: dict[int, dict[str, Any]] = {}
        self.item_lines: dict[str, tuple[tuple[str, str, str], list[Any]]] = {}
        # the mode hook and the region pass the writer records; a test sets the profile and the mode
        self.profile: Any = None
        self.text_mode = 'raw'
        self.passes: list[dict[str, int]] = []
        self.pass_id = uuid.uuid4()
        self._box_keys: dict[tuple[int, str], int] = {}
        self._jobs: list[_AssistJob] = []

    def start_assist_job(self, verify: str, crop_ids: Sequence[str]) -> None:
        """A running assist job whose ``job_items`` hold ``crop_ids`` and whose params carry ``verify``.
        An item written after this call has spent the choice (the poll's rule: a region write after
        the job's start)."""
        self._jobs.append(_AssistJob(verify, frozenset(crop_ids), len(self.writes)))

    def _run_verify(self, item: _Stored) -> str | None:
        for job in reversed(self._jobs):
            spent = item.written_at is not None and item.written_at >= job.started_at
            if item.crop_id in job.crop_ids and not spent:
                return job.verify
        return None

    def freeze(self, crop_id: str) -> None:
        """A person freezes the item into the test holdout, whatever a task read of it before."""
        self.held.add(crop_id)

    def status(self, crop_id: str) -> str | None:
        """The item's stored region status now."""
        return self._by_crop(crop_id).status

    def reset(self, crop_id: str, status: str) -> None:
        """Put an item back to ``status`` with no box, as a requeue does."""
        item = self._by_crop(crop_id)
        item.status, item.boxes = status, {}

    def stored_boxes(self, crop_id: str) -> list[dict[str, Any]]:
        """The item's stored ``region_boxes`` rows now, in id order of writing."""
        return list(self._by_crop(crop_id).boxes.values())

    def writes_of(self, crop_id: str) -> list[ItemWrite]:
        return [w for w in self.writes if w.crop_id == crop_id]

    def _by_crop(self, crop_id: str) -> _Stored:
        return next(i for i in self._items.values() if i.crop_id == crop_id)

    def _pending_item(self, item: _Stored) -> PendingRegionItem:
        doc = item.doc
        return PendingRegionItem(
            item_key=item.key,
            crop_id=item.crop_id,
            image_id=str(doc.get('image_id') or f'img-{item.crop_id}'),
            storage_key='photo.jpg',
            bbox=tuple(doc.get('bbox_norm') or (0.0, 0.0, 1.0, 1.0)),
            status=str(item.status),
            class_name=doc.get('class_name'),
            proposal_name=doc.get('proposal_name'),
            class_source=doc.get('class_source'),
            class_confidence=doc.get('confidence'),
            class_validated=bool(doc.get('class_validated')),
            holdout=bool(doc.get('test_holdout')),
            region_revision=1 + item.region_seq,
            box_seq=item.box_seq,
            run_verify=self._run_verify(item),
            boxes=tuple(_domain_box(r) for r in item.boxes.values()),
        )

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace the repository calls of the worker's poll (``cascade``) and writer (``bulk_writer``)."""

        async def poll(
            _s: Any,
            _project: Any,
            *,
            limit: int,
            busy: Sequence[str] = (),
            parent_classes: Sequence[str] = (),
        ) -> list[PendingRegionItem]:
            self.calls.append('poll')
            parents = {p.lower() for p in parent_classes}
            out = []
            for item in self._items.values():
                if item.status not in PENDING or item.crop_id in busy:
                    continue
                names = {str(item.doc.get('class_name') or '').lower()}
                names.add(str(item.doc.get('proposal_name') or '').lower())
                if parents and not parents & names:
                    continue
                out.append(self._pending_item(item))
            return out[:limit]

        async def keys(_s: Any, _p: Any, ids: Any) -> dict[str, int]:
            return {i.crop_id: i.key for i in self._items.values() if i.crop_id in set(ids)}

        async def lock(_s: Any, item_keys: Any) -> list[int]:
            self.calls.append('lock')
            return sorted(k for k in item_keys if k in self._items)

        async def statuses(_s: Any, item_keys: Any) -> dict[int, str | None]:
            self.calls.append('status')
            return {k: self._items[k].status for k in item_keys}

        async def held_out(_s: Any, item_keys: Any) -> set[int]:
            return {k for k in item_keys if self._items[k].crop_id in self.held}

        async def prepare(_s: Any, items: Sequence[RegionItemResult]) -> RegionPrepared:
            self.calls.append('prepare')
            self.prepared = list(items)
            live = sorted((i for i in items if i.item_key in self._items), key=lambda i: i.item_key)
            plans, seqs = {}, {}
            for item in live:
                stored = self._items[item.item_key]
                plans[item.item_key] = plan_box_ids(
                    {bid: tuple(row['bbox']) for bid, row in stored.boxes.items()},
                    {},
                    [b.bbox for b in item.boxes],
                    box_seq=stored.box_seq,
                )
                seqs[item.item_key] = stored.region_seq + 1
                # The repository deletes a stored machine box the new pass does not carry on.
                stored.boxes = {
                    b: r for b, r in stored.boxes.items() if b in plans[item.item_key].ids
                }
            keys_ = [i.item_key for i in live]
            for k in keys_:
                self._items[k].box_seq = plans[k].box_seq
            return RegionPrepared(_writes(live, plans, seqs), keys_, ())

        async def apply(_s: Any, _p: Any, *, results: Sequence[ResultWrite], **kw: Any) -> None:
            self.calls.append('apply')
            self._apply(results, kw['item_keys'])

        async def box_keys(_s: Any, item_keys: Any) -> dict[tuple[int, str], int]:
            self.calls.append('box_keys')
            return {
                (k, bid): self._box_key(k, bid) for k in item_keys for bid in self._items[k].boxes
            }

        async def replace(_s: Any, _p: Any, _space: str, rows: Any) -> int:
            self.calls.append('replace')
            by_key = {v: k for k, v in self._box_keys.items()}
            for box_key, vector in rows:
                item_key, box_id = by_key[box_key]
                self.vectors.append((self._items[item_key].crop_id, box_id, vector))
            return len(rows)

        async def item_lines(_s: Any, _p: Any, analyser_id: int, lines: Any) -> None:
            self.calls.append('item_lines')
            for k, rows in lines.items():
                self.item_lines[self._items[k].crop_id] = (self.analysers[analyser_id], list(rows))

        async def analyser(_s: Any, **kw: Any) -> int:
            identity = (kw['kind'], kw['name'], kw['version'])
            for known, existing in self.analysers.items():
                if existing == identity:
                    return known
            self.analysers[len(self.analysers) + 1] = identity
            self.analyser_params[len(self.analysers)] = dict(kw.get('params') or {})
            self.analyser_refs[len(self.analysers)] = dict(kw.get('config_ref') or {})
            return len(self.analysers)

        async def space(*_a: Any) -> Any:
            return type('Space', (), {'space_key': 'box-primary'})()

        async def context(*_a: Any) -> object:
            return object()

        async def nothing(*_a: Any, **_k: Any) -> int:
            return 0

        async def mode(*_a: Any) -> str:
            return self.text_mode

        async def marked(*_a: Any) -> bool:
            return marks_plate_text(self.profile)

        async def record_pass(_project: Any, _profile: Any, counts: Any) -> uuid.UUID:
            self.passes.append(dict(counts))
            return self.pass_id

        @asynccontextmanager
        async def tx(session: Any, _project: Any):
            yield session

        @asynccontextmanager
        async def session():
            yield object()

        for module, replaced in {
            cascade: {
                'pending_region_items': poll,
                'project_tx': tx,
                'async_session_factory': lambda: lambda: session(),
                'current_project_id': lambda: PROJECT,
            },
            bulk_writer: {
                'item_keys_by_crop_id': keys,
                'lock_items': lock,
                'current_statuses': statuses,
                'held_out_among': held_out,
                'prepare_region_write': prepare,
                'apply': apply,
                'box_keys_of_items': box_keys,
                'replace_box_vectors': replace,
                'replace_item_lines': item_lines,
                'get_primary_space': space,
                'get_or_create_analyser': analyser,
                'fold_context': context,
                'project_tx': tx,
                'require_encoder_for': nothing,
                'current_project_id': lambda: PROJECT,
                'async_session_factory': lambda: lambda: session(),
                'project_mode': mode,
                'region_text_marked': marked,
                '_record_pass': record_pass,
                'get_active_region_profile': lambda: self.profile,
            },
        }.items():
            for name, fn in replaced.items():
                monkeypatch.setattr(module, name, fn)
        monkeypatch.setattr(bulk_writer.near_dup_pending, 'enqueue_pending_bound', nothing)

    def _box_key(self, item_key: int, box_id: str) -> int:
        return self._box_keys.setdefault((item_key, box_id), len(self._box_keys) + 1)

    def _apply(self, results: Sequence[ResultWrite], item_keys: Sequence[int]) -> None:
        per_item = {k: ItemWrite(self._items[k].crop_id, k) for k in item_keys}
        for write in results:
            for row in write.rows:
                if row['item_key'] in per_item:
                    per_item[row['item_key']].rows.setdefault(write.table, []).append(dict(row))
        for key, item_write in per_item.items():
            item = self._items[key]
            item.written_at = len(self.writes)
            item.status = item_write.status
            if 'region_boxes' in item_write.rows:
                item.region_seq += 1
                item.boxes = {r['box_id']: r for r in item_write.boxes}
        self.writes.extend(per_item.values())


def _box_row(box: RegionBox) -> dict[str, Any]:
    return {
        'box_id': box.box_id,
        'bbox': list(box.bbox_norm),
        'state': box.state,
        'score': box.score,
        'detector': box.detector,
        'detector_version': box.detector_version,
        'source': box.source,
        'confidence': box.confidence,
        'rejection_reason': box.rejection_reason,
        'texts': [],
    }


def _domain_box(row: Mapping[str, Any]) -> RegionBox:
    return RegionBox(
        box_id=row['box_id'],
        bbox_norm=tuple(row['bbox']),
        state=row['state'],
        score=row['score'],
        detector=row['detector'],
        detector_version=row['detector_version'],
        source=row['source'],
        confidence=row['confidence'],
        rejection_reason=row['rejection_reason'],
    )
