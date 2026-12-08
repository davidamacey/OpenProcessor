"""Writes of the meanings build (INTERFACE section 12, statements B4, B5 and B7, and the details rows).

Every function takes a session inside ``project_tx`` and never commits. A write is the difference: a row
that already holds what the build computed is not written, so a re-run after one phrase edit changes only
the rows of that meaning (each function returns what it wrote, and the tests count it).

B4b, :func:`write_keep_out_difference`, keeps the ``meaning_keep_out`` rows of the batch's photos (the
photos a utility meaning keeps out of created outputs without listing them) equal to the build's.

B5, the ledger rows of a batch, is :func:`src.db.repos.analysers.record_ledger`; the refold of
``membership_state`` for the pairs an edge change touched is
:func:`src.db.repos.gallery_state.store_memberships`, called by the build once per batch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from sqlalchemy import ARRAY, BigInteger, bindparam, func, text

from src.db.models.library_advanced import EventMeaning, MeaningDetail, MeaningKeepOut
from src.db.repos.results import ResultWrite, upsert_results
from src.db.repos.upserts import upsert_distinct


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
Pair = tuple[int, int]
"""``(meaning entity key, photo key)``."""

# B4 read: the machine edges of a batch of photos to meaning entities (ix_entity_edges_subject)
_EXISTING = text(
    """SELECT entity_key, subject_key, analyser_id, weight FROM entity_edges
WHERE project_id = :project AND subject_kind = 'photo' AND subject_key = ANY(:photos)
  AND entity_key = ANY(:meanings)"""
).bindparams(bindparam('photos', type_=_KEYS), bindparam('meanings', type_=_KEYS))

# B4 delete: whole primary keys, the analyser included; read by pk_entity_edges or ix_entity_edges_subject
_DELETE = text(
    """DELETE FROM entity_edges e
USING unnest(CAST(:entities AS bigint[]), CAST(:photos AS bigint[]), CAST(:analysers AS bigint[]))
  AS d(entity_key, subject_key, analyser_id)
WHERE e.entity_key = d.entity_key AND e.subject_kind = 'photo' AND e.subject_key = d.subject_key
  AND e.analyser_id = d.analyser_id AND e.project_id = :project"""
)

# B7 read: the stored event matches of a batch of events (primary key of event_meanings)
_EVENT_EXISTING = text(
    """SELECT entity_key, meaning_entity_key, analyser_id, score, share FROM event_meanings
WHERE project_id = :project AND entity_key = ANY(:events)"""
).bindparams(bindparam('events', type_=_KEYS))
_EVENT_DELETE = text(
    """DELETE FROM event_meanings e
USING unnest(CAST(:events AS bigint[]), CAST(:meanings AS bigint[])) AS d(entity_key, meaning_entity_key)
WHERE e.entity_key = d.entity_key AND e.meaning_entity_key = d.meaning_entity_key
  AND e.project_id = :project"""
)

# B4b read: the keep-out rows of a batch of photos (pk_meaning_keep_out, led by the photo)
_KEEP_OUT_EXISTING = text(
    """SELECT photo_key, entity_key, score FROM meaning_keep_out
WHERE project_id = :project AND photo_key = ANY(:photos)"""
).bindparams(bindparam('photos', type_=_KEYS))
# B4b delete: whole primary keys; the photo list leads the probe of pk_meaning_keep_out (an unnest join
# alone is estimated at 1,000 rows and hashed against the whole table)
_KEEP_OUT_DELETE = text(
    """DELETE FROM meaning_keep_out k
WHERE k.project_id = :project AND k.photo_key = ANY(CAST(:photos AS bigint[]))
  AND (k.photo_key, k.entity_key) IN (
    SELECT * FROM unnest(CAST(:photos AS bigint[]), CAST(:entities AS bigint[])))"""
)

_TOUCH: Final = text('UPDATE meaning_details SET updated_at = now() WHERE project_id = :project')


def _real(value: float) -> float:
    """``value`` as the ``real`` column stores it, so a stored number compares equal to its source."""
    return float(np.float32(value))


@dataclass(frozen=True)
class EdgePlan:
    """What one batch changes: whole keys to delete, rows to upsert, and the pairs that changed."""

    delete: list[tuple[int, int, int]] = field(default_factory=list)
    upsert: list[tuple[int, int, float]] = field(default_factory=list)
    changed: set[Pair] = field(default_factory=set)


@dataclass(frozen=True)
class EdgeWrite:
    """The rows one batch wrote: a count for each kind of change and the pairs to refold."""

    inserted: int
    updated: int
    removed: int
    pairs: list[Pair]


def plan_edges(
    existing: Mapping[Pair, Sequence[tuple[int, float | None]]],
    wanted: Mapping[Pair, float],
    analyser_id: int,
) -> EdgePlan:
    """The difference between the stored edges of a batch and the matches just computed.

    ``existing`` maps a pair to its ``(analyser, weight)`` rows; ``wanted`` maps a pair to the score it
    should hold. A pair that is no longer wanted loses every row. A wanted pair keeps a row that already
    has the score, whichever revision's analyser wrote it (the analyser is in the key, so re-keying the
    rows of a meaning nobody edited would rewrite them all), drops any other row of the pair, and gets
    one upsert under ``analyser_id`` when no row has the score."""
    delete: list[tuple[int, int, int]] = []
    upsert: list[tuple[int, int, float]] = []
    changed: set[Pair] = set()
    for pair, rows in existing.items():
        if pair not in wanted:
            delete.extend((*pair, analyser) for analyser, _weight in rows)
            changed.add(pair)
    for pair, score in wanted.items():
        rows = existing.get(pair, ())
        target = _real(score)
        kept = next((analyser for analyser, weight in rows if weight == target), None)
        # a row of the current analyser with another score is updated by the upsert, not deleted
        drop = [
            analyser
            for analyser, _weight in rows
            if analyser != (analyser_id if kept is None else kept)
        ]
        delete.extend((*pair, analyser) for analyser in drop)
        if kept is None:
            upsert.append((*pair, target))
        if drop or kept is None:
            changed.add(pair)
    return EdgePlan(sorted(delete), sorted(upsert), changed)


async def existing_edges(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    meaning_keys: Sequence[int],
) -> dict[Pair, list[tuple[int, float | None]]]:
    """B4, read half: the machine edges between these photos and these meaning entities, by pair."""
    if not photo_keys or not meaning_keys:
        return {}
    found: dict[Pair, list[tuple[int, float | None]]] = {}
    rows = await session.execute(
        _EXISTING,
        {
            'project': project,
            'photos': sorted(set(photo_keys)),
            'meanings': sorted(set(meaning_keys)),
        },
    )
    for r in rows:
        weight = None if r.weight is None else float(r.weight)
        found.setdefault((r.entity_key, r.subject_key), []).append((r.analyser_id, weight))
    return found


async def write_edge_difference(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    analyser_id: int,
    meaning_keys: Sequence[int],
    photo_keys: Sequence[int],
    wanted: Mapping[Pair, float],
) -> EdgeWrite:
    """B4: bring the edges of ``photo_keys`` to meaning entities (``meaning_keys``, every one the
    project has, active or not) to ``wanted``, writing only the rows that differ.

    The caller holds the entities and the photos (lock ranks 4 and 5) and refolds the returned pairs
    with ``store_memberships`` once for the batch."""
    existing = await existing_edges(session, project, photo_keys, meaning_keys)
    plan = plan_edges(existing, wanted, analyser_id)
    if plan.delete:
        await session.execute(
            _DELETE,
            {
                'project': project,
                'entities': [e for e, _p, _a in plan.delete],
                'photos': [p for _e, p, _a in plan.delete],
                'analysers': [a for _e, _p, a in plan.delete],
            },
        )
    await upsert_results(
        session,
        project,
        [
            ResultWrite(
                'entity_edges',
                [
                    {
                        'entity_key': e,
                        'subject_kind': 'photo',
                        'subject_key': p,
                        'analyser_id': analyser_id,
                        'weight': w,
                    }
                    for e, p, w in plan.upsert
                ],
            )
        ],
    )
    had = {(e, p) for e, p, _w in plan.upsert if (e, p) in existing}
    return EdgeWrite(
        inserted=len(plan.upsert) - len(had),
        updated=len(had),
        removed=len({(e, p) for e, p, _a in plan.delete} - {(e, p) for e, p, _w in plan.upsert}),
        pairs=sorted(plan.changed),
    )


async def write_keep_out_difference(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    photo_keys: Sequence[int],
    wanted: Mapping[Pair, float],
) -> int:
    """B4b: bring the ``meaning_keep_out`` rows of ``photo_keys`` to ``wanted`` (``(meaning entity key,
    photo key)`` to the score), writing only the rows that differ; the rows written or deleted.

    Every row of these photos that is not wanted goes, whichever meaning it names (a meaning the
    document dropped, or a limit that moved above the photo's score). The caller holds the photos."""
    if not photo_keys:
        return 0
    stored = {
        (int(r.entity_key), int(r.photo_key)): float(r.score)
        for r in await session.execute(
            _KEEP_OUT_EXISTING, {'project': project, 'photos': sorted(set(photo_keys))}
        )
    }
    gone = sorted(pair for pair in stored if pair not in wanted)
    if gone:
        await session.execute(
            _KEEP_OUT_DELETE,
            {
                'project': project,
                'photos': [p for _e, p in gone],
                'entities': [e for e, _p in gone],
            },
        )
    rows: list[dict[str, Any]] = [
        {'photo_key': p, 'entity_key': e, 'project_id': project, 'score': _real(score)}
        for (e, p), score in sorted(wanted.items())
        if stored.get((e, p)) != _real(score)
    ]
    await upsert_distinct(session, MeaningKeepOut, rows, key=('photo_key', 'entity_key'))
    return len(rows) + len(gone)


@dataclass(frozen=True)
class EventWrite:
    """The ``event_meanings`` rows one batch of events wrote."""

    written: int
    removed: int


async def replace_event_meanings(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    analyser_id: int,
    event_keys: Sequence[int],
    wanted: Mapping[Pair, tuple[float, float | None]],
) -> EventWrite:
    """B7: make the matches of these events ``wanted`` (``(event key, meaning key)`` to ``(score,
    share)``); a stored row that is no longer wanted is deleted, a row that already holds the same
    numbers and analyser is left alone."""
    if not event_keys:
        return EventWrite(0, 0)
    stored = {
        (r.entity_key, r.meaning_entity_key): (r.analyser_id, r.score, r.share)
        for r in await session.execute(
            _EVENT_EXISTING, {'project': project, 'events': sorted(set(event_keys))}
        )
    }
    gone = sorted(pair for pair in stored if pair not in wanted)
    if gone:
        await session.execute(
            _EVENT_DELETE,
            {
                'project': project,
                'events': [e for e, _m in gone],
                'meanings': [m for _e, m in gone],
            },
        )
    rows: list[dict[str, Any]] = [
        {
            'entity_key': e,
            'meaning_entity_key': m,
            'project_id': project,
            'score': score,
            'share': share,
            'analyser_id': analyser_id,
        }
        for (e, m), (score, share) in sorted(wanted.items())
        if stored.get((e, m))
        != (analyser_id, _real(score), None if share is None else _real(share))
    ]
    await upsert_distinct(session, EventMeaning, rows, key=('entity_key', 'meaning_entity_key'))
    return EventWrite(len(rows), len(gone))


async def upsert_details(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """The ``meaning_details`` rows (``entity_key``, ``meaning_kind``, ``mode``, ``active``,
    ``document_revision``); a row that holds the same values is not written."""
    return await upsert_distinct(
        session,
        MeaningDetail,
        [{'project_id': project, **r} for r in rows],
        key=('entity_key',),
        no_compare=('updated_at',),
        set_extra={'updated_at': func.now()},
    )


async def touch_details(session: AsyncSession, project: uuid.UUID) -> None:
    """Move ``updated_at`` of every details row of the project: what ``last_run_at`` of the status
    answer reads, so a run that changed nothing still says when it ran (at most 300 rows)."""
    await session.execute(_TOUCH, {'project': project})


__all__ = [
    'EdgePlan',
    'EdgeWrite',
    'EventWrite',
    'Pair',
    'existing_edges',
    'plan_edges',
    'replace_event_meanings',
    'touch_details',
    'upsert_details',
    'write_edge_difference',
]
