"""The fold's output and the one writer of every counted fact (15a section 2.4, 15b section 6.2).

``item_state`` and ``box_state`` are derived. A fold writes only rows that differ (``IS DISTINCT
FROM``), so an unchanged item writes no tuple and a label write is HOT whenever no indexed column
changes (https://www.postgresql.org/docs/18/storage-hot.html); ``updated_at`` moves only with another
column. Callers hold the item locks: no path writes a state row without first holding its ``items`` lock.

:func:`store_states` is the only function that writes ``item_state``, ``box_state``, ``photo_capture``
and ``sum_deltas``, and the only one that deletes counted rows ahead of a cascade. Each write reads the
old and the new values of the counted columns from its own statement (``RETURNING old.x, new.x``,
PostgreSQL 18, https://www.postgresql.org/docs/18/dml-returning.html) and the signed summary deltas are
inserted in the same transaction, so a count follows every write exactly and no writer waits on a
counter. ``tests/storage/test_counted_writers.py`` fails when another module writes these tables.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    DateTime,
    Double,
    Integer,
    SmallInteger,
    Text,
    bindparam,
    delete,
    func,
    literal_column,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.clustering import ClusterActivation, ClusterMembership
from src.db.models.item_state import BoxStateRow, ItemStateRow
from src.db.models.near_dup import NearDupMember, NearDupRun
from src.db.models.photos import Photo, PhotoCapture
from src.db.repos import settings as settings_repo, text_search
from src.db.repos.gallery_state import delete_photo_memberships
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_state import delete_photo_states, is_library, store_photo_states
from src.db.repos.upserts import any_of, fill_template, upsert_returning
from src.domain import tallies
from src.domain.location_policy import capture_row_within
from src.domain.wire_ids import to_uuid


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.fold_state import BoxState, ItemFold, ItemState


def _uuid(value: str | None) -> uuid.UUID | None:
    return None if value is None else uuid.UUID(value)


def item_state_row(project_id: uuid.UUID, item_key: int, s: ItemState) -> dict[str, Any]:
    """The columns of 15a section 2.4. Not stored, because they are derived at read from rows that
    are: the class name (the registry), the deciding claim's labeler and profile, the VLM
    suggestion (its opinion row), ``excluded_by_human`` and the two wire lock flags."""
    return {
        'item_key': item_key,
        'project_id': project_id,
        'photo_key': s.photo_key,
        'crop_id': to_uuid(s.crop_id),
        'bbox': list(s.bbox),
        'area': s.area,
        'rank': s.rank,
        'geometry_source': s.geometry_source,
        'geometry_revision': s.geometry_revision,
        'class_id': s.class_id,
        'class_source': s.class_source,
        'label_source': s.label_source,
        'class_validated': s.class_validated,
        'class_unresolved': s.class_unresolved,
        'class_labeled_at': s.class_labeled_at,
        'class_confidence': s.class_confidence,
        'class_claim_id': s.class_claim_id,
        'class_op_id': _uuid(s.class_op_id),
        'class_opinion_source': s.class_opinion_source,
        'vlm_suggestion_dismissed': s.vlm_suggestion_dismissed,
        'needs_new_class': s.needs_new_class,
        'probe_dismissed_class': s.probe_dismissed_class,
        'excluded': s.excluded,
        'excluded_reason': s.excluded_reason,
        'excluded_at': s.excluded_at,
        'holdout': s.holdout,
        'review_dismissed_at': s.review_dismissed_at,
        'audit_sample': s.audit_sample,
        'audit_outcome': s.audit_outcome,
        'combine_conflict': s.combine_conflict,
        'import_ids': [uuid.UUID(i) for i in s.import_ids] or None,
        'region_status': s.region_status,
        'region_validated': s.region_validated,
        'region_verifier': s.region_verifier,
        'region_label_source': s.region_label_source,
        'region_count': s.region_count,
        'region_rejected_count': s.region_rejected_count,
        'region_max_score': s.region_max_score,
        'region_revision': s.region_revision,
        'region_set_complete': s.region_set_complete,
        'region_seen_seq': s.region_seen_seq,
        'geometry_pinned': s.geometry_pinned,
        'moved_partition_id': _uuid(s.moved_partition_id),
        'moved_cluster_uid': _uuid(s.moved_cluster_uid),
        'created_at': s.created_at,
        'updated_at': s.updated_at,
        'detector_class_name': s.detector_class_name,
        'detector_confidence': s.detector_confidence,
        'vlm_confidence': s.vlm_confidence,
        'vlm_class_empty': s.vlm_class_empty,
        'detector_analyser_id': s.detector_analyser_id,
    }


def box_state_row(
    project_id: uuid.UUID, item_key: int, b: BoxState, box_keys: Mapping[str, int]
) -> dict[str, Any]:
    return {
        'project_id': project_id,
        'item_key': item_key,
        'box_id': b.box_id,
        'box_key': None if b.from_claims_only else box_keys.get(b.box_id),
        'bbox': list(b.bbox),
        'state': b.state,
        'score': b.score,
        'detector': b.detector,
        'detector_version': b.detector_version,
        'source': b.source,
        'bbox_correct': b.bbox_correct,
        'confidence': b.confidence,
        'rejection_reason': b.rejection_reason,
        'text': b.text,
        'text_source': b.text_source,
        'text_choice': b.text_choice,
        'text_disagreement': b.text_disagreement,
        'text_fold': b.text_fold,
        'ordinal': b.ordinal,
        'detected_at': None if b.detected_at is None else datetime.fromisoformat(b.detected_at),
        'text_frame': b.text_frame,
        'text_tier': b.text_tier,
        'text_reader': b.text_reader,
        'text_reader_version': b.text_reader_version,
        'text_conf_char_min': b.text_conf_char_min,
        'text_frames': b.text_frames,
        'text_frames_agree': b.text_frames_agree,
        'text_vote_id': _uuid(b.text_vote_id),
    }


_ABSENT: Final = 'absent'  # NULL in ``old`` exactly when the written row is an insert
_ITEM_COLUMNS: Final = (*tallies.COUNTED_ITEM_COLUMNS, 'area', 'rank')
_BOX_COLUMNS: Final = tallies.COUNTED_BOX_COLUMNS


@dataclass(frozen=True)
class StoreOutcome:
    rows_written: int
    """State rows inserted, changed, or deleted as stale boxes (what ``apply`` reports)."""
    deltas: int
    """Rows inserted into ``sum_deltas``."""


async def count_unresolved(session: AsyncSession, project_id: uuid.UUID) -> int:
    """The items whose class is unresolved: a label or machine class no class can be told for.
    Such an item has no class, so the read is by the class index."""
    found = await session.execute(
        select(func.count())
        .select_from(ItemStateRow)
        .where(
            ItemStateRow.project_id == project_id,
            ItemStateRow.class_id.is_(None),
            ItemStateRow.class_unresolved,
        )
    )
    return int(found.scalar_one())


async def load_ranks(session: AsyncSession, item_keys: Sequence[int]) -> dict[int, int]:
    """The stored rank of each item that has a state row."""
    if not item_keys:
        return {}
    rows = await session.execute(
        select(ItemStateRow.item_key, ItemStateRow.rank).where(
            any_of(ItemStateRow.item_key, item_keys)
        )
    )
    return {r.item_key: r.rank for r in rows}


def _returning(columns: Sequence[str], present_key: str) -> dict[str, str]:
    """``RETURNING old.x AS o_x, new.x AS n_x``: aliased, because two output columns of one name
    cannot both be read back by name (round 3, section 14.1 item 4)."""
    return {
        f'o_{_ABSENT}': f'old.{present_key}',
        **{f'o_{c}': f'old.{c}' for c in columns},
        **{f'n_{c}': f'new.{c}' for c in columns},
    }


def _pair(row: Any, columns: Sequence[str]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    old = (
        None
        if getattr(row, f'o_{_ABSENT}') is None
        else {c: getattr(row, f'o_{c}') for c in columns}
    )
    return old, {c: getattr(row, f'n_{c}') for c in columns}


async def _store_items(
    session: AsyncSession, project_id: uuid.UUID, folds: Mapping[int, ItemFold]
) -> tuple[int, list[tallies.ItemChange]]:
    rows = await upsert_returning(
        session,
        ItemStateRow,
        [item_state_row(project_id, k, f.state) for k, f in sorted(folds.items())],
        key=('item_key',),
        no_compare=('updated_at',),
        returning={'k': 'new.item_key', **_returning(_ITEM_COLUMNS, 'item_key')},
    )
    await _sync_sort_columns(session, rows)
    return len(rows), [
        tallies.ItemChange(*_pair(r, tallies.COUNTED_ITEM_COLUMNS), r.k) for r in rows
    ]


_SYNC_SORT = text(
    'UPDATE items SET sort_area = n.area, sort_rank = n.rank '
    'FROM unnest(:keys, :areas, :ranks) AS n(item_key, area, rank) '
    'WHERE items.item_key = n.item_key '
    'AND (items.sort_area, items.sort_rank) IS DISTINCT FROM (n.area, n.rank)'
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('areas', type_=ARRAY(Integer())),
    bindparam('ranks', type_=ARRAY(SmallInteger())),
)


async def _sync_sort_columns(session: AsyncSession, rows: Sequence[Any]) -> None:
    """``items.sort_area`` and ``sort_rank`` copy the state row's, written only when they change
    (15a section 2.3), so the sort indexes X29 and X30 sit where a label writes nothing."""
    moved = [
        r
        for r in rows
        if getattr(r, f'o_{_ABSENT}') is None or (r.o_area, r.o_rank) != (r.n_area, r.n_rank)
    ]
    if moved:
        await session.execute(
            _SYNC_SORT,
            {
                'keys': [r.k for r in moved],
                'areas': [r.n_area for r in moved],
                'ranks': [r.n_rank for r in moved],
            },
        )


_STALE_BOXES = text(
    'DELETE FROM box_state b WHERE b.item_key = ANY(:items) AND NOT EXISTS ('
    'SELECT 1 FROM unnest(:keep_items, :keep_boxes) AS k(item_key, box_id) '
    'WHERE k.item_key = b.item_key AND k.box_id = b.box_id) '
    'RETURNING b.item_key, b.text_fold, b.detector, b.state'
).bindparams(
    bindparam('items', type_=ARRAY(BigInteger())),
    bindparam('keep_items', type_=ARRAY(BigInteger())),
    bindparam('keep_boxes', type_=ARRAY(Text())),
)


async def _store_boxes(
    session: AsyncSession,
    project_id: uuid.UUID,
    folds: Mapping[int, ItemFold],
    box_keys: Mapping[int, Mapping[str, int]],
) -> tuple[int, list[tallies.BoxChange], set[int]]:
    """Write the box rows that differ and delete the rows of boxes the fold no longer shows.

    Also answers the items whose box texts changed (a ``text_fold`` written, changed or removed)."""
    rows = [
        box_state_row(project_id, k, b, box_keys.get(k, {}))
        for k, f in sorted(folds.items())
        for b in f.boxes
    ]
    written = await upsert_returning(
        session,
        BoxStateRow,
        rows,
        key=('item_key', 'box_id'),
        returning={
            'k': 'new.item_key',
            'o_text_fold': 'old.text_fold',
            'n_text_fold': 'new.text_fold',
            **_returning(_BOX_COLUMNS, 'box_row_key'),
        },
    )
    changes = [tallies.BoxChange(*_pair(r, _BOX_COLUMNS)) for r in written]
    texts = {r.k for r in written if r.o_text_fold != r.n_text_fold}
    stale = (
        await session.execute(
            _STALE_BOXES,
            {
                'items': sorted(folds),
                'keep_items': [r['item_key'] for r in rows],
                'keep_boxes': [r['box_id'] for r in rows],
            },
        )
    ).all()
    removed = [tallies.BoxChange({'detector': g.detector, 'state': g.state}, None) for g in stale]
    texts |= {g.item_key for g in stale if g.text_fold is not None}
    return len(written) + len(removed), [*changes, *removed], texts


async def _delete_items(
    session: AsyncSession, item_keys: Sequence[int] = (), photo_keys: Sequence[int] = ()
) -> tuple[list[tallies.ItemChange], list[tallies.BoxChange]]:
    """Delete the state rows of vanished items (or of every item of ``photo_keys``), answering what
    they counted in. The ``items`` identity rows are the attach step's to delete, not this."""
    boxes = delete(BoxStateRow).returning(BoxStateRow.detector, BoxStateRow.state)
    items = delete(ItemStateRow).returning(
        ItemStateRow.item_key, *(ItemStateRow.__table__.c[c] for c in tallies.COUNTED_ITEM_COLUMNS)
    )
    if photo_keys:
        keys = select(ItemStateRow.item_key).where(any_of(ItemStateRow.photo_key, photo_keys))
        boxes = boxes.where(BoxStateRow.item_key.in_(keys))
        items = items.where(any_of(ItemStateRow.photo_key, photo_keys))
    else:
        boxes = boxes.where(any_of(BoxStateRow.item_key, item_keys))
        items = items.where(any_of(ItemStateRow.item_key, item_keys))
    box_changes = [
        tallies.BoxChange({'detector': r.detector, 'state': r.state}, None)
        for r in await session.execute(boxes)
    ]
    item_changes = [
        tallies.ItemChange(
            {c: getattr(r, c) for c in tallies.COUNTED_ITEM_COLUMNS}, None, r.item_key
        )
        for r in await session.execute(items)
    ]
    return item_changes, box_changes


async def _store_capture(
    session: AsyncSession, project_id: uuid.UUID, capture: Sequence[Mapping[str, Any]]
) -> list[tallies.CaptureChange]:
    """The upsert locks the row it replaces, so of two racing writers (source backfill, location
    purge) the second sees the first's committed row as ``old``: a position moves the ``located``
    count once, with no photo lock (M4)."""
    rows = await upsert_returning(
        session,
        PhotoCapture,
        [{'project_id': project_id, **r} for r in capture],
        key=('photo_key',),
        returning={
            'k': 'new.photo_key',
            'was': 'old.lat IS NOT NULL',
            'now': 'new.lat IS NOT NULL',
        },
    )
    return [tallies.CaptureChange(r.k, r.was, r.now) for r in rows]


async def _delete_captures(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, bool]:
    statement: Any = (
        delete(PhotoCapture)
        .where(any_of(PhotoCapture.photo_key, photo_keys))
        .returning(PhotoCapture.photo_key, literal_column('lat IS NOT NULL').label('located'))
    )
    return {r.photo_key: bool(r.located) for r in await session.execute(statement)}


async def tally_context(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Collection[int],
    item_keys: Collection[int] = (),
) -> tallies.TallyContext:
    """What the counted columns lack (15b section 6.2, item 7): each touched photo's ``source`` (one read
    by primary key), and for the changed ``item_keys`` their memberships in the serving and pending
    partitions of the project's item activations and their groups in the current item near-duplicate
    run (the cluster kinds, lane S6a)."""
    sources: dict[int, str] = {}
    if photo_keys:
        rows = await session.execute(
            select(Photo.photo_key, Photo.source).where(any_of(Photo.photo_key, sorted(photo_keys)))
        )
        sources = {r.photo_key: r.source for r in rows}
    if not item_keys:
        return tallies.TallyContext(sources)
    return tallies.TallyContext(
        sources,
        await _memberships(session, project_id, sorted(item_keys)),
        await _dup_groups(session, project_id, sorted(item_keys)),
    )


async def _memberships(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Sequence[int]
) -> dict[int, list[tallies.Membership]]:
    """The items' clustered memberships in the partitions an item activation names: the activation by
    ``uq_cluster_activations_served_key``, the memberships by the primary key
    ``(partition_id, subject_key)``."""
    activations = await session.execute(
        select(
            ClusterActivation.serving_partition_id, ClusterActivation.pending_partition_id
        ).where(ClusterActivation.project_id == project_id, ClusterActivation.target == 'item')
    )
    partitions = sorted({p for row in activations for p in row if p is not None})
    if not partitions:
        return {}
    rows = await session.execute(
        select(
            ClusterMembership.subject_key,
            ClusterMembership.partition_id,
            ClusterMembership.cluster_uid,
            ClusterMembership.score,
        )
        .where(
            any_of(ClusterMembership.partition_id, partitions),
            any_of(ClusterMembership.subject_key, item_keys),
            ClusterMembership.cluster_uid.is_not(None),
        )
        .order_by(ClusterMembership.subject_key, ClusterMembership.partition_id)
    )
    out: dict[int, list[tallies.Membership]] = {}
    for r in rows:
        out.setdefault(r.subject_key, []).append(
            tallies.Membership(r.partition_id, r.cluster_uid, r.score)
        )
    return out


async def _dup_groups(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Sequence[int]
) -> dict[int, tallies.DupGroup]:
    """The items' ``dedup`` groups of the project's current item run (none: no run, or no group)."""
    run = (
        await session.execute(
            select(NearDupRun.id).where(
                NearDupRun.project_id == project_id,
                NearDupRun.level == 'item',
                NearDupRun.status == 'current',
            )
        )
    ).scalar_one_or_none()
    if run is None:
        return {}
    rows = await session.execute(
        select(NearDupMember.member_id, NearDupMember.group_id).where(
            NearDupMember.run_id == run,
            NearDupMember.purpose == 'dedup',
            any_of(NearDupMember.member_id, item_keys),
        )
    )
    return {r.member_id: tallies.DupGroup(run, r.group_id) for r in rows}


async def tally_placements(
    session: AsyncSession,
    project_id: uuid.UUID,
    placed: Mapping[int, Sequence[tallies.Membership]],
) -> int:
    """Count items in the clusters they were just placed in (a placement at ingest, after the state row
    was written): one read of the items' counted rows, one delta insert. The memberships are already
    inserted; the deltas of later writes find them through :func:`tally_context`."""
    if not placed:
        return 0
    keys = sorted(placed)
    rows = await session.execute(
        select(
            ItemStateRow.item_key,
            *(ItemStateRow.__table__.c[c] for c in tallies.COUNTED_ITEM_COLUMNS),
        ).where(any_of(ItemStateRow.item_key, keys))
    )
    items = [
        tallies.Placed(
            r.item_key, {c: getattr(r, c) for c in tallies.COUNTED_ITEM_COLUMNS}, placed[r.item_key]
        )
        for r in rows
    ]
    context = tallies.TallyContext({}, dup_groups=await _dup_groups(session, project_id, keys))
    deltas = tallies.tally_deltas(tallies.Changes(placed=items), context)
    return await _insert_deltas(session, project_id, deltas)


_DELTA_COLUMNS: Final = (
    ('source', Text), ('class_id', Integer), ('class_source', Text), ('label_source', Text),
    ('class_validated', Boolean), ('excluded', Boolean), ('holdout', Boolean), ('tab', Text),
    ('region_status', Text), ('region_validated', Boolean), ('region_verifier', Text),
    ('detector', Text), ('state', Text), ('located', Boolean), ('photo_key', BigInteger),
    ('partition_id', UUID(as_uuid=True)), ('cluster_uid', UUID(as_uuid=True)),
    ('detector_class_name', Text), ('run_id', UUID(as_uuid=True)),
    ('group_id', UUID(as_uuid=True)),
)  # fmt: skip
_MEASURES: Final = ('m1', 'm2', 'm3', 'm4')
_DELTA_NAMES: Final = ', '.join(name for name, _ in _DELTA_COLUMNS)
_INSERT_DELTAS = text(
    fill_template(
        """INSERT INTO sum_deltas (project_id, kind, @NAMES@, n, m, conf_sum, max_updated)
SELECT :p, u.kind, @UNAMES@, u.n,
       CASE WHEN u.m1 IS NULL THEN NULL ELSE ARRAY[u.m1, u.m2, u.m3, u.m4] END,
       u.conf_sum, u.max_updated
FROM unnest(:kind, @PARAMS@, :n, :m1, :m2, :m3, :m4, :conf_sum, :max_updated)
  AS u(kind, @NAMES@, n, m1, m2, m3, m4, conf_sum, max_updated)""",
        NAMES=_DELTA_NAMES,
        UNAMES=', '.join(f'u.{name}' for name, _ in _DELTA_COLUMNS),
        PARAMS=', '.join(f':{name}' for name, _ in _DELTA_COLUMNS),
    )
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)),
    bindparam('kind', type_=ARRAY(SmallInteger())),
    *(
        bindparam(name, type_=ARRAY(kind() if isinstance(kind, type) else kind))
        for name, kind in _DELTA_COLUMNS
    ),
    bindparam('n', type_=ARRAY(BigInteger())),
    *(bindparam(m, type_=ARRAY(Integer())) for m in _MEASURES),
    bindparam('conf_sum', type_=ARRAY(Double())),
    bindparam('max_updated', type_=ARRAY(DateTime(timezone=True))),
)  # the column list is the constant above; every value is a bound parameter


async def _insert_deltas(
    session: AsyncSession, project_id: uuid.UUID, deltas: Sequence[tallies.Delta]
) -> int:
    """One ``INSERT ... SELECT FROM unnest(...)`` for every delta row of the write (6.2 item 8)."""
    if not deltas:
        return 0
    keyed = [dict(d.key) for d in deltas]
    params: dict[str, Any] = {
        'p': project_id,
        'kind': [d.kind for d in deltas],
        'n': [d.n for d in deltas],
        **{name: [k.get(name) for k in keyed] for name, _ in _DELTA_COLUMNS},
        **{m: [None if d.m is None else d.m[i] for d in deltas] for i, m in enumerate(_MEASURES)},
        'conf_sum': [d.conf_sum for d in deltas],
        'max_updated': [d.max_updated for d in deltas],
    }
    await session.execute(_INSERT_DELTAS, params)
    return len(deltas)


# one array bind for the keys, so a batch of any size stays one statement under the protocol's limit of
# 65,535 bind parameters (seven per row as a VALUES list stopped at 9,362 photos)
_ADD_ZERO_COUNTS = text(
    'INSERT INTO photo_counts (photo_key, project_id, items, labeled, validated, unlabeled, '
    'in_holdout) SELECT u.k, :p, 0, 0, 0, 0, 0 FROM unnest(:keys) AS u(k) ORDER BY u.k '
    'ON CONFLICT (photo_key) DO NOTHING'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())), bindparam('p', type_=UUID(as_uuid=True)))


async def _add_zero_counts(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> None:
    """The photo's ``photo_counts`` base row: a new key no other transaction can hold."""
    await session.execute(_ADD_ZERO_COUNTS, {'p': project_id, 'keys': sorted(photo_keys)})


async def store_states(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    folds: Mapping[int, ItemFold] | None = None,
    box_keys: Mapping[int, Mapping[str, int]] | None = None,
    delete_items: Sequence[int] = (),
    photos_added: Sequence[int] = (),
    capture: Sequence[Mapping[str, Any]] = (),
    delete_photos: Sequence[int] = (),
) -> StoreOutcome:
    """Write state and emit the summary deltas of the write, in the caller's transaction (15b 6.2).

    In order: the item and box upserts (``folds``; ``box_keys`` maps each item to its boxes' keys)
    and the fragment copy of the items whose box texts changed (``txt.put_box_text``), the vanished items (``delete_items``), the capture upsert (``capture``: ``photo_capture`` rows),
    the photos an erasure or a project delete removes (``delete_photos``: the caller holds the photos
    ``FOR UPDATE``; their catalogue delete cascades afterwards), the new photos (``photos_added``:
    ``sum_photos`` and a zero ``photo_counts`` row), then one read of what the keys lack
    (:func:`tally_context`) and one insert of the deltas. On a library project the photos'
    ``photo_state`` rows follow (:mod:`src.db.repos.photo_state`): deleted with their reversing
    month counts before the photos' captures go (with their memberships and the albums' member
    counts), and refolded after the capture and the new photos are stored, so no capture writer,
    insert or erasure can forget them.
    """
    items: list[tallies.ItemChange] = []
    boxes: list[tallies.BoxChange] = []
    written = 0
    if folds:
        count, changed = await _store_items(session, project_id, folds)
        items += changed
        box_count, box_changes, texts = await _store_boxes(
            session, project_id, folds, box_keys or {}
        )
        boxes += box_changes
        written += count + box_count
        if texts:
            await text_search.put_box_text(session, texts)
    if delete_items:
        more_items, more_boxes = await _delete_items(session, item_keys=delete_items)
        items += more_items
        boxes += more_boxes
    library = bool(photos_added or capture or delete_photos) and await is_library(
        session, project_id
    )
    if library and capture:
        # the photo lock before the capture rows: photo_state's writer folds under it, and an erasure
        # holds the photos before it deletes their captures, so the order is the same for both
        await lock_photos(session, sorted({r['photo_key'] for r in capture}))
    if capture:
        # the writer's own read of the policy may be from before a change: the stored row follows the
        # policy of this transaction, held until it commits
        policy = await settings_repo.location_policy_for_write(session, project_id)
        capture = [capture_row_within(r, policy) for r in capture]
    captures = await _store_capture(session, project_id, capture) if capture else []
    gone: list[tallies.PhotoGone] = []
    if delete_photos:
        if library:
            await delete_photo_states(session, project_id, delete_photos)
            await delete_photo_memberships(session, project_id, delete_photos)
        more_items, more_boxes = await _delete_items(session, photo_keys=delete_photos)
        items += more_items
        boxes += more_boxes
        located = await _delete_captures(session, delete_photos)
        gone = [tallies.PhotoGone(k, located.get(k, False)) for k in sorted(set(delete_photos))]
    if photos_added:
        await _add_zero_counts(session, project_id, photos_added)
    if library and (photos_added or capture):
        # a photo with no capture row (parser failed, policy blocked) still gets its undated row
        await store_photo_states(
            session, project_id, sorted(set(photos_added) | {r['photo_key'] for r in capture})
        )
    touched = {r['photo_key'] for c in items for r in (c.old, c.new) if r is not None}
    touched |= {c.photo_key for c in captures} | set(photos_added) | set(delete_photos)
    context = await tally_context(
        session,
        project_id,
        touched,
        {c.item_key for c in items if c.item_key is not None},
    )
    deltas = tallies.tally_deltas(
        tallies.Changes(items, boxes, captures, tuple(photos_added), gone), context
    )
    return StoreOutcome(written, await _insert_deltas(session, project_id, deltas))
