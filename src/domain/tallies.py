"""The one function that turns state changes into summary delta rows (15b section 6.2).

``tally_deltas(changes, context)`` is pure. For each changed item it takes one signed row for every key
the old row counted in (``-1``) and one for every key the new row counts in (``+1``), per summary
kind, sums them per (kind, key) and drops the zeros. Writers never update a summary row: the delta
rows are inserted in the writer's own transaction and the compactor folds them into the base rows.

Base key columns are ``NOT NULL`` with a sentinel for "none" (class ``-1``, text ``''``);
:func:`class_key` is the one place that maps a class id to its key and back.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.domain import review_tabs
from src.domain.library_visibility import visibility


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence
    from datetime import datetime

NO_CLASS = -1
"""``class_id`` of a summary key when an item has no class (``item_state.class_id IS NULL``)."""
CONF_EPSILON = 1e-9
"""A confidence sum this small is float noise, not a change (a delta of it is dropped)."""

# the delta kinds of ``sum_deltas`` (15b section 6.1); 7 to 10 are the cluster family
KIND_ITEMS = 1
KIND_REVIEW = 2
KIND_REGION = 3
KIND_BOX = 4
KIND_PHOTOS = 5
KIND_PHOTO_COUNTS = 6
KIND_CLUSTER = 7
KIND_CLUSTER_CLASS = 8
KIND_CLUSTER_REVIEW = 9
KIND_CLUSTER_DUP = 10
# photos per month and visibility of a library; written only by ``src/db/repos/photo_state.py``
KIND_TIMELINE = 11
KINDS = (
    KIND_ITEMS,
    KIND_REVIEW,
    KIND_REGION,
    KIND_BOX,
    KIND_PHOTOS,
    KIND_PHOTO_COUNTS,
    KIND_TIMELINE,
)
LIBRARY_SUMMARY_KINDS = (KIND_PHOTOS, KIND_TIMELINE)
"""The summaries a library's photo writes keep (a rebuild of a library rebuilds these)."""

UNDATED_BUCKET = dt.date(1, 1, 1)
"""The month key of a photo with no capture time (the timeline's "no date" bucket)."""
BUCKET_SQL = "coalesce(date_trunc('month', taken_local)::date, DATE '0001-01-01')"
"""The SQL form of :func:`bucket_of` over ``photo_state.taken_local`` (local time, no zone)."""

COUNTED_ITEM_COLUMNS: tuple[str, ...] = (
    'photo_key',
    'class_id',
    'class_source',
    'label_source',
    'class_validated',
    'excluded',
    'holdout',
    'region_status',
    'region_validated',
    'region_verifier',
    'region_count',
    'region_rejected_count',
    'needs_new_class',
    'audit_sample',
    'review_dismissed_at',
    'vlm_confidence',
    'vlm_class_empty',
    'updated_at',
    'detector_class_name',
    'detector_confidence',
)
"""The ``item_state`` columns a summary key or a counted review tab reads (15b section 6.2). A write
that changes none of them emits no delta."""
COUNTED_BOX_COLUMNS: tuple[str, ...] = ('detector', 'state')


def class_key(class_id: int | None) -> int:
    """The base-table key of a class id: ``-1`` for no class."""
    return NO_CLASS if class_id is None else class_id


@dataclass(frozen=True)
class Membership:
    """An item's place in one partition the project's item activation names (serving or pending):
    a cluster of it and the membership score. An unassigned member has no cluster and counts nowhere."""

    partition_id: uuid.UUID
    cluster_uid: uuid.UUID
    score: float | None


@dataclass(frozen=True)
class DupGroup:
    """An item's group in the project's current item near-duplicate run (purpose ``dedup``)."""

    run_id: uuid.UUID
    group_id: uuid.UUID


@dataclass(frozen=True)
class TallyContext:
    """What the counted columns lack: each touched photo's ``source`` (15b section 6.2 item 7) and,
    for the cluster kinds, the changed items' memberships and near-duplicate groups (lane S6a)."""

    photo_sources: Mapping[int, str]
    memberships: Mapping[int, Sequence[Membership]] = field(default_factory=dict)
    dup_groups: Mapping[int, DupGroup] = field(default_factory=dict)


@dataclass(frozen=True)
class ItemChange:
    """One item row before and after a write; ``old`` is ``None`` for an insert and ``new`` for a
    delete. Both hold the columns of :data:`COUNTED_ITEM_COLUMNS`. ``item_key`` names the item for the
    cluster kinds (``None``: the change has no membership to count in)."""

    old: Mapping[str, Any] | None
    new: Mapping[str, Any] | None
    item_key: int | None = None


@dataclass(frozen=True)
class Placed:
    """An item given memberships after its state row was written (a placement at ingest): its present
    counted row, counted into the clusters of ``memberships``."""

    item_key: int
    row: Mapping[str, Any]
    memberships: Sequence[Membership]


@dataclass(frozen=True)
class BoxChange:
    """One box row before and after a write (``detector``, ``state``)."""

    old: Mapping[str, Any] | None
    new: Mapping[str, Any] | None


@dataclass(frozen=True)
class CaptureChange:
    """A photo's position known or not, before and after a capture write or a purge."""

    photo_key: int
    was_located: bool
    now_located: bool


@dataclass(frozen=True)
class PhotoGone:
    """A photo an erasure or a project delete removes: its ``source`` and whether it had a position."""

    photo_key: int
    located: bool


@dataclass(frozen=True)
class Changes:
    items: Sequence[ItemChange] = ()
    boxes: Sequence[BoxChange] = ()
    captures: Sequence[CaptureChange] = ()
    photos_added: Sequence[int] = ()
    photos_gone: Sequence[PhotoGone] = ()
    placed: Sequence[Placed] = ()


@dataclass(frozen=True)
class Delta:
    """One row of ``sum_deltas``: the kind, its key columns (by column name) and the signed counts.
    ``n`` is the kind's first measure; ``m`` the others of ``photo_counts`` (labeled, validated,
    unlabeled, in_holdout) or of ``sum_cluster`` (n_all, labelled_live, validated_live,
    conf_n_live); ``conf_sum`` and ``max_updated`` are the other two measures of ``sum_cluster``."""

    kind: int
    key: tuple[tuple[str, Any], ...]
    n: int
    m: tuple[int, ...] | None = None
    conf_sum: float | None = None
    max_updated: datetime | None = None


@dataclass
class _Sums:
    totals: dict[tuple[int, tuple[tuple[str, Any], ...]], list[int]] = field(default_factory=dict)
    conf: dict[tuple[int, tuple[tuple[str, Any], ...]], float] = field(default_factory=dict)
    newest: dict[tuple[int, tuple[tuple[str, Any], ...]], datetime] = field(default_factory=dict)

    def add(self, kind: int, key: tuple[tuple[str, Any], ...], sign: int, *values: int) -> None:
        row = self.totals.setdefault((kind, key), [0] * len(values))
        for i, value in enumerate(values):
            row[i] += sign * value

    def add_cluster(
        self,
        key: tuple[tuple[str, Any], ...],
        sign: int,
        values: tuple[int, ...],
        *,
        conf: float = 0.0,
        updated: datetime | None = None,
        kind: int = KIND_CLUSTER,
    ) -> None:
        """A cluster-kind contribution; ``conf`` is a signed float sum, ``updated`` a maximum that only a
        counted new row sets (an old row's removal cannot lower a maximum)."""
        self.add(kind, key, sign, *values)
        if conf:
            self.conf[kind, key] = self.conf.get((kind, key), 0.0) + sign * conf
        if updated is not None and sign > 0:
            self.newest[kind, key] = max(updated, self.newest.get((kind, key), updated))


def _item_contributions(
    row: Mapping[str, Any], source: str
) -> Iterable[tuple[int, tuple[tuple[str, Any], ...], tuple[int, ...]]]:
    """Every key one item row counts in, with its measures."""
    cls = class_key(row['class_id'])
    yield (
        KIND_ITEMS,
        (
            ('source', source),
            ('class_id', cls),
            ('class_source', row['class_source'] or ''),
            ('label_source', row['label_source'] or ''),
            ('class_validated', row['class_validated']),
            ('excluded', row['excluded']),
            ('holdout', row['holdout']),
        ),
        (1,),
    )
    for tab in review_tabs.TALLIED_TABS:
        if review_tabs.matches(tab, row):
            yield KIND_REVIEW, (('tab', tab), ('class_id', cls), ('holdout', row['holdout'])), (1,)
    yield (
        KIND_REGION,
        (
            ('class_id', cls),
            ('region_status', row['region_status'] or ''),
            ('region_validated', row['region_validated']),
            ('region_verifier', row['region_verifier'] or ''),
        ),
        (1,),
    )
    live = not row['excluded']
    shown = live and not row['holdout']
    labeled = shown and row['class_id'] is not None
    yield (
        KIND_PHOTO_COUNTS,
        (('photo_key', row['photo_key']),),
        (
            int(shown),
            int(labeled),
            int(shown and row['class_validated']),
            int(shown and row['class_id'] is None),
            int(live and row['holdout']),
        ),
    )


def _is_live(row: Mapping[str, Any]) -> bool:
    """Not excluded and not held out: the members a cluster's live counts hold."""
    return not row['excluded'] and not row['holdout']


def _add_member(
    sums: _Sums, sign: int, row: Mapping[str, Any], member: Membership, dup: DupGroup | None
) -> None:
    """What one item row counts in one cluster: kinds 7 to 10 (the fill's definitions, ``sum_cluster_sql``)."""
    live = _is_live(row)
    cluster = (
        ('partition_id', member.partition_id),
        ('cluster_uid', member.cluster_uid),
        ('detector_class_name', row['detector_class_name'] or ''),
    )
    confidence = row['detector_confidence']
    counted_confidence = live and confidence is not None
    sums.add_cluster(
        cluster,
        sign,
        (
            int(live),
            1,
            int(live and row['class_id'] is not None),
            int(live and bool(row['class_validated'])),
            int(counted_confidence),
        ),
        conf=float(confidence) if counted_confidence else 0.0,
        updated=row['updated_at'] if live else None,
    )
    if not live:
        return
    sums.add_cluster(
        (*cluster, ('class_id', class_key(row['class_id']))), sign, (1,), kind=KIND_CLUSTER_CLASS
    )
    for tab in review_tabs.COUNTED_TABS:
        if review_tabs.cluster_matches(tab, row, member.score):
            sums.add_cluster((*cluster, ('tab', tab)), sign, (1,), kind=KIND_CLUSTER_REVIEW)
    if dup is not None:
        key = (*cluster, ('run_id', dup.run_id), ('group_id', dup.group_id))
        sums.add_cluster(key, sign, (1,), kind=KIND_CLUSTER_DUP)


def _members_of(
    sums: _Sums, sign: int, row: Mapping[str, Any], item_key: int, context: TallyContext
) -> None:
    for member in context.memberships.get(item_key, ()):
        _add_member(sums, sign, row, member, context.dup_groups.get(item_key))


def tally_deltas(changes: Changes, context: TallyContext) -> list[Delta]:
    """The delta rows of ``changes``: summed per (kind, key), zeros dropped, in a stable order."""
    sums = _Sums()
    for change in changes.items:
        for sign, row in ((-1, change.old), (1, change.new)):
            if row is not None:
                source = _source(context, row['photo_key'])
                for kind, key, values in _item_contributions(row, source):
                    sums.add(kind, key, sign, *values)
                if change.item_key is not None:
                    _members_of(sums, sign, row, change.item_key, context)
    for placed in changes.placed:
        for member in placed.memberships:
            _add_member(sums, 1, placed.row, member, context.dup_groups.get(placed.item_key))
    for box in changes.boxes:
        for sign, row in ((-1, box.old), (1, box.new)):
            if row is not None:
                key = (('detector', row['detector'] or ''), ('state', row['state']))
                sums.add(KIND_BOX, key, sign, 1)
    for photo in changes.photos_added:
        sums.add(KIND_PHOTOS, _photo_key(context, photo, located=False), 1, 1)
    for capture in changes.captures:
        if capture.was_located != capture.now_located:
            sums.add(
                KIND_PHOTOS,
                _photo_key(context, capture.photo_key, located=capture.was_located),
                -1,
                1,
            )
            sums.add(
                KIND_PHOTOS,
                _photo_key(context, capture.photo_key, located=capture.now_located),
                1,
                1,
            )
    for gone in changes.photos_gone:
        sums.add(KIND_PHOTOS, _photo_key(context, gone.photo_key, located=gone.located), -1, 1)
    return [
        _delta(kind, key, values, sums.conf.get((kind, key)), sums.newest.get((kind, key)))
        for (kind, key), values in sorted(
            sums.totals.items(), key=lambda kv: (kv[0][0], repr(kv[0][1]))
        )
        if any(values)
        or abs(sums.conf.get((kind, key), 0.0)) > CONF_EPSILON
        or (kind, key) in sums.newest
    ]


def _source(context: TallyContext, photo_key: int) -> str:
    try:
        return context.photo_sources[photo_key]
    except KeyError:
        raise LookupError(
            f'photo {photo_key} is not in the project: its tallies have no source'
        ) from None


def _photo_key(
    context: TallyContext, photo_key: int, *, located: bool
) -> tuple[tuple[str, Any], ...]:
    return (('source', _source(context, photo_key)), ('located', located))


def _delta(
    kind: int,
    key: tuple[tuple[str, Any], ...],
    values: list[int],
    conf_sum: float | None,
    max_updated: datetime | None,
) -> Delta:
    if kind in (KIND_PHOTO_COUNTS, KIND_CLUSTER):
        return Delta(kind, key, values[0], tuple(values[1:]), conf_sum, max_updated)
    return Delta(kind, key, values[0])


TimelineKey = tuple[dt.date, int]
"""One photo's place in the month counts: (first day of its month, visibility)."""


def bucket_of(taken_local: dt.datetime | None) -> dt.date:
    """The first day of the month of ``taken_local``; :data:`UNDATED_BUCKET` for no capture time."""
    if taken_local is None:
        return UNDATED_BUCKET
    return dt.date(taken_local.year, taken_local.month, 1)


def timeline_key(
    taken_local: dt.datetime | None,
    trashed_at: dt.datetime | None,
    hidden: bool,
    archived: bool,
    locked: bool = False,
) -> TimelineKey:
    """The month and visibility a ``photo_state`` row counts under (a locked photo apart)."""
    return bucket_of(taken_local), visibility(trashed_at, hidden, archived, locked=locked)


def timeline_deltas(old: TimelineKey | None, new: TimelineKey | None) -> tuple[Delta, ...]:
    """The kind 11 rows of one ``photo_state`` write: ``-1`` for the key the row counted under,
    ``+1`` for the key it counts under now. ``None`` is no row (an insert has no ``old``, a delete no
    ``new``); an unchanged key emits nothing."""
    if old == new:
        return ()
    rows = []
    for key, sign in ((old, -1), (new, 1)):
        if key is not None:
            rows.append(Delta(KIND_TIMELINE, (('bucket', key[0]), ('vis', key[1])), sign))
    return tuple(rows)
