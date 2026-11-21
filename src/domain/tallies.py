"""The one function that turns state changes into summary delta rows (15b section 6.2).

``tally_deltas(changes, context)`` is pure. For each changed item it takes one signed row for every key
the old row counted in (``-1``) and one for every key the new row counts in (``+1``), per summary
kind, sums them per (kind, key) and drops the zeros. Writers never update a summary row: the delta
rows are inserted in the writer's own transaction and the compactor folds them into the base rows.

Base key columns are ``NOT NULL`` with a sentinel for "none" (class ``-1``, text ``''``);
:func:`class_key` is the one place that maps a class id to its key and back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.domain import review_tabs


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

NO_CLASS = -1
"""``class_id`` of a summary key when an item has no class (``item_state.class_id IS NULL``)."""

# the delta kinds of ``sum_deltas`` (15b section 6.1); 7 to 10 are the cluster family
KIND_ITEMS = 1
KIND_REVIEW = 2
KIND_REGION = 3
KIND_BOX = 4
KIND_PHOTOS = 5
KIND_PHOTO_COUNTS = 6
KINDS = (KIND_ITEMS, KIND_REVIEW, KIND_REGION, KIND_BOX, KIND_PHOTOS, KIND_PHOTO_COUNTS)
KIND_CLUSTER = 7
KIND_CLUSTER_CLASS = 8
KIND_CLUSTER_REVIEW = 9
KIND_CLUSTER_DUP = 10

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
class TallyContext:
    """What the counted columns lack: each touched photo's ``source`` (15b section 6.2 item 7).
    The cluster kinds add the changed items' memberships (lane S6a)."""

    photo_sources: Mapping[int, str]


@dataclass(frozen=True)
class ItemChange:
    """One item row before and after a write; ``old`` is ``None`` for an insert and ``new`` for a
    delete. Both hold the columns of :data:`COUNTED_ITEM_COLUMNS`."""

    old: Mapping[str, Any] | None
    new: Mapping[str, Any] | None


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


@dataclass(frozen=True)
class Delta:
    """One row of ``sum_deltas``: the kind, its key columns (by column name) and the signed counts.
    ``n`` is the kind's first measure; ``m`` the others of ``photo_counts`` (labeled, validated,
    unlabeled, in_holdout)."""

    kind: int
    key: tuple[tuple[str, Any], ...]
    n: int
    m: tuple[int, ...] | None = None


@dataclass
class _Sums:
    totals: dict[tuple[int, tuple[tuple[str, Any], ...]], list[int]] = field(default_factory=dict)

    def add(self, kind: int, key: tuple[tuple[str, Any], ...], sign: int, *values: int) -> None:
        row = self.totals.setdefault((kind, key), [0] * len(values))
        for i, value in enumerate(values):
            row[i] += sign * value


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


def tally_deltas(changes: Changes, context: TallyContext) -> list[Delta]:
    """The delta rows of ``changes``: summed per (kind, key), zeros dropped, in a stable order."""
    sums = _Sums()
    for change in changes.items:
        for sign, row in ((-1, change.old), (1, change.new)):
            if row is not None:
                source = _source(context, row['photo_key'])
                for kind, key, values in _item_contributions(row, source):
                    sums.add(kind, key, sign, *values)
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
        _delta(kind, key, values)
        for (kind, key), values in sorted(
            sums.totals.items(), key=lambda kv: (kv[0][0], repr(kv[0][1]))
        )
        if any(values)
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


def _delta(kind: int, key: tuple[tuple[str, Any], ...], values: list[int]) -> Delta:
    if kind == KIND_PHOTO_COUNTS:
        return Delta(kind, key, values[0], tuple(values[1:]))
    return Delta(kind, key, values[0])
