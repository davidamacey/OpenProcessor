"""A source item and photo as the rows a combine writes into the target (D6).

Pure: nothing here reads or writes a row. A machine result is copied as a row under its own
analyser (``analysers`` is a deployment table), with the source's ``import_id`` cleared (it names
the source's import) and its class names turned into the target's by :data:`Rename` (class identity
is the name). A person's decision is not copied here: it travels as a claim
(:mod:`src.domain.claim_builders_combine`). The keys the target numbers itself (``detection_key``,
``box_key``, ``note_key``, ``item_key``, ``photo_key``) are left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos.analysers import LedgerEntry
from src.db.repos.combine_reads import ITEM_RESULT_MODELS
from src.db.repos.rerun_writes import dated_at_write
from src.db.repos.results import ResultWrite
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.claim_builders_combine import frozen_at
from src.domain.fold_class import borrowed_hint
from src.services.curation.dataset_import.mapping import norm_class_name
from src.services.record.attach import FoundObject
from src.services.source_backfill.capture import capture_row


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from src.domain.claim_builders_combine import BorrowHint, Rename
    from src.domain.claim_payloads import Box4
    from src.domain.results import RegistrySnapshot
    from src.services.curation.dataset_import.mapping import MapTarget
    from src.services.projects.combine.source import SourceItem

type Row = dict[str, Any]

_RENAMED_TABLES = ('class_opinions', 'probe_predictions', 'assist_answers')
"""Result tables whose ``class_name`` is a project class (a detector's own class is not)."""
_KEYS = frozenset({'detection_key', 'box_key', 'item_key', 'photo_key', 'project_id', 'note_key'})
_NEEDS_OP = frozenset({'assist_propagated', 'adopted_detector'})
"""Opinion sources whose row must name the operation that wrote it (a table CHECK)."""
LEDGER_KINDS = frozenset(
    {
        'detector',
        'open_vocab',
        'pose',
        'obb',
        'region_stage',
        'text_reader',
        'vlm',
        'classifier',
        'probe',
        'score',
        'projection',
        'assist',
        'capture_parser',
        'renditions',
    }
)
"""The ledger kinds whose results a combine copies; ``encoder:<space key>`` joins for a space
whose vectors were copied."""


def renamer(
    per_source: Mapping[str, MapTarget],
    target_ids: Mapping[str, int],
    source: RegistrySnapshot,
) -> Rename:
    """A stored source class name and its hint to ``(target name, target class id)``. The name is
    first read by the ``source`` registry, so a label stored before a rename follows its class.
    ``None`` for a class the mapping skips or turns into a region class (an item of it is not a
    target item), and for a name whose source class cannot be told."""

    def rename(name: str, hint: int | None) -> tuple[str, int | None] | None:
        present = source.present_name(name, hint)
        if present is None:
            return None
        target = per_source.get(present)
        if target is None or target.kind != 'item' or target.class_name is None:
            return None
        return target.class_name, target_ids.get(target.class_name)

    return rename


def hint_borrower(item: SourceItem, source: RegistrySnapshot) -> BorrowHint:
    """The fold's rule for a freeze with no class id, over the source item's own opinions and in
    the ``source`` registry. Not the item's folded class: that may be stale."""
    said = [
        (r['class_name'], r['class_id_hint'], r['created_at'])
        for r in item.results.get('class_opinions', ())
    ]
    return lambda name, frozen_at: borrowed_hint(said, name, source, frozen_at)


def _row(source: Mapping[str, Any]) -> Row:
    """A source row without the keys the target numbers, its import cleared."""
    row = {k: v for k, v in source.items() if k not in _KEYS}
    if 'import_id' in row:
        row['import_id'] = None
    if 'op_id' in row:
        row['op_id'] = None
    return row


def _renamed_row(table: str, source: Mapping[str, Any], rename: Rename, op_id: uuid.UUID) -> Row:
    row = _row(source)
    if table in _RENAMED_TABLES and row.get('class_name') is not None:
        found = rename(row['class_name'], row.get('class_id_hint'))
        row['class_name'] = None if found is None else found[0]
        if 'class_id_hint' in row:
            row['class_id_hint'] = None if found is None else found[1]
    if table == 'class_opinions' and row.get('source') in _NEEDS_OP:
        row['op_id'] = op_id
    return row


def chosen_detection(item: SourceItem) -> Mapping[str, Any] | None:
    """The detection row that gave the item its box: the one at the item's current box, else the
    first (lowest key). ``None`` for an item no detector found (a person drew it)."""
    rows = item.results.get('detections', ())
    if not rows:
        return None
    box = list(item.state.bbox)
    return next((r for r in rows if list(r['bbox']) == box), min(rows, key=_detection_key))


def _detection_key(row: Mapping[str, Any]) -> Any:
    return row['detection_key']


def _dated_after_freeze(item: SourceItem, rows: list[Row]) -> list[Row]:
    """The item's opinion rows for a target that takes its freeze. That freeze is dated at the
    combine while a copied row keeps its source's time, so an answer given after the source's freeze
    would read as one the target's freeze holds: it is dated as it lands instead."""
    since = frozen_at(item.claims)
    if since is None:
        return rows
    return [dated_at_write(r) if r['created_at'] > since else r for r in rows]


def item_results(
    item: SourceItem,
    rename: Rename,
    op_id: uuid.UUID,
    *,
    chosen: Mapping[str, Any] | None,
    texts: bool,
    freeze: bool,
) -> dict[str, list[Row]]:
    """The item's result rows by table, ready for the target (``item_key`` is added by the writer):
    every table but ``item_notes`` (see :func:`notes_of`), the chosen detection left out, and each
    ``box_texts`` row keyed by ``box_id`` instead of the source's box key. ``texts`` says whether
    the target may store readings of plate text (its mode, read once per job); when it may
    not, no ``box_texts`` row is copied. ``freeze`` says the item's freeze is carried with it (see
    :func:`_dated_after_freeze`)."""
    out: dict[str, list[Row]] = {}
    for table in ITEM_RESULT_MODELS:
        if table == 'item_notes':
            continue
        rows = [
            _renamed_row(table, r, rename, op_id)
            for r in item.results.get(table, ())
            if not (table == 'detections' and r is chosen)
        ]
        if freeze and table == 'class_opinions':
            rows = _dated_after_freeze(item, rows)
        if rows:
            out[table] = rows
    box_ids = {r['box_key']: r['box_id'] for r in item.results.get('region_boxes', ())}
    readings = [
        {**_row(r), 'box_id': box_ids[r['box_key']]}
        for r in item.results.get('box_texts', ())
        if texts and r['box_key'] in box_ids
    ]
    if readings:
        out['box_texts'] = readings
    return out


def found_object(
    item: SourceItem, rename: Rename, op_id: uuid.UUID, *, texts: bool, freeze: bool
) -> FoundObject | None:
    """The item as an object a detector found, for ``attach``; ``None`` for an item with no
    detection (the page writes such an item itself and gives it its rows by item key). ``texts`` and
    ``freeze`` are as for :func:`item_results`."""
    chosen = chosen_detection(item)
    if chosen is None:
        return None
    x1, y1, x2, y2 = item.state.bbox
    box: Box4 = (x1, y1, x2, y2)
    return FoundObject(
        crop_id=item.keys.crop_id,
        bbox=box,
        detection=_row(chosen),
        results=item_results(item, rename, op_id, chosen=chosen, texts=texts, freeze=freeze),
    )


@dataclass(frozen=True)
class NoteDraft:
    """One item note to write (its item key is the target's, known after the item exists)."""

    kind: str
    analyser_id: int
    body: Any


def notes_of(item: SourceItem) -> list[NoteDraft]:
    """The item's notes, without the source import they named."""
    return [
        NoteDraft(r['kind'], r['analyser_id'], r['body'])
        for r in item.results.get('item_notes', ())
    ]


def capture_of(row: Mapping[str, Any], policy: str, *, photo_key: int) -> Row:
    """The ``photo_capture`` row of the target from the source's, its position kept only as the
    target's location ``policy`` allows (the source's own policy may have been looser)."""
    place = (
        None
        if row['lat'] is None or row['lon'] is None
        else CaptureLocation(
            latitude=row['lat'],
            longitude=row['lon'],
            altitude_m=row['altitude_m'],
            accuracy_m=row['location_accuracy_m'],
            heading_deg=row['heading_deg'],
            precision=row['location_precision'] or 'exact',
            speed_mps=row['gps_speed_mps'],
            direction_ref=row['gps_direction_ref'],
            datum=row['gps_datum'],
        )
    )
    meta = CaptureMetadata(
        exif_status=row['exif_status'],
        taken_local=_iso(row['taken_local']),
        taken_utc=_iso(row['taken_utc']),
        offset_minutes=row['offset_minutes'],
        time_source=row['time_source'],
        offset_source=row['offset_source'],
        time_precision=row['time_precision'],
        camera_make=row['camera_make'],
        camera_model=row['camera_model'],
        lens_model=row['lens_model'],
        focal_length_mm=row['focal_length_mm'],
        focal_length_35mm=row['focal_length_35mm'],
        orientation=row['orientation'],
        location=place,
        has_location=row['has_location'],
        camera_serial=row['camera_serial'],
        software=row['software'],
        title=row['title'],
        caption=row['caption'],
        keywords_read=tuple(row['keywords_read'] or ()),
        projection=row['projection'],
        content_identifier=row['content_identifier'],
    )
    return capture_row(meta, policy, photo_key=photo_key, analyser_id=row['analyser_id'])


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def derivatives_of(row: Mapping[str, Any], *, photo_key: int) -> ResultWrite:
    """The ``photo_derivatives`` row (thumbhash, aspect, grid key) as a result write."""
    return ResultWrite('photo_derivatives', [{**_row(row), 'photo_key': photo_key}])


def ledger_of(
    rows: Sequence[Mapping[str, Any]], *, photo_key: int, copied_spaces: Collection[str]
) -> list[LedgerEntry]:
    """The source ledger entries of the results a page copies: the kinds in :data:`LEDGER_KINDS`,
    and ``encoder:<space key>`` only for a space whose vectors were copied."""
    wanted = {*LEDGER_KINDS, *(f'encoder:{s}' for s in copied_spaces)}
    return [
        LedgerEntry(photo_key, r['kind'], r['analyser_id'], r['state'], r['reason'])
        for r in rows
        if r['kind'] in wanted
    ]


def map_negative_for(
    names: Sequence[str],
    per_source: Mapping[str, MapTarget],
    target_names: Collection[str],
    source: RegistrySnapshot,
) -> list[str]:
    """A reviewed negative's class names as target class names, each read by the ``source``
    registry first (:meth:`~src.domain.results.RegistrySnapshot.present_name`); a name whose class
    cannot be told, or that the mapping skipped or turned into a region class, does not carry
    over. A name no row names is kept when the target has a class of that name (by normalised
    name)."""
    by_norm = {norm_class_name(n): n for n in target_names}
    out: list[str] = []
    for stored in names:
        name = source.present_name(stored, None)
        if name is None:
            continue
        target = per_source.get(name)
        resolved = (
            target.class_name
            if target and target.kind == 'item'
            else by_norm.get(norm_class_name(name))
        )
        if resolved and resolved not in out and (target is None or target.kind == 'item'):
            out.append(resolved)
    return out


__all__ = [
    'LEDGER_KINDS',
    'NoteDraft',
    'capture_of',
    'chosen_detection',
    'derivatives_of',
    'found_object',
    'hint_borrower',
    'item_results',
    'ledger_of',
    'map_negative_for',
    'notes_of',
    'renamer',
]
