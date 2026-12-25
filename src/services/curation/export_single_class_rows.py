"""Manifest-to-rows half of the single-class / class-subset dataset export.

Split out of :mod:`src.services.curation.export_single_class` along a
real seam, not a line count: this module answers *"which frames, with
which boxes, in which stratum"* from the manifest of one snapshot of the
record, and knows nothing about splits, label files, manifests or
checksums. The service module consumes :class:`_FrameRow` objects and
never issues a query.

That separation is what lets the exporter support two very different box
sources — an item's own class-labeled bbox, or the region-of-interest
sub-annotation hanging off an item — behind one materialization path.
"""

from __future__ import annotations

import asyncio
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.config.region_state import RegionStatus
from src.db.repos.export_reads import read_manifest_rows, read_negative_rows
from src.services.curation.export_models import BoxReading
from src.services.curation.export_negatives import current_negative_names, negative_frames_from_rows


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.results import RegistrySnapshot
    from src.services.curation.export_models import SingleClassExportProfile
    from src.services.curation.export_source import ExportSource


ImageMode = Literal['whole_frame', 'item_crop']

# Region states this exporter reads, by role. Values come from the
# canonical RegionStatus enum -- never literal strings.
POSITIVE_REGION_STATUSES: frozenset[str] = frozenset({RegionStatus.DETECTED.value})
# A detector drew a box here and a human rejected it. The most valuable
# background frames there are, so they are ALWAYS kept in full and never
# subject to the empty-background ratio.
HARD_NEGATIVE_REGION_STATUSES: frozenset[str] = frozenset({RegionStatus.FALSE_POSITIVE.value})
# Genuinely region-free frames. Plentiful and cheap, so sampled rather
# than exported wholesale. VERIFY_REJECTED is deliberately excluded: a
# model-rejected region is an unverified non-detection, and mixing those
# into the negatives teaches the next detector the current one's mistakes.
EMPTY_REGION_STATUSES: frozenset[str] = frozenset({RegionStatus.NO_REGION_VISIBLE.value})

# The cluster part of a stratum for a box the serving partition does not place (no serving
# partition, not a member, unassigned) and for a frame that holds no box.
UNCLUSTERED = 'none'


@dataclass
class _FrameRow:
    """One output image's worth of state: its boxes, stratum and split key.

    Structurally satisfies both
    :class:`~src.services.curation.export_split.SplittableRow` (via
    ``item_id`` / ``class_id`` / ``has_test_crop``) and
    ``CollapsibleRow`` (via ``image_id`` / ``has_test_crop``), so
    the same objects flow through the shared splitter and the shared
    near-duplicate collapse without an adapter.
    """

    # Globally unique output stem. Source basenames collide heavily across
    # capture folders, so this is never derived from the file name.
    item_id: str
    image_id: str
    image_path: str
    # Dense class id + YOLO cx, cy, w, h, all relative to the OUTPUT image.
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    stratum: str = ''
    # Dense ordinal of `stratum`, the stratification key stratified_split reads.
    class_id: int = 0
    has_test_crop: bool = False
    # item_crop mode: the parent item region to crop out before resizing.
    crop_norm: tuple[float, float, float, float] | None = None
    # A detector fired here and a human rejected it. Kept in full.
    is_hard_negative: bool = False
    # The stratum an import recorded for this frame (preferred over the
    # computed one, so a re-export keeps the source's strings).
    import_stratum: str | None = None
    # Dataset-import provenance: the split the frame was filed under
    # and the stem its label file had in the export it was imported from.
    dataset_split: str | None = None
    import_source_stem: str | None = None
    # The integer key of the frame's photo: the export records the photos it holds by it.
    photo_key: int | None = None
    # The reading of the box on each label line, by the line's index in `boxes`; only for an export
    # asked for them (`include_plate_text`), else empty.
    readings: dict[int, BoxReading] = field(default_factory=dict)

    def add_region_box(
        self, box: tuple[float, float, float, float], source: dict[str, Any], *, with_reading: bool
    ) -> None:
        """A label line for the accepted region box ``source`` (a manifest box), and with
        ``with_reading`` its reading."""
        if with_reading:
            reading = source.get('reading') or {}
            self.readings[len(self.boxes)] = BoxReading(
                box_id=str(source['box_id']),
                text=reading.get('text'),
                tier=reading.get('tier'),
                reader=reading.get('reader'),
                agreement=reading.get('agreement'),
            )
        self.boxes.append((0, *box))

    @property
    def is_positive(self) -> bool:
        return bool(self.boxes)


def _apply_import_fields(
    row: _FrameRow,
    *,
    dataset_split: str | None,
    import_source_stem: str | None,
    import_stratum: str | None,
    hard_negative: bool,
) -> None:
    """Stamp a dataset import's provenance on an export row (first writer
    wins per field, so a frame's items and its negative record can both feed it).
    ``import_stratum`` is what a re-export writes into ``stratum_map.json``,
    so bake-off per-stratum metrics stay comparable across a round trip."""
    row.dataset_split = row.dataset_split or dataset_split
    row.import_source_stem = row.import_source_stem or import_source_stem
    row.import_stratum = row.import_stratum or import_stratum
    row.is_hard_negative = row.is_hard_negative or hard_negative


def _apply_import_fields_from(row: _FrameRow, item: dict[str, Any]) -> None:
    _apply_import_fields(
        row,
        dataset_split=item.get('dataset_split') or None,
        import_source_stem=item.get('source_stem') or None,
        import_stratum=item.get('stratum') or None,
        hard_negative=bool(item.get('hard_negative')),
    )


def _frame_row_for(per_frame: dict[str, _FrameRow], item: dict[str, Any]) -> _FrameRow | None:
    """The row of the manifest row ``item``'s source frame (created on first sight, import
    provenance stamped), or ``None`` for an item with no ``storage_key``."""
    image_path = str(item.get('storage_key') or '')
    if not image_path:
        return None
    frame_key = str(item.get('image_id') or image_path)
    row = per_frame.setdefault(
        frame_key,
        _FrameRow(
            item_id=frame_key,
            image_id=frame_key,
            image_path=image_path,
            photo_key=item.get('photo_key'),
        ),
    )
    row.has_test_crop = row.has_test_crop or bool(item.get('holdout'))
    _apply_import_fields_from(row, item)
    return row


def _accepted_boxes(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The manifest boxes of the item a person or the verifier accepted (``bbox`` is
    ``[x1, y1, x2, y2]``)."""
    return [b for b in item.get('boxes') or () if b['state'] == 'accepted']


def _cluster_key(item: dict[str, Any], state: str) -> str:
    """The serving region cluster of the item's first ``state`` box (accepted for a positive,
    false_positive for a hard negative), for stratification. The boxes come in their stored order,
    so the key is deterministic; a box with no cluster is :data:`UNCLUSTERED`."""
    box = next((b for b in item.get('boxes') or () if b['state'] == state), None)
    return (box or {}).get('cluster_uid') or UNCLUSTERED


def _item_cluster_key(item: dict[str, Any]) -> str:
    """The item's own cluster in the serving item partition (a background frame's stratum);
    an item with none is :data:`UNCLUSTERED`."""
    return item.get('cluster_uid') or UNCLUSTERED


class RowCollector:
    """Turns the manifest of one snapshot into per-output-image export rows."""

    def __init__(
        self,
        source: ExportSource,
        *,
        profile: SingleClassExportProfile,
        class_names: Sequence[str] = (),
    ) -> None:
        self.source = source
        self.profile = profile
        self.include_plate_text = False
        """Whether the last :meth:`collect` kept the reading of each exported region box (the
        manifest asks the database for it)."""
        # The dataset's class names: an imported negative frame is a
        # background for this export when its ``negative_for`` names one.
        self.class_names = frozenset(class_names)
        self.negatives_skipped = 0
        """Reviewed negatives the last :meth:`collect` left out because a name's class can no
        longer be told."""
        self.excluded_detectors: tuple[str, ...] = ()
        """The served ids of the detectors switched off for the last :meth:`collect` (its manifest
        records them)."""

    async def collect(
        self,
        *,
        registry: RegistrySnapshot,
        image_mode: ImageMode,
        empty_bg_ratio: float,
        seed: int,
        include_plate_text: bool = False,
    ) -> list[_FrameRow]:
        """The export's rows. The manifest is written in one transaction and read whole from the
        file, so no transaction is open from here on; ``seed`` picks the empty-frame sample. The
        training-set choice (the profile's ``excluded_detectors``, else the saved one) is resolved
        once here and applies to both box sources. ``include_plate_text`` (region boxes only)
        keeps each exported box's reading in its row. ``registry`` says what the stored names of
        an imported negative mean now."""
        self.include_plate_text = include_plate_text
        self.negatives_skipped = 0
        choice = await self.source.resolve_choice(self.profile.excluded_detectors)
        self.excluded_detectors = choice.ids
        negatives = image_mode != 'item_crop'  # a frame-sized background has no place in a crop set
        with tempfile.TemporaryDirectory(prefix='op-export-manifest-') as tmp:
            path = Path(tmp) / 'manifest.jsonl'
            if self.profile.box_source == 'region':
                await self.source.write_region_manifest(
                    path,
                    statuses=sorted(POSITIVE_REGION_STATUSES | HARD_NEGATIVE_REGION_STATUSES),
                    empty_statuses=sorted(EMPTY_REGION_STATUSES),
                    class_ids=self.profile.class_ids,
                    excluded_detector_ids=choice.analyser_ids,
                    empty_bg_ratio=empty_bg_ratio,
                    sample_seed=seed,
                    negatives=negatives,
                    with_plate_text=self.include_plate_text,
                )
            else:
                await self.source.write_manifest(
                    path, None, excluded_detector_ids=choice.analyser_ids, negatives=negatives
                )
            items = await asyncio.to_thread(lambda: list(read_manifest_rows(path)))
            frames = negative_frames_from_rows(read_negative_rows(path)) if negatives else []
        if self.profile.box_source == 'region':
            rows = self._region_rows(items, image_mode=image_mode)
        else:
            rows = self._item_rows(items)
        return self._merge_imported_negatives(rows, frames, registry) if negatives else rows

    def _merge_imported_negatives(
        self, rows: list[_FrameRow], frames: Sequence[Any], registry: RegistrySnapshot
    ) -> list[_FrameRow]:
        """Add (or annotate) the frames a dataset import marked as reviewed
        negatives for this export's classes.

        A frame that already has a row (it carries other items) keeps its row
        and takes the import's stem/split/stratum/hard-negative marker; one
        with no items becomes a label-free background row.
        """
        by_image = {r.image_id: r for r in rows}
        for frame in frames:
            names = current_negative_names(frame.negative_for, registry)
            if names is None:
                self.negatives_skipped += 1
                continue
            if not names & self.class_names:
                continue
            row = by_image.get(frame.image_id)
            if row is None:
                row = _FrameRow(
                    item_id=frame.image_id,
                    image_id=frame.image_id,
                    image_path=frame.image_path,
                    stratum=frame.import_stratum or 'bg:import_negative',
                    photo_key=frame.photo_key,
                )
                rows.append(row)
                by_image[frame.image_id] = row
            _apply_import_fields(
                row,
                dataset_split=frame.dataset_split,
                import_source_stem=frame.import_source_stem,
                import_stratum=frame.import_stratum,
                hard_negative=frame.import_hard_negative,
            )
            row.stratum = row.import_stratum or row.stratum
        return rows

    # ------------------------------------------------------------- item mode

    def _item_rows(self, items: list[dict[str, Any]]) -> list[_FrameRow]:
        """Group validated items into per-frame rows for a class subset.

        Frames carrying at least one target-class item are positives; every
        other validated frame becomes a background. That background pool is
        exactly what a narrowed detector needs: real scenes full of the
        classes it must learn to ignore.
        """
        dense_by_registry_id = {cid: i for i, cid in enumerate(self.profile.class_ids)}
        per_frame: dict[str, _FrameRow] = {}
        for item in items:
            row = _frame_row_for(per_frame, item)
            if row is None:
                continue
            class_id = item.get('class_id')
            dense = dense_by_registry_id.get(int(class_id)) if class_id is not None else None
            if dense is None:
                continue
            box = xyxy_to_yolo(item.get('bbox'))
            if box is not None:
                row.boxes.append((dense, *box))

        for row in per_frame.values():
            row.stratum = row.import_stratum or self._fallback_stratum(row)
        return list(per_frame.values())

    # ----------------------------------------------------------- region mode

    def _region_rows(
        self, items: list[dict[str, Any]], *, image_mode: ImageMode
    ) -> list[_FrameRow]:
        """Region-of-interest rows: positives, hard negatives, then the sampled empties.

        The manifest holds the positives and hard negatives in full and a bounded, seeded sample
        of the region-free items (see ``write_region_manifest``); an empty frame that already
        has a row through another item is not added twice.
        """
        counted = POSITIVE_REGION_STATUSES | HARD_NEGATIVE_REGION_STATUSES
        main = [i for i in items if i.get('region_status') in counted]
        rows = self._build_region_rows(main, image_mode=image_mode)
        seen = {r.image_id for r in rows}
        empties = [i for i in items if i.get('region_status') not in counted]
        return rows + [
            r
            for r in self._build_region_rows(empties, image_mode=image_mode)
            if r.image_id not in seen
        ]

    def _build_region_rows(
        self, items: list[dict[str, Any]], *, image_mode: ImageMode
    ) -> list[_FrameRow]:
        if image_mode == 'item_crop':
            return self._build_region_crop_rows(items)
        return self._build_region_frame_rows(items)

    def _build_region_frame_rows(self, items: list[dict[str, Any]]) -> list[_FrameRow]:
        """whole_frame: one row per source frame, boxes in frame coordinates."""
        per_frame: dict[str, _FrameRow] = {}
        cluster_keys: dict[str, list[str]] = defaultdict(list)
        for item in items:
            row = _frame_row_for(per_frame, item)
            if row is None:
                continue
            frame_key = row.item_id
            status = str(item.get('region_status') or '')
            if status in POSITIVE_REGION_STATUSES:
                # An item can carry more than one accepted box: every
                # accepted box on this item becomes its own label line on the frame.
                any_box = False
                for accepted in _accepted_boxes(item):
                    box = xyxy_to_yolo(accepted['bbox'])
                    if box is not None:
                        row.add_region_box(box, accepted, with_reading=self.include_plate_text)
                        any_box = True
                if any_box:
                    cluster_keys[frame_key].append(f'pos:{_cluster_key(item, "accepted")}')
            elif status in HARD_NEGATIVE_REGION_STATUSES:
                row.is_hard_negative = True
                cluster_keys[frame_key].append(
                    f'neg:{_cluster_key(item, RegionStatus.FALSE_POSITIVE.value)}'
                )
            else:
                cluster_keys[frame_key].append(f'bg:{_item_cluster_key(item)}')

        for key, row in per_frame.items():
            row.stratum = (
                row.import_stratum
                or dominant(cluster_keys.get(key, []))
                or self._fallback_stratum(row)
            )
        return list(per_frame.values())

    def _build_region_crop_rows(self, items: list[dict[str, Any]]) -> list[_FrameRow]:
        """item_crop: one row per item, the region re-projected into crop coords.

        Rows still carry their source ``image_id``, so the shared splitter's
        group key keeps every crop of a frame in the same split — no frame's
        background can straddle train and test, and the two image modes split
        the same underlying frame partition, which is what makes a
        whole-frame-vs-crop A/B honest.
        """
        rows: list[_FrameRow] = []
        for item in items:
            image_path = str(item.get('storage_key') or '')
            item_id = str(item.get('crop_id') or '')
            parent = as_xyxy(item.get('bbox'))
            if not image_path or not item_id or parent is None:
                continue
            row = _FrameRow(
                item_id=item_id,
                image_id=str(item.get('image_id') or image_path),
                image_path=image_path,
                has_test_crop=bool(item.get('holdout')),
                crop_norm=parent,
                photo_key=item.get('photo_key'),
            )
            _apply_import_fields_from(row, item)
            status = str(item.get('region_status') or '')
            if status in POSITIVE_REGION_STATUSES:
                # Every accepted box on this item that lands
                # inside its own parent crop becomes a label line; if none
                # do, this item is dropped entirely.
                for accepted in _accepted_boxes(item):
                    box = reproject_into_crop(accepted['bbox'], parent)
                    if box is not None:
                        row.add_region_box(box, accepted, with_reading=self.include_plate_text)
                if not row.boxes:
                    continue  # no accepted box landed inside its own parent crop
                row.stratum = f'pos:{_cluster_key(item, "accepted")}'
            elif status in HARD_NEGATIVE_REGION_STATUSES:
                row.is_hard_negative = True
                row.stratum = f'neg:{_cluster_key(item, RegionStatus.FALSE_POSITIVE.value)}'
            else:
                row.stratum = f'bg:{_item_cluster_key(item)}'
            row.stratum = row.import_stratum or row.stratum
            rows.append(row)
        return rows

    @staticmethod
    def _fallback_stratum(row: _FrameRow) -> str:
        """Dominant class for positives, a background key for the rest."""
        if row.is_positive:
            return f'pos:{dominant([str(b[0]) for b in row.boxes])}'
        return f'{"neg" if row.is_hard_negative else "bg"}:{UNCLUSTERED}'


# =============================================================================
# Geometry helpers
# =============================================================================


def as_xyxy(bbox: Any) -> tuple[float, float, float, float] | None:
    """Validate a normalized ``[x1,y1,x2,y2]``; ``None`` if absent or degenerate."""
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def xyxy_to_yolo(bbox: Any) -> tuple[float, float, float, float] | None:
    """Normalized ``[x1,y1,x2,y2]`` -> YOLO ``cx, cy, w, h``, clamped to 0..1."""
    box = as_xyxy(bbox)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return (
        min(max((x1 + x2) / 2.0, 0.0), 1.0),
        min(max((y1 + y2) / 2.0, 0.0), 1.0),
        min(max(x2 - x1, 0.0), 1.0),
        min(max(y2 - y1, 0.0), 1.0),
    )


def reproject_into_crop(
    bbox: Any, crop: tuple[float, float, float, float]
) -> tuple[float, float, float, float] | None:
    """Map a source-frame box into a parent crop's own coordinate space.

    Returns ``None`` when the box lands entirely outside the crop, so the
    caller can drop that item rather than write a zero-area label.
    """
    box = as_xyxy(bbox)
    if box is None:
        return None
    px1, py1, px2, py2 = box
    cx1, cy1, cx2, cy2 = crop
    cw, ch = cx2 - cx1, cy2 - cy1
    if cw <= 0 or ch <= 0:
        return None
    rx1 = min(max((px1 - cx1) / cw, 0.0), 1.0)
    ry1 = min(max((py1 - cy1) / ch, 0.0), 1.0)
    rx2 = min(max((px2 - cx1) / cw, 0.0), 1.0)
    ry2 = min(max((py2 - cy1) / ch, 0.0), 1.0)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    return ((rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0, rx2 - rx1, ry2 - ry1)


def dominant(keys: list[str]) -> str:
    """Most common key, ties broken by sort order so it stays deterministic."""
    if not keys:
        return ''
    counts = Counter(keys)
    best = max(counts.values())
    return min(k for k, c in counts.items() if c == best)


__all__ = [
    'EMPTY_REGION_STATUSES',
    'HARD_NEGATIVE_REGION_STATUSES',
    'POSITIVE_REGION_STATUSES',
    'RowCollector',
    'as_xyxy',
    'dominant',
    'reproject_into_crop',
    'xyxy_to_yolo',
]
