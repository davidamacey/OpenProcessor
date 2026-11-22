"""The record seams of an assist run over a store of plain item documents, for tests of the flow
around them (the route, the job, the chunk, the proposal, the scope check).

An assist run reads its targets, the items' crops and boxes and the lock rule from the record, and
writes class opinions, assist answers and box verdicts to it. Here those seams are Python over a dict
of ``crop_id -> document`` (the stack's item store, or a loop world's). The statements behind the seams
are tested against PostgreSQL where they are written (``tests/db/test_assist_member_reads.py``,
``test_assist_class_locks.py``, ``test_vlm_work_list_plans.py``); the rule each fake applies is the
fold's (``fold_locks.is_locked_class``: a person's class, a validated import's class, the holdout), so a
test of the flow fails if the flow stops asking for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos.photo_reads import CropSource, PhotoSource
from src.db.repos.region_fp_rows import ItemBoxRow
from src.domain.region_boxes import read_boxes
from src.services.curation import vlm_class_batch
from src.services.curation.assist import (
    box_attributes,
    chunk,
    member_reads,
    runner,
    scope,
    segment,
    verify,
)
from src.services.curation.assist.member_reads import Members
from src.services.curation.assist_loop import audit
from src.services.curation.derived_files import DerivedPhoto


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import pytest

    from src.services.curation.region_verify import BoxVerdict


def is_class_locked(doc: Mapping[str, Any]) -> bool:
    """The class half of the item lock over a document (``fold_locks.is_locked_class``)."""
    source = str(doc.get('class_source') or '')
    return (
        source.startswith('human')
        or (source == 'external_label' and bool(doc.get('class_validated')))
        or bool(doc.get('test_holdout'))
    )


def _photo(photo: PhotoSource) -> DerivedPhoto:
    return DerivedPhoto(photo.image_id, f'/data/{photo.image_id}.jpg')


@dataclass
class DocSeams:
    """Patches the record seams of the assist package onto the documents ``docs()`` returns."""

    docs: Callable[[], dict[str, dict[str, Any]]]
    assist_answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    """The assist answer rows written, by crop id (the last write wins)."""
    box_answers: dict[str, dict[str, list[dict[str, str]]]] = field(default_factory=dict)
    verdict_calls: list[dict[str, int]] = field(default_factory=list)
    opinion_stamps: list[str | None] = field(default_factory=list)
    """The prompt-pack stamp of each class opinion write."""

    def key(self, crop_id: str) -> int:
        return list(self.docs()).index(crop_id) + 1

    def assist_of(self, crop_id: str) -> dict[str, Any] | None:
        """The item's assist answer as the wire shows it (``None``: no answer)."""
        row = self.assist_answers.get(crop_id)
        if row is None:
            return None
        return {
            'run_id': str(row['run_id']),
            'class_name': row['class_name'],
            'class_confidence': row['class_confidence'],
            'attributes': row['attributes'],
            'boxes': self.box_answers.get(crop_id, {}),
        }

    # ---- reads

    def _visible(self, doc: Mapping[str, Any]) -> bool:
        return not doc.get('test_holdout') and not doc.get('class_excluded')

    async def filter_members(self, flt: Any) -> Members:
        if flt.model_fields_set - {'cluster_uids'}:
            raise NotImplementedError(
                f'the fake reads only cluster_uids, got {flt.model_fields_set}'
            )
        wanted = {str(u) for u in flt.cluster_uids}
        named = {c: d for c, d in self.docs().items() if d.get('cluster_uid') in wanted}
        ids = sorted(c for c, d in named.items() if self._visible(d))
        return Members(
            ids,
            sum(1 for d in named.values() if d.get('test_holdout')),
            sum(1 for d in named.values() if d.get('class_excluded') and not d.get('test_holdout')),
            {c: self.key(c) for c in ids},
        )

    async def crop_members(self, crop_ids: Sequence[str]) -> Members:
        found = [c for c in dict.fromkeys(crop_ids) if c in self.docs()]
        docs = self.docs()
        visible = [c for c in found if self._visible(docs[c])]
        return Members(
            visible,
            sum(1 for c in found if docs[c].get('test_holdout')),
            sum(
                1
                for c in found
                if docs[c].get('class_excluded') and not docs[c].get('test_holdout')
            ),
            {c: self.key(c) for c in visible},
            not_found=len(set(crop_ids)) - len(found),
        )

    async def split_by_class_lock(self, ids: Sequence[str]) -> tuple[list[str], list[str]]:
        found = [i for i in dict.fromkeys(ids) if i in self.docs()]
        locked = [i for i in found if is_class_locked(self.docs()[i])]
        return [i for i in found if i not in locked], locked

    async def read_crops(self, ids: Sequence[str]) -> dict[str, CropSource]:
        found: dict[str, CropSource] = {}
        for crop_id in sorted(set(ids)):
            doc = self.docs().get(crop_id)
            if doc is None:
                continue
            key = self.key(crop_id)
            photo = PhotoSource(key, doc['image_id'], 'a/frame.jpg', 1, '00', None, 10, 10)
            found[crop_id] = CropSource(
                photo,
                key,
                tuple(doc['bbox_norm']),
                doc.get('detector_class_name'),
                doc.get('detector_confidence'),
            )
        return found

    async def item_keys(self, ids: Sequence[str]) -> list[int]:
        return [self.key(c) for c in ids if c in self.docs()]

    async def statuses(self, keys: Sequence[int]) -> list[str | None]:
        by_key = {self.key(c): d for c, d in self.docs().items()}
        return [by_key[k].get('region_status') for k in keys]

    async def requeue_for_run(self, ids: Sequence[str], *, run_id: str, verify: str) -> int:
        """The segment stage's requeue over the documents: a validated region set is left out (the
        lock rule), every other item is stamped with the run and its verify choice and goes back to
        pending, as ``region_requeue`` does on the record."""
        queued = 0
        for crop_id in ids:
            doc = self.docs()[crop_id]
            if doc.get('region_validated') and doc.get('region_verifier') in ('human', 'import'):
                continue
            doc.update(
                region_run_id=run_id, region_run_verify=verify, region_status='pending_detection'
            )
            queued += 1
        return queued

    async def read_item_boxes(self, item_keys: Sequence[int]) -> dict[int, list[ItemBoxRow]]:
        by_key = {self.key(c): d for c, d in self.docs().items()}
        out: dict[int, list[ItemBoxRow]] = {}
        for key in item_keys:
            doc = by_key.get(key)
            if doc is None:
                continue
            out[key] = [
                ItemBoxRow(
                    key,
                    key * 100 + n,
                    b.box_id,
                    b.state,
                    tuple(b.bbox_norm),
                    None if b.source == 'human' else 1,
                    b.source == 'import',
                    None,
                )
                for n, b in enumerate(read_boxes(doc))
            ]
        return out

    # ---- writes

    async def write_vlm_opinions(
        self, ctx: Any, rows: Mapping[str, dict[str, Any]], _crops: Any
    ) -> int:
        # a matched answer is this item's class (the fold: an opinion), any other outcome changes none
        self.opinion_stamps.append(getattr(ctx, 'pack_stamp', None))
        for crop_id, row in rows.items():
            if row['outcome'] == 'matched':
                self.docs()[crop_id].update(
                    class_id=row['class_id_hint'], class_name=row['class_name'], class_source='vlm'
                )
        return len(rows)

    async def write_assist_answers(
        self, _meta: Any, rows: Mapping[str, dict[str, Any]], _crops: Any
    ) -> int:
        self.assist_answers.update(rows)
        return len(rows)

    async def write_assist_box_attributes(
        self, _meta: Any, by_crop: Mapping[str, Mapping[str, list[dict[str, str]]]]
    ) -> int:
        for crop_id, boxes in by_crop.items():
            self.box_answers.setdefault(crop_id, {}).update(boxes)
        return len(by_crop)

    async def write_verdicts(
        self, verdicts: Mapping[int, Sequence[BoxVerdict]], *, model: str, pack_stamp: str
    ) -> tuple[int, int]:
        del model, pack_stamp
        by_key = {self.key(c): d for c, d in self.docs().items()}
        applied = left = 0
        for key, items in verdicts.items():
            doc = by_key[key]
            for verdict in items:
                box = next((b for b in doc['region_boxes'] if b['box_id'] == verdict.box_id), None)
                if (
                    box is None
                    or box.get('source') in ('human', 'import')
                    or box['state'] == 'rejected'
                ):
                    left += 1
                    continue
                box['state'] = 'accepted' if verdict.is_region else 'rejected'
                applied += 1
        self.verdict_calls.append({'applied': applied, 'left': left})
        return applied, left

    def patches(self) -> list[tuple[Any, str, Any]]:
        """``(module, name, replacement)`` of every seam, for a test that binds them itself."""
        patches: list[tuple[Any, str, Any]] = [
            (member_reads, 'filter_members', self.filter_members),
            (member_reads, 'crop_members', self.crop_members),
            (scope, 'split_by_class_lock', self.split_by_class_lock),
            (chunk, 'split_by_class_lock', self.split_by_class_lock),
            (chunk, 'read_crops', self.read_crops),
            (audit, 'read_crops', self.read_crops),
            (verify, 'read_crops', self.read_crops),
            (box_attributes, 'read_crops', self.read_crops),
            (runner, 'requeue_for_run', self.requeue_for_run),
            (segment, '_item_keys', self.item_keys),
            (segment, '_statuses', self.statuses),
            (scope, 'read_item_boxes', self.read_item_boxes),
            (verify, 'read_item_boxes', self.read_item_boxes),
            (box_attributes, 'read_item_boxes', self.read_item_boxes),
            (chunk, 'write_vlm_opinions', self.write_vlm_opinions),
            (chunk, 'write_assist_answers', self.write_assist_answers),
            (box_attributes, 'write_assist_box_attributes', self.write_assist_box_attributes),
            (verify, 'write_verdicts', self.write_verdicts),
        ]
        patches.extend(
            (m, 'derived_photo', _photo) for m in (vlm_class_batch, verify, box_attributes)
        )
        return patches

    def install(self, monkeypatch: pytest.MonkeyPatch) -> DocSeams:
        for module, name, value in self.patches():
            monkeypatch.setattr(module, name, value)
        return self
