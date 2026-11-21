"""What the ``embed`` scope embeds: which items, which parts, only the missing.

Resolved once at plan time and persisted with a job, so a dry run, an in-request run and a background
job act on the same ids. ``crop_ids`` is ``None`` when the target was whole images (every item on
them); a crop-id or filter target embeds exactly the items it named. The targets are read from the
record: the items of the photos with their boxes (``item_state``, ``box_state``) and, for an
only-missing run, which of them already have a vector in the primary item and box spaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from src.clients import photo_path
from src.config import get_curation_config
from src.config.project_context import current_project_id, current_project_key
from src.config.region_fields import get_region_fields
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.rerun_reads import (
    ItemBoxes,
    box_ids_with_current_vector,
    items_with_boxes,
    keys_with_vector,
)
from src.db.session import async_session_factory, project_tx
from src.db.vector_ddl import qualified_of
from src.domain.embedding_spaces import Target
from src.domain.region_boxes import read_boxes
from src.services.curation.region_box_embeddings import embeddable, missing_boxes
from src.services.curation.reprocess_embed import ALL_PARTS, EmbedTarget, target_has_work


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.reprocess_models import EmbedOptions

# Frame vectors are written by ingest and never go missing for an item, so an
# only-missing run leaves them alone unless asked.
_MISSING_PARTS = frozenset({'crop', 'region'})


class EmbedSpec(BaseModel):
    crop_ids: list[str] | None = None
    only_missing: bool = False
    parts: list[str]

    @classmethod
    def build(cls, options: EmbedOptions, crop_ids: list[str] | None) -> EmbedSpec:
        default = _MISSING_PARTS if options.only_missing else ALL_PARTS
        return cls(
            crop_ids=crop_ids,
            only_missing=options.only_missing,
            parts=sorted(set(options.parts) if options.parts is not None else default),
        )

    @property
    def part_set(self) -> frozenset[str]:
        return frozenset(self.parts)


async def _table(session: AsyncSession, target: Target) -> str | None:
    space = await get_primary_space(session, current_project_id(), target)
    return None if space is None else qualified_of(current_project_key(), space)


def _source(item: ItemBoxes, current: set[str]) -> dict[str, Any]:
    """The item as the ``embed`` scope reads a document: its box, its region boxes and the boxes
    whose stored vector is current (entries without the vectors, as ``current_vectors`` allows)."""
    F = get_region_fields()
    return {
        'bbox_norm': list(item.bbox),
        F.boxes: [dict(b) for b in item.boxes],
        F.box_embeddings: [
            {'box_id': b['box_id'], 'bbox_norm': b['bbox_norm'], 'embedding': []}
            for b in item.boxes
            if b['box_id'] in current
        ],
    }


@dataclass
class _Read:
    items: list[ItemBoxes]
    have: set[int]
    """Item keys that already have a vector in the primary item space."""
    current: dict[int, set[str]]
    """Per item, the box ids whose vector is current (only read for an only-missing run)."""


async def _read(photos: Sequence[StoredPhoto], spec: EmbedSpec) -> _Read:
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        items = await items_with_boxes(session, [p.photo_key for p in photos])
        if spec.crop_ids is not None:
            wanted = set(spec.crop_ids)
            items = [i for i in items if i.crop_id in wanted]
        keys = [i.item_key for i in items]
        item_table = await _table(session, Target.ITEM)
        box_table = await _table(session, Target.BOX)
        have = await keys_with_vector(session, item_table, keys) if item_table and keys else set()
        current = (
            await box_ids_with_current_vector(session, box_table, keys)
            if box_table and spec.only_missing
            else {}
        )
    return _Read(items, have, current)


def _targets(photos: Sequence[StoredPhoto], spec: EmbedSpec, read: _Read) -> list[EmbedTarget]:
    by_photo: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    skip: set[str] = set()
    for item in read.items:
        by_photo.setdefault(item.photo_key, []).append(
            (item.crop_id, _source(item, read.current.get(item.item_key, set())))
        )
        if spec.only_missing and item.item_key in read.have:
            skip.add(item.crop_id)
    return [
        EmbedTarget(
            image_id=photo.image_id,
            image_path=str(photo_path.key_path(photo.storage_key)),
            items=by_photo.get(photo.photo_key, []),
            skip_crop=frozenset(skip),
        )
        for photo in photos
    ]


async def embed_targets(photos: Sequence[StoredPhoto], spec: EmbedSpec) -> list[EmbedTarget]:
    """The targets the ``embed`` scope runs over, one per photo: the one selection behind the applied
    run and the dry run."""
    return _targets(photos, spec, await _read(photos, spec))


async def plan_embed_counts(photos: Sequence[StoredPhoto], spec: EmbedSpec) -> dict[str, int]:
    """Dry-run counters from the same targets the applied run uses: ``to_embed`` equals
    ``crop_written`` and ``images_to_embed`` equals ``queued`` when every image is readable."""
    read = await _read(photos, spec)
    targets = _targets(photos, spec, read)
    items = [pair for t in targets for pair in t.items]
    crops = sum(
        1 for t in targets for cid, s in t.items if s.get('bbox_norm') and cid not in t.skip_crop
    )
    to_embed = crops if 'crop' in spec.part_set else 0
    cfg = get_curation_config()
    return {
        'items': len(items),
        'without_vector': len(read.items) - len(read.have),
        'to_embed': to_embed,
        'estimated_vector_kb': to_embed * cfg.encoder_embedding_dim * 4 // 1000,
        'images_to_embed': sum(
            target_has_work(t, spec.part_set, only_missing=spec.only_missing) for t in targets
        ),
        'region_boxes_to_embed': sum(
            len(embeddable(read_boxes(src)) if not spec.only_missing else missing_boxes(src))
            for _, src in items
        )
        if 'region' in spec.part_set
        else 0,
    }


__all__ = ['EmbedSpec', 'embed_targets', 'plan_embed_counts']
