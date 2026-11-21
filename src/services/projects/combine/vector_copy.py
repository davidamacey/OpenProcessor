"""Which of a source page's vectors a combine writes into the target, and the write (D10).

A vector is comparable between two projects only when both hold a space of the same ``space_key``
(model and version), and it is the vector of what the subject is now only when its ``input_rev``
is the subject's own revision (the token of its box for an item, region for a box, none for a
frame; a label or a freeze keeps an item's vector current, a moved box does not). The pure
part (:func:`vector_plan`, :func:`current`, :func:`select_vectors`) decides which source vectors
qualify; :func:`copy_vectors` writes them with the target's own revisions, read after the page's
last fold. A vector that does not qualify is left out and counted: the person's ``backfill``
re-index finds the subject by the missing row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.db.repos.reindex_reads import EMBEDDED_BOX_STATES
from src.db.repos.vectors import VectorRow, box_keys_of_items, insert_vectors
from src.domain.embedding_spaces import Role, Target


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    import numpy as np
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow
    from src.services.projects.combine.source import SourceVectors

FRAME_REVISION = 0
"""A frame vector has no subject revision."""


def vector_plan(
    source_spaces: Mapping[Target, str], target_spaces: Sequence[SpaceRow]
) -> dict[Target, SpaceRow | None]:
    """For each kind the source has a primary space of (``source_spaces``: its ``space_key``), the
    target's live primary space of the same key, or ``None`` when the target has none (those
    vectors are not copied)."""
    live = {(s.target, s.space_key): s for s in target_spaces if s.role is Role.PRIMARY}
    return {kind: live.get((kind, key)) for kind, key in source_spaces.items()}


def current(row_rev: int, state_rev: int) -> bool:
    """A vector is the subject's own when it was computed from the revision the subject is at."""
    return row_rev == state_rev


@dataclass(frozen=True)
class ItemSubject:
    source_key: int
    target_key: int
    crop_revision: int
    """The token of the source item's box (``src.domain.item_geometry.crop_revision``)."""
    region_revision: int


@dataclass(frozen=True)
class PhotoSubject:
    source_key: int
    target_key: int


@dataclass(frozen=True)
class BoxSubject:
    source_box_key: int
    target_item_key: int
    box_id: str
    state: str
    """The source box's state: only a box a person or the verifier settled has a vector."""
    region_revision: int
    """The source item's region revision."""


@dataclass
class Selection:
    items: dict[int, np.ndarray] = field(default_factory=dict)
    """Target item key to its vector."""
    frames: dict[int, np.ndarray] = field(default_factory=dict)
    boxes: dict[tuple[int, str], np.ndarray] = field(default_factory=dict)
    """(target item key, box id) to the vector."""
    dropped: int = 0
    """Source vectors left out: another space, or computed from an older revision."""
    copied_spaces: set[str] = field(default_factory=set)


def select_vectors(
    plan: Mapping[Target, SpaceRow | None],
    vectors: Mapping[Target, SourceVectors],
    *,
    items: Sequence[ItemSubject],
    photos: Sequence[PhotoSubject],
    boxes: Sequence[BoxSubject],
) -> Selection:
    """The source vectors of the page's copied subjects that the target can hold, by target key."""
    picked = Selection()
    if (held := vectors.get(Target.ITEM)) is not None:
        for subject in items:
            vector = _take(
                picked, plan.get(Target.ITEM), held, subject.source_key, subject.crop_revision
            )
            if vector is not None:
                picked.items[subject.target_key] = vector
    if (held := vectors.get(Target.FRAME)) is not None:
        for photo in photos:
            vector = _take(picked, plan.get(Target.FRAME), held, photo.source_key, FRAME_REVISION)
            if vector is not None:
                picked.frames[photo.target_key] = vector
    if (held := vectors.get(Target.BOX)) is not None:
        for box in boxes:
            if box.state not in EMBEDDED_BOX_STATES:
                continue
            vector = _take(
                picked, plan.get(Target.BOX), held, box.source_box_key, box.region_revision
            )
            if vector is not None:
                picked.boxes[(box.target_item_key, box.box_id)] = vector
    return picked


def _take(
    picked: Selection, space: SpaceRow | None, vectors: SourceVectors, key: int, state_rev: int
) -> np.ndarray | None:
    """The source's vector of the subject when the target can hold it; else ``None``, counted
    dropped when the source had one."""
    held = vectors.rows.get(key)
    if held is None:
        return None
    embedding, row_rev = held
    if space is None or not current(row_rev, state_rev):
        picked.dropped += 1
        return None
    return embedding


async def copy_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    lock_key: int,
    plan: Mapping[Target, SpaceRow | None],
    picked: Selection,
    revisions: Mapping[int, tuple[int, int]],
) -> int:
    """Write the selected vectors; ``revisions`` are the target items' ``(crop, region)``
    revisions after the page's last fold. A box the target has no row for is counted dropped.
    Returns the number of vectors dropped here and in :func:`select_vectors`."""
    dropped = picked.dropped
    if picked.items and (space := plan[Target.ITEM]) is not None:
        rows = [VectorRow(k, _floats(v), revisions[k][0]) for k, v in picked.items.items()]
        await insert_vectors(session, project_id, lock_key, space, rows)
        picked.copied_spaces.add(space.space_key)
    if picked.frames and (space := plan[Target.FRAME]) is not None:
        rows = [VectorRow(k, _floats(v), FRAME_REVISION) for k, v in picked.frames.items()]
        await insert_vectors(session, project_id, lock_key, space, rows)
        picked.copied_spaces.add(space.space_key)
    if picked.boxes and (space := plan[Target.BOX]) is not None:
        box_keys = await box_keys_of_items(session, {i for i, _ in picked.boxes})
        rows = []
        for (item_key, box_id), vector in picked.boxes.items():
            box_key = box_keys.get((item_key, box_id))
            if box_key is None:
                dropped += 1
            else:
                rows.append(VectorRow(box_key, _floats(vector), revisions[item_key][1]))
        await insert_vectors(session, project_id, lock_key, space, rows)
        if rows:
            picked.copied_spaces.add(space.space_key)
    return dropped


def _floats(vector: np.ndarray) -> list[float]:
    return [float(v) for v in vector]


__all__ = [
    'FRAME_REVISION',
    'BoxSubject',
    'ItemSubject',
    'PhotoSubject',
    'Selection',
    'copy_vectors',
    'current',
    'select_vectors',
    'vector_plan',
]
