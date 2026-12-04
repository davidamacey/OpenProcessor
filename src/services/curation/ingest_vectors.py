"""The vectors of a commit group: the spaces ingest writes into, the vectors of the items and photos it stores, and
the placement of new items in the serving partition (15a section 6).

Split out of :mod:`src.services.curation.ingest_index`, which decides what the group stores; this module writes
what the stored photos' embeddings are: the primary item and frame spaces (and a library's face space), one vector per
item and frame (a gap where there is none), and the membership rows of new items. Every function runs in the group's
transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.project_context import current_project
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.items import item_keys_of_photos
from src.db.repos.placements import NewMembership, insert_memberships
from src.db.repos.reindex_reads import current_revisions
from src.db.repos.state import tally_placements
from src.db.repos.vectors import VectorRow, insert_vectors, missing_vector_tables, record_gaps
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import FAILED
from src.domain.tallies import Membership
from src.services.clustering.assign import place_new
from src.services.curation.ingest_refresh import clear_held_box_vectors, redo_kept
from src.services.curation.ingest_rerun import redo_moved
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow
    from src.services.curation.ingest_index import _Group
    from src.services.record.attach import AttachOutcome


def project_predates_record(slug: str) -> Exception:
    """The refusal for a project made before the record store (it has no vector tables)."""
    return rejection(
        409,
        'project_predates_record',
        f'project {slug!r}: this project predates the record store: create a new project and '
        'ingest again',
    )


@dataclass(frozen=True)
class WriteSpaces:
    item: SpaceRow
    frame: SpaceRow | None
    face: SpaceRow | None = None
    """A library's face space; ``None`` for a workspace project."""


async def write_spaces(
    session: AsyncSession, project: uuid.UUID, lock_key: int, *, library: bool = False
) -> WriteSpaces:
    """The primary item and frame spaces ingest writes (and a library's face space); refuses a
    project without their tables."""
    live = await list_spaces(session, project, live_only=True)
    primary = {s.target: s for s in live if s.role is Role.PRIMARY}
    item = primary.get(Target.ITEM)
    slug = current_project().record.slug
    if item is None:
        raise project_predates_record(slug)
    frame = primary.get(Target.FRAME)
    face = primary.get(Target.FACE) if library else None
    if library and face is None:
        raise project_predates_record(slug)
    wanted = [item] + [s for s in (frame, face) if s is not None]
    if await missing_vector_tables(session, lock_key, wanted):
        raise project_predates_record(slug)
    return WriteSpaces(item, frame, face)


async def revisions_before(
    session: AsyncSession, project: uuid.UUID, group: _Group
) -> dict[int, int]:
    """The box token of each item the group's stored photos already have, read before ``attach``:
    what a vector computed earlier stands against."""
    stored = [
        group.photo_keys[i]
        for i in group.live()
        if i in group.photo_keys and i not in group.inserted
    ]
    keys = await item_keys_of_photos(session, stored)
    return await current_revisions(session, project, Target.ITEM, keys)


async def write_vectors(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    spaces: WriteSpaces,
    group: _Group,
    attached: AttachOutcome,
    before: Mapping[int, int],
    *,
    frame_mode_none: bool,
) -> None:
    """The vectors of the items created now and of the new photos; a gap for each that has none.
    A kept item of a stored photo whose box token moved since ``before`` (the machine gave it a new
    box) gets the run's vector against the new token, or loses its old one and gets a gap: a vector
    that stood for another box must never be served. A kept item whose box a person set keeps its
    token, so its vector stays. Every item a refreshed photo kept (found again, or held by a person's claim and not
    found) stood for the old pixels: it gets the run's vector or none and a gap (``redo_kept``), and the box vectors of
    the held ones go (``clear_held_box_vectors``)."""
    created = set(attached.created)
    embedded: list[tuple[int, list[float]]] = []
    gaps: list[tuple[int, str]] = []
    kept: dict[int, tuple[list[float] | None, str]] = {}
    kept_refreshed: dict[int, tuple[list[float] | None, str]] = {
        key: (None, 'not_selected')
        for key in await item_keys_of_photos(
            session, [group.photo_keys[i] for i in group.refreshed]
        )
        if key not in set(attached.item_keys.values())
    }
    held = sorted(kept_refreshed)
    for i in sorted(group.photo_keys):
        p = group.prepared[i]
        for cid, item in zip(p.cids, p.items, strict=True):
            key = attached.item_keys[cid]
            reason = 'failed' if item.embedding_state == FAILED else 'not_selected'
            vector = None if item.pe_embedding is None else [float(v) for v in item.pe_embedding]
            if key in created:
                if vector is not None:
                    embedded.append((key, vector))
                else:
                    gaps.append((key, reason))
            elif key in before:
                kept[key] = (vector, reason)
            elif i in group.refreshed:
                kept_refreshed[key] = (vector, reason)
    # stored against the token of the box the fold gave each item, so a later move makes it stale
    now = await current_revisions(
        session,
        project,
        Target.ITEM,
        [k for k, _ in embedded] + sorted(before) + sorted(kept_refreshed),
    )
    vectors = [VectorRow(key, vector, now[key]) for key, vector in embedded]
    await insert_vectors(session, project, lock_key, spaces.item, vectors)
    gaps += await redo_moved(session, project, lock_key, spaces.item, kept, before, now)
    await record_gaps(session, project, spaces.item.id, gaps)
    await redo_kept(session, project, lock_key, spaces.item, kept_refreshed, now)
    await clear_held_box_vectors(session, project, lock_key, held)
    if spaces.frame is None:
        return
    frames: list[VectorRow] = []
    frame_gaps: list[tuple[int, str]] = []
    for i in sorted(group.inserted):
        whole = group.prepared[i].whole_frame_embedding
        if whole is not None and len(whole):
            frames.append(VectorRow(group.photo_keys[i], [float(v) for v in whole]))
        else:
            frame_gaps.append(
                (group.photo_keys[i], 'not_selected' if frame_mode_none else 'failed')
            )
    await insert_vectors(session, project, lock_key, spaces.frame, frames)
    await record_gaps(session, project, spaces.frame.id, frame_gaps)


async def place_created(
    session: AsyncSession, project: uuid.UUID, group: _Group, attached: AttachOutcome
) -> None:
    """Place the items created now in the serving partition of the item target: their membership rows
    are written in this transaction and counted in their clusters (``tally_placements``). Nothing when
    the project serves no partition, or none fitted to this embedding space; an item with no vector
    has nothing to place by."""
    created = set(attached.created)
    keys: list[int] = []
    vectors: list[Any] = []
    for i in sorted(group.photo_keys):
        p = group.prepared[i]
        for cid, item in zip(p.cids, p.items, strict=True):
            key = attached.item_keys[cid]
            if key in created and item.pe_embedding is not None:
                keys.append(key)
                vectors.append(item.pe_embedding)
    if not keys:
        return
    placements = await place_new(
        session,
        project=project,
        target='item',
        item_ids=[str(k) for k in keys],
        vectors=np.asarray(vectors, dtype=np.float32),
    )
    if not placements:
        return
    new = [
        NewMembership(p.partition_id, key, p.cluster_uid, p.state, p.score, p.margin)
        for key, p in zip(keys, placements, strict=True)
    ]
    await insert_memberships(session, project, new)
    await tally_placements(
        session,
        project,
        {
            m.item_key: [Membership(m.partition_id, m.cluster_uid, m.score)]
            for m in new
            if m.cluster_uid is not None
        },
    )
