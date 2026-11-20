"""Read the vectors a near-duplicate run groups, by member key.

A project level reads its space's vector table on the record (``vector_stream``): a frame by its
photo key, an item by its item key with the photo it stands on and its detector class. The core
level reads the core global index (``env.core``): its member key is the image's
``image_contents.id``, turned into the index's image id at this boundary and back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.db.repos import near_dup as repo
from src.db.repos.vector_stream import (
    read_items_by_keys,
    read_items_of_photos,
    read_vectors_by_keys,
    stream_frame_vectors,
)
from src.services.near_duplicates.candidates import unit_rows


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from src.db.repos.vector_stream import ItemVector
    from src.services.near_duplicates.runs import CoreSource, Env

MGET_CHUNK = 500
FRAME_BATCH = 20_000


@dataclass(frozen=True)
class MemberDoc:
    """One group member: its key, unit vector, and for an item its photo key and detector class."""

    member_id: int
    vector: np.ndarray
    photo_key: int | None = None
    detector_class: str | None = None


def project_source(env: Env) -> tuple[uuid.UUID, str, int]:
    """The project, vector table and dimension a project level reads (fail closed otherwise)."""
    if env.project_id is None or env.plan.vector_table is None:
        msg = f'the {env.plan.level} level has no project vector table'
        raise RuntimeError(msg)
    return env.project_id, env.plan.vector_table, env.plan.dim


def _item_member(item: ItemVector) -> MemberDoc:
    return MemberDoc(
        item.item_key, unit_rows(item.vector.reshape(1, -1))[0], item.photo_key, item.detector_class
    )


async def _core_members(env: Env, core: CoreSource, keys: list[int]) -> dict[int, MemberDoc]:
    async with env.scope() as session:
        image_ids = await repo.core_image_ids(session, keys)
    key_of = {image_id: key for key, image_id in image_ids.items()}
    wanted = sorted(key_of)
    found: dict[int, MemberDoc] = {}
    for start in range(0, len(wanted), MGET_CHUNK):
        response = await core.client.mget(
            index=core.index,
            body={'ids': wanted[start : start + MGET_CHUNK]},
            _source_includes=[core.field],
        )
        for doc in response.get('docs') or []:
            raw = (doc.get('_source') or {}).get(core.field) if doc.get('found') else None
            if raw:
                key = key_of[doc['_id']]
                found[key] = MemberDoc(key, unit_rows([raw])[0])
    return found


async def fetch_members(env: Env, keys: Iterable[int]) -> dict[int, MemberDoc]:
    """The members of ``keys`` that exist and carry a vector; the others are simply absent."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    if env.core is not None:
        return await _core_members(env, env.core, wanted)
    project, table, dim = project_source(env)
    async with env.scope() as session:
        if env.plan.is_item:
            items = await read_items_by_keys(
                session, project, table=table, dim=dim, item_keys=wanted
            )
            return {i.item_key: _item_member(i) for i in items}
        vectors = await read_vectors_by_keys(session, project, table=table, dim=dim, keys=wanted)
    return {key: MemberDoc(key, unit_rows(v.reshape(1, -1))[0]) for key, v in vectors.items()}


async def all_frames(env: Env) -> dict[int, MemberDoc]:
    """Every frame of the level's space that has a vector, read in photo-key batches."""
    project, _table, _dim = project_source(env)
    found: dict[int, MemberDoc] = {}
    after = 0
    while True:
        async with env.scope() as session:
            block = await stream_frame_vectors(
                session, project, env.plan.space_key, after, FRAME_BATCH
            )
        if not block.photo_keys:
            return found
        unit = unit_rows(block.matrix)
        found.update((k, MemberDoc(k, unit[row])) for row, k in enumerate(block.photo_keys))
        after = block.photo_keys[-1]


async def items_of_photos(env: Env, photo_keys: Iterable[int]) -> list[MemberDoc]:
    """Every item with a vector that stands on one of ``photo_keys``."""
    project, table, dim = project_source(env)
    async with env.scope() as session:
        items = await read_items_of_photos(
            session, project, table=table, dim=dim, photo_keys=sorted(set(photo_keys))
        )
    return [_item_member(i) for i in items]


def stack(members: Iterable[MemberDoc]) -> tuple[list[int], np.ndarray]:
    """Members sorted by key, with their vectors as one matrix."""
    ordered = sorted(members, key=lambda m: m.member_id)
    if not ordered:
        return [], np.zeros((0, 0), dtype=np.float32)
    return [m.member_id for m in ordered], np.stack([m.vector for m in ordered])
