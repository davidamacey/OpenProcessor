"""Items written through the record's own writers, for the review route tests (needs PostgreSQL)."""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from typing import Any

from fastapi.testclient import TestClient

from src.db.repos import items as items_repo, photos as photos_repo, state
from src.db.session import async_session_factory, project_tx
from src.domain.fold_state import ItemFold
from src.domain.results import ItemRow
from tests.domain.fold_support import folded, inputs, t


class SeededClient(TestClient):
    """The test client of a curation app, with the id of the item each seeded name holds."""

    crops: dict[str, uuid.UUID]


def seed_items(project: uuid.UUID, specs: dict[str, dict[str, Any]]) -> dict[str, uuid.UUID]:
    """Write one photo and one item per name; ``{name: crop id}``."""

    async def write() -> dict[str, uuid.UUID]:
        crops: dict[str, uuid.UUID] = {}
        async with async_session_factory()() as session, project_tx(session, project):
            folds: dict[int, ItemFold] = {}
            for n, (name, fields) in enumerate(specs.items(), start=1):
                shown = f'{n:032x}'
                stored = await photos_repo.insert_photos(
                    session,
                    project,
                    [photos_repo.NewPhoto(f'{n:032x}', bytes([n]) * 16, bytes([n]) * 32, f'root/{n}.jpg', 10, 4, 3, 1, 'gpu', 'upload')],
                )  # fmt: skip
                (photo,) = stored.values()
                keys = await items_repo.insert_items(
                    session, project, [items_repo.NewItem(photo, shown)]
                )
                (item_key,) = keys.values()
                base = folded(inputs(item=ItemRow(crop_id=shown, photo_key=photo, created_at=t(0))))
                folds[item_key] = ItemFold(
                    state=dataclasses.replace(base.state, **fields, detector_analyser_id=None),
                    boxes=(),
                    conflicts=(),
                )
                crops[name] = uuid.UUID(shown)
            await state.store_states(session, project, folds=folds, box_keys={})
        return crops

    return asyncio.run(write())
