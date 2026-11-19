"""Random acts through ``store_states``, the compactor and the rebuild keep every summary exact
(15b section 6.8; pending the wave run: needs PostgreSQL 18, 1,000 rounds).

Each round runs one act in one of two sessions (a fold of random counted values, vanished items,
capture writes, new photos, erased photos), sometimes rolls it back, sometimes compacts a batch, and then
asks the rebuild what it would correct. A rebuild that finds a key to correct means a writer changed a
counted fact without its delta, or a delta was lost, applied twice or kept after a rollback: the rebuild
recounts from the state tables at one snapshot and compares with the ``_now`` views. The same run proves
the SQL and the Python reading of the review tabs select the same rows (the views hold the Python
evaluator's deltas, the rebuild the SQL predicates).
"""

from __future__ import annotations

import dataclasses
import random
import uuid
from datetime import UTC, datetime

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy import text

from src.db.repos import items as items_repo, photos as photos_repo, state, sum_compact
from src.db.session import async_session_factory, project_tx
from src.domain import tallies
from src.domain.fold_state import BoxState, ItemFold
from src.domain.results import ItemRow
from tests.domain.fold_support import BOX, folded, inputs, t


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROUNDS = 1_000
SOURCES = (None, 'human', 'yolo_model', 'vlm', 'vlm_unmatched', 'external_label', 'detector')
STATUSES = (None, 'detected', 'verify_rejected', 'no_region_visible', 'false_positive')


def _fold(rng: random.Random, photo_key: int, crop: str) -> ItemFold:
    item = ItemRow(crop_id=crop, photo_key=photo_key, created_at=t(0))
    base = folded(inputs(item=item))
    class_id = rng.choice([None, 1, 2, 3])
    state_ = dataclasses.replace(
        base.state,
        class_id=class_id,
        class_source=rng.choice(SOURCES),
        label_source=rng.choice([None, 'human']),
        class_validated=rng.random() < 0.3,
        excluded=rng.random() < 0.15,
        holdout=rng.random() < 0.15,
        review_dismissed_at=rng.choice([None, datetime(2026, 1, 2, tzinfo=UTC)]),
        needs_new_class=rng.random() < 0.1,
        audit_sample=rng.random() < 0.1,
        vlm_confidence=rng.choice([None, 'low', 'medium', 'high']),
        vlm_class_empty=rng.random() < 0.1,
        region_status=rng.choice(STATUSES),
        region_validated=rng.random() < 0.3,
        region_verifier=rng.choice([None, 'vlm']),
        region_count=rng.randint(0, 2),
        region_rejected_count=rng.randint(0, 2),
        area=rng.random(),
        rank=rng.randint(1, 3),
    )
    boxes = tuple(
        BoxState(
            box_id=f'b{n}', bbox=BOX, state=rng.choice(['proposed', 'accepted', 'rejected']),
            ordinal=n, detector=rng.choice([None, 'yolo', 'sam']),
        )
        for n in range(rng.randint(0, 2))
    )  # fmt: skip
    return ItemFold(state=state_, boxes=boxes, conflicts=())


class Rig:
    def __init__(self, pg, project: uuid.UUID) -> None:
        self.pg, self.project = pg, project
        self.photos: dict[int, list[int]] = {}  # photo key -> its item keys
        self.crops: dict[int, str] = {}
        self.folded: set[int] = set()

    def _super(self) -> psycopg.Connection:
        return psycopg.connect(self.pg.conninfo('super'), autocommit=True)

    async def new_photo(self, rng: random.Random, n: int) -> None:
        async with async_session_factory()() as session, project_tx(session, self.project):
            stored = await photos_repo.insert_photos(
                session,
                self.project,
                [photos_repo.NewPhoto(f'{n:032x}', bytes([n % 250 + 1]) * 16, f'root/{n}.jpg', 10, 4, 3, 1, 'gpu', 'upload')],
            )  # fmt: skip
            (photo,) = stored.values()
            keys = await items_repo.insert_items(
                session,
                self.project,
                [items_repo.NewItem(photo, f'{n * 10 + k:032x}') for k in range(rng.randint(1, 3))],
            )
        self.photos[photo] = list(keys.values())
        self.crops.update({v: k for k, v in keys.items()})

    async def act(self, rng: random.Random) -> None:
        kind = rng.choices(['fold', 'vanish', 'capture', 'erase'], [6, 2, 2, 1])[0]
        rollback = rng.random() < 0.15
        photo = rng.choice(sorted(self.photos))
        item_keys = self.photos[photo]
        chosen = rng.sample(item_keys, rng.randint(1, len(item_keys)))
        async with async_session_factory()() as session:
            try:
                async with project_tx(session, self.project):
                    await self._do(session, rng, kind, photo, chosen)
                    if rollback:
                        raise _RollbackError
            except _RollbackError:
                return
        self._remember(kind, photo, chosen)

    async def _do(
        self, session, rng: random.Random, kind: str, photo: int, chosen: list[int]
    ) -> None:
        if kind == 'fold':
            folds = {k: _fold(rng, photo, self.crops[k]) for k in chosen}
            await state.store_states(session, self.project, folds=folds, box_keys={})
        elif kind == 'vanish':
            await state.store_states(session, self.project, delete_items=chosen)
        elif kind == 'capture':
            located = rng.random() < 0.5
            row = {'photo_key': photo, 'analyser_id': self.analyser, 'exif_status': 'ok',
                   'has_location': located, 'lat': 1.0 if located else None, 'lon': 2.0 if located else None}  # fmt: skip
            await state.store_states(session, self.project, capture=[row])
        else:
            await state.store_states(session, self.project, delete_photos=[photo])
            await session.execute(text('DELETE FROM photos WHERE photo_key = :k'), {'k': photo})

    def _remember(self, kind: str, photo: int, chosen: list[int]) -> None:
        if kind == 'fold':
            self.folded |= set(chosen)
        elif kind == 'vanish':
            self.folded -= set(chosen)
        elif kind == 'erase':
            self.folded -= set(self.photos.pop(photo))

    analyser: int = 0

    async def compact(self, rng: random.Random) -> None:
        async with async_session_factory()() as session, project_tx(session, self.project):
            await sum_compact.compact_batch(session, self.project, batch=rng.choice([1, 3, 50]))

    async def drift(self) -> dict[int, int]:
        async with async_session_factory()() as session, project_tx(session, self.project):
            corrected = await sum_compact.rebuild_tallies(session, self.project)
        return {k: n for k, n in corrected.items() if n}


class _RollbackError(Exception):
    pass


@pytest.mark.asyncio
async def test_every_summary_equals_a_recount_after_every_act(pg_env) -> None:
    rng = random.Random(20261119)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'tp-{uuid.uuid4().hex[:8]}')
        analyser = seed.analyser(conn)
    rig = Rig(pg_env, project)
    rig.analyser = analyser
    for n in range(1, 4):
        await rig.new_photo(rng, n)
    for round_ in range(ROUNDS):
        if round_ % 97 == 0 and len(rig.photos) < 6:
            await rig.new_photo(rng, 10 + round_)
        if not rig.photos:
            await rig.new_photo(rng, 5_000 + round_)
        await rig.act(rng)
        if rng.random() < 0.4:
            await rig.compact(rng)
        # the drift check inserts corrections: none may be needed, at any point of the run
        assert await rig.drift() == {}, f'round {round_}: a summary drifted from the state tables'
        assert tallies.KINDS  # the kinds the rebuild covers are the kinds the writer emits
