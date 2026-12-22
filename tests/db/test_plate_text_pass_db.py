"""The library's plate pass against the record (pending the wave run: needs PostgreSQL 18).

One 4000 x 3000 photo holds one large car item. The engine is replaced by a fake that finds two plates (and
the frame engine's model list by a fixed answer); the database is real. A page of the box pass stores the plates as
accepted machine boxes in the photo's frame and settles its ledger; a second run stores no second set of boxes; a box a person rejected stays rejected
when the detector finds it again; the stored plate boxes are what the reading pass is offered, and a box a
person typed on is not. Synthetic data only.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from _plate_text_world import ITEM_BOX, claim, seed_item
from _typed_fakes import as_job_context
from sqlalchemy import text

from src.config.library_plates import VEHICLE_CLASSES
from src.db.repos.analysers import photos_needing
from src.db.repos.claims import append_claims
from src.db.repos.library_text_box_reads import text_boxes_of_photos, vehicles_of_photos
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import BoxStateSet, BoxTextSet
from src.services.detection import region_text_read
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.library import plate_pass as passes
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

FRONT = (0.1, 0.2, 0.4, 0.3)
BACK = (0.5, 0.6, 0.8, 0.7)
_BOXES = (
    'SELECT box_id, bbox::text AS bbox, state, detector FROM box_state WHERE item_key = :k '
    'ORDER BY ordinal'
)


class _Ctx:
    def __init__(self, project: uuid.UUID) -> None:
        self.project = project

    @asynccontextmanager
    async def session(self) -> Any:
        async with async_session_factory()() as session, project_tx(session, self.project):
            yield session


@pytest.fixture
def car(
    pg_env: Any, world: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> tuple[uuid.UUID, int, int]:
    """``(project, item_key, photo_key)``: a car item filling a 4000 x 3000 photo, folded, with a fake engine."""
    project, item_key, _det, _reader, photo_key = seed_item(pg_env, world)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE photos SET width = 4000, height = 3000 WHERE photo_key = %s', (photo_key,)
        )
        # the item fills the photo: the detection holds it, because the item's box is folded from the detection
        # again by every write of the pass (a box set on the folded state would be lost at the first run)
        conn.execute("UPDATE detections SET bbox = '{0,0,1,1}' WHERE item_key = %s", (item_key,))

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await apply(
                session, project, item_keys=[item_key], context=await fold_context(session, project)
            )

    asyncio.run(fold())

    class Engine:
        def __init__(self, _profile: Any) -> None:
            pass

        async def detect_batch_multi(self, _photo: Any, boxes: Any) -> list[list[Any]]:
            found = [
                RegionCandidate(bbox_norm=b, score=s, source='x', rectangularity=None)
                for b, s in ((FRONT, 0.9), (BACK, 0.8))
            ]
            return [found for _ in boxes]

    async def photo_file(key: str) -> Any:
        return SimpleNamespace(key=key)

    async def line_reader_absent(_model: str) -> bool:
        return False  # the plan asks the frame engine which models it holds: a database test has no frame engine

    monkeypatch.setattr(passes, 'RegionDetector', Engine)
    monkeypatch.setattr(region_text_read, 'model_installed', line_reader_absent)
    monkeypatch.setattr(passes, 'photo_file_for_key', photo_file)
    return project, item_key, photo_key


async def _plan(project: uuid.UUID) -> passes.Plan:
    async with _Ctx(project).session() as session:
        return await passes.make_plan(session)


async def _find(project: uuid.UUID, photo_key: int) -> dict[str, int]:
    plan = await _plan(project)
    counts = dict.fromkeys(passes.OWN_COUNTS, 0)
    await passes.find_plates(as_job_context(_Ctx(project)), project, [photo_key], plan, counts)
    return counts


async def _boxes(project: uuid.UUID, item_key: int) -> list[Any]:
    async with _Ctx(project).session() as session:
        return list((await session.execute(text(_BOXES), {'k': item_key})).all())


def test_the_vehicle_of_the_page_is_found_with_the_photos_size(car: Any) -> None:
    project, item_key, photo_key = car

    async def read() -> list[Any]:
        async with _Ctx(project).session() as session:
            return await vehicles_of_photos(session, project, [photo_key], VEHICLE_CLASSES)

    [vehicle] = asyncio.run(read())

    assert (vehicle.item_key, vehicle.width, vehicle.height) == (item_key, 4000, 3000)
    assert vehicle.long_side_px == pytest.approx(4000)


def test_the_box_pass_stores_the_plates_in_the_photos_frame_and_settles_the_ledger(
    car: Any,
) -> None:
    project, item_key, photo_key = car

    counts = asyncio.run(_find(project, photo_key))

    boxes = asyncio.run(_boxes(project, item_key))
    assert [(b.state, b.detector) for b in boxes] == [('accepted', 'plate_detector')] * 2
    assert counts['boxes_found'] == 2

    async def waiting() -> list[int]:
        plan = await _plan(project)
        async with _Ctx(project).session() as session:
            return await photos_needing(
                session,
                project,
                kind='plate_boxes',
                analyser_id=plan.boxes_analyser,
            )

    assert asyncio.run(waiting()) == []


def test_a_second_run_keeps_the_box_ids(car: Any) -> None:
    project, item_key, photo_key = car
    asyncio.run(_find(project, photo_key))
    first = [b.box_id for b in asyncio.run(_boxes(project, item_key))]

    asyncio.run(_find(project, photo_key))

    assert [b.box_id for b in asyncio.run(_boxes(project, item_key))] == first


def test_a_box_a_person_rejected_is_not_recreated(car: Any) -> None:
    project, item_key, photo_key = car
    asyncio.run(_find(project, photo_key))
    [front, _back] = asyncio.run(_boxes(project, item_key))

    async def reject() -> None:
        async with _Ctx(project).session() as session:
            crop = (
                await session.execute(
                    text('SELECT replace(crop_id::text, :d, :e) FROM items WHERE item_key = :k'),
                    {'d': '-', 'e': '', 'k': item_key},
                )
            ).scalar_one()
            payload = BoxStateSet(item_bbox=ITEM_BOX, state='rejected', region_seq=1)
            await append_claims(
                session,
                project,
                [claim(ClaimKind.BOX_STATE_SET, photo_key, crop, front.box_id, FRONT, payload)],
            )
            await apply(
                session, project, item_keys=[item_key], context=await fold_context(session, project)
            )

    asyncio.run(reject())
    asyncio.run(_find(project, photo_key))

    states = {b.box_id: b.state for b in asyncio.run(_boxes(project, item_key))}
    assert states[front.box_id] == 'rejected'


def test_the_reading_pass_is_offered_the_plates_and_not_a_box_a_person_typed_on(car: Any) -> None:
    project, item_key, photo_key = car
    asyncio.run(_find(project, photo_key))
    [front, back] = asyncio.run(_boxes(project, item_key))

    async def offered() -> list[str]:
        async with _Ctx(project).session() as session:
            [photo] = await text_boxes_of_photos(
                session,
                project,
                [photo_key],
                detector='plate_detector',
                min_height_px=32,
                per_photo=16,
            )
        return [b.box_id for i in photo.items for b in i.boxes]

    async def type_on_back() -> None:
        async with _Ctx(project).session() as session:
            crop = (
                await session.execute(
                    text('SELECT replace(crop_id::text, :d, :e) FROM items WHERE item_key = :k'),
                    {'d': '-', 'e': '', 'k': item_key},
                )
            ).scalar_one()
            payload = BoxTextSet(item_bbox=ITEM_BOX, text='ZZ99QQ88', region_seq=1)
            await append_claims(
                session,
                project,
                [claim(ClaimKind.BOX_TEXT_SET, photo_key, crop, back.box_id, BACK, payload)],
            )
            await apply(
                session, project, item_keys=[item_key], context=await fold_context(session, project)
            )

    assert asyncio.run(offered()) == [front.box_id, back.box_id]
    asyncio.run(type_on_back())
    assert asyncio.run(offered()) == [front.box_id]
