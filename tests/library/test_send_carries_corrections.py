"""What a person set survives a send into a project, over real rows (database tests, pending the wave run).

The corrections are claims of the library folded into ``photo_state`` by its one writer; the send's job is the
registered handler, run as in ``test_send_to_project.py``. The offline halves are in
``tests/projects/combine/test_combine_corrections.py``, ``test_combine_region_seed.py`` and
``test_send_abandoned_target.py``.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import insert_row, sql
from psycopg.types.json import Jsonb

from src.db.repos.claims import append_claims
from src.db.repos.photo_state import store_photo_states
from src.db.repos.photos import captures_for_update
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_library_meta import place_corrected, text_set, time_corrected
from src.services.periodic import project_delete_sweep
from src.services.projects.combine import job, runs
from src.services.source_backfill import capture as backfill
from tests.library.test_send_to_project import _id, _library, _run_part, world
from tests.projects.combine.record_seed import region_profile


if TYPE_CHECKING:
    from tests.projects.combine.world import RecordWorld

pytestmark = pytest.mark.db

__all__ = ['world']

RAW_TIME = dt.datetime.fromisoformat('2024-03-05T14:22:11')
SET_TIME = dt.datetime.fromisoformat('2019-07-01T09:00:00')


async def _person_sets(world: RecordWorld) -> tuple[list[str], list[int]]:
    """Every library photo read its time and position from the file; photo one then gets a person's time, place,
    title and caption, and photo two a camera clock three minutes on."""
    await _library(world)
    library = _id(world, 'lib')
    rows = sql(
        world.pg,
        "SELECT photo_key, encode(uuid_send(image_id), 'hex') FROM photos WHERE project_id = %s ORDER BY photo_key",
        library,
    )
    keys, ids = [r[0] for r in rows], [r[1] for r in rows]
    sql(
        world.pg,
        "WITH parser AS (INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('capture_parser', "
        "'send-test', '1', repeat('c', 64)) ON CONFLICT DO NOTHING RETURNING analyser_id) "
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, taken_utc, '
        'offset_minutes, time_source, camera_model, lat, lon, has_location) '
        "SELECT p.photo_key, p.project_id, a.analyser_id, 'ok', %s, %s, 0, 'exif_original', 'X-T3', 48.0, 11.0, true "
        'FROM photos p CROSS JOIN (SELECT analyser_id FROM parser UNION SELECT analyser_id FROM analysers '
        "WHERE name = 'send-test') a WHERE p.project_id = %s",
        RAW_TIME,
        RAW_TIME,
        library,
    )
    sql(
        world.pg,
        'INSERT INTO camera_clocks (project_id, camera_key, raw_from, raw_to, offset_seconds, created_by) '
        "VALUES (%s, 'model:|X-T3', NULL, NULL, 180, 'test')",
        library,
    )
    drafts = [
        time_corrected(keys[0], taken_local=SET_TIME, offset_minutes=120, op_id=None),
        place_corrected(keys[0], lat=43.123456, lon=5.654321, op_id=None),
        text_set(keys[0], title='Harbour', caption='First morning', op_id=None),
    ]
    async with async_session_factory()() as session, project_tx(session, library):
        await append_claims(session, library, drafts)
        await store_photo_states(session, library, keys)
    return ids, keys


def _captures(world: RecordWorld, slug: str) -> dict[str, tuple[Any, ...]]:
    rows = sql(
        world.pg,
        "SELECT encode(uuid_send(p.image_id), 'hex'), c.taken_local, c.taken_utc, c.lat, c.lon, c.title, c.caption "
        'FROM photos p JOIN photo_capture c USING (photo_key) WHERE p.project_id = %s',
        _id(world, slug),
    )
    return {r[0]: r[1:] for r in rows}


async def _reread_the_files(world: RecordWorld, slug: str, policy: str) -> None:
    """``source_backfill``'s write of a second file read: the file's time, no title, another position."""
    project = _id(world, slug)
    keys = [
        r[0] for r in sql(world.pg, 'SELECT photo_key FROM photos WHERE project_id = %s', project)
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await captures_for_update(session, keys)
        file_rows = [
            {
                **r,
                'taken_local': RAW_TIME,
                'taken_utc': None,
                'time_source': 'exif_original',
                'title': None,
                'caption': None,
                'lat': None,
                'lon': None,
            }
            for r in rows
        ]
        writes = backfill.CaptureWrites(file_rows, [], backfill.CaptureCounts())
        await backfill.store_captures(session, project, writes, policy)


@pytest.mark.asyncio
async def test_an_erased_source_photo_is_not_held(world: RecordWorld) -> None:
    await _library(world)
    library = _id(world, 'lib')
    keys = [
        r[0] for r in sql(world.pg, 'SELECT photo_key FROM photos WHERE project_id = %s', library)
    ]
    await world.project('cars', [])
    async with async_session_factory()() as session, project_tx(session, _id(world, 'cars')):
        held = await runs.hold_source_photos(session, library, [*keys, max(keys) + 1000])
    assert held == set(keys)


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', ['store', 'drop'])
async def test_the_targets_capture_holds_what_the_person_set(
    world: RecordWorld, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    ids, _keys = await _person_sets(world)
    await world.project('cars', [])

    async def location(_target: Any) -> str:
        return policy

    monkeypatch.setattr(job, '_location_policy_of', location)

    await _run_part(world, 'cars', ids)

    got = _captures(world, 'cars')
    place = (43.123456, 5.654321) if policy == 'store' else (None, None)
    assert got[ids[0]] == (
        SET_TIME,
        SET_TIME - dt.timedelta(minutes=120),
        *place,
        'Harbour',
        'First morning',
    )
    claims = sql(
        world.pg,
        'SELECT c.kind, c.actor_kind, c.carried_actor_kind FROM claims c JOIN photos p USING (photo_key) '
        "WHERE c.project_id = %s AND encode(uuid_send(p.image_id), 'hex') = %s AND c.subject_crop_id IS NULL "
        'ORDER BY c.kind',
        _id(world, 'cars'),
        ids[0],
    )
    assert claims == [('capture_corrected', 'combine', 'human'), ('text_set', 'combine', 'human')]
    positions = sql(
        world.pg,
        "SELECT payload->>'lat', payload->>'lon' FROM claims WHERE project_id = %s",
        _id(world, 'cars'),
    )
    assert set(positions) == {(None, None)}  # a claim is never changed, so none names a place
    await _reread_the_files(world, 'cars', policy)
    assert _captures(world, 'cars')[ids[0]] == got[ids[0]]

    shifted = RAW_TIME + dt.timedelta(seconds=180)
    assert got[ids[1]][:2] == (shifted, shifted)
    assert got[ids[1]][2:4] == ((48.0, 11.0) if policy == 'store' else (None, None))


@pytest.mark.asyncio
@pytest.mark.parametrize('profile', [True, False])
async def test_copied_items_are_queued_for_an_active_region_profile_only(
    world: RecordWorld, profile: bool
) -> None:
    await _library(world)
    await world.project('cars', [])
    if profile:
        await region_profile(world, 'cars')
    ids = list(world.images('lib'))

    await _run_part(world, 'cars', ids)

    statuses = sql(
        world.pg,
        'SELECT region_status, count(*) FROM item_state WHERE project_id = %s GROUP BY region_status',
        _id(world, 'cars'),
    )
    assert statuses == [('pending_detection' if profile else None, 4)]


@pytest.mark.asyncio
async def test_a_canceled_first_job_leaves_the_new_project_failed(world: RecordWorld) -> None:
    await _library(world)
    target = await world.project('fresh', [], status='building')
    sql(
        world.pg,
        "UPDATE projects SET status = 'building', origin = %s WHERE id = %s",
        Jsonb({'kind': 'send', 'sources': ['lib']}),
        target.id,
    )
    job_id = insert_row(world.pg, _id(world, 'lib'), 'cancelled', kind='library_send')
    sql(
        world.pg,
        'INSERT INTO combine_runs (job_id, target_project_id, holdout_mode, class_mapping) '
        "VALUES (%s, %s, 'drop', '{}'::jsonb)",
        job_id,
        target.id,
    )

    report = await project_delete_sweep.tick(time.time() + 600)

    assert report.done == ['fresh']
    assert sql(world.pg, 'SELECT status FROM projects WHERE id = %s', target.id) == [('failed',)]
