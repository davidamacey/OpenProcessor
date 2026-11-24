"""Every surface honours the exclusion rules: a walk over the route table names each ``{L}`` photo list
route a case here proves, and one hide rule removes its photos from each (database tests, pending the
wave run, except the walk)."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.photo_state import store_photo_states
from src.db.repos.sum_compact import rebuild_tallies
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ExclusionDecision
from src.domain.tallies import KIND_TIMELINE
from src.schemas.curation.library_curate import (
    ExclusionPreviewRequest,
    ExclusionRuleCreate,
    ExclusionRulePatch,
)
from src.schemas.curation.library_organise import (
    NeighboursQuery,
    TimelineBucketsQuery,
    TimelineLocateQuery,
    TimelinePhotosQuery,
)
from src.services.library import exclusions, operations, timeline
from src.services.record import human


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _library_gf_seed import builder_for, library_photos, library_project
from test_library_route_table import LIBRARY, _list_routes


PHOTOS = 8
BUCKET = '2019-06'
# Each {L} photo list route (from the route-table walk) and the test below that proves a hide rule
# reaches it. A list route a later lane adds fails here until its case is written.
SURFACE_CASES = {
    'timeline/photos': 'test_a_hide_rule_leaves_every_list_and_count',
    'timeline/buckets': 'test_a_hide_rule_leaves_every_list_and_count',
    'timeline/locate': 'test_a_hidden_photo_has_no_place_in_a_list',
    'photos/{image_id}/neighbours': 'test_a_hidden_photo_has_no_place_in_a_list',
    'smart_albums/{smart_album_id}/photos': 'test_a_hide_rule_leaves_every_list_and_count',
    'smart_albums/preview': 'test_a_hide_rule_leaves_every_list_and_count',
    'facets': 'test_library_route_table: build() applies the view clauses',
    'search': 'test_library_route_table: build() applies the view clauses',
    'places': 'test_library_route_table: build() applies the view clauses',
    'map/cells': 'test_library_route_table: build() applies the view clauses',
    'trash': 'test_library_route_table: build() applies the view clauses',
    'albums/{album_id}/photos': 'test_library_route_table: build() applies the view clauses',
    'people/{person_id}/photos': 'test_library_route_table: build() applies the view clauses',
}


def test_every_photo_list_route_has_a_case() -> None:
    paths = {r.path.removeprefix(LIBRARY) for r in _list_routes()}
    assert paths <= set(SURFACE_CASES), sorted(paths - set(SURFACE_CASES))


def _sql(pg: Any, statement: str, *args: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(statement, args)
        return cur.fetchall() if cur.description else []


def _analyser(pg: Any, kind: str) -> int:
    _sql(
        pg,
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        kind, f'excl-{kind}', '1', 'a' * 64,
    )  # fmt: skip
    return int(_sql(pg, 'SELECT analyser_id FROM analysers WHERE name = %s', f'excl-{kind}')[0][0])


def _person(pg: Any, project: uuid.UUID, grouping: int, name: str) -> tuple[int, str]:
    key, entity_id = _sql(
        pg,
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'person', %s) "
        'RETURNING entity_key, entity_id',
        project, grouping,
    )[0]  # fmt: skip
    _sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'person', %s, 'active', 1, now())",
        key, project, name,
    )  # fmt: skip
    return int(key), str(entity_id)


def _face(pg: Any, project: uuid.UUID, photo: int, detector: int, person: int, state: str) -> None:
    (face,) = _sql(
        pg,
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
        "det_score, side_px) VALUES (%s, %s, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
        'array_fill(0.5::real, ARRAY[10]), 0.9, 80) RETURNING face_key',
        project, photo, detector,
    )[0]  # fmt: skip
    _sql(
        pg,
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        'VALUES (%s, %s, %s, %s)',
        face, project, person, state,
    )  # fmt: skip


async def _refold(project: uuid.UUID, keys: list[int]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await store_photo_states(session, project, keys)


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """Eight photos of June 2019, all checked for faces; the person Ana holds a face on the first
    (assigned) and on the second (in the question band), Bo a face on the third."""
    project = library_project(pg, 'excl')
    keys = asyncio.run(library_photos(project, PHOTOS))
    detector, grouping = _analyser(pg, 'face_detector'), _analyser(pg, 'face_grouping')
    parser = _analyser(pg, 'capture_parser')
    for i, k in enumerate(keys):
        _sql(
            pg,
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
            "has_location, lat, lon) VALUES (%s, %s, %s, 'ok', %s, true, 38.7, -9.1)",
            k, project, parser, dt.datetime.combine(dt.date(2019, 6, 1 + i), dt.time(12)),
        )  # fmt: skip
    asyncio.run(_refold(project, keys))
    ana, ana_id = _person(pg, project, grouping, 'Ana')
    bo, bo_id = _person(pg, project, grouping, 'Bo')
    _face(pg, project, keys[0], detector, ana, 'assigned')
    _face(pg, project, keys[1], detector, ana, 'suggested')
    _face(pg, project, keys[2], detector, bo, 'confirmed')
    for kind, analyser in (('face_detector', detector), ('face_grouping', grouping)):
        _sql(
            pg,
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT photo_key, project_id, %s, %s, 'done' FROM photos WHERE project_id = %s",
            kind, analyser, project,
        )  # fmt: skip
    ids = dict(
        _sql(
            pg,
            "SELECT photo_key, encode(uuid_send(image_id), 'hex') FROM photos WHERE project_id = %s",
            project,
        )
    )
    asyncio.run(rebuild_tallies(async_session_factory(), project, kinds=(KIND_TIMELINE,)))
    return {'project': project, 'keys': keys, 'ids': ids, 'ana': ana_id, 'bo': bo_id, 'pg': pg}


async def _create(world: dict[str, Any], level: str, person: str = 'ana') -> Any:
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': 'person', 'subject': {'person_id': world[person]}, 'level': level}
    )
    async with async_session_factory()() as session:
        return (await exclusions.create_rule(session, world['project'], request)).rule


async def _timeline(world: dict[str, Any]) -> tuple[list[str], int, int]:
    async with async_session_factory()() as session:
        page = await timeline.timeline_photos(
            session, world['project'], TimelinePhotosQuery(bucket=BUCKET, limit=50)
        )
    async with async_session_factory()() as session:
        buckets = await timeline.timeline_buckets(
            session, world['project'], TimelineBucketsQuery(granularity='month')
        )
    return [t.image_id for t in page.photos], page.total, buckets.total


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hide_rule_leaves_every_list_and_count(world: dict[str, Any]) -> None:
    keys, ids = world['keys'], world['ids']
    shown, total, months = await _timeline(world)
    assert (len(shown), total, months) == (PHOTOS, PHOTOS, PHOTOS)
    rule = await _create(world, 'hide')
    assert (rule.subject_label, rule.n_excluded, rule.n_waiting) == ('Ana', 2, 0)
    shown, total, months = await _timeline(world)
    assert ids[keys[0]] not in shown
    assert ids[keys[1]] not in shown
    assert (len(shown), total, months) == (PHOTOS - 2, PHOTOS - 2, PHOTOS - 2)
    for level, expected in (('block', PHOTOS), ('show_less', PHOTOS), ('hide', PHOTOS - 2)):
        async with async_session_factory()() as session:
            rule = await exclusions.patch_rule(
                session,
                world['project'],
                rule.rule_id,
                ExclusionRulePatch(level=level, expected_revision=rule.revision),
            )
        assert (await _timeline(world))[1:] == (expected, expected)
    async with async_session_factory()() as session:
        rule = await exclusions.patch_rule(
            session,
            world['project'],
            rule.rule_id,
            ExclusionRulePatch(enabled=False, expected_revision=rule.revision),
        )
    assert (await _timeline(world))[1:] == (PHOTOS, PHOTOS)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_photo_has_no_place_in_a_list(world: dict[str, Any]) -> None:
    hidden = world['ids'][world['keys'][0]]
    await _create(world, 'hide')
    async with async_session_factory()() as session:
        around = await timeline.neighbours(session, world['project'], hidden, NeighboursQuery())
    assert (around.position, around.previous_image_id, around.next_image_id) == (None, None, None)
    assert around.total == PHOTOS - 2
    async with async_session_factory()() as session:
        with pytest.raises(timeline.PhotoNotInLibraryError):
            await timeline.locate(session, world['project'], TimelineLocateQuery(image_id=hidden))


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_rule_fails_closed_on_a_photo_not_yet_checked(world: dict[str, Any]) -> None:
    waiting = world['keys'][5]
    _sql(
        world['pg'],
        "UPDATE analysis_ledger SET state = 'pending' WHERE photo_key = %s AND kind = 'face_detector'",
        waiting,
    )
    rule = await _create(world, 'hide')
    assert rule.n_waiting == 1
    shown, total, _ = await _timeline(world)
    assert world['ids'][waiting] not in shown
    assert total == PHOTOS - 3
    async with async_session_factory()() as session, project_tx(session, world['project']):
        reasons = await exclusions.reasons_for_photo(session, world['project'], waiting)
    assert [r.reason_label for r in reasons] == ['Not yet checked for faces of Ana']


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_preview_counts_each_surface(world: dict[str, Any]) -> None:
    async with async_session_factory()() as session:
        preview = await exclusions.preview_rule(
            session,
            world['project'],
            ExclusionPreviewRequest.model_validate(
                {'subject_kind': 'person', 'subject': {'person_id': world['ana']}, 'level': 'block'}
            ),
        )
    assert preview.by_surface == {'views': 0, 'created': 2, 'send_to_project': 2}
    assert (preview.n_candidates, preview.n_waiting) == (0, 0)


@pytest.mark.db
@pytest.mark.asyncio
async def test_another_librarys_rule_is_not_found_and_not_listed(
    world: dict[str, Any], pg: Any
) -> None:
    rule = await _create(world, 'hide')
    other = library_project(pg, 'excl-other')
    async with async_session_factory()() as session:
        assert (await exclusions.list_rules(session, other)).rules == []
    async with async_session_factory()() as session:
        with pytest.raises(exclusions.RuleNotFoundError):
            await exclusions.get_rule(session, other, rule.rule_id)


async def _decide(world: dict[str, Any], photo: int, kind: Any, rule_id: str) -> Any:
    return await human.run_gallery_act(
        world['project'],
        kind='annotate',
        params={},
        photo_keys=[photo],
        build_for=builder_for(kind, ExclusionDecision(rule_id=uuid.UUID(rule_id))),
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_decision_overrides_the_rule_both_ways(world: dict[str, Any]) -> None:
    keys, ids = world['keys'], world['ids']
    rule = await _create(world, 'hide')
    await _decide(world, keys[0], ClaimKind.EXCLUSION_RELEASED, rule.rule_id)
    await _decide(world, keys[4], ClaimKind.EXCLUSION_FORCED, rule.rule_id)
    shown, total, _ = await _timeline(world)
    assert ids[keys[0]] in shown
    assert ids[keys[4]] not in shown
    assert total == PHOTOS - 2


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stale_patch_is_refused(world: dict[str, Any]) -> None:
    rule = await _create(world, 'hide')
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as refused:
            await exclusions.patch_rule(
                session,
                world['project'],
                rule.rule_id,
                ExclusionRulePatch(level='block', expected_revision=rule.revision + 1),
            )
    assert refused.value.status_code == 409


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_delete_undo_brings_the_rule_and_its_decisions_back(
    world: dict[str, Any],
) -> None:
    keys, ids = world['keys'], world['ids']
    rule = await _create(world, 'hide')
    await _decide(world, keys[4], ClaimKind.EXCLUSION_FORCED, rule.rule_id)
    async with async_session_factory()() as session:
        deleted = await exclusions.delete_rule(session, world['project'], rule.rule_id)
    assert deleted.n_photos == 1
    assert deleted.op_id is not None
    assert (await _timeline(world))[1] == PHOTOS
    await operations.undo_operation(world['project'], deleted.op_id)
    async with async_session_factory()() as session:
        back = await exclusions.get_rule(session, world['project'], rule.rule_id)
    assert (back.rule_id, back.level, back.revision) == (rule.rule_id, 'hide', rule.revision + 1)
    shown, total, _ = await _timeline(world)
    assert ids[keys[4]] not in shown
    assert total == PHOTOS - 3


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_rule_follows_a_merge_and_outlives_a_gone_person(world: dict[str, Any]) -> None:
    pg, project = world['pg'], world['project']
    rule = await _create(world, 'hide', person='bo')
    (bo_key,) = _sql(pg, 'SELECT entity_key FROM entities WHERE entity_id = %s', world['bo'])[0]
    (ana_key,) = _sql(pg, 'SELECT entity_key FROM entities WHERE entity_id = %s', world['ana'])[0]
    _sql(pg, 'UPDATE entity_state SET merged_into = %s WHERE entity_key = %s', ana_key, bo_key)
    _sql(
        pg,
        'UPDATE face_state SET person_entity_key = %s WHERE person_entity_key = %s',
        ana_key,
        bo_key,
    )
    async with async_session_factory()() as session:
        merged = await exclusions.get_rule(session, project, rule.rule_id)
    assert (merged.subject_label, merged.n_excluded) == ('Ana', 3)
    _sql(pg, 'DELETE FROM entities WHERE entity_key IN (%s, %s)', ana_key, bo_key)
    async with async_session_factory()() as session:
        gone = await exclusions.get_rule(session, project, rule.rule_id)
    assert (gone.subject_label, gone.n_excluded) == (exclusions.GONE_PERSON, 0)
    assert (await _timeline(world))[1] == PHOTOS


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_library_holds_at_most_200_rules(world: dict[str, Any]) -> None:
    _sql(
        world['pg'],
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, enabled, revision) '
        "SELECT %s, 'text', jsonb_build_object('text', 'w' || i), 'hide', false, 1 "
        'FROM generate_series(1, %s) i',
        world['project'], exclusions.RULES_MAX,
    )  # fmt: skip
    with pytest.raises(RequestRejectedError) as refused:
        await _create(world, 'hide')
    assert refused.value.status_code == 422
