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
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_places, meaning_reads, settings as settings_repo
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.gallery_state import create_machine_entity, store_memberships
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ExclusionDecision
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_browse import AlbumCreate
from src.schemas.curation.library_curate import (
    ExclusionPreviewRequest,
    ExclusionRuleCreate,
    ExclusionRulePatch,
)
from src.schemas.curation.library_metadata import TrackQuery
from src.schemas.curation.library_organise import (
    LibrarySelection,
    NeighboursQuery,
    PageQuery,
    TimelineBucketsQuery,
    TimelineLocateQuery,
    TimelinePhotosQuery,
    TrashRequest,
)
from src.schemas.curation.library_people import FacesQuery, PeopleMergeRequest, PeopleQuery
from src.schemas.curation.library_search import SuggestQuery
from src.schemas.curation.library_today import SmartAlbumPhotosRequest
from src.services.library import (
    album_members,
    albums,
    exclusion_filters,
    exclusions,
    map as library_map,
    operations,
    photo_detail,
    query,
    search,
    settings as library_settings,
    summary,
    timeline,
    today as today_service,
)
from src.services.library.annotations import run_photo_act, trash_act
from src.services.library.calendar import albums as calendar_albums
from src.services.library.meanings import browse, document
from src.services.library.memories import featured, surfacing
from src.services.library.metadata import keywords, report, tracks
from src.services.library.people import edits as people_edits, faces, listing
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row
from src.services.record import human
from tests._fake_args import present


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _calendar_album_world import entry, image_ids, make, serve, source
from _exclusion_worlds import (
    BUCKET,
    PHOTOS,
    _analyser,
    _face,
    _june_first,
    _listed,
    _sql,
    add_june_photo,
    create_person_rule,
)
from _library_gf_seed import builder_for, library_project
from _memories_world import bound, meanings_off
from _route_walk import LIBRARY, list_routes
from _today_world import pick_profile, seed_memory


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
    'operations/{op_id}': 'test_a_hide_rule_and_the_locked_folder_leave_the_photos_of_an_operation',
    'colours/{colour}/photos': 'test_colour_ranked: test_the_colour_list_leaves_out_what_every_list_leaves_out, and test_library_route_table: build() applies the view clauses',
    'people/{person_id}/photos': 'test_library_route_table: build() applies the view clauses',
    'meanings/{meaning_id}/photos': 'test_a_hidden_photo_never_comes_back_through_a_thing',
    'memories/{memory_id}/candidates': 'test_memory_add_photos: test_a_candidate_is_never_a_photo_a_person_could_not_add',
    'prints/{print_id}/candidates': 'test_print_edits: test_the_candidates_are_the_sources_photos_not_on_the_page_read_by_the_shorter_rule, the rule itself test_memory_add_photos: test_a_candidate_is_never_a_photo_a_person_could_not_add',
    'today': 'test_a_hide_rule_leaves_the_day_and_the_album_candidates',
    'smart_albums/{smart_album_id}/candidates': 'test_a_hide_rule_leaves_the_day_and_the_album_candidates',
    'events/{event_id}/photos': 'test_library_route_table: build() applies the view clauses',
    'featured': 'test_memory_featured_db: test_a_hide_rule_added_after_the_pick_removes_the_photo',
    'stacks': 'test_stack_top: test_a_hidden_photo_is_in_no_stack_and_no_count',
    'stacks/{group_id}': 'test_stack_top: test_a_hidden_photo_is_in_no_stack_and_no_count',
    'stacks/{group_id}/top': 'test_stack_top: test_a_hidden_photo_is_in_no_stack_and_no_count',
    'culling/suggestions': 'test_culling: test_a_hidden_photo_is_never_suggested',
}


def test_every_photo_list_route_has_a_case() -> None:
    paths = {r.path.removeprefix(LIBRARY) for r in list_routes()}
    assert paths <= set(SURFACE_CASES), sorted(paths - set(SURFACE_CASES))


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
    rule = await create_person_rule(world, 'hide')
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
async def test_a_hide_rule_and_the_locked_folder_leave_the_photos_of_an_operation(
    world: dict[str, Any],
) -> None:
    """An operation that trashed five photos lists the trashed ones (the operation did it), but not a photo a
    hide rule covers and not a photo that was locked since: the list rules of every photo list apply, whoever
    asks."""
    keys, ids, project = world['keys'], world['ids'], world['project']
    touched = keys[:5]
    done = await run_photo_act(
        project, trash_act(), LibrarySelection(image_ids=[ids[k] for k in touched]), dry=False
    )

    assert done.op_id is not None
    op_id = done.op_id

    async def listed() -> list[str]:
        async with async_session_factory()() as session:
            detail = await operations.operation_detail(
                session, project, op_id, cursor=None, limit=50
            )
        return [t.image_id for t in detail.photos]

    assert sorted(await listed()) == sorted(ids[k] for k in touched), 'trashed photos are listed'
    await create_person_rule(world, 'hide')  # Ana: the first two photos
    assert sorted(await listed()) == sorted(ids[k] for k in touched[2:])
    _sql(
        world['pg'],
        'UPDATE photo_state SET locked = true, hidden = true WHERE photo_key = %s',
        touched[4],
    )
    assert sorted(await listed()) == sorted(ids[k] for k in touched[2:4])


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_photo_has_no_place_in_a_list(world: dict[str, Any]) -> None:
    hidden = world['ids'][world['keys'][0]]
    await create_person_rule(world, 'hide')
    async with async_session_factory()() as session:
        around = await timeline.neighbours(session, world['project'], hidden, NeighboursQuery())
    assert (around.position, around.before, around.after) == (None, [], [])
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
    rule = await create_person_rule(world, 'hide')
    assert rule.n_waiting == 1
    shown, total, months = await _timeline(world)
    assert world['ids'][waiting] not in shown
    assert (total, months) == (PHOTOS - 3, PHOTOS - 3)
    async with async_session_factory()() as session, project_tx(session, world['project']):
        reasons = await exclusions.reasons_for_photo(session, world['project'], waiting)
    assert [r.reason_label for r in reasons] == ['Not yet checked for faces of Ana']


_TOWN, _TOWN_NO_REGION = 990_000_001, 990_000_002


def _kinds_world(world: dict[str, Any]) -> None:
    """One photo of the world for each rule kind: a place in a town of a region, a place in a town
    with no region, a word, a class; the album and the dates are made by the test."""
    pg, project, keys = world['pg'], world['project'], world['keys']
    for geonames_id, admin1 in ((_TOWN, '14'), (_TOWN_NO_REGION, None)):
        _sql(
            pg,
            'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, admin1_code, lat, '
            "lon, dataset_version) VALUES (%s, 'Testtown', 'Testtown', 'PT', %s, 38.7, -9.1, 'test') "
            'ON CONFLICT (geonames_id) DO NOTHING',
            geonames_id, admin1,
        )  # fmt: skip
    parser = _analyser(pg, 'capture_parser')
    for key, geonames_id, admin1 in ((keys[3], _TOWN, '14'), (keys[6], _TOWN_NO_REGION, None)):
        _sql(
            pg,
            'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, country_code, '
            "admin1) VALUES (%s, %s, %s, %s, 'PT', %s)",
            key, project, parser, geonames_id, admin1,
        )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO photo_search (photo_key, project_id, doc) '
        "VALUES (%s, %s, to_tsvector('simple', 'invoice')) "
        'ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc',
        keys[5], project,
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 902) '
        'ON CONFLICT (project_id) DO NOTHING',
        project,
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO project_classes (project_id, class_id, name, name_key) '
        "VALUES (%s, 901, 'kayak', 'kayak')",
        project,
    )  # fmt: skip
    (item,) = _sql(
        pg,
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, gen_random_uuid()) '
        'RETURNING item_key, crop_id',
        project, keys[7],
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, region_revision, class_id, created_at, updated_at) '
        "VALUES (%s, %s, %s, %s, '{0.1,0.1,0.3,0.3}', 0.04, 0, 'detector', 1, 1, 901, now(), now())",
        item[0], project, keys[7], item[1],
    )  # fmt: skip


async def _hide(project: uuid.UUID, kind: str, subject: dict[str, Any]) -> Any:
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': kind, 'subject': subject, 'level': 'hide'}
    )
    async with async_session_factory()() as session:
        return (await exclusions.create_rule(session, project, request)).rule


async def _library_total(project: uuid.UUID) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await query.library_scope(session, project)
        return (await query.count(session, scope, query.ListSpec(LibraryFilterSpec()))).n


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_counts_under_a_rule_of_each_kind_are_the_photos_in_view(
    world: dict[str, Any],
) -> None:
    """The summary less the photos the rule hides (read through the rule kind's own index) equals the
    photos the list shows, for every rule kind: the month count, the bucket's page total and the
    library's total."""
    project, keys, ids = world['project'], world['keys'], world['ids']
    _kinds_world(world)
    made = await albums.create_album(project, AlbumCreate(title='Kept apart'))
    await album_members.change_members(
        project,
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=[ids[keys[4]]])),
    )
    cases = (
        ('date_range', {'from': '2019-06-01', 'to': '2019-06-01'}, PHOTOS - 1),
        ('annual_date', {'month': 6, 'day': 2}, PHOTOS - 1),
        ('place', {'country_code': 'PT'}, PHOTOS - 2),
        ('place', {'country_code': 'PT', 'admin1': '14'}, PHOTOS - 1),
        ('place', {'locality': str(_TOWN)}, PHOTOS - 1),
        ('place', {'locality': str(_TOWN_NO_REGION)}, PHOTOS - 1),
        ('place', {'bbox': [-10.0, 38.0, -9.0, 39.0]}, 0),
        ('text', {'text': 'invoice'}, PHOTOS - 1),
        ('album', {'album_id': made.album_id}, PHOTOS - 1),
        ('class', {'class_name': 'kayak'}, PHOTOS - 1),
    )
    seen = []
    for kind, subject, _ in cases:
        rule = await _hide(project, kind, subject)
        shown, total, months = await _timeline(world)
        seen.append((kind, subject, len(shown), total, months, await _library_total(project)))
        async with async_session_factory()() as session:
            await exclusions.delete_rule(session, project, rule.rule_id)
    assert seen == [(k, s, n, n, n, n) for k, s, n in cases]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('town', [_TOWN, _TOWN_NO_REGION])
async def test_a_town_rule_still_hides_after_the_towns_are_stripped(
    world: dict[str, Any], town: int
) -> None:
    """Under ``store_coarse`` the purge strips every town: a town rule then covers the town's region, so
    the photos it hid stay hidden."""
    project, keys = world['project'], world['keys']
    _kinds_world(world)
    await _hide(project, 'place', {'locality': str(town)})
    async with async_session_factory()() as session, project_tx(session, project):
        row = await settings_repo.get_settings(session, project)
        await settings_repo.put_settings(
            session,
            project,
            expected_revision=0 if row is None else row.revision,
            changes={'location_policy': 'store_coarse'},
        )
        await library_places.strip_towns(session, keys)
    assert await _library_total(project) == PHOTOS - 1
    # set back to store: the rows stay without a town, so the rule still covers the region
    async with async_session_factory()() as session, project_tx(session, project):
        row = await settings_repo.get_settings(session, project)
        await settings_repo.put_settings(
            session,
            project,
            expected_revision=present(row).revision,
            changes={'location_policy': 'store'},
        )
    assert await _library_total(project) == PHOTOS - 1


async def _left_out_and_excluded(project: uuid.UUID) -> tuple[int, int]:
    """The photos of the hidden set the view leaves out (``ViewFilter.left_out``, read through each
    rule kind's index), and the photos the view clauses leave out of the whole library."""
    async with async_session_factory()() as session, project_tx(session, project):
        view = await exclusion_filters.view_filter(session, project)
        left = await session.execute(text(f'SELECT count(*) FROM ({view.left_out}) h'), view.params)
        excluded = await session.execute(
            text(
                'SELECT count(*) FROM photo_state s WHERE s.project_id = CAST(:whole AS uuid) '
                f'AND NOT ({" AND ".join(view.where)})'
            ),
            {**view.params, 'whole': project},
        )
        return int(left.scalar_one()), int(excluded.scalar_one())


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_hidden_set_holds_every_photo_the_view_leaves_out(world: dict[str, Any]) -> None:
    """Audit M7 (ruled): for each rule kind, and a person rule over a photo a write path just added
    (its face ledger rows pending), the hidden set holds every photo the view clauses leave out, and
    the summary less it is the grouped count (the month count, the page total and the library's
    total)."""
    project, keys, ids = world['project'], world['keys'], world['ids']
    _kinds_world(world)
    await add_june_photo(world, PHOTOS + 1)
    every = PHOTOS + 1
    made = await albums.create_album(project, AlbumCreate(title='Kept apart'))
    await album_members.change_members(
        project,
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=[ids[keys[4]]])),
    )
    cases = (
        ('date_range', {'from': '2019-06-01', 'to': '2019-06-01'}, every - 1),
        ('annual_date', {'month': 6, 'day': 2}, every - 1),
        ('place', {'country_code': 'PT', 'admin1': '14'}, every - 1),
        ('place', {'bbox': [-10.0, 38.0, -9.0, 39.0]}, 0),
        ('text', {'text': 'invoice'}, every - 1),
        ('album', {'album_id': made.album_id}, every - 1),
        ('class', {'class_name': 'kayak'}, every - 1),
        # Ana's two photos and the new photo not yet checked for faces
        ('person', {'person_id': world['ana']}, every - 3),
    )
    seen = []
    for kind, subject, _ in cases:
        rule = await _hide(project, kind, subject)
        left, excluded = await _left_out_and_excluded(project)
        shown, total, months = await _timeline(world)
        seen.append((kind, left, excluded, len(shown), total, months))
        async with async_session_factory()() as session:
            await exclusions.delete_rule(session, project, rule.rule_id)
    assert seen == [(k, every - n, every - n, n, n, n) for k, _s, n in cases]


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
    rule = await create_person_rule(world, 'hide')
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


async def _served_report(project: uuid.UUID, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The report ``read_report`` serves when the newest stored result is the one the job stores
    now (the job itself is not started: its start is recorded on the report module)."""
    stored = await report.stored_result(project)

    async def newest(*_a: Any, **_k: Any) -> dict[str, Any]:
        return stored

    async def fake_start(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(report.repo, 'newest_result', newest)
    monkeypatch.setattr(report, 'start_job', fake_start)
    async with async_session_factory()() as session:
        return await report.read_report(session, project)


async def _still_served(project: uuid.UUID) -> bool:
    async with async_session_factory()() as session:
        return not (await report.read_report(session, project)).refreshing


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_decision_or_a_merge_makes_the_stored_report_stale(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report stored under a person rule is not served once a person decides a photo under the
    rule, nor once another person is merged into the hidden person (both change what the rule
    hides while its revision stays)."""
    project, keys = world['project'], world['keys']
    rule = await create_person_rule(world, 'hide')
    assert not (await _served_report(project, monkeypatch)).refreshing
    await _decide(world, keys[5], ClaimKind.EXCLUSION_FORCED, rule.rule_id)
    after_decision = await _still_served(project)
    assert not (await _served_report(project, monkeypatch)).refreshing
    ((slug,),) = _sql(world['pg'], 'SELECT slug FROM projects WHERE id = %s', project)
    with bind_project(record_from_row(await get_row(slug))):
        await people_edits.merge_people(
            project,
            PeopleMergeRequest(
                person_ids=[world['bo']],
                into_person_id=world['ana'],
                expected_revisions={world['bo']: 1, world['ana']: 1},
            ),
        )
    after_merge = await _still_served(project)
    assert (after_decision, after_merge) == (False, False)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_decision_overrides_the_rule_both_ways(world: dict[str, Any]) -> None:
    keys, ids = world['keys'], world['ids']
    rule = await create_person_rule(world, 'hide')
    await _decide(world, keys[0], ClaimKind.EXCLUSION_RELEASED, rule.rule_id)
    await _decide(world, keys[4], ClaimKind.EXCLUSION_FORCED, rule.rule_id)
    shown, total, _ = await _timeline(world)
    assert ids[keys[0]] in shown
    assert ids[keys[4]] not in shown
    assert total == PHOTOS - 2


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_release_frees_a_photo_from_its_own_rule_only(world: dict[str, Any]) -> None:
    """Two rules cover the first photo (Ana's face, the first of June): released from one, the other
    still hides it; released from both, it shows. Forced under the date rule, a photo its date does
    not match is hidden."""
    keys, ids = world['keys'], world['ids']
    person, day = await create_person_rule(world, 'hide'), await _june_first(world)
    await _decide(world, keys[0], ClaimKind.EXCLUSION_RELEASED, person.rule_id)
    await _decide(world, keys[1], ClaimKind.EXCLUSION_RELEASED, person.rule_id)
    await _decide(world, keys[5], ClaimKind.EXCLUSION_FORCED, day.rule_id)
    shown, total, _ = await _timeline(world)
    assert ids[keys[0]] not in shown
    assert ids[keys[1]] in shown
    assert ids[keys[5]] not in shown
    assert total == PHOTOS - 2
    await _decide(world, keys[0], ClaimKind.EXCLUSION_RELEASED, day.rule_id)
    shown, total, _ = await _timeline(world)
    assert ids[keys[0]] in shown
    assert total == PHOTOS - 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stale_patch_is_refused(world: dict[str, Any]) -> None:
    rule = await create_person_rule(world, 'hide')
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
    rule = await create_person_rule(world, 'hide')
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
async def test_two_undos_of_one_delete_never_raise_a_server_error(world: dict[str, Any]) -> None:
    """Audit L9: of two undos at once one brings the rule back; the other answers 409
    ``already_undone`` (it read the status before the first finished) or ``n_media`` 0 (after)."""
    rule = await create_person_rule(world, 'hide')
    async with async_session_factory()() as session:
        deleted = await exclusions.delete_rule(session, world['project'], rule.rule_id)
    assert deleted.op_id is not None
    results = await asyncio.gather(
        operations.undo_operation(world['project'], deleted.op_id),
        operations.undo_operation(world['project'], deleted.op_id),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            assert isinstance(result, RequestRejectedError)
            assert (result.status_code, result.detail['error']) == (409, 'already_undone')
    ((n,),) = _sql(
        world['pg'],
        'SELECT count(*) FROM exclusion_rules WHERE project_id = %s AND rule_id = %s',
        world['project'],
        rule.rule_id,
    )
    assert n == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_rule_follows_a_merge_and_outlives_a_gone_person(world: dict[str, Any]) -> None:
    pg, project = world['pg'], world['project']
    rule = await create_person_rule(world, 'hide', person='bo')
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
        await create_person_rule(world, 'hide')
    assert refused.value.status_code == 422


@pytest.mark.db
@pytest.mark.asyncio
async def test_two_creates_at_the_cap_leave_200_rules(world: dict[str, Any]) -> None:
    """Audit L8: with room for one rule, two concurrent creates leave exactly 200 (one is refused);
    the count is read under the rule lock."""
    _sql(
        world['pg'],
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, enabled, revision) '
        "SELECT %s, 'text', jsonb_build_object('text', 'w' || i), 'hide', false, 1 "
        'FROM generate_series(1, %s) i',
        world['project'], exclusions.RULES_MAX - 1,
    )  # fmt: skip
    results = await asyncio.gather(
        create_person_rule(world, 'block'), create_person_rule(world, 'block', 'bo'),
        return_exceptions=True,
    )  # fmt: skip
    refused = [r for r in results if isinstance(r, RequestRejectedError)]
    assert [r.status_code for r in refused] == [422]
    ((n,),) = _sql(
        world['pg'], 'SELECT count(*) FROM exclusion_rules WHERE project_id = %s', world['project']
    )
    assert n == exclusions.RULES_MAX


# --- the surfaces that read photos with their own statement ---------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_person_leaves_the_people_list_and_the_suggestions(
    world: dict[str, Any],
) -> None:
    project = world['project']
    _listed(world)
    async with async_session_factory()() as session:
        before = await listing.list_people(session, project, PeopleQuery())
    assert {p.name for p in before.people} == {'Ana', 'Bo'}
    await create_person_rule(world, 'hide')
    async with async_session_factory()() as session:
        after = await listing.list_people(session, project, PeopleQuery())
    assert ([p.name for p in after.people], after.total) == (['Bo'], 1)
    async with async_session_factory()() as session:
        said = await search.suggest(session, project, SuggestQuery(q='An'))
    assert all(i.kind != 'person' for i in said.items)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_persons_count_cover_and_faces_follow_the_photos_in_view(
    world: dict[str, Any],
) -> None:
    project, keys, ids, pg = world['project'], world['keys'], world['ids'], world['pg']
    (ana_key,) = _sql(pg, 'SELECT entity_key FROM entities WHERE entity_id = %s', world['ana'])[0]
    _face(pg, project, keys[3], _analyser(pg, 'face_detector'), ana_key, 'assigned')
    _listed(world)
    await _june_first(world)
    async with async_session_factory()() as session:
        page = await listing.list_people(session, project, PeopleQuery())
    ana = next(p for p in page.people if p.name == 'Ana')
    assert (ana.photo_count, ana.cover_url) == (1, None)
    async with async_session_factory()() as session:
        detail = await listing.person_detail(session, project, world['ana'])
    # the June 1 face is on a hidden photo; the suggestion on June 2 is in view (audit L1)
    assert (detail.photo_count, detail.face_count, detail.suggested_count) == (1, 1, 1)
    async with async_session_factory()() as session:
        owned = await faces.list_person_faces(session, project, world['ana'], FacesQuery())
    assert ([f.image_id for f in owned.faces], owned.total) == ([ids[keys[3]]], 1)
    async with async_session_factory()() as session:
        asked = await faces.list_suggestions(session, project, world['ana'], FacesQuery())
    assert [f.image_id for f in asked.faces] == [world['ids'][world['keys'][1]]]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_a_hide_rule_names_is_not_found_by_id(world: dict[str, Any]) -> None:
    """Audit L1 (ruled): the person a hide rule names answers 404, as the people list leaves it out;
    a block rule hides nothing, so the person is served."""
    project = world['project']
    rule = await create_person_rule(world, 'block')
    async with async_session_factory()() as session:
        assert (await listing.person_detail(session, project, world['ana'])).name == 'Ana'
    async with async_session_factory()() as session:
        await exclusions.delete_rule(session, project, rule.rule_id)
    await create_person_rule(world, 'hide')
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as refused:
            await listing.person_detail(session, project, world['ana'])
    assert refused.value.status_code == 404


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_detail_names_the_rule_and_the_summary_and_map_count_without_it(
    world: dict[str, Any],
) -> None:
    project, keys = world['project'], world['keys']
    rule = await create_person_rule(world, 'hide')
    async with async_session_factory()() as session, project_tx(session, project):
        detail = await photo_detail.read_photo_detail(session, project, 'store', keys[0])
        scope = await query.library_scope(session, project)
        totals = await summary.library_summary(session, scope)
    assert detail is not None
    assert [(r.rule_id, r.level, r.reason_label) for r in detail.excluded_by] == [
        (rule.rule_id, 'hide', 'Ana')
    ]
    assert totals.photos_total == PHOTOS - 2
    async with async_session_factory()() as session:
        meta = await library_map.library_map_meta(
            session, project, tile_url='', tile_attribution=''
        )
    assert meta.n_located == PHOTOS - 2


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_albums_cover_and_count_and_a_keywords_count_leave_out_hidden_photos(
    world: dict[str, Any],
) -> None:
    """The album through ``get_album`` and ``list_albums``, the keyword through the keyword list
    (``keyword_page``, its ``_counts``), as the routes serve them (audit L10)."""
    project, keys, ids = world['project'], world['keys'], world['ids']
    made = await albums.create_album(project, AlbumCreate(title='June'))
    await album_members.change_members(
        project,
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=[ids[keys[0]], ids[keys[3]]])),
    )
    await keywords.tag_photos(project, [keys[0], keys[3]], add=['Summer'], remove=[])
    assert await _keyword_counts(project) == {'Summer': 2}
    async with async_session_factory()() as session:
        shown = await albums.get_album(session, project, made.album_id)
    assert shown.member_count == 2
    assert shown.cover_url is not None
    assert ids[keys[0]] in shown.cover_url
    await create_person_rule(world, 'hide')
    async with async_session_factory()() as session:
        shown = await albums.get_album(session, project, made.album_id)
    assert shown.member_count == 1
    assert shown.cover_url is not None
    assert ids[keys[3]] in shown.cover_url
    async with async_session_factory()() as session:
        page = await albums.list_albums(session, project, None, 10)
    assert [a.member_count for a in page.albums if a.album_id == made.album_id] == [1]
    assert await _keyword_counts(project) == {'Summer': 1}


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_album_a_rule_names_or_hides_whole_leaves_the_album_list(
    world: dict[str, Any],
) -> None:
    """Audit L2 (ruled): an album a hide rule names and an album whose members a hide rule all hides
    leave the list and its total; an empty album and an album with a member in view stay."""
    project, keys, ids = world['project'], world['keys'], world['ids']
    made = {}
    for title, members in (('Named', [3]), ('Ana only', [0, 1]), ('Mixed', [0, 4]), ('Empty', [])):
        made[title] = (await albums.create_album(project, AlbumCreate(title=title))).album_id
        if members:
            await album_members.change_members(
                project,
                made[title],
                'add',
                TrashRequest(selection=LibrarySelection(image_ids=[ids[keys[i]] for i in members])),
            )

    async def listed() -> tuple[set[str], int]:
        async with async_session_factory()() as session:
            page = await albums.list_albums(session, project, None, 50)
        return {a.title for a in page.albums}, page.total

    assert await listed() == ({'Favorites', 'Named', 'Ana only', 'Mixed', 'Empty'}, 5)
    await create_person_rule(world, 'hide')
    await _hide(project, 'album', {'album_id': made['Named']})
    assert await listed() == ({'Favorites', 'Mixed', 'Empty'}, 3)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_suggestion_never_names_what_a_hide_rule_names(world: dict[str, Any]) -> None:
    """Audit L3 (ruled): a class a hide rule names, a keyword no photo in view holds and the words
    of a hide text rule are not suggested; with no rule each is."""
    project, keys = world['project'], world['keys']
    _kinds_world(world)
    await keywords.tag_photos(project, [keys[0]], add=['Kayak trip'], remove=[])

    async def said(typed: str) -> set[tuple[str, str]]:
        async with async_session_factory()() as session:
            found = await search.suggest(session, project, SuggestQuery(q=typed))
        return {(i.kind, i.label) for i in found.items}

    before = await said('kayak')
    assert {('class', 'kayak'), ('keyword', 'Kayak trip')} <= before
    assert ('text', 'invoice') in await said('invoice')
    await create_person_rule(world, 'hide')
    await _hide(project, 'class', {'class_name': 'kayak'})
    await _hide(project, 'text', {'text': 'invoice'})
    after = await said('kayak')
    assert not {('class', 'kayak'), ('keyword', 'Kayak trip')} & after
    assert ('text', 'Invoice') not in await said('Invoice')


async def _keyword_counts(project: uuid.UUID) -> dict[str, int]:
    async with async_session_factory()() as session:
        page, _cursor, _total, _capped = await keywords.keyword_page(session, project, None, 10)
    return {k.path: k.count for k in page}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_tracks_photos_along_leave_out_hidden_photos(world: dict[str, Any]) -> None:
    """The photos along a track through ``track_detail``, as the route serves them (audit L10; a
    person rule drops no track). The duplicate groups are proven through ``groups()`` and
    ``group()`` in ``tests/near_duplicates/test_exclusion_groups.py``."""
    project, keys, ids = world['project'], world['keys'], world['ids']
    start = dt.datetime(2019, 5, 31, tzinfo=dt.UTC)
    ((track_id,),) = _sql(
        world['pg'],
        'INSERT INTO media_tracks (project_id, source_kind, file_name, start_utc, end_utc, '
        'n_points, min_lon, min_lat, max_lon, max_lat, simplified, policy_applied) '
        "VALUES (%s, 'gpx_upload', 'june.gpx', %s, %s, 2, -9.2, 38.6, -9.0, 38.8, "
        '\'{"type": "LineString", "coordinates": []}\'::jsonb, \'store\') RETURNING track_id',
        project, start, start + dt.timedelta(days=30),
    )  # fmt: skip

    async def along() -> set[str]:
        async with async_session_factory()() as session:
            detail = await tracks.track_detail(session, project, track_id, TrackQuery(limit=10))
        assert detail is not None
        return {uuid.UUID(p.image_id).hex for p in detail.photos_along}

    assert await along() == {ids[k] for k in keys}
    await create_person_rule(world, 'hide')
    assert await along() == {ids[k] for k in keys[2:]}


async def _thing(world: dict[str, Any], name: str, photo_keys: list[int]) -> None:
    """A thing of the library holding ``photo_keys`` as stored matches, written through the
    repositories the meanings build uses (an entity, its details row, an edge and a membership per
    match)."""
    project = world['project']
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await get_or_create_analyser(
            session, kind='meanings', name='meaning_set', version='1@test@1', params={}
        )
        ref = await create_machine_entity(
            session, project, 'meaning', name, {'analyser_id': analyser}
        )
        await session.execute(
            text(
                'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
                "document_revision) VALUES (:k, :project, 'theme', 'photo', true, 1)"
            ),
            {'k': ref.entity_key, 'project': project},
        )
        await session.execute(
            text(
                'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                "analyser_id, weight) SELECT :k, :project, 'photo', p, :a, 0.3 "
                'FROM unnest(CAST(:photos AS bigint[])) p'
            ),
            {'k': ref.entity_key, 'project': project, 'a': analyser, 'photos': photo_keys},
        )
        await store_memberships(session, project, [(ref.entity_key, k) for k in photo_keys])


async def _thing_in_view(world: dict[str, Any]) -> dict[str, Any]:
    """What each surface that reaches photos through the thing ``beach`` serves now: the list route's
    photos and total, the count the list of things shows, and the stored matches a typed search of its
    name fuses."""
    project = world['project']
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await meaning_reads.list_meanings_page(session, project, ['theme'], None, 10)
        (row,) = [r for r in rows if r.name == 'beach']
        scope = await query.library_scope(session, project)
        counted = (await browse._counts(session, project, scope, [row]))[row.entity_key]
        built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
        searched = await search.stored_match_keys(session, project, 'beach', built)
    async with async_session_factory()() as session:
        page = await browse.list_meaning_photos(
            session, project, row.entity_id, cursor=None, limit=50
        )
    return {
        'listed': {p.image_id for p in page.photos},
        'total': page.total,
        'count': counted,
        'searched': set(searched),
    }


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_photo_never_comes_back_through_a_thing(world: dict[str, Any]) -> None:
    """``meanings/{meaning_id}/photos``, the count in the list of things and the stored matches of a
    typed search that names a thing all read through the view clauses: a photo a hide rule covers is
    not listed, not counted and not fused into a search. A block rule hides nothing."""
    keys, ids = world['keys'], world['ids']
    held = [keys[0], keys[1], keys[3], keys[4]]  # Ana's two photos and two others
    await _thing(world, 'beach', held)
    everywhere = {
        'listed': {ids[k] for k in held},
        'total': 4,
        'count': (4, False),
        'searched': set(held),
    }
    assert await _thing_in_view(world) == everywhere
    rule = await create_person_rule(world, 'block')
    assert await _thing_in_view(world) == everywhere
    async with async_session_factory()() as session:
        rule = await exclusions.patch_rule(
            session,
            world['project'],
            rule.rule_id,
            ExclusionRulePatch(level='hide', expected_revision=rule.revision),
        )
    assert await _thing_in_view(world) == {
        'listed': {ids[keys[3]], ids[keys[4]]},
        'total': 2,
        'count': (2, False),
        'searched': {keys[3], keys[4]},
    }


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_photo_opens_by_id_with_what_it_was_recognised_as(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``photos/{photo_id}/meanings`` is a read of one photo by id, like its detail, preview and faces
    (which open at every level so a person can see why it is hidden and release it): it names the
    things of the photo whether or not a hide rule covers it. It lists no photo, so it leaks no other."""
    monkeypatch.setattr(document, 'load_set', AsyncMock(return_value=None))
    keys, ids = world['keys'], world['ids']
    await _thing(world, 'beach', [keys[0], keys[3]])
    await create_person_rule(world, 'hide')

    async def of(key: int) -> list[str]:
        async with async_session_factory()() as session:
            found = await browse.meanings_of_photo(session, world['project'], ids[key], None)
        return [m.name for m in found.meanings]

    assert await of(keys[0]) == ['beach']
    assert await of(keys[3]) == ['beach']


@pytest.mark.db
@pytest.mark.asyncio
async def test_forgetting_a_person_deletes_its_rules(world: dict[str, Any]) -> None:
    project = world['project']
    rule = await create_person_rule(world, 'hide')
    (ana_key,) = _sql(
        world['pg'], 'SELECT entity_key FROM entities WHERE entity_id = %s', world['ana']
    )[0]
    deleted = await exclusions.forget_person_rules(project, [ana_key])
    assert deleted == 1
    async with async_session_factory()() as session:
        with pytest.raises(exclusions.RuleNotFoundError):
            await exclusions.get_rule(session, project, rule.rule_id)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hide_rule_leaves_the_day_and_the_album_candidates(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    pick_profile(monkeypatch)
    keys, ids = world['keys'], world['ids']
    ana = {ids[k] for k in keys[:2]}
    real = library_settings.moment_of
    june_fourth = dt.datetime(2020, 6, 4, 12, tzinfo=dt.UTC)

    def moment(values: Any, now: dt.datetime | None = None) -> Any:
        return real(values, now or june_fourth)

    monkeypatch.setattr(library_settings, 'moment_of', moment)
    _key, ana_memory = seed_memory(
        world, 'trip', dt.date(2019, 6, 1), dt.date(2019, 6, 2), keys[:2]
    )  # a memory of nothing but Ana's two photos, picked for the day
    async with bound(world):
        await featured.build_day(world['project'], dt.date(2020, 6, 4))
        assert await surfacing.pick_day(world['project'], dt.date(2020, 6, 4)) == 1
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        keys[3],
    )
    _, entry_id = entry(world, source(world), 'Week')
    album = await make(world, entry_id)
    everything = SmartAlbumPhotosRequest(image_ids=image_ids(world, *range(PHOTOS)))
    await serve(
        world,
        lambda s: calendar_albums.remove_photos(
            s, world['project'], album.smart_album_id, everything
        ),
    )

    async def read() -> tuple[set[str], set[str], dict[str, str | None], set[str]]:
        async with bound(world), async_session_factory()() as session:
            day = await today_service.get_today(session, world['project'])
            page = await calendar_albums.candidates(
                session, world['project'], album.smart_album_id, PageQuery(limit=50)
            )
        return (
            {p.image_id for p in day.featured},
            {p.image_id for p in page.photos},
            {p.image_id: p.mark for p in page.photos},
            {m.memory.memory_id for m in day.memories},
        )

    strip, offered, marks, picked = await read()
    assert ana <= offered
    assert strip
    assert str(uuid.UUID(ana_memory)) in picked
    await create_person_rule(world, 'hide')
    strip_after, offered_after, marks_after, picked_after = await read()
    assert not ana & (strip_after | offered_after)
    assert str(uuid.UUID(ana_memory)) not in picked_after
    assert strip_after <= strip
    assert offered_after == offered - ana
    assert marks_after[ids[keys[3]]] == marks[ids[keys[3]]] is not None
