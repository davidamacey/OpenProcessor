"""The exclusion rules on the surfaces beyond the photo lists: a person with no photo in view, the
suggestions, the video lists, the reads by id at every level, and forgetting a person (database
tests, pending the wave run)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _exclusion_worlds import _analyser, _june_first, _listed, _sql, create_person_rule

from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_browse import AlbumCreate
from src.schemas.curation.library_curate import ExclusionRuleCreate, ExclusionRulePatch
from src.schemas.curation.library_organise import LibrarySelection, PageQuery, TrashRequest
from src.schemas.curation.library_people import ForgetRequest, PeopleQuery
from src.schemas.curation.library_search import SuggestQuery
from src.services.library import album_members, albums, exclusions, photo_detail, search
from src.services.library.metadata import tracks
from src.services.library.people import faces, forget, listing
from src.services.library.video.detail import read_video_detail


async def _suggested(project: uuid.UUID, typed: str) -> list[tuple[str, str]]:
    async with async_session_factory()() as session:
        said = await search.suggest(session, project, SuggestQuery(q=typed))
    return [(i.kind, i.label) for i in said.items]


async def _rule(project: uuid.UUID, kind: str, subject: dict[str, Any]) -> Any:
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': kind, 'subject': subject, 'level': 'hide'}
    )
    async with async_session_factory()() as session:
        return (await exclusions.create_rule(session, project, request)).rule


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_with_no_photo_in_view_leaves_the_list_and_its_total(
    world: dict[str, Any],
) -> None:
    project = world['project']
    _listed(world)
    await _june_first(world)
    async with async_session_factory()() as session:
        page = await listing.list_people(session, project, PeopleQuery())
    assert ([p.name for p in page.people], page.total) == (['Bo'], 1)
    async with async_session_factory()() as session:
        opened = await listing.person_detail(session, project, world['ana'])
    assert (opened.name, opened.photo_count) == ('Ana', 0)
    assert ('person', 'Ana') not in await _suggested(project, 'An')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_place_or_an_album_whose_photos_are_all_hidden_is_not_suggested(
    world: dict[str, Any],
) -> None:
    project, keys, ids, pg = world['project'], world['keys'], world['ids'], world['pg']
    _sql(
        pg,
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, country_code) '
        'VALUES (%s, %s, %s, %s)',
        keys[0], project, _analyser(pg, 'capture_parser'), 'PT',
    )  # fmt: skip
    made = await albums.create_album(project, AlbumCreate(title='Junebug'))
    await album_members.change_members(
        project,
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=[ids[keys[0]]])),
    )
    await albums.create_album(project, AlbumCreate(title='Juneempty'))
    assert ('place', 'Portugal') in await _suggested(project, 'Portu')
    assert {('album', 'Junebug'), ('album', 'Juneempty')} <= set(await _suggested(project, 'June'))
    await _june_first(world)
    assert ('place', 'Portugal') not in await _suggested(project, 'Portu')
    said = await _suggested(project, 'June')
    assert ('album', 'Junebug') not in said
    assert ('album', 'Juneempty') in said


async def _video(world: dict[str, Any], name: str, taken_local: str | None) -> str:
    """A video is a photo of the video kind, dated in its ``photo_state``, with its stream facts; its wire
    id is the photo's ``image_id``."""
    from _library_gf_seed import library_photos

    pg, project = world['pg'], world['project']
    (key,) = await library_photos(project, 1)
    _sql(
        pg,
        "UPDATE photos SET media_kind = 'video', storage_key = %s WHERE photo_key = %s",
        f'v/{name}',
        key,
    )
    _sql(
        pg,
        "UPDATE photo_state SET media_kind = 'video', taken_local = %s WHERE photo_key = %s",
        taken_local,
        key,
    )
    _sql(
        pg,
        'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes) '
        'VALUES (%s, %s, %s, %s, 1)',
        project, key, f'ck-{name}', f'v/{name}',
    )  # fmt: skip
    ((image_id,),) = _sql(pg, 'SELECT image_id FROM photos WHERE photo_key = %s', key)
    return str(image_id)


async def _video_names(project: uuid.UUID) -> tuple[set[str], int | None]:
    async with async_session_factory()() as session:
        page = await tracks.list_videos(session, project, PageQuery(limit=50))
    return {v.file_name for v in page.videos}, page.total


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_date_rule_leaves_a_video_out_of_the_video_list_and_its_detail_opens(
    world: dict[str, Any],
) -> None:
    project = world['project']
    first = await _video(world, 'first.mp4', '2019-06-01T10:00:00')
    await _video(world, 'fifth.mp4', '2019-06-05T10:00:00')
    await _video(world, 'undated.mp4', None)
    assert await _video_names(project) == ({'first.mp4', 'fifth.mp4', 'undated.mp4'}, 3)
    await _june_first(world)
    assert await _video_names(project) == ({'fifth.mp4', 'undated.mp4'}, 2)
    await _rule(project, 'annual_date', {'month': 6, 'day': 5, 'span_days': 0})
    assert await _video_names(project) == ({'undated.mp4'}, 1)
    async with async_session_factory()() as session, project_tx(session, project):
        opened = await read_video_detail(session, project, uuid.UUID(first), transcode_on=False)
    assert opened is not None


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_and_its_face_open_by_id_at_every_level(world: dict[str, Any]) -> None:
    project, keys, ids = world['project'], world['keys'], world['ids']
    (face_id,) = _sql(world['pg'], 'SELECT face_id FROM faces WHERE photo_key = %s', keys[0])[0]
    rule = await create_person_rule(world, 'hide')
    for level in ('hide', 'block', 'show_less'):
        if rule.level != level:
            async with async_session_factory()() as session:
                rule = await exclusions.patch_rule(
                    session,
                    project,
                    rule.rule_id,
                    ExclusionRulePatch(level=level, expected_revision=rule.revision),
                )
        async with async_session_factory()() as session, project_tx(session, project):
            detail = await photo_detail.read_photo_detail(session, project, 'store', keys[0])
        assert detail is not None
        assert [(r.rule_id, r.level) for r in detail.excluded_by] == [(rule.rule_id, level)]
        async with async_session_factory()() as session:
            _crop, image_id = await faces.face_crop(session, project, face_id)
        assert image_id == ids[keys[0]]


@pytest.mark.db
@pytest.mark.asyncio
async def test_forgetting_a_person_deletes_the_rules_that_name_it(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def queued(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4()))

    # the erasure job is the queue's; the test is about the rules the forget deletes at once
    monkeypatch.setattr(forget, 'start_job', queued)
    project = world['project']
    rule = await create_person_rule(world, 'hide')
    counted = await forget.forget_person(project, world['ana'], ForgetRequest(dry_run=True))
    await forget.forget_person(
        project, world['ana'], ForgetRequest(dry_run=False, confirm_count=counted.n_faces)
    )
    async with async_session_factory()() as session:
        with pytest.raises(exclusions.RuleNotFoundError):
            await exclusions.get_rule(session, project, rule.rule_id)
