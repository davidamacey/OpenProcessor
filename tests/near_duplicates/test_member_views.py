"""The group view carries what a page draws: pictures, class, holdout state, the pin to the
representative, the decisions list, and why an empty answer is empty."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
import pytest_asyncio
from fixtures.job_rows import sql

from src.db.repos import near_dup as near_dup_repo
from src.db.session import async_session_factory, project_tx
from src.domain.derived_keys import cache_key
from src.schemas.curation import near_duplicates as wire
from src.services.near_duplicates import member_views, status as service
from src.services.near_duplicates.build import full_build

from .engine import make_env, patch_space_resolution, seed_images


@pytest.fixture
def api_base(monkeypatch: pytest.MonkeyPatch) -> str:
    base = '/curation/projects/nd'
    monkeypatch.setattr(member_views, 'project_api_base', lambda: base)
    return base


def test_a_thumbnail_is_the_r3_image_route_at_the_image_level_and_the_crop_route_at_the_item_level(
    api_base: str,
) -> None:
    key = 'aaaaaaaaaaaa'
    assert (
        member_views.thumbnail_url('image', 'img-1', key)
        == f'{api_base}/images/img-1/thumbnail?c={key}'
    )
    assert (
        member_views.thumbnail_url('item', 'crop-1', key)
        == f'{api_base}/crops/crop-1/thumbnail?c={key}'
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_member_facts_read_the_image_and_holdout_of_items_and_photos(pg, project) -> None:
    lib = await seed_images(pg, project, {}, ['i1', 'i2'])
    flat = [1.0] + [0.0] * (lib.item.dim - 1)
    lib.add_items({'c1': ('i1', flat, None), 'c2': ('i2', flat, None)})
    lib.hold_out('c2')
    async with async_session_factory()() as session, project_tx(session, project):
        by_item = await near_dup_repo.member_facts(
            session, project, 'item', [lib.items['c1'], lib.items['c2']]
        )
        by_photo = await near_dup_repo.member_facts(
            session, project, 'image', [lib.photos['i1'], lib.photos['i2']]
        )
    assert by_item[lib.items['c1']] == near_dup_repo.MemberFacts(lib.wire('i1'), None, False)
    assert by_item[lib.items['c2']] == near_dup_repo.MemberFacts(lib.wire('i2'), None, True)
    photo = by_photo[lib.photos['i1']].photo
    assert photo is not None
    assert (photo.width, photo.height) > (0, 0)
    assert photo.size_bytes >= 0
    assert photo.edited is False
    assert (by_photo[lib.photos['i1']].in_holdout, by_photo[lib.photos['i2']].in_holdout) == (
        False,
        True,
    )
    assert by_photo[lib.photos['i2']].image_id == lib.wire('i2')


def test_a_member_view_of_an_item_names_its_crop_and_its_pin(api_base: str) -> None:
    pin = wire.NearDupPin(id='d1', kind='different')
    view = member_views.member_view(
        'item',
        ('c1', False, 0.99),
        {'c1': near_dup_repo.MemberFacts('i1', 'van', True)},
        {'c1': pin},
        {'c1': 'aaaaaaaaaaaa'},
        cut=0.98,
    )
    assert (view.crop_id, view.image_id, view.class_name, view.in_holdout) == (
        'c1',
        'i1',
        'van',
        True,
    )
    assert view.decision == pin
    assert view.thumbnail_url == f'{api_base}/crops/c1/thumbnail?c=aaaaaaaaaaaa'


def test_a_member_view_of_an_image_serves_the_facts_that_decide_a_keep(api_base: str) -> None:
    photo = near_dup_repo.PhotoFileFacts(
        width=4032,
        height=3024,
        size_bytes=4_200_000,
        source_identifier='trips/IMG_0042.jpg',
        storage_key='store/ab/cdef',
        taken_local=dt.datetime.fromisoformat('2024-06-14T18:22:05'),
        edited=True,
    )
    view = member_views.member_view(
        'image',
        ('i1', False, 0.99),
        {'i1': near_dup_repo.MemberFacts('i1', None, False, photo)},
        {},
        {'i1': 'aaaaaaaaaaaa'},
        cut=0.98,
    )
    assert view.photo == wire.NearDupPhotoFacts(
        file_name='IMG_0042.jpg',
        file_format='JPEG',
        width=4032,
        height=3024,
        size_bytes=4_200_000,
        taken_local='2024-06-14T18:22:05',
        edited=True,
    )


def test_a_member_view_without_a_taken_time_serves_none_and_an_item_serves_no_photo_facts(
    api_base: str,
) -> None:
    photo = near_dup_repo.PhotoFileFacts(
        width=10, height=10, size_bytes=5, source_identifier=None,
        storage_key='store/ab/IMG_1.HEIF', taken_local=None, edited=False,
    )  # fmt: skip
    image = member_views.member_view(
        'image',
        ('i1', False, 0.99),
        {'i1': near_dup_repo.MemberFacts('i1', None, False, photo)},
        {},
        {'i1': 'aaaaaaaaaaaa'},
        cut=0.98,
    )
    assert image.photo is not None
    assert (image.photo.taken_local, image.photo.file_format) == (None, 'HEIC')
    item = member_views.member_view(
        'item',
        ('c1', False, 0.99),
        {'c1': near_dup_repo.MemberFacts('i1', 'van', False, photo)},
        {},
        {'c1': 'aaaaaaaaaaaa'},
        cut=0.98,
    )
    assert item.photo is None


@pytest_asyncio.fixture
async def spaces(project, monkeypatch: pytest.MonkeyPatch) -> None:
    await patch_space_resolution(monkeypatch, project)


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_decisions_list_is_newest_first_and_pages_by_cursor(pg, project) -> None:
    lib = await seed_images(pg, project, {}, list('abcdef'))
    _w = lib.wire

    def _pair(a: str, b: str) -> tuple[str, str]:
        # a verdict names its pair in id order, whichever way it was posted
        first, second = sorted((_w(a), _w(b)))
        return first, second

    for a, b in [('a', 'b'), ('c', 'd'), ('e', 'f')]:
        async with async_session_factory()() as session:
            await service.decide(
                session,
                project,
                wire.NearDupDecisionIn(level='image', a_id=_w(a), b_id=_w(b), decision='same'),
            )
    async with async_session_factory()() as session:
        first = await service.decisions(
            session, project, level='image', member_id=None, cursor=None, limit=2
        )
    assert [(d.a_id, d.b_id) for d in first.items] == [_pair('e', 'f'), _pair('c', 'd')]
    assert first.next_cursor is not None
    async with async_session_factory()() as session:
        second = await service.decisions(
            session, project, level='image', member_id=None, cursor=first.next_cursor, limit=2
        )
    assert [(d.a_id, d.b_id) for d in second.items] == [_pair('a', 'b')]
    assert second.next_cursor is None
    async with async_session_factory()() as session:
        named = await service.decisions(
            session, project, level=None, member_id=_w('d'), cursor=None, limit=10
        )
    assert [(d.a_id, d.b_id) for d in named.items] == [_pair('c', 'd')]


@pytest.mark.db
@pytest.mark.asyncio
async def test_decisions_of_another_project_are_not_listed(pg, project) -> None:
    from .conftest import make_project

    lib = await seed_images(pg, project, {}, ['a', 'b'])
    _w = lib.wire

    async with async_session_factory()() as session:
        await service.decide(
            session,
            project,
            wire.NearDupDecisionIn(level='image', a_id=_w('a'), b_id=_w('b'), decision='same'),
        )
    other = await make_project()
    async with async_session_factory()() as session:
        page = await service.decisions(
            session, other, level=None, member_id=None, cursor=None, limit=10
        )
    assert page.items == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_group_detail_serves_the_pin_to_the_representative(
    pg, project, api_base: str, spaces: None
) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2', 'a3']}, ['s1'])
    _w = lib.wire
    await full_build(await make_env(pg, lib))
    lib.add_items({'on_a2': ('a2', [1.0] + [0.0] * (lib.item.dim - 1), None)})
    lib.hold_out('on_a2')
    async with async_session_factory()() as session:
        page = await service.groups(
            session, project, level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=10,
        )  # fmt: skip
    group = page.items[0]
    ((sha, imohash),) = sql(
        pg,
        'SELECT content_sha256, imohash FROM photos WHERE project_id = %s AND image_id = %s::uuid',
        project,
        group.representative_id,
    )
    assert group.representative_thumbnail_url == (
        f'{api_base}/images/{group.representative_id}/thumbnail?c={cache_key(sha, imohash)}'
    )
    gid = uuid.UUID(group.group_id)
    async with async_session_factory()() as session:
        before = await service.group(session, project, 'image', gid)
    assert all(m.decision is None for m in before.members)
    other = next(m.member_id for m in before.members if not m.is_representative)
    async with async_session_factory()() as session:
        pinned = await service.decide(
            session,
            project,
            wire.NearDupDecisionIn(
                level='image', a_id=group.representative_id, b_id=other, decision='different'
            ),
        )
    async with async_session_factory()() as session:
        after = await service.group(session, project, 'image', gid)
    by_id = {m.member_id: m for m in after.members}
    assert by_id[other].decision == wire.NearDupPin(id=pinned.id, kind='different')
    assert by_id[group.representative_id].decision is None
    assert by_id[group.representative_id].similarity is None
    other_similarity = by_id[other].similarity
    assert other_similarity is not None
    assert other_similarity.words in {'Nearly identical', 'Very similar', 'Similar'}
    assert by_id[_w('a2')].in_holdout is True
    assert by_id[_w('a1')].in_holdout is False
    assert all(m.image_id == m.member_id and m.crop_id is None for m in after.members)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_empty_page_names_the_cut_and_the_scored_count(pg, project, spaces: None) -> None:
    lib = await seed_images(pg, project, {}, ['s1', 's2', 's3'])
    await full_build(await make_env(pg, lib))
    async with async_session_factory()() as session:
        page = await service.groups(
            session, project, level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=10,
        )  # fmt: skip
    assert page.items == []
    assert page.empty_reason == '0 dedup groups at cosine 0.98 among 3 images'


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_empty_page_counts_the_images_without_a_vector(pg, project, spaces: None) -> None:
    lib = await seed_images(pg, project, {}, ['s1', 's2', 's3'])
    await full_build(await make_env(pg, lib))
    lib.drop_vector('s1')
    lib.drop_vector('s2')
    async with async_session_factory()() as session:
        page = await service.groups(
            session, project, level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=10,
        )  # fmt: skip
    assert (page.empty_reason or '').startswith(
        '0 dedup groups at cosine 0.98 among 3 images; 2 images have no vector'
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_level_with_no_run_says_to_build_it(project, spaces: None) -> None:
    async with async_session_factory()() as session:
        page = await service.groups(
            session, project, level='item', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=10,
        )  # fmt: skip
    assert page.empty_reason == 'Duplicate items have not been searched for yet.'
    assert page.empty_title == 'Duplicate items not searched yet'
