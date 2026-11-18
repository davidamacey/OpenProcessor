"""``delete_items`` under a version conflict: a write that lands between the
re-read and the delete makes the delete re-read, never a silent no-op."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from curation.derived_fakes import PROJECT_KEY
from curation.query_fakes import QueryFakeOpenSearch
from src.clients import photo_path
from src.config.curation_accessors import get_curation_config
from src.domain import derived_keys
from src.services.curation import item_delete
from src.services.curation.item_delete import delete_items


def _index() -> str:
    """The bound project's items index (a delete marks near-duplicate rows by index role)."""
    return get_curation_config().items_index


async def _always(_crop_id: str, _doc: dict[str, Any]) -> bool:
    return True


def _store() -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch({_index(): {'c1': {'crop_id': 'c1'}, 'c2': {'crop_id': 'c2'}}})


def _bump_before_each_bulk(fake: QueryFakeOpenSearch, victim: str, times: int) -> None:
    """A version-only write (the document is unchanged) just before the
    first ``times`` conditional bulk deletes."""
    real = fake.bulk
    left = {'n': times}

    async def bumping(*, body: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        if left['n'] > 0:
            left['n'] -= 1
            fake._bump(_index(), victim)
        return await real(body=body, **kw)

    fake.bulk = bumping


@pytest.mark.asyncio
async def test_a_conflicted_delete_is_re_read_and_deleted_on_the_next_round() -> None:
    fake = _store()
    _bump_before_each_bulk(fake, 'c1', times=1)

    result = await delete_items(
        fake, ['c1', 'c2'], items_index=_index(), crop_cache_dir=None, deletable=_always
    )

    assert fake.docs(_index()) == {}
    assert (result['deleted'], result['skipped'], result['errors']) == (2, [], [])


@pytest.mark.asyncio
async def test_a_document_that_conflicts_every_round_is_reported_skipped_and_kept() -> None:
    fake = _store()
    _bump_before_each_bulk(fake, 'c1', times=99)

    result = await delete_items(
        fake, ['c1', 'c2'], items_index=_index(), crop_cache_dir=None, deletable=_always
    )

    assert set(fake.docs(_index())) == {'c1'}
    assert (result['deleted'], result['skipped'], result['errors']) == (1, ['c1'], [])


@pytest.mark.asyncio
async def test_a_deleted_item_marks_its_image_for_a_recount(
    image_counts_dirty: dict[str, set[str]],
) -> None:
    fake = QueryFakeOpenSearch(
        {
            _index(): {
                'c1': {'crop_id': 'c1', 'image_id': 'img-1'},
                'c2': {'crop_id': 'c2', 'image_id': 'img-2'},
                'c3': {'crop_id': 'c3', 'image_id': 'img-3'},
            }
        }
    )

    async def not_c3(crop_id: str, _doc: dict[str, Any]) -> bool:
        return crop_id != 'c3'

    await delete_items(
        fake, ['c1', 'c2', 'c3'], items_index=_index(), crop_cache_dir=None, deletable=not_c3
    )

    assert image_counts_dirty == {'op:image_counts:dirty:default': {'img-1', 'img-2'}}


IMAGE_A, IMAGE_B = 'a1' * 16, 'b2' * 16


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=0)
    monkeypatch.setattr(item_delete.photo_path, 'get_photo_path_client', lambda: client)
    return client


def _item(crop_id: str, image_id: str, x: float) -> dict[str, Any]:
    return {'crop_id': crop_id, 'image_id': image_id, 'bbox_norm': [x, 0.1, x + 0.2, 0.5]}


def _crops(*rows: tuple[str, str, float]) -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch({_index(): {c: _item(c, i, x) for c, i, x in rows}})


def _name(x: float) -> str:
    return derived_keys.crop_name([x, 0.1, x + 0.2, 0.5])


@pytest.mark.asyncio
async def test_deleting_items_erases_their_plain_crops_in_one_call_for_both_photos(
    front: MagicMock,
) -> None:
    fake = _crops(('c1', IMAGE_A, 0.1), ('c2', IMAGE_A, 0.3), ('c3', IMAGE_B, 0.5))

    result = await delete_items(
        fake, ['c1', 'c2', 'c3'], items_index=_index(), crop_cache_dir=None, deletable=_always
    )

    assert (result['deleted'], result['errors']) == (3, [])
    front.forget_derived.assert_awaited_once_with(
        PROJECT_KEY, names={IMAGE_A: [_name(0.1), _name(0.3)], IMAGE_B: [_name(0.5)]}
    )


@pytest.mark.asyncio
async def test_an_item_that_is_kept_keeps_its_crop(front: MagicMock) -> None:
    fake = _crops(('c1', IMAGE_A, 0.1), ('c2', IMAGE_A, 0.3))

    async def not_c2(crop_id: str, _doc: dict[str, Any]) -> bool:
        return crop_id != 'c2'

    await delete_items(
        fake, ['c1', 'c2'], items_index=_index(), crop_cache_dir=None, deletable=not_c2
    )

    front.forget_derived.assert_awaited_once_with(PROJECT_KEY, names={IMAGE_A: [_name(0.1)]})


@pytest.mark.asyncio
async def test_a_failed_erase_is_an_error_for_each_item_and_the_items_stay_deleted(
    front: MagicMock,
) -> None:
    front.forget_derived.side_effect = photo_path.PhotoPathUnavailableError('front is down')
    fake = _crops(('c1', IMAGE_A, 0.1), ('c2', IMAGE_B, 0.3))

    result = await delete_items(
        fake, ['c1', 'c2'], items_index=_index(), crop_cache_dir=None, deletable=_always
    )

    assert fake.docs(_index()) == {}
    assert result['deleted'] == 2
    assert sorted(e['crop_id'] for e in result['errors']) == ['c1', 'c2']
    assert all('front is down' in e['error'] for e in result['errors'])


@pytest.mark.asyncio
async def test_more_than_512_names_go_in_calls_of_at_most_512(front: MagicMock) -> None:
    removed = [f'c{i}' for i in range(600)]
    fresh = {c: (_item(c, IMAGE_A, i / 5000), 1, 1) for i, c in enumerate(removed)}
    errors: list[dict[str, Any]] = []

    await item_delete._forget_crop_files(removed, fresh, errors)

    sizes = [
        sum(len(group) for group in call.kwargs['names'].values())
        for call in front.forget_derived.await_args_list
    ]
    assert sizes == [512, 88]
    assert errors == []


@pytest.mark.asyncio
async def test_an_item_that_never_had_a_derived_file_asks_for_nothing(front: MagicMock) -> None:
    fake = QueryFakeOpenSearch({_index(): {'c1': {'crop_id': 'c1', 'image_id': 'not-a-wire-id'}}})

    await delete_items(fake, ['c1'], items_index=_index(), crop_cache_dir=None, deletable=_always)

    front.forget_derived.assert_not_awaited()
