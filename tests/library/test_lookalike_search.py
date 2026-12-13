"""A plate search is made by look-alike key (plan 15 section 4.6): ``AB0123`` finds ``ABD123`` and ``AB0I23``, and the
three stay three entries. Offline: the database reads are replaced by what they return; the definer function that turns
keys into folds is proved by ``tests/db/test_plate_reads_isolation.py`` and ``tests/db/test_vehicle_analyst_plans.py``
(pending the wave run)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _plate_text_library import bound_library

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder, FilterScope
from src.db.queries.library_filter import plate_text
from src.domain.region_text import BoxTextQuery, box_text_query, kept_folds, lookalike_key
from src.services.curation import region_text_search as search
from src.services.library import plate_text_filter as served


PROJECT = uuid.UUID(int=9)
STORED = ('AB0123', 'ABD123', 'AB0I23')
KEY = 'A80123'
"""Three different plates a camera could read: one real entry each."""


def test_the_three_plates_share_one_key_and_stay_three_stored_folds() -> None:
    assert {lookalike_key(f) for f in STORED} == {KEY}
    assert len(set(STORED)) == 3


@pytest.mark.parametrize('typed', ['AB0123', 'ABD-123', 'ab0i23', 'AB O123'])
def test_exact_is_the_key_of_the_typed_text_whatever_look_alike_was_typed(typed: str) -> None:
    assert box_text_query(typed, 'exact', {}, '') == BoxTextQuery(keys=(KEY,))


def test_fragment_and_near_carry_the_key_too() -> None:
    assert box_text_query('ABD1', 'fragment', {}, '') == BoxTextQuery(fragment='A801')
    assert box_text_query('ABD123', 'fuzzy', {}, '', max_edits=2) == BoxTextQuery(near=(KEY, 2))


def test_a_one_edit_variant_list_is_a_list_of_keys_with_no_look_alike_letter() -> None:
    q = box_text_query('ABD12', 'fuzzy', {}, 'A-Z0-9')
    assert q.keys is not None
    assert 'A8012' in q.keys
    assert not set(''.join(q.keys)) & set('OQDIZSGB'), 'a key never holds a look-alike letter'


def test_the_trigram_keep_step_compares_keys() -> None:
    assert kept_folds(KEY, STORED) == tuple(sorted(STORED))
    assert kept_folds(KEY, ['AB0129', 'XY0123']) == ('AB0129',)


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Any:
    asked: dict[str, Any] = {'folds_by_key': [], 'video': []}

    async def folds_by_key(_s: Any, keys: Any) -> tuple[list[str], bool]:
        asked['folds_by_key'].append(tuple(keys))
        return sorted(f for f in STORED if lookalike_key(f) in keys), False

    async def video_near(_s: Any, key: str, edits: int) -> tuple[list[str], bool]:
        asked['video'].append(('near', key, edits))
        return ['A80124'], False

    async def video_fragment(_s: Any, fragment: str) -> tuple[list[str], bool]:
        asked['video'].append(('fragment', fragment))
        return [KEY], False

    async def fragment_items(_s: Any, _frag: str) -> tuple[int, ...]:
        return (1,)

    async def near_tokens(_s: Any, key: str, edits: int) -> tuple[list[str], bool]:
        return [KEY, 'A80124'], False

    async def profile(_s: Any, _p: Any) -> None:
        return None

    monkeypatch.setattr(search, 'folds_by_key', folds_by_key)
    monkeypatch.setattr(search, 'fragment_item_keys', fragment_items)
    monkeypatch.setattr(search, 'near_folds', near_tokens)
    monkeypatch.setattr(served, 'video_near_keys', video_near)
    monkeypatch.setattr(served, 'video_fragment_keys', video_fragment)
    monkeypatch.setattr(served, 'active_region_profile', profile)
    with bound_library(monkeypatch, PROJECT) as state:
        state['asked'] = asked
        yield state


@pytest.mark.asyncio
async def test_an_exact_search_for_the_digit_finds_both_letter_readings_and_the_video_key(
    library: Any,
) -> None:
    found = await served.resolve(None, PROJECT, 'AB0123', 'exact')  # type: ignore[arg-type]
    assert found.query.folds == tuple(sorted(STORED)), 'three entries, never merged'
    assert found.keys == (KEY,), 'a video reading is matched by the same key'
    assert library['asked']['folds_by_key'] == [(KEY,)]


@pytest.mark.asyncio
async def test_a_near_search_reads_the_keys_of_photos_and_videos(library: Any) -> None:
    found = await served.resolve(None, PROJECT, 'ABD123', 'fuzzy')  # type: ignore[arg-type]
    assert found.keys == (KEY, 'A80124')
    assert library['asked']['video'] == [('near', KEY, 2)]


@pytest.mark.asyncio
async def test_a_fragment_searches_the_keys_of_videos_too(library: Any) -> None:
    found = await served.resolve(None, PROJECT, 'ABD1', 'fragment')  # type: ignore[arg-type]
    assert found.item_keys == (1,)
    assert found.keys == (KEY,)
    assert library['asked']['video'] == [('fragment', 'A801')]


@pytest.mark.asyncio
async def test_a_capped_video_probe_says_to_narrow_the_search(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def capped(_s: Any, _key: str, _edits: int) -> tuple[list[str], bool]:
        return [], True

    monkeypatch.setattr(served, 'video_near_keys', capped)
    with pytest.raises(RequestRejectedError) as caught:
        await served.resolve(None, PROJECT, 'ABD123', 'fuzzy')  # type: ignore[arg-type]
    assert caught.value.detail['error'] == 'plate_text_too_many'


def test_the_filter_holds_a_photo_by_its_folds_and_a_video_by_its_keys() -> None:
    scope = FilterScope(
        project_id=PROJECT,
        box_text=BoxTextQuery(folds=('ABD123',)),
        box_text_video_keys=(KEY,),
    )
    b = Binder(prefix='t')
    sql = plate_text.holding(scope.box_text, None, PROJECT, b, scope.box_text_video_keys)  # type: ignore[arg-type]
    assert 'bx.text_fold = ANY(' in sql
    assert 'FROM video_still_boxes r' in sql
    assert 'r.text_key = ANY(' in sql
    assert [KEY] in b.params.values()
    assert KEY not in sql, 'values are bound'


def test_a_filter_with_no_video_key_is_the_photo_test_alone() -> None:
    sql = plate_text.holding(BoxTextQuery(folds=('ABD123',)), None, PROJECT, Binder(prefix='t'))
    assert 'video_still_boxes' not in sql
