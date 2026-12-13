"""The plate filter and the typed plate of the search box (offline: the statements are proved by
``tests/db/test_plate_text_library_search_plans.py``, and the search by plate by
``tests/db/test_plate_text_library_search_db.py``, both pending the wave run)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _plate_text_library import bound_library
from pydantic import ValidationError

from src.config.detection_profile import DetectionProfile
from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import FilterScope
from src.db.queries.library_filter import FAMILIES, known_fields, plate_text
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec, set_fields
from src.domain.region_text import BoxTextQuery
from src.schemas.curation.library_organise import LibraryFilter
from src.services.curation.region_text_search import ResolvedBoxText
from src.services.library import plate_text_filter as served, query, search


PROJECT = uuid.UUID(int=5)
NO_SESSION: Any = None


def _scope(q: BoxTextQuery | None, keys: tuple[int, ...] | None = None) -> FilterScope:
    return FilterScope(project_id=PROJECT, box_text=q, box_text_keys=keys)


def _where(scope: FilterScope, **f: Any) -> tuple[str, ...]:
    return query.build(scope, query.ListSpec(LibraryFilterSpec(**f))).where


def test_the_family_is_served_and_both_fields_are_filter_fields() -> None:
    fields = {'plate_text', 'plate_text_match', 'plate_text_to_check'}
    assert FAMILIES['plate_text'].fields == frozenset(fields)
    assert fields <= known_fields() <= FILTER_FIELDS | {'smart_album', 'rule'}


def test_a_plate_filter_is_one_semi_join_over_the_live_boxes_of_the_folds() -> None:
    built = query.build(
        _scope(BoxTextQuery(folds=('ABC123',))),
        query.ListSpec(LibraryFilterSpec(plate_text='ABC-123')),
    )
    sql = built.where[-1]
    assert sql.startswith('s.photo_key IN (SELECT i.photo_key FROM items i JOIN box_state bx ')
    assert "bx.state <> 'rejected'" in sql
    assert 'bx.text_fold = ANY(CAST(:' in sql
    assert 'ABC' not in sql, 'the text is bound, never spliced'
    assert ['ABC123'] in list(built.params.values())
    assert PROJECT in built.params.values()


def _checked_scope() -> LibraryScope:
    return LibraryScope(project_id=PROJECT, reading_check=True)


def test_the_plates_to_check_are_the_photos_with_a_live_box_the_readers_disagree_on() -> None:
    built = query.build(
        _checked_scope(), query.ListSpec(LibraryFilterSpec(plate_text_to_check=True))
    )
    sql = built.where[-1]
    assert sql.startswith('s.photo_key IN (SELECT i.photo_key FROM items i JOIN box_state bx ')
    assert 'bx.text_disagreement' in sql
    assert "bx.state <> 'rejected'" in sql
    assert 'bx.detector = :' in sql
    assert 'plate_detector' in built.params.values()
    assert PROJECT in built.params.values()


def test_plates_to_check_is_never_run_before_the_mode_was_checked() -> None:
    with pytest.raises(ValueError, match='mode checked first'):
        _where(_scope(None), plate_text_to_check=True)


def test_plates_to_check_false_adds_no_clause() -> None:
    assert _where(_scope(None), plate_text_to_check=False) == _where(_scope(None))


def test_the_wire_filter_carries_plates_to_check_to_the_spec() -> None:
    spec = query.spec_of(LibraryFilter(plate_text_to_check=True))
    assert spec.plate_text_to_check is True


@pytest.mark.asyncio
async def test_a_library_scope_asking_the_plates_to_check_refuses_while_reading_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def off(*_a: Any) -> None:
        raise RequestRejectedError(400, {'error': 'plate_text_off', 'message': 'off'})

    monkeypatch.setattr(query.plate_text_filter, 'require_reading_on', off)
    with pytest.raises(RequestRejectedError) as caught:
        await query.library_scope(NO_SESSION, PROJECT, reading_check=True)
    assert caught.value.detail['error'] == 'plate_text_off'


def test_a_fragment_is_a_like_inside_the_items_its_copy_named() -> None:
    sql = _where(_scope(BoxTextQuery(fragment='BC12'), (7, 9)), plate_text='bc12')[-1]
    assert 'txt.lookalike_key(bx.text_fold) LIKE :' in sql
    assert 'i.item_key = ANY(CAST(:' in sql


def test_a_fragment_that_named_too_many_items_is_never_run_unbounded() -> None:
    with pytest.raises(ValueError, match='refused earlier'):
        _where(_scope(BoxTextQuery(fragment='BC12'), None), plate_text='bc12')


def test_a_filter_the_scope_did_not_resolve_fails_closed() -> None:
    with pytest.raises(ValueError, match='resolved first'):
        _where(_scope(None), plate_text='ABC123')


def test_no_plate_means_no_conjunct_and_the_match_alone_sets_nothing_to_read() -> None:
    assert plate_text.clauses(LibraryFilterSpec(), _scope(None), query.Binder()) == []
    assert set_fields(LibraryFilterSpec(plate_text='AB1', plate_text_match=None)) == {'plate_text'}


def test_no_rule_field_names_a_plate() -> None:
    assert plate_text.RULE_FIELDS == ()
    with pytest.raises(ValueError, match='not a rule field'):
        plate_text.condition('plate_text', 'matches', 'x', _scope(None), query.Binder())


def test_the_wire_filter_takes_a_match_only_with_a_plate() -> None:
    assert LibraryFilter(plate_text='ABC123').plate_text_match is None
    assert LibraryFilter(plate_text='ABC123', plate_text_match='fuzzy').plate_text_match == 'fuzzy'
    with pytest.raises(ValidationError):
        LibraryFilter(plate_text_match='fuzzy')
    with pytest.raises(ValidationError):
        LibraryFilter(plate_text='ABC123', plate_text_match='regex')


def test_typed_text_of_names_the_text_and_defaults_to_exact() -> None:
    assert query.typed_text_of(LibraryFilterSpec()) is None
    assert query.typed_text_of(LibraryFilterSpec(plate_text='ab1')) == ('ab1', 'exact')
    assert query.typed_text_of(LibraryFilterSpec(plate_text='ab1', plate_text_match='fuzzy')) == (
        'ab1',
        'fuzzy',
    )


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Any:
    async def profile(_s: Any, _p: Any) -> DetectionProfile:
        return DetectionProfile(name='plates', text_confusables={'O': '0'})

    monkeypatch.setattr(served, 'active_region_profile', profile)
    seen: list[BoxTextQuery] = []

    async def candidates(_s: Any, _p: Any, q: BoxTextQuery) -> ResolvedBoxText:
        seen.append(q)
        return ResolvedBoxText(q, item_keys=(1,) if q.fragment else None)

    monkeypatch.setattr(served, 'read_candidates', candidates)

    async def no_video_near(_s: Any, _key: str, _edits: int) -> tuple[list[str], bool]:
        return [], False

    async def no_video_fragment(_s: Any, _fragment: str) -> tuple[list[str], bool]:
        return [], False

    monkeypatch.setattr(served, 'video_near_keys', no_video_near)
    monkeypatch.setattr(served, 'video_fragment_keys', no_video_fragment)
    with bound_library(monkeypatch, PROJECT) as state:
        state['seen'] = seen
        yield state


async def _refusal(call: Any) -> dict[str, str]:
    with pytest.raises(RequestRejectedError) as caught:
        await call
    assert caught.value.status_code == 400
    return caught.value.detail


@pytest.mark.asyncio
async def test_a_plate_is_folded_as_stored_so_a_hyphen_and_a_confusable_do_not_matter(
    library: Any,
) -> None:
    await served.resolve(None, PROJECT, 'AB-O12', 'exact')  # type: ignore[arg-type]
    assert library['seen'] == [BoxTextQuery(keys=('A8012',))], 'the key of the fold: B reads as 8'


@pytest.mark.asyncio
async def test_fuzzy_asks_the_two_edit_probe_with_the_folded_key(library: Any) -> None:
    await served.resolve(None, PROJECT, 'ab 12 cd', 'fuzzy')  # type: ignore[arg-type]
    assert library['seen'] == [BoxTextQuery(near=('A812C0', 2))]


@pytest.mark.asyncio
@pytest.mark.parametrize('how', ['row', 'ceiling'])
async def test_a_plate_filter_is_400_plate_text_off_while_the_mode_is_off(
    library: Any, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    if how == 'row':
        library['row'] = 'off'
    else:
        monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
    detail = await _refusal(served.resolve(None, PROJECT, 'ABC123', 'exact'))  # type: ignore[arg-type]
    assert detail['error'] == 'plate_text_off'
    assert library['seen'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('text', 'match', 'code'),
    [
        ('AB', 'fragment', 'text_too_short'),
        ('AB', 'fuzzy', 'fuzzy_not_supported'),
        ('A' * 13, 'fuzzy', 'fuzzy_not_supported'),
        ('--', 'exact', 'text_invalid'),
    ],
)
async def test_a_text_the_search_cannot_take_is_a_coded_400(
    library: Any, text: str, match: Any, code: str
) -> None:
    assert (await _refusal(served.resolve(None, PROJECT, text, match)))['error'] == code  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_search_that_reaches_its_cap_says_to_narrow_it(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def capped(_s: Any, _p: Any, q: BoxTextQuery) -> ResolvedBoxText:
        return ResolvedBoxText(BoxTextQuery(folds=()), total_unknown=True)

    monkeypatch.setattr(served, 'read_candidates', capped)
    detail = await _refusal(served.resolve(None, PROJECT, 'ABC123', 'fuzzy'))  # type: ignore[arg-type]
    assert detail == {'error': 'plate_text_too_many', 'message': served.TOO_MANY_SENTENCE}


@pytest.mark.asyncio
async def test_a_typed_query_names_the_whole_text_and_each_word_as_plates(library: Any) -> None:
    folds = await served.typed_folds(None, PROJECT, 'my ABC-123 car')  # type: ignore[arg-type]
    assert folds == ('MYABC123CAR', 'ABC123', 'CAR')


@pytest.mark.asyncio
async def test_a_word_under_three_characters_names_no_plate(library: Any) -> None:
    assert await served.typed_folds(None, PROJECT, 'a1') == ()  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_typed_query_names_no_plate_while_the_mode_is_off(library: Any) -> None:
    library['row'] = 'off'
    assert await served.typed_folds(None, PROJECT, 'ABC-123') == ()  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_the_typed_plate_is_one_more_ranked_list_inside_the_filter(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: dict[str, Any] = {}

    async def ranked(_s: Any, where: Any, params: Any, *, limit: int) -> list[int]:
        asked.update(where=list(where), params=dict(params), limit=limit)
        return [42]

    async def folds_by_key(_s: Any, keys: Any) -> tuple[list[str], bool]:
        asked['keys'] = list(keys)
        return ['ABC123'], False

    monkeypatch.setattr(served, 'ranked_plates', ranked)
    monkeypatch.setattr(served, 'folds_by_key', folds_by_key)
    built = query.build(_scope(None), query.ListSpec(LibraryFilterSpec()))
    keys = await served.typed_text_keys(
        NO_SESSION, PROJECT, built.where, built.params, 'ABC-123', limit=search.SEARCH_DEPTH
    )
    assert keys == [42]
    assert asked['limit'] == search.SEARCH_DEPTH
    assert asked['where'][: len(built.where)] == list(built.where), (
        'the filter and the view come first'
    )
    assert 'bx.text_fold = ANY(' in asked['where'][-1]
    assert ['ABC123'] in asked['params'].values(), 'a photo is held by the stored folds'
    assert asked['keys'] == ['A8C123']
    assert ['A8C123'] in asked['params'].values(), 'a video by the key'
    library['row'] = 'off'
    off = await served.typed_text_keys(
        NO_SESSION, PROJECT, built.where, built.params, 'ABC-123', limit=10
    )
    assert off == []
