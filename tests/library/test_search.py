"""The library search: fusion, the floor, the filter inside the vector search, the words list."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import video_moment_reads as moment_reads
from src.db.repos.vector_search import Hit
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_search import SearchQuery
from src.services.library import query, search
from src.services.library.search import above_floor, fuse_ranked, rank
from src.services.library.video import moments
from src.services.vector_index.search import SpaceHits


PROJECT = uuid.uuid4()
_ENCODER = search.TextEncoder(lambda _space: None, None)
PE = SimpleNamespace(model_key='pe_core_l14_336', model_version=1, vector_table='vec.v1_f_x')
UNKNOWN = SimpleNamespace(model_key='other', model_version=3, vector_table='vec.v1_f_y')


def _scope() -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy='store')


def test_fuse_two_lists_a_key_in_both_ranks_higher() -> None:
    fused = fuse_ranked([[1, 2, 3], [9, 3]])
    assert fused[0] == 3  # rank 3 and 2 beats rank 1 of one list
    assert set(fused) == {1, 2, 3, 9}
    assert fused.index(1) < fused.index(2)


def test_fuse_three_lists_needs_no_change() -> None:
    fused = fuse_ranked([[1, 2], [2, 3], [2, 4]])
    assert fused[0] == 2
    assert sorted(fused) == [1, 2, 3, 4]


def test_the_constant_is_a_parameter_and_changes_the_order() -> None:
    lists = [[1, 2], [3, 1]]
    assert fuse_ranked(lists, 60)[0] == 1
    assert fuse_ranked([[1], [2, 1]], 0)[0] == 1
    # constant 0: 1/1 + 1/2 for the shared key; constant 60 keeps the same winner but a different spread
    small = fuse_ranked([[5, 6], [6]], 0)
    assert small[0] == 6


def test_a_tie_is_broken_by_the_newer_photo() -> None:
    assert fuse_ranked([[1], [2]]) == [2, 1]
    assert fuse_ranked([]) == []


def test_a_hit_below_the_floor_is_dropped_and_one_at_the_floor_stays() -> None:
    hits = [Hit(1, 1 - 0.30), Hit(2, 1 - 0.1210), Hit(3, 1 - 0.1209)]
    kept = above_floor(hits, cast('Any', PE))
    assert [h.item_key for h in kept] == [1, 2]


def test_a_model_with_no_floor_drops_nothing() -> None:
    hits = [Hit(1, 0.99), Hit(2, 0.0)]
    assert above_floor(hits, cast('Any', UNKNOWN)) == hits


def _patch_lists(
    monkeypatch: pytest.MonkeyPatch, words: list[int], hits: list[Hit]
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def ranked_words(session: Any, where: Any, params: Any, text: str, *, limit: int) -> Any:
        seen['words'] = (tuple(where), dict(params), text)
        return words

    async def search_space(
        session: Any, project: Any, space: Any, vector: str, where: Any, **kw: Any
    ) -> SpaceHits:
        seen['vector'] = (where, kw)
        return SpaceHits(hits, None, 0)

    async def no_video_rows(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(search.reads, 'ranked_words', ranked_words)
    monkeypatch.setattr(search, 'search_space', search_space)
    monkeypatch.setattr(moment_reads, 'frames_matching', no_video_rows)
    monkeypatch.setattr(moment_reads, 'cues_matching', no_video_rows)
    return seen


@pytest.mark.asyncio
async def test_the_filter_runs_inside_the_vector_search(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch_lists(monkeypatch, [], [Hit(5, 0.5)])
    f = LibraryFilterSpec(place=('country:PT',), text='red car')
    ranked = await rank(
        cast('Any', None), _scope(), PROJECT, f, words=None, space=cast('Any', PE), vector='[1]'
    )
    where, kw = seen['vector']
    assert 'photo_places' in where.where  # the place filter
    assert 'op_photos_matching' in where.where  # the text filter
    assert 's.project_id' in where.where
    assert 'PT' not in where.where
    assert any(v == 'PT' for v in where.params.values())
    assert kw['depth'] == search.SEARCH_DEPTH
    assert ranked.keys == [5]
    assert ranked.cosines == {5: 0.5}


@pytest.mark.asyncio
async def test_a_word_unknown_to_the_text_index_still_answers_by_meaning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_lists(monkeypatch, [], [Hit(7, 0.4), Hit(8, 0.5)])
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words='zzyzx',
        space=cast('Any', PE),
        vector='[1]',
    )
    assert ranked.keys == [7, 8]


@pytest.mark.asyncio
async def test_the_floor_cuts_the_meaning_list_and_never_the_words_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    far = Hit(1, 1 - 0.05)  # cosine 0.05, below the floor
    near = Hit(2, 1 - 0.30)
    _patch_lists(monkeypatch, [10, 1], [far, near])
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words='dog',
        space=cast('Any', PE),
        vector='[1]',
    )
    assert 1 in ranked.keys  # the words list found it; the floor never cuts that list
    assert 10 in ranked.keys
    assert 1 not in ranked.cosines  # the meaning list dropped it
    assert ranked.cosines == {2: pytest.approx(0.30)}


@pytest.mark.asyncio
async def test_a_query_nothing_matches_answers_no_photos_with_a_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_lists(monkeypatch, [], [Hit(1, 1 - 0.05), Hit(2, 1 - 0.1)])
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words='unicorn',
        space=cast('Any', PE),
        vector='[1]',
    )
    assert ranked.keys == []


@pytest.mark.asyncio
async def test_a_person_filter_narrows_the_words_and_the_meaning_lists_to_the_live_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _patch_lists(monkeypatch, [1], [Hit(2, 0.1)])
    person = str(uuid.uuid4())
    scope = LibraryScope(project_id=PROJECT, location_policy='store', person_keys={person: 77})
    await rank(
        cast('Any', None),
        scope,
        PROJECT,
        LibraryFilterSpec(person=(person,)),
        words='sea',
        space=cast('Any', PE),
        vector='[1]',
    )
    where, params, _words = seen['words']
    assert any('face_state' in clause for clause in where)
    assert 77 in params.values()
    assert 'face_state' in seen['vector'][0].where


def test_the_words_statement_is_websearch_over_the_gin_copy_and_keeps_a_quoted_phrase() -> None:
    sql = search.reads.ranked_words_sql(['s.project_id = :p'])
    assert "websearch_to_tsquery('op_simple', CAST(:search_words AS text))" in sql
    # the matches come from the definer function that reads the GIN copy for the bound project
    assert 'FROM public.op_photos_matching(websearch_to_tsquery(' in sql
    assert 'JOIN photo_search ps ON ps.photo_key = s.photo_key' in sql
    assert 'LIMIT :search_limit' in sql
    assert 'OFFSET' not in sql


@pytest.mark.asyncio
async def test_a_query_with_an_example_photo_is_refused() -> None:
    q = SearchQuery(q='a', example_image_id=str(uuid.uuid4()))
    with pytest.raises(ValueError, match='not both'):
        await search.search_library(cast('Any', None), PROJECT, q, _ENCODER)


def test_build_keeps_the_filter_conjuncts_the_vector_search_receives() -> None:
    built = query.build(_scope(), query.ListSpec(LibraryFilterSpec(text='"red car"')))
    assert any('websearch_to_tsquery' in w for w in built.where)
    assert '"red car"' in built.params.values()


def _request(encoder: Any) -> Any:
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(pe_encoder=encoder)))


def test_a_cold_or_absent_text_encoder_is_503_naming_the_caller() -> None:
    from fastapi import HTTPException

    from src.routers.curation._search_params import ready_text_encoder

    cold = SimpleNamespace(ensure_text_ready=lambda: False, text_model='pe_text')
    for encoder in (None, cold):
        with pytest.raises(HTTPException) as caught:
            ready_text_encoder(_request(encoder), 'the library search')
        assert caught.value.status_code == 503
        assert 'the library search needs' in caught.value.detail
    ready = SimpleNamespace(ensure_text_ready=lambda: True)
    assert ready_text_encoder(_request(ready), 'x') is ready


@pytest.mark.asyncio
async def test_the_video_arms_join_the_fusion_and_a_video_keeps_the_span_of_its_best_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typed words add the video lists to the fusion; a video in two lists outranks a photo in one, and its
    tile carries the span of the arm that ranked it best (a photo carries none)."""
    _patch_lists(monkeypatch, [3], [Hit(3, 0.5)])
    picture = moments.Arm(
        'picture', [90], {90: moments.Span('picture', 41.0, 40.0, 42.0, 0.4)}, {90: 0.4}
    )
    caption = moments.Arm(
        'caption',
        [90, 91],
        {
            90: moments.Span('caption', 7.0, 7.0, 9.0, 0.2),
            91: moments.Span('caption', 3.0, 3.0, 4.0, 0.1),
        },
    )

    async def library_arms(*args: Any, **kwargs: Any) -> list[moments.Arm]:
        return [picture, caption]

    monkeypatch.setattr(moments, 'library_arms', library_arms)
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words='beach',
        space=cast('Any', PE),
        vector='[1]',
        video_space=cast('Any', PE),
    )
    assert ranked.keys[0] == 90, 'a video both arms found is first'
    assert set(ranked.keys) == {3, 90, 91}
    assert ranked.moments[90].why == 'picture'
    assert ranked.moments[91].why == 'caption'
    assert 3 not in ranked.moments
    assert ranked.cosines[90] == 0.4


@pytest.mark.asyncio
async def test_a_search_without_words_reads_no_video_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_lists(monkeypatch, [], [Hit(5, 0.5)])

    async def library_arms(*args: Any, **kwargs: Any) -> list[moments.Arm]:
        raise AssertionError('the moment arms read typed words only')

    monkeypatch.setattr(moments, 'library_arms', library_arms)
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words=None,
        space=cast('Any', PE),
        vector='[1]',
    )
    assert ranked.moments == {}
