"""The library search: fusion, the floor, the filter inside the vector search, the words list."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import video_moment_reads as moment_reads, video_object_reads as object_reads
from src.db.repos.vector_search import Hit
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_search import SearchQuery
from src.services.library import query, search
from src.services.library.search import above_floor, fuse_ranked, rank
from src.services.library.video import moments, objects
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

    async def ranked_words(
        session: Any, where: Any, params: Any, text: str, *, limit: int, plates: bool
    ) -> Any:
        seen['words'] = (tuple(where), dict(params), text)
        seen['plates'] = plates
        return words

    async def search_space(
        session: Any, project: Any, space: Any, vector: str, where: Any, **kw: Any
    ) -> SpaceHits:
        seen['vector'] = (where, kw)
        return SpaceHits(hits, None, 0)

    async def no_video_rows(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    no_plates = no_video_rows
    monkeypatch.setattr(search.reads, 'ranked_words', ranked_words)
    monkeypatch.setattr(search.plate_text_filter, 'typed_text_keys', no_plates)
    monkeypatch.setattr(search, 'search_space', search_space)

    async def no_class(*args: Any, **kwargs: Any) -> tuple[str, ...]:
        return ()

    monkeypatch.setattr(moment_reads, 'frames_matching', no_video_rows)
    monkeypatch.setattr(moment_reads, 'cues_matching', no_video_rows)
    monkeypatch.setattr(object_reads, 'family_names_of', no_class)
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


@pytest.mark.asyncio
@pytest.mark.parametrize('searchable', [False, True])
async def test_the_words_read_is_told_whether_plate_text_may_match(
    monkeypatch: pytest.MonkeyPatch, searchable: bool
) -> None:
    seen = _patch_lists(monkeypatch, [], [])
    scope = LibraryScope(
        project_id=PROJECT, location_policy='store', plate_text_searchable=searchable
    )
    await rank(
        cast('Any', None),
        scope,
        PROJECT,
        LibraryFilterSpec(),
        words='abc',
        space=cast('Any', PE),
        vector=None,
    )
    assert seen['plates'] is searchable


def test_a_scope_that_did_not_read_the_mode_hides_plate_text() -> None:
    assert LibraryScope().plate_text_searchable is False


def test_the_words_statement_ranks_over_the_document_the_mode_leaves_visible() -> None:
    sql = search.reads.ranked_words_sql(['s.project_id = :p'])
    assert 'CAST(:search_plates AS boolean)) AS m(photo_key)' in sql
    assert 'public.op_search_doc(ps.doc, CAST(:search_plates AS boolean))' in sql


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
    assert ranked.moments[90].why == 'caption', (
        'the words are said there, the picture only resembles them'
    )
    assert ranked.moments[90].t_s == 7.0
    assert ranked.moments[91].why == 'caption'
    assert 3 not in ranked.moments
    assert ranked.cosines[90] == 0.4


@pytest.mark.asyncio
async def test_a_word_in_a_caption_outranks_videos_the_meaning_lists_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ch14 gate typed a word spoken in one video ("barley") and the video came 27th: a video the words, the
    meaning and the picture lists all lead adds three reciprocal ranks, a video only the caption arm holds adds
    one, so every video with some picture near the word came first. A word read exactly in a caption (or in a
    frame) is direct evidence and weighs :data:`moments.EXACT_WORD_WEIGHT` ranks."""
    _patch_lists(monkeypatch, [10, 11], [Hit(10, 0.6), Hit(11, 0.5)])
    picture = moments.Arm(
        'picture',
        [10, 11],
        {k: moments.Span('picture', 1.0, 0.0, 2.0, 0.4) for k in (10, 11)},
        {10: 0.4, 11: 0.3},
    )
    caption = moments.Arm(
        'caption',
        [99],
        {99: moments.Span('caption', 6.0, 6.0, 8.0, 0.3)},
        weight=moments.EXACT_WORD_WEIGHT,
    )

    async def library_arms(*args: Any, **kwargs: Any) -> list[moments.Arm]:
        return [picture, caption]

    monkeypatch.setattr(moments, 'library_arms', library_arms)
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words='barley',
        space=cast('Any', PE),
        vector='[1]',
        video_space=cast('Any', PE),
    )
    assert ranked.keys[0] == 99


@pytest.mark.asyncio
async def test_a_typed_class_name_ranks_the_videos_the_class_is_seen_in_and_opens_them_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ch14 objects row: "dog" listed the videos the pictures and the meaning lists led (a husky for
    "horse", a dark frame for "cup") and opened each at a picture. The object arm holds the videos with a dog
    track, weighs as an exact arm and gives each its dog moment."""
    _patch_lists(monkeypatch, [], [Hit(10, 0.6), Hit(11, 0.5)])
    picture = moments.Arm(
        'picture',
        [10, 11, 50],
        {k: moments.Span('picture', 1.0, 0.0, 2.0, 0.4) for k in (10, 11, 50)},
        {10: 0.4, 11: 0.3, 50: 0.2},
    )
    found = moments.Arm(
        'object',
        [50, 51],
        {
            50: moments.Span('object', 33.0, 30.0, 40.0, 0.9),
            51: moments.Span('object', 4.0, 4.0, 6.0, 0.7),
        },
        weight=moments.EXACT_WORD_WEIGHT,
    )

    async def library_arms(*args: Any, **kwargs: Any) -> list[moments.Arm]:
        return [found, picture]

    monkeypatch.setattr(moments, 'library_arms', library_arms)
    ranked = await rank(
        cast('Any', None),
        _scope(),
        PROJECT,
        LibraryFilterSpec(),
        words='dog',
        space=cast('Any', PE),
        vector='[1]',
        video_space=cast('Any', PE),
    )
    assert ranked.keys[:2] == [50, 51], 'the videos the dog is seen in come first'
    assert (ranked.moments[50].why, ranked.moments[50].t_s) == ('object', 33.0)
    assert ranked.moments[10].why == 'picture'


def test_a_weight_scales_what_a_list_adds_to_a_key() -> None:
    assert fuse_ranked([[1], [2]], weights=[1.0, 3.0]) == [2, 1]
    assert fuse_ranked([[1, 2], [2]], weights=[1.0, 1.0]) == [2, 1]
    assert fuse_ranked([[1, 2], [2]], weights=[1.0, 0.01]) == [1, 2]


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


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def _stub_a_page(monkeypatch: pytest.MonkeyPatch, keys: list[int]) -> None:
    """The page of ``keys`` as tiles under a scope that knows ``dog``; the tracks of video 7 hold a dog."""
    from src.schemas.curation.library_organise import PhotoTile, sample

    async def scope_for(*_a: Any) -> LibraryScope:
        return LibraryScope(
            project_id=PROJECT,
            location_policy='store',
            class_families={'dog': (1, 2), 'cat': (3,)},
            class_family_names={'dog': ('dog', 'puppy'), 'cat': ('cat',)},
        )

    async def keyed_tiles_for(_s: Any, _scope: Any, found: list[int]) -> Any:
        return [(k, PhotoTile(**sample(PhotoTile))) for k in found]

    async def spans_of_classes(
        _s: Any, _p: Any, found: list[int], names: list[str]
    ) -> list[object_reads.ObjectTrack]:
        assert sorted(names) == ['dog', 'puppy']
        return [
            object_reads.ObjectTrack(7, 1, 'dog', 3.0, 5.0, 4.0, 0.5, 2.0),
            object_reads.ObjectTrack(7, 2, 'puppy', 20.0, 22.0, 21.0, 0.8, 2.0),
        ]

    async def family_names_of(_s: Any, _p: Any, words: str) -> tuple[str, ...]:
        return ('dog', 'puppy') if words == 'dog' else ()

    async def page_keys(*_a: Any, **_k: Any) -> Any:
        return query.Page(keys, None)

    async def count(*_a: Any) -> Any:
        from src.domain.list_totals import Total

        return Total.exact(len(keys))

    async def collections(*_a: Any) -> list:
        return []

    monkeypatch.setattr(search, 'project_tx', lambda *a, **k: _Tx())
    monkeypatch.setattr(search.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(search, 'keyed_tiles_for', keyed_tiles_for)
    monkeypatch.setattr(objects, 'spans_of_classes', spans_of_classes)
    monkeypatch.setattr(object_reads, 'family_names_of', family_names_of)
    monkeypatch.setattr(query, 'page_keys', page_keys)
    monkeypatch.setattr(query, 'count', count)
    monkeypatch.setattr(search, 'collections_found', collections)


def _class_evidence(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    """Photo 5 holds a dog item at 0.6; video 7 a puppy track at 0.8 (and a dog one at 0.5), video 9 a doubtful
    dog glimpse at 0.3."""

    async def best_items(
        _s: Any, _p: Any, ids: list[int], where: Any, params: Any, *, cap: int
    ) -> tuple[list[tuple[int, float]], bool]:
        seen['ids'] = list(ids)
        seen['items_where'] = list(where)
        return [(5, 0.6)], False

    async def best_tracks(
        _s: Any, _p: Any, names: Any, where: Any, params: Any, *, cap: int
    ) -> tuple[list[object_reads.ObjectTrack], bool]:
        seen['names'] = list(names)
        seen['tracks_where'] = list(where)
        return [
            object_reads.ObjectTrack(7, 2, 'puppy', 20.0, 22.0, 21.0, 0.8, 2.0),
            object_reads.ObjectTrack(9, 1, 'dog', 1.0, 2.0, 1.5, 0.3, 2.0),
        ], False

    async def storyboards(*_a: Any) -> dict:
        return {}

    monkeypatch.setattr(search.reads, 'best_items', best_items)
    monkeypatch.setattr(object_reads, 'best_tracks', best_tracks)
    monkeypatch.setattr(moments, 'storyboards', storyboards)


@pytest.mark.asyncio
async def test_a_class_chip_alone_lists_the_class_strongest_first_and_each_video_at_its_best_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ch14 objects row picked the class "dog" with ``media_kind=video``: the list came newest first, so a
    video with one doubtful dog frame stood beside a video full of dogs (precision at 10 was 0.42). The class's
    own list ranks by the best evidence of the class, the detector's confidence pooled by the maximum."""
    _stub_a_page(monkeypatch, [7, 5])
    seen: dict[str, Any] = {}
    _class_evidence(monkeypatch, seen)
    got = await search.search_library(
        cast('Any', None), PROJECT, SearchQuery(class_name=['dog']), _ENCODER
    )
    assert len(got.photos) == 3
    video, photo, glimpse = got.photos
    assert video.moment is not None
    assert (video.moment.why, video.moment.t_s) == ('object', 21.0), 'the best track of the family'
    assert photo.moment is None
    assert glimpse.moment is not None
    assert glimpse.moment.t_s == 1.5
    assert (seen['ids'], seen['names']) == ([1, 2], ['dog', 'puppy'])
    assert seen['items_where'] == seen['tracks_where'], 'both halves keep what the filter keeps'
    assert any('video_object_tracks' in w for w in seen['tracks_where']), (
        'the class chip is a filter'
    )
    assert (got.total, got.total_capped) == (3, False)


@pytest.mark.asyncio
async def test_the_viewer_steps_through_a_class_chips_list_in_its_ranked_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.schemas.curation.library_organise import NeighboursQuery

    _stub_a_page(monkeypatch, [7, 5])
    _class_evidence(monkeypatch, {})
    stepped: dict[str, Any] = {}

    async def own_key(*_a: Any) -> int:
        return 5

    async def pinned(_s: Any, keys: list[int]) -> dict:
        return {}

    async def timeline_neighbours(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('a class chip steps through its ranked list, not the timeline')

    def answer(before: list[int], after: list[int], *_a: Any) -> Any:
        stepped.update(before=before, after=after)
        return None

    monkeypatch.setattr(search.timeline, 'photo_key', own_key)
    monkeypatch.setattr(search.timeline, 'neighbours', timeline_neighbours)
    monkeypatch.setattr(search.timeline, 'neighbours_answer', answer)
    monkeypatch.setattr(search, 'pin_pictures', pinned)
    monkeypatch.setattr(search, 'pin_media_kinds', pinned)
    await search.search_neighbours(
        cast('Any', None),
        PROJECT,
        'abc',
        NeighboursQuery(context='search', class_name=['dog'], reach=5),
        _ENCODER,
    )
    assert stepped == {'before': [7], 'after': [9]}


@pytest.mark.asyncio
async def test_a_typed_class_name_gives_each_video_of_the_ranked_page_its_object_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_a_page(monkeypatch, [7, 5])
    prepared = search._Prepared('dog', cast('Any', PE), None, None)

    async def prepare(*_a: Any, **_k: Any) -> Any:
        return prepared

    async def ranked_in(*_a: Any, **_k: Any) -> Any:
        return search.Ranked([7, 5], {}, bounded=False), 'dog'

    monkeypatch.setattr(search, '_prepare', prepare)
    monkeypatch.setattr(search, '_ranked_in', ranked_in)
    got = await search.search_library(cast('Any', None), PROJECT, SearchQuery(q='dog'), _ENCODER)
    assert [(p.moment.why, p.moment.t_s) if p.moment else None for p in got.photos] == [
        ('object', 21.0),
        None,
    ]


@pytest.mark.asyncio
async def test_a_video_another_arm_placed_keeps_that_moment_and_other_words_read_no_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_a_page(monkeypatch, [7])
    caption = moments.Span('caption', 1.0, 1.0, 2.0, 0.3)
    prepared = search._Prepared('sale', cast('Any', PE), None, None)

    async def prepare(*_a: Any, **_k: Any) -> Any:
        return prepared

    async def ranked_in(*_a: Any, **_k: Any) -> Any:
        return search.Ranked([7], {}, bounded=False, moments={7: caption}), 'sale'

    monkeypatch.setattr(search, '_prepare', prepare)
    monkeypatch.setattr(search, '_ranked_in', ranked_in)
    got = await search.search_library(cast('Any', None), PROJECT, SearchQuery(q='sale'), _ENCODER)
    assert got.photos[0].moment is not None
    assert got.photos[0].moment.why == 'caption'
