"""The moment of a video on a list that is not a search: a class or a person the list asks for, a smart album's
rule that names them, and a memory's highlight (chapter 14, the owner's request of 6 December: a list that holds
a video because something is in it opens the video at that second, as the search does).

The reads are fakes; the statements and their plans are read against a database by
``tests/db/test_video_plans.py`` at the wave run.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import video_highlight_reads, video_people_reads as people_reads
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import positive_values
from src.domain.video_analysis import SAMPLE_EVERY_S
from src.schemas.curation.library_organise import PhotoTile, sample
from src.services.library.video import list_moments, moments
from src.services.library.video.moments import Span


PROJECT = uuid.uuid4()
SESSION: Any = None
ANA = '5d0b8a0e-1c0e-4f7e-8d3a-0a4c9a2b7e11'


def _rule(*conditions: dict[str, Any], match: str = 'all') -> dict[str, Any]:
    return {'match': match, 'rules': list(conditions)}


def _is(field: str, op: str, *value: str) -> dict[str, Any]:
    return {'field': field, 'op': op, 'value': list(value)}


def test_a_rule_asks_for_the_values_it_keeps_never_the_ones_it_leaves_out() -> None:
    rule = _rule(
        _is('class_name', 'contains_any', 'dog'),
        {
            'group': _rule(
                _is('class_name', 'contains_none', 'cat'), _is('person', 'contains_all', ANA)
            )
        },
        _is('class_name', 'contains_all', 'car'),
    )
    assert positive_values(rule, 'class_name') == ['dog', 'car']
    assert positive_values(rule, 'person') == [ANA]


def _scope(**keys: Any) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy='store', **keys)


def _tile(image_id: str, kind: str) -> PhotoTile:
    return PhotoTile.model_validate({**sample(PhotoTile), 'image_id': image_id, 'media_kind': kind})


def _track(
    key: int, t_s: float, start_s: float = 1.0, end_s: float = 3.0, quality: float = 0.5
) -> Any:
    return people_reads.PersonTrack(key, start_s, end_s, t_s, quality, 2.0)


@pytest.mark.asyncio
async def test_a_class_the_list_asks_for_opens_a_video_at_its_best_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def object_spans(session: Any, project: Any, keys: Any, names: Any) -> dict[int, Span]:
        asked.append((list(keys), list(names)))
        return {7: Span('object', 4.0, 3.0, 6.0, 0.9)}

    monkeypatch.setattr(moments, 'object_spans', object_spans)
    scope = _scope(class_family_names={'dog': ('dog', 'puppy')})
    found = await list_moments.spans_for(
        SESSION, scope, PROJECT, LibraryFilterSpec(class_name=('dog',)), [7, 8]
    )
    assert found == {7: Span('object', 4.0, 3.0, 6.0, 0.9)}
    assert asked == [([7, 8], ['dog', 'puppy'])], 'one read for the page, the families of the class'


@pytest.mark.asyncio
async def test_a_smart_album_opens_a_video_at_what_its_rule_keeps_not_at_what_it_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def object_spans(session: Any, project: Any, keys: Any, names: Any) -> dict[int, Span]:
        asked.append(sorted(names))
        return {}

    monkeypatch.setattr(moments, 'object_spans', object_spans)
    rule = _rule(
        _is('class_name', 'contains_any', 'dog'), _is('class_name', 'contains_none', 'cat')
    )
    scope = _scope(
        smart_album_rules={'album-1': rule},
        class_family_names={'dog': ('dog',), 'cat': ('cat',)},
    )
    await list_moments.spans_for(
        SESSION, scope, PROJECT, LibraryFilterSpec(smart_album='album-1'), [7]
    )
    assert asked == [['dog']]


@pytest.mark.asyncio
async def test_a_person_opens_a_video_at_the_frame_of_their_best_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    async def person_tracks(
        session: Any, project: Any, keys: Any, persons: Any, *, cap: int
    ) -> list[Any]:
        seen.append((list(keys), list(persons)))
        return [
            _track(7, t_s=12.0, start_s=10.0, end_s=14.0, quality=0.4),
            _track(7, t_s=31.0, start_s=30.0, end_s=33.0, quality=0.9),
            _track(7, t_s=50.0, start_s=49.0, end_s=52.0, quality=0.9),
        ]

    monkeypatch.setattr(people_reads, 'person_tracks_in', person_tracks)
    scope = _scope(person_keys={ANA: 41})
    found = await list_moments.spans_for(
        SESSION, scope, PROJECT, LibraryFilterSpec(person=(ANA,)), [7]
    )
    assert seen == [([7], [41])]
    assert found == {7: Span('person', 31.0, 30.0, 33.0, 0.9)}, (
        'the sharpest face, the earliest on a tie, opened at the frame it was found in'
    )
    assert moments.wire(found[7], 'abc').why == 'person'


@pytest.mark.asyncio
async def test_a_person_the_library_no_longer_holds_asks_for_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(*args: Any, **kwargs: Any) -> list[Any]:
        raise AssertionError('no person to read')

    monkeypatch.setattr(people_reads, 'person_tracks_in', boom)
    scope = _scope(person_keys={ANA: None})
    assert (
        await list_moments.spans_for(SESSION, scope, PROJECT, LibraryFilterSpec(person=(ANA,)), [7])
        == {}
    )


@pytest.mark.asyncio
async def test_a_list_that_asks_for_nothing_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('nothing is asked')

    monkeypatch.setattr(moments, 'object_spans', boom)
    monkeypatch.setattr(people_reads, 'person_tracks_in', boom)
    assert await list_moments.spans_for(SESSION, _scope(), PROJECT, LibraryFilterSpec(), [7]) == {}
    assert (
        await list_moments.spans_for(
            SESSION, _scope(), PROJECT, LibraryFilterSpec(class_name=('dog',)), []
        )
        == {}
    )


@pytest.mark.asyncio
async def test_a_video_the_class_placed_is_not_read_again_for_the_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def object_spans(session: Any, project: Any, keys: Any, names: Any) -> dict[int, Span]:
        return {7: Span('object', 4.0, 3.0, 6.0, 0.9)}

    seen: list[Any] = []

    async def person_tracks(
        session: Any, project: Any, keys: Any, persons: Any, *, cap: int
    ) -> list[Any]:
        seen.append(list(keys))
        return []

    monkeypatch.setattr(moments, 'object_spans', object_spans)
    monkeypatch.setattr(people_reads, 'person_tracks_in', person_tracks)
    scope = _scope(class_family_names={'dog': ('dog',)}, person_keys={ANA: 41})
    f = LibraryFilterSpec(class_name=('dog',), person=(ANA,))
    found = await list_moments.spans_for(SESSION, scope, PROJECT, f, [7, 8])
    assert seen == [[8]]
    assert set(found) == {7}


@pytest.mark.asyncio
async def test_a_memory_opens_a_video_at_the_start_of_its_highlight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def spans_of(session: Any, project: Any, keys: Any) -> dict[int, Any]:
        assert list(keys) == [7, 9]
        return {7: video_highlight_reads.HighlightSpan(7, 71.0, 79.0, 0.82, ('face',))}

    monkeypatch.setattr(video_highlight_reads, 'spans_of', spans_of)
    found = await list_moments.highlights(SESSION, PROJECT, [7, 9])
    assert found == {7: Span('highlight', 71.0, 71.0, 79.0, 0.82)}
    shown = moments.wire(found[7], 'abc')
    assert (shown.t_s, shown.time_words, shown.why_words) == (
        71.0,
        '1:11',
        'The best part of the video.',
    )


def test_the_moment_is_laid_on_the_video_tiles_of_a_page_only() -> None:
    tiles = [(7, _tile('a' * 32, 'video')), (8, _tile('b' * 32, 'photo'))]
    shown = list_moments.attach(tiles, {7: Span('object', 4.0, 3.0, 3.0 + SAMPLE_EVERY_S, 0.9)})
    assert [t.image_id for t in shown] == ['a' * 32, 'b' * 32]
    assert shown[0].moment is not None
    assert shown[0].moment.frame is None, 'a video with no storyboard shows its poster'
    assert shown[1].moment is None


@pytest.mark.asyncio
async def test_a_person_of_a_ten_second_video_is_shown_for_ten_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def person_tracks(*args: Any, **kwargs: Any) -> list[Any]:
        return [people_reads.PersonTrack(7, 30.0, 30.0, 30.0, 0.5, 10.0)]

    monkeypatch.setattr(people_reads, 'person_tracks_in', person_tracks)
    found = await list_moments.person_spans(SESSION, PROJECT, [7], [41])
    assert (found[7].start_s, found[7].end_s) == (30.0, 40.0)


def _route(path: str) -> Any:
    from _route_helpers import api_routes

    from src.main import app

    return next(r for r in api_routes(app) if r.path.endswith(path) and 'GET' in r.methods)


@pytest.mark.parametrize(
    'path',
    [
        '/library/timeline/photos',
        '/library/smart_albums/{smart_album_id}/photos',
        '/library/people/{person_id}/photos',
    ],
)
def test_the_lists_that_find_a_video_by_what_is_in_it_answer_the_moment_shape(path: str) -> None:
    from src.schemas.curation.library_moment import MomentPhotos

    assert _route(path).response_model is MomentPhotos


def test_a_memory_photo_carries_the_same_moment_as_a_search_hit() -> None:
    from src.schemas.curation.library_create import MemoryPhoto
    from src.schemas.curation.library_moment import MomentTile
    from src.schemas.curation.library_search import SearchTile

    assert issubclass(MemoryPhoto, MomentTile)
    assert issubclass(SearchTile, MomentTile)
    assert MemoryPhoto.model_fields['moment'] is not None
