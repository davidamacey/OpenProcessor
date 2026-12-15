"""The objects of a video (lane L-VOB, chapter 14): the page's classes with their spans, the Objects filter
that lists videos beside photos, the facet that counts a video once per class.

The offline groups run anywhere; the groups marked ``db`` need PostgreSQL and run at the stage 2 wave.
A class is a name (the registry's spelling), never an index.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _video_fakes import IMAGE_ID, World, install

from src.db.repos.video_object_reads import ObjectTrack
from src.domain import video_words
from src.domain.library_filter import LibraryFilterSpec
from src.domain.video_analysis import SAMPLE_EVERY_S
from src.schemas.curation.library_video import VideoDetail
from src.schemas.curation.library_video_analysis import MAX_OBJECTS_PER_VIDEO, MAX_SPANS_PER_VIDEO
from src.services.library.video import moments
from src.services.library.video.detail import read_video_detail
from src.services.library.video.objects import objects_of
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()


def _track(
    no: int, name: str, start: float, end: float, step: float = SAMPLE_EVERY_S
) -> ObjectTrack:
    return ObjectTrack(501, no, name, start, end, start, 0.9, step)


# --- the words and the field -------------------------------------------------------------------------


def test_the_object_words_say_the_class_and_how_often() -> None:
    assert video_words.object_words('dog', 3) == 'A dog, seen 3 times.'
    assert video_words.object_words('dog', 1) == 'A dog, seen once.'
    assert video_words.object_words('owl', 2) == 'An owl, seen 2 times.'
    assert video_words.span_words(12.0, 20.4) == '0:12 to 0:20'


def test_the_classes_are_most_seen_first_then_by_name_and_the_spans_in_time_order() -> None:
    found = objects_of(
        [
            _track(1, 'car', 5.0, 9.0),
            _track(2, 'dog', 8.0, 12.0),
            _track(3, 'dog', 1.0, 4.0),
            _track(4, 'bike', 0.0, 2.0),
        ]
    )
    assert [o.class_name for o in found] == ['dog', 'bike', 'car']
    assert found[0].words == 'A dog, seen 2 times.'
    assert [(s.start_s, s.end_s, s.words) for s in found[0].spans] == [
        (1.0, 4.0, '0:01 to 0:04'),
        (8.0, 12.0, '0:08 to 0:12'),
    ]


def test_a_track_seen_in_one_frame_still_serves_a_span_that_ends_after_it_starts() -> None:
    (only,) = objects_of([_track(1, 'dog', 20.0, 20.0)])
    assert only.spans[0].end_s > only.spans[0].start_s
    assert (only.spans[0].start_s, only.spans[0].end_s) == (20.0, 20.0 + SAMPLE_EVERY_S)


def test_a_track_of_a_video_sampled_every_ten_seconds_is_shown_for_ten_seconds() -> None:
    (only,) = objects_of([_track(1, 'dog', 20.0, 20.0, 10.0)])
    assert (only.spans[0].start_s, only.spans[0].end_s) == (20.0, 30.0)
    (longer,) = objects_of([_track(1, 'dog', 20.0, 24.0, 10.0)])
    assert (longer.spans[0].start_s, longer.spans[0].end_s) == (20.0, 30.0)


def test_the_field_is_bounded_to_fifty_classes_and_two_hundred_spans() -> None:
    many = objects_of([_track(i, f'class{i:03d}', float(i), i + 1.0) for i in range(80)])
    assert len(many) == MAX_OBJECTS_PER_VIDEO
    one = objects_of([_track(i, 'dog', float(i), i + 1.0) for i in range(300)])
    assert len(one[0].spans) == MAX_SPANS_PER_VIDEO
    assert one[0].words == 'A dog, seen 300 times.'


def test_the_objects_hold_names_and_never_an_integer_class() -> None:
    (found,) = objects_of([_track(1, 'dog', 1.0, 2.0)])
    dumped = found.model_dump()
    assert isinstance(dumped['class_name'], str)
    assert set(dumped) == {'class_name', 'words', 'spans'}
    assert not any(isinstance(v, int) and not isinstance(v, bool) for v in dumped.values())


# --- the detail ----------------------------------------------------------------------------------------


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, bound_library: Any) -> World:
    return install(monkeypatch, World())


async def _detail() -> VideoDetail:
    found = await read_video_detail(fake_session(), PROJECT, IMAGE_ID, transcode_on=True)
    assert found is not None
    return found


@pytest.mark.asyncio
async def test_the_detail_serves_the_objects_of_the_video(world: World) -> None:
    world.object_tracks = [_track(1, 'dog', 1.0, 4.0), _track(2, 'dog', 8.0, 12.0)]
    got = await _detail()
    assert [o.class_name for o in got.objects] == ['dog']
    assert got.objects[0].words == 'A dog, seen 2 times.'
    VideoDetail.model_validate(got.model_dump())


@pytest.mark.asyncio
async def test_an_unanalysed_video_serves_no_objects_and_its_analysis_words_say_why(
    world: World,
) -> None:
    got = await _detail()
    assert got.objects == []
    assert got.analysis is not None
    assert got.analysis.words == 'Waiting to be analyzed.'


@pytest.mark.asyncio
async def test_a_video_the_view_leaves_out_serves_no_objects_and_reads_no_tracks(
    world: World,
) -> None:
    world.object_tracks = [_track(1, 'dog', 1.0, 4.0)]
    world.in_view = False
    assert (await _detail()).objects == []
    assert 'objects' not in world.calls


# --- the Objects filter and the facet, against a database (pending the wave run) --------------------------

db = pytest.mark.db


@pytest.fixture(params=['pe', 'mobileclip'])
def objects_world(
    request: pytest.FixtureRequest, pg: Any, bound_async_engine: Any, monkeypatch: Any
) -> Any:
    """The library of videos under each core encoder: objects read no vector, so every result below must be
    the same under both."""
    from _video_object_world import object_world

    from src.config.settings import TritonModelConfig

    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', request.param)
    return object_world(pg, f'vobj-{request.param}')


@db
def test_a_video_with_a_dog_track_is_listed_by_the_objects_filter(objects_world: Any) -> None:
    from _video_object_world import listed

    w = objects_world
    got = asyncio.run(listed(w, LibraryFilterSpec(class_name=('dog',), media_kind='video')))
    assert set(got) == {w.videos[0], w.videos[1]}, 'video 1 holds Canine, merged into dog'
    assert w.videos[2] not in got


@db
def test_a_class_merged_into_dog_lists_the_video_and_a_name_the_registry_lacks_lists_nothing(
    objects_world: Any,
) -> None:
    from _video_object_world import listed

    w = objects_world
    assert w.videos[1] in asyncio.run(listed(w, LibraryFilterSpec(class_name=('dog',))))
    assert asyncio.run(listed(w, LibraryFilterSpec(class_name=('unicorn',)))) == []


@db
def test_every_class_named_is_needed_by_the_video(
    objects_world: Any,
) -> None:
    from _video_object_world import listed

    w = objects_world
    assert asyncio.run(listed(w, LibraryFilterSpec(class_name=('dog', 'car')))) == [w.videos[0]]


@db
def test_another_projects_dog_is_never_listed(objects_world: Any) -> None:
    from _video_object_world import listed

    w = objects_world
    assert w.media.other_photo_key not in asyncio.run(
        listed(w, LibraryFilterSpec(class_name=('dog',)))
    )


@db
def test_the_class_facet_counts_a_video_once_per_class_by_the_name_of_its_root(
    objects_world: Any,
) -> None:
    from sqlalchemy import text

    from src.db.queries.library_filter import facet_sql
    from src.db.session import async_session_factory, project_tx

    w = objects_world

    async def counts() -> dict[str, int]:
        async with async_session_factory()() as session, project_tx(session, w.project):
            rows = await session.execute(
                text(facet_sql('class_name', ['s.media_kind = :kind'], limit_param='lim')),
                {'kind': 'video', 'lim': 20},
            )
            return {r.value: r.n for r in rows}

    got = asyncio.run(counts())
    # video 0: three dog tracks and a car; video 1: Canine (root dog); video 2: two car tracks
    assert got == {'dog': 2, 'car': 2}


@db
def test_the_class_chip_and_the_typed_name_give_the_same_object_moments_under_both_encoders(
    objects_world: Any,
) -> None:
    from src.db.session import async_session_factory, project_tx
    from src.services.library import query

    w = objects_world

    async def read(typed: str | None) -> tuple[tuple[str, ...], dict[int, moments.Span]]:
        async with async_session_factory()() as session, project_tx(session, w.project):
            chip = typed is None
            scope = await query.library_scope(
                session, w.project, class_names=('dog',) if chip else ()
            )
            names = await moments.object_names(
                session, w.project, scope, ['dog'] if chip else [], typed
            )
            return names, await moments.object_spans(session, w.project, w.videos, names)

    chip = asyncio.run(read(None))
    assert chip[0] == ('Canine', 'dog'), (
        'the merged class is part of the family, by its registry name'
    )
    assert asyncio.run(read('Dog')) == chip
    assert chip[1] == {
        w.videos[0]: moments.Span('object', 1.0, 1.0, 4.0, 0.9),
        w.videos[1]: moments.Span('object', 2.0, 2.0, 6.0, 0.9),
    }, 'a car-only video and the neighbor project dog have no moment'
    assert asyncio.run(read('unicorn')) == ((), {})
