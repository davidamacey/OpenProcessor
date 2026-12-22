"""The moment search: spans from consecutive frames, one hit per video, the best span of the arm that ranks a
video best, the filter that keeps hidden and locked videos out, and the moments route's answers.

The reads are fakes; the SQL and its plans are read against a database by ``tests/db/test_video_plans.py``
(V3, V5, V9, V12, V26) at the stage 2 wave.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.config.project_context import project_api_base
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import video_moment_reads as reads, video_object_reads as object_reads
from src.db.repos.vector_search import Hit
from src.domain.embedding_spaces import Target
from src.domain.video_analysis import SAMPLE_EVERY_S
from src.domain.video_words import MOMENT_WHY_WORDS
from src.domain.wire_ids import to_wire
from src.services.library import search
from src.services.library.video import moments, objects, storyboard_files
from src.services.library.video.moments import Arm, Span


if TYPE_CHECKING:
    from collections.abc import Sequence

PROJECT = uuid.uuid4()
SESSION: Any = None
ENCODER: Any = None


class _Space:
    target = Target.VIDEO_FRAME


class _Found:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits


SPACE: Any = _Space()
_NoFilter = moments.FilterSql('TRUE', {})


def _hit(frame_key: int, score: float) -> Hit:
    return Hit(frame_key, 1.0 - score)


def _keep_all(hits: Sequence[Hit], space: Any) -> list[Hit]:
    return list(hits)


def _floor(minimum: float) -> Any:
    return lambda hits, space: [h for h in hits if h.score >= minimum]


def test_a_ten_second_videos_frames_join_ten_seconds_apart_with_spans_of_at_least_ten_seconds() -> (
    None
):
    spans = moments.spans_of_frames([(10.0, 0.3), (20.0, 0.4), (60.0, 0.5)], 'picture', 10.0)
    assert [(s.start_s, s.end_s) for s in spans] == [(10.0, 20.0), (60.0, 70.0)]
    lone = moments.spans_of_frames([(5.0, 0.3)], 'text', 10.0)
    assert [(s.start_s, s.end_s) for s in lone] == [(5.0, 15.0)]


def test_frames_at_40_and_41_seconds_are_one_span_from_40_to_41() -> None:
    spans = moments.spans_of_frames([(41.0, 0.30), (40.0, 0.35)], 'picture', SAMPLE_EVERY_S)
    assert spans == [Span('picture', 40.0, 40.0, 40.0 + SAMPLE_EVERY_S, 0.35)]


def test_frames_further_apart_than_a_missed_sample_are_two_spans_and_a_lone_frame_stands_for_its_sample() -> (
    None
):
    spans = moments.spans_of_frames(
        [(10.0, 0.3), (12.0, 0.4), (60.0, 0.5)], 'picture', SAMPLE_EVERY_S
    )
    assert [(s.start_s, s.end_s) for s in spans] == [(10.0, 12.0), (60.0, 60.0 + SAMPLE_EVERY_S)]
    assert all(s.end_s > s.start_s for s in spans), (
        'the wire refuses a span that does not end after it starts'
    )


def test_a_span_opens_at_its_best_frame() -> None:
    (span,) = moments.spans_of_frames(
        [(40.0, 0.31), (41.0, 0.52), (42.0, 0.40)], 'picture', SAMPLE_EVERY_S
    )
    assert (span.t_s, span.start_s, span.end_s, span.strength) == (41.0, 40.0, 42.0, 0.52)


@pytest.mark.asyncio
async def test_the_picture_arm_gives_one_entry_per_video_with_its_span_and_cosine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def search_space(*args: Any, **kwargs: Any) -> _Found:
        return _Found([_hit(1, 0.40), _hit(2, 0.38), _hit(3, 0.33), _hit(4, 0.31)])

    async def frames_by_key(
        session: Any, project: Any, keys: Sequence[int]
    ) -> dict[int, reads.FrameAt]:
        at = {1: (70, 40.0), 2: (70, 41.0), 3: (80, 5.0), 4: (70, 90.0)}
        return {k: reads.FrameAt(k, *at[k], 2.0) for k in keys}

    monkeypatch.setattr(moments, 'search_space', search_space)
    monkeypatch.setattr(reads, 'frames_by_key', frames_by_key)
    arm = await moments.picture_arm(SESSION, PROJECT, SPACE, '[0.1]', _NoFilter, _keep_all)
    assert arm.keys == [70, 80], 'a video is one entry however many frames match, best video first'
    assert (arm.spans[70].start_s, arm.spans[70].end_s) == (40.0, 40.0 + SAMPLE_EVERY_S)
    assert arm.spans[70].why == 'picture'
    assert arm.cosines == {70: pytest.approx(0.40), 80: pytest.approx(0.33)}


@pytest.mark.asyncio
async def test_a_frame_below_the_floor_of_the_encoder_is_not_a_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def search_space(*args: Any, **kwargs: Any) -> _Found:
        return _Found([_hit(1, 0.40), _hit(2, 0.20)])

    async def frames_by_key(
        session: Any, project: Any, keys: Sequence[int]
    ) -> dict[int, reads.FrameAt]:
        return {k: reads.FrameAt(k, 70 + k, 1.0, 2.0) for k in keys}

    monkeypatch.setattr(moments, 'search_space', search_space)
    monkeypatch.setattr(reads, 'frames_by_key', frames_by_key)
    arm = await moments.picture_arm(SESSION, PROJECT, SPACE, '[0.1]', _NoFilter, _floor(0.28))
    assert arm.keys == [71]


@pytest.mark.asyncio
async def test_the_text_and_caption_arms_carry_their_why(monkeypatch: pytest.MonkeyPatch) -> None:
    async def frames_matching(*args: Any, **kwargs: Any) -> tuple[list[reads.VideoFrames], bool]:
        return [
            reads.VideoFrames(90, (3.0,), 2.0),
            reads.VideoFrames(70, (12.0, 14.0), 2.0),
        ], False

    async def cues_matching(*args: Any, **kwargs: Any) -> tuple[list[reads.CueAt], bool]:
        return [
            reads.CueAt(90, 50.0, 52.0, 0.9, 2.0),
            reads.CueAt(70, 8.0, 9.0, 0.1, 2.0),
        ], False

    monkeypatch.setattr(reads, 'frames_matching', frames_matching)
    monkeypatch.setattr(reads, 'cues_matching', cues_matching)
    text = await moments.text_arm(SESSION, PROJECT, 'sale', ['NOT s.locked'], {})
    caption = await moments.caption_arm(SESSION, PROJECT, 'sale', ['NOT s.locked'], {})
    assert (text.why, text.keys) == ('text', [90, 70])
    assert (text.spans[70].start_s, text.spans[70].end_s) == (12.0, 14.0)
    assert (caption.why, caption.keys) == ('caption', [90, 70])
    assert (caption.spans[90].t_s, caption.spans[90].end_s) == (50.0, 52.0), (
        'the best cue of the video'
    )
    assert (text.weight, caption.weight) == (moments.EXACT_WORD_WEIGHT, moments.EXACT_WORD_WEIGHT)


class _Rows:
    """A session whose one read answers ``rows``; what it was asked is kept."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.params: dict[str, Any] = {}

    async def execute(self, statement: Any, params: dict[str, Any]) -> list[tuple[Any, ...]]:
        self.params = params
        return self.rows


@pytest.mark.asyncio
async def test_a_words_read_that_reached_its_bound_says_so_when_the_filter_leaves_no_video() -> (
    None
):
    read = reads.WORDS_READ_MAX
    frames: Any = _Rows([(None, None, None, read)])
    cues: Any = _Rows([(None, None, None, None, None, read)])
    text = await moments.text_arm(frames, PROJECT, 'sale', ['NOT s.locked'], {})
    caption = await moments.caption_arm(cues, PROJECT, 'sale', ['NOT s.locked'], {})
    assert (text.keys, text.bounded) == ([], True)
    assert (caption.keys, caption.bounded) == ([], True)


@pytest.mark.asyncio
async def test_the_words_arms_read_past_the_videos_they_list_and_judge_the_bound_on_what_was_read() -> (
    None
):
    """One long video's 3,000 frames do not use up the read: the second video is listed and nothing is cut."""
    session: Any = _Rows(
        [(90, [3.0], 2.0, 3001), (70, [float(t) for t in range(0, 6000, 2)], 2.0, 3001)]
    )
    arm = await moments.text_arm(session, PROJECT, 'sale', [], {})
    assert (arm.keys, arm.bounded) == ([90, 70], False)
    assert (arm.spans[70].start_s, arm.spans[70].end_s) == (0.0, 5998.0)
    assert session.params['moment_read_cap'] > 3001 > session.params['moment_cap']


def test_a_video_shows_the_span_of_the_arm_that_ranks_it_best_and_a_tie_goes_to_the_earlier_arm() -> (
    None
):
    picture = Arm(
        'picture',
        [1, 2, 4],
        {
            1: Span('picture', 1, 1, 2, 0.4),
            2: Span('picture', 5, 5, 6, 0.3),
            4: Span('picture', 2, 2, 3, 0.2),
        },
    )
    text = Arm('text', [2, 3, 4], {k: Span('text', 9, 9, 11, 1) for k in (2, 3, 4)})
    caption = Arm(
        'caption', [3, 1], {3: Span('caption', 4, 4, 5, 1), 1: Span('caption', 8, 8, 9, 1)}
    )
    chosen = moments.pick([picture, text, caption])
    assert chosen[1].why == 'caption'  # first in picture, but the words are in a caption
    assert chosen[2].why == 'text'  # second place in picture, first in text
    assert chosen[3].why == 'caption'  # second place in text, first in caption
    assert chosen[4].why == 'text'  # third place in both words arms and the picture: words win
    assert set(chosen) == {1, 2, 3, 4}


def test_the_words_of_a_search_open_where_they_are_read_never_at_the_picture_that_resembles_them() -> (
    None
):
    """A planted sign is read at 20 s; the picture arm ranks the same video first for a frame at 4 s."""
    picture = Arm(
        'picture', [7, 8], {7: Span('picture', 4, 4, 6, 0.9), 8: Span('picture', 1, 1, 2, 0.8)}
    )
    text = Arm('text', [8, 7], {7: Span('text', 20, 20, 22, 1), 8: Span('text', 3, 3, 5, 1)})
    chosen = moments.pick([picture, text])
    assert (chosen[7].why, chosen[7].t_s) == ('text', 20)
    assert (chosen[8].why, chosen[8].t_s) == ('text', 3)


def test_a_video_the_words_did_not_find_keeps_its_picture_span() -> None:
    picture = Arm('picture', [7], {7: Span('picture', 4, 4, 6, 0.9)})
    text = Arm('text', [8], {8: Span('text', 3, 3, 5, 1)})
    assert moments.pick([picture, text])[7].why == 'picture'


def test_a_moment_is_served_with_its_words_and_clock() -> None:
    wire = moments.wire(Span('caption', 61.2, 60.0, 64.0, 0.5), 'abc')
    assert (wire.why, wire.why_words, wire.time_words) == (
        'caption',
        MOMENT_WHY_WORDS['caption'],
        '1:01',
    )


def test_a_moment_serves_the_storyboard_tile_of_its_second() -> None:
    grid = storyboard_files.Layout(2.0, 160, 90, 123)
    wire = moments.wire(moments.framed(Span('text', 61.2, 60.0, 64.0, 1.0), grid), 'abc')
    assert wire.frame is not None
    assert wire.frame.sheet_url == f'{project_api_base()}/library/videos/abc/storyboard/0.jpg'
    # tile 30 of sheet 0: column 0 of row 3
    assert (wire.frame.x, wire.frame.y, wire.frame.w, wire.frame.h) == (0, 270, 160, 90)
    assert (wire.frame.sheet_w, wire.frame.sheet_h) == (1600, 900)


def test_a_moment_of_a_video_with_no_storyboard_carries_no_tile() -> None:
    span = Span('text', 61.2, 60.0, 64.0, 1.0)
    assert moments.framed(span, None) is span
    assert moments.wire(span, 'abc').frame is None


@pytest.mark.asyncio
async def test_a_page_of_spans_is_framed_by_one_read_of_the_recorded_storyboards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def stored(_session: Any, _project: Any, keys: Any) -> dict[int, Any]:
        asked.append(list(keys))
        return {
            7: {
                'interval_s': 2.0,
                'tile_w': 160,
                'tile_h': 90,
                'tiles': 123,
                'sheets': ['a', 'b'],
            }
        }

    monkeypatch.setattr(moments.library_video_reads, 'storyboards_by_photo_keys', stored)
    spans = {7: Span('text', 205.0, 204.0, 206.0, 1.0), 8: Span('text', 5.0, 4.0, 6.0, 1.0)}
    framed = await moments.framed_by_key(SESSION, uuid.uuid4(), spans)
    assert asked == [[7, 8]]
    assert framed[7].tile == storyboard_files.Tile(1, 320, 0, 160, 90, 1600, 900)
    assert framed[8].tile is None


@pytest.mark.asyncio
async def test_the_library_arms_keep_only_the_videos_the_filter_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def picture_arm(
        session: Any, project: Any, space: Any, vector: str, where: Any, floor: Any
    ) -> Arm:
        seen['picture'] = where
        return Arm('picture')

    async def frames_matching(
        session: Any, project: Any, words: str, where: Any, params: Any, *, cap: int
    ) -> tuple[list, bool]:
        seen['text'] = where
        return [], False

    async def cues_matching(
        session: Any, project: Any, words: str, where: Any, params: Any, *, cap: int
    ) -> tuple[list, bool]:
        seen['caption'] = where
        return [], False

    monkeypatch.setattr(moments, 'picture_arm', picture_arm)
    monkeypatch.setattr(reads, 'frames_matching', frames_matching)
    monkeypatch.setattr(reads, 'cues_matching', cues_matching)
    monkeypatch.setattr(object_reads, 'family_names_of', _no_class)
    rules = ['NOT s.locked', 's.trashed_at IS NULL']
    arms = await moments.library_arms(
        SESSION,
        PROJECT,
        'beach',
        vector='[0.1]',
        space=SPACE,
        where=rules,
        params={'xv_1': 3},
        floor=_keep_all,
    )
    assert [a.why for a in arms] == ['picture', 'text', 'caption']
    assert seen['text'] == seen['caption'] == rules
    probe = seen['picture'].where
    assert probe.startswith(
        'EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = ps.photo_key AND '
    )
    assert 'NOT s.locked' in probe
    assert seen['picture'].params == {'xv_1': 3}


@pytest.mark.asyncio
async def test_a_library_without_a_video_frame_space_has_no_picture_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reads, 'frames_matching', _no_words)
    monkeypatch.setattr(reads, 'cues_matching', _no_words)
    monkeypatch.setattr(object_reads, 'family_names_of', _no_class)
    arms = await moments.library_arms(
        SESSION,
        PROJECT,
        'beach',
        vector='[0.1]',
        space=None,
        where=[],
        params={},
        floor=_keep_all,
    )
    assert [a.why for a in arms] == ['text', 'caption']


def test_the_filter_probe_and_the_statements_read_the_video_by_its_key_under_the_filter() -> None:
    where = ['NOT s.locked']
    assert (
        reads.keeps('f.photo_key', where)
        == 'EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = f.photo_key AND NOT s.locked)'
    )
    frames, cues = reads.frames_matching_sql(where), reads.cues_matching_sql(where)
    assert 'public.op_video_frames_matching(' in frames
    assert 's.photo_key = per_video.photo_key AND NOT s.locked' in frames
    assert 'public.op_video_cues_matching(' in cues
    assert 's.photo_key = b.photo_key AND NOT s.locked' in cues
    assert all(':moment_words' in sql and 'OFFSET' not in sql for sql in (frames, cues))


def test_a_caption_cue_with_no_length_is_served_as_a_span_of_one_sample() -> None:
    arm = moments._arm_of_cues([reads.CueAt(70, 30.0, 30.0, 0.5, 2.0)], bounded=False)
    span = arm.spans[70]
    assert (span.t_s, span.start_s, span.end_s) == (30.0, 30.0, 30.0 + SAMPLE_EVERY_S)
    assert moments.wire(span, 'abc').end_s > moments.wire(span, 'abc').start_s


@pytest.mark.asyncio
async def test_the_moments_of_a_video_are_picture_then_text_then_caption_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def search_space(*args: Any, **kwargs: Any) -> _Found:
        return _Found([_hit(1, 0.4), _hit(2, 0.35)])

    async def frames_by_key(
        session: Any, project: Any, keys: Sequence[int]
    ) -> dict[int, reads.FrameAt]:
        return {1: reads.FrameAt(1, 70, 40.0, 2.0), 2: reads.FrameAt(2, 70, 41.0, 2.0)}

    async def frames_with_words(
        session: Any, project: Any, photo: int, words: str, *, cap: int
    ) -> list:
        return [reads.FrameAt(5, photo, 10.0, 2.0)]

    async def cues_with_words(
        session: Any, project: Any, photo: int, words: str, *, cap: int
    ) -> list:
        return [reads.CueAt(photo, 20.0, 23.0, 0.1, 2.0), reads.CueAt(photo, 30.0, 33.0, 0.7, 2.0)]

    monkeypatch.setattr(moments, 'search_space', search_space)
    monkeypatch.setattr(reads, 'frames_by_key', frames_by_key)
    monkeypatch.setattr(reads, 'frames_with_words', frames_with_words)
    monkeypatch.setattr(reads, 'cues_with_words', cues_with_words)
    found = await moments.moments_in_video(
        SESSION,
        PROJECT,
        70,
        'beach',
        vector='[0.1]',
        space=SPACE,
        floor=_keep_all,
    )
    assert [(s.why, s.start_s) for s in found] == [
        ('picture', 40.0),
        ('text', 10.0),
        ('caption', 30.0),
        ('caption', 20.0),
    ]


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def _wire_the_route_service(
    monkeypatch: pytest.MonkeyPatch, *, video: dict | None, shown: list[int]
) -> None:
    class _Prepared:
        vector = None
        video_space = None
        note = None

    async def prepare(*args: Any, **kwargs: Any) -> _Prepared:
        return _Prepared()

    async def video_by_image_id(session: Any, project: Any, image_id: Any) -> dict | None:
        return video

    async def visible(session: Any, project: Any, keys: Sequence[int]) -> list[int]:
        return [k for k in keys if k in shown]

    async def frames_with_words(
        session: Any, project: Any, photo: int, words: str, *, cap: int
    ) -> list:
        return [reads.FrameAt(5, photo, 10.0, 2.0)]

    async def none(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr(search, '_prepare', prepare)
    monkeypatch.setattr(search, 'project_tx', lambda *a, **k: _Tx())
    monkeypatch.setattr(search.library_video_reads, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(search, 'visible_photo_keys', visible)

    async def no_family(*args: Any, **kwargs: Any) -> tuple[str, ...]:
        return ()

    monkeypatch.setattr(reads, 'frames_with_words', frames_with_words)
    monkeypatch.setattr(reads, 'cues_with_words', none)
    monkeypatch.setattr(object_reads, 'family_names_of', no_family)


@pytest.mark.asyncio
async def test_the_moments_route_service_answers_the_spans_of_a_visible_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire_the_route_service(monkeypatch, video={'photo_key': 70}, shown=[70])
    image_id = uuid.uuid4()
    found = await search.video_moments(SESSION, PROJECT, image_id, ' sale ', ENCODER)
    assert found is not None
    assert found.image_id == to_wire(image_id)
    assert [(m.why, m.t_s) for m in found.moments] == [('text', 10.0)]
    assert found.moments[0].frame is None, 'a video with no storyboard shows its poster'
    assert found.note == ''


@pytest.mark.asyncio
async def test_a_video_the_view_hides_or_the_locked_folder_holds_has_no_moments_to_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire_the_route_service(monkeypatch, video={'photo_key': 70}, shown=[])
    assert await search.video_moments(SESSION, PROJECT, uuid.uuid4(), 'sale', ENCODER) is None
    _wire_the_route_service(monkeypatch, video=None, shown=[70])
    assert await search.video_moments(SESSION, PROJECT, uuid.uuid4(), 'sale', ENCODER) is None


@pytest.mark.asyncio
async def test_a_video_with_no_match_says_so_in_served_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire_the_route_service(monkeypatch, video={'photo_key': 70}, shown=[70])

    async def none(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr(reads, 'frames_with_words', none)
    found = await search.video_moments(SESSION, PROJECT, uuid.uuid4(), 'sale', ENCODER)
    assert found is not None
    assert found.moments == []
    assert found.note


@pytest.mark.asyncio
async def test_empty_words_are_refused_before_anything_is_read() -> None:
    with pytest.raises(ValueError, match='words'):
        await search.video_moments(SESSION, PROJECT, uuid.uuid4(), '   ', ENCODER)


def test_the_moments_route_is_registered_with_its_wire_model() -> None:
    from _route_helpers import api_routes

    from src.main import app
    from src.schemas.curation.library_video_analysis import VideoMoments

    route = next(
        r for r in api_routes(app) if r.path.endswith('/library/videos/{image_id}/moments')
    )
    assert route.response_model is VideoMoments
    assert route.methods == {'GET'}


# --- the object moments ----------------------------------------------------------------------------


def _scope_of(**families: tuple[str, ...]) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy='store', class_family_names=families)


async def _no_family(*args: Any, **kwargs: Any) -> tuple[str, ...]:
    raise AssertionError('the registry is read for typed words only')


async def _no_class(*args: Any, **kwargs: Any) -> tuple[str, ...]:
    return ()


async def _no_words(*args: Any, **kwargs: Any) -> tuple[list, bool]:
    return [], False


@pytest.mark.asyncio
async def test_a_videos_object_moment_is_its_best_track_opened_at_the_best_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def spans_of_classes(*args: Any, **kwargs: Any) -> list[object_reads.ObjectTrack]:
        return [
            object_reads.ObjectTrack(90, 1, 'dog', 10.0, 12.0, 11.0, 0.6, 2.0),
            object_reads.ObjectTrack(90, 2, 'puppy', 30.0, 30.0, 30.0, 0.9, 2.0),
            object_reads.ObjectTrack(90, 3, 'dog', 50.0, 52.0, 51.0, 0.9, 2.0),
            object_reads.ObjectTrack(70, 1, 'dog', 5.0, 9.0, 6.0, 0.4, 2.0),
        ]

    monkeypatch.setattr(objects, 'spans_of_classes', spans_of_classes)
    found = await moments.object_spans(SESSION, PROJECT, [70, 90], ['dog', 'puppy'])
    assert found[90] == Span('object', 30.0, 30.0, 30.0 + SAMPLE_EVERY_S, 0.9), (
        'the highest score, the earliest track on a tie, and the one-frame track is widened'
    )
    assert found[70] == Span('object', 6.0, 5.0, 9.0, 0.4)
    assert moments.wire(found[70], 'abc').why == 'object'


@pytest.mark.asyncio
async def test_the_class_filter_names_its_own_families_and_never_a_smart_albums_or_a_hide_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(object_reads, 'family_names_of', _no_family)
    scope = _scope_of(dog=('dog', 'puppy'), cat=('cat',), car=('car',))
    names = await moments.object_names(SESSION, PROJECT, scope, ['dog'], 'beach')
    assert names == ('dog', 'puppy'), 'cat and car are named by a smart album or a rule, not asked'


@pytest.mark.asyncio
async def test_typed_words_name_the_class_the_registry_spells_like_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    async def family_names_of(session: Any, project: Any, words: str) -> tuple[str, ...]:
        asked.append(words)
        return ('dog', 'puppy')

    monkeypatch.setattr(object_reads, 'family_names_of', family_names_of)
    assert await moments.object_names(SESSION, PROJECT, _scope_of(), [], 'dog') == ('dog', 'puppy')
    assert asked == ['dog']


@pytest.mark.asyncio
async def test_a_request_with_no_class_and_no_words_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(object_reads, 'family_names_of', _no_family)
    assert await moments.object_names(SESSION, PROJECT, _scope_of(), [], None) == ()


@pytest.mark.asyncio
async def test_the_moments_of_a_video_start_with_every_track_of_the_named_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The video opened from a search of "dog" opens at its first listed moment: where the dog is seen, before a
    frame that reads the word "dog" on a sign."""

    async def no_frames(*args: Any, **kwargs: Any) -> list:
        return []

    async def frames_with_words(*args: Any, **kwargs: Any) -> list[reads.FrameAt]:
        return [reads.FrameAt(5, 70, 3.0, 2.0)]

    async def spans_of_classes(
        session: Any, project: Any, keys: Sequence[int], names: Sequence[str]
    ) -> list[object_reads.ObjectTrack]:
        assert (list(keys), list(names)) == ([70], ['dog'])
        return [
            object_reads.ObjectTrack(70, 1, 'dog', 10.0, 12.0, 11.0, 0.6, 2.0),
            object_reads.ObjectTrack(70, 2, 'dog', 40.0, 44.0, 42.0, 0.8, 2.0),
        ]

    monkeypatch.setattr(reads, 'frames_with_words', frames_with_words)
    monkeypatch.setattr(reads, 'cues_with_words', no_frames)
    monkeypatch.setattr(objects, 'spans_of_classes', spans_of_classes)
    found = await moments.moments_in_video(
        SESSION, PROJECT, 70, 'dog', vector=None, space=None, floor=_keep_all, object_names=['dog']
    )
    assert [(s.why, s.t_s) for s in found] == [('object', 42.0), ('object', 11.0), ('text', 3.0)]


# --- the object arm: a typed class name finds the videos the class is seen in ------------------------------


def _tracks_read(
    found: list[object_reads.ObjectTrack], seen: dict[str, Any], bounded: bool = False
) -> Any:
    async def best_tracks(
        session: Any,
        project: Any,
        names: Sequence[str],
        where: Sequence[str],
        params: Any,
        *,
        cap: int,
    ) -> tuple[list[object_reads.ObjectTrack], bool]:
        seen.update(names=list(names), where=list(where), params=dict(params), cap=cap)
        return found, bounded

    return best_tracks


@pytest.mark.asyncio
async def test_typed_words_that_name_a_class_add_the_object_arm_first_over_the_videos_the_filter_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ch14 objects row typed "dog": no arm read the dog tracks, so the videos came in the order of pictures
    that resemble a dog and every moment was a picture's (0 of 62 served the dog)."""

    async def family_names_of(session: Any, project: Any, words: str) -> tuple[str, ...]:
        return ('dog', 'puppy') if words == 'dog' else ()

    seen: dict[str, Any] = {}
    tracks = [
        object_reads.ObjectTrack(90, 4, 'dog', 20.0, 30.0, 26.0, 0.93, 2.0),
        object_reads.ObjectTrack(70, 1, 'puppy', 5.0, 5.0, 5.0, 0.41, 2.0),
    ]
    monkeypatch.setattr(reads, 'frames_matching', _no_words)
    monkeypatch.setattr(reads, 'cues_matching', _no_words)
    monkeypatch.setattr(object_reads, 'family_names_of', family_names_of)
    monkeypatch.setattr(object_reads, 'best_tracks', _tracks_read(tracks, seen, bounded=True))
    rules = ['NOT s.locked']
    arms = await moments.library_arms(
        SESSION,
        PROJECT,
        'dog',
        vector=None,
        space=None,
        where=rules,
        params={'xv_1': 3},
        floor=_keep_all,
    )
    assert [a.why for a in arms] == ['object', 'text', 'caption']
    found = arms[0]
    assert found.keys == [90, 70], 'the order the read gives: the strongest best track first'
    assert found.spans[90] == Span('object', 26.0, 20.0, 30.0, 0.93), 'opens at the best second'
    assert found.spans[70] == Span('object', 5.0, 5.0, 5.0 + SAMPLE_EVERY_S, 0.41)
    assert (found.weight, found.bounded) == (moments.EXACT_WORD_WEIGHT, True)
    assert seen == {
        'names': ['dog', 'puppy'],
        'where': rules,
        'params': {'xv_1': 3},
        'cap': moments.OBJECT_DEPTH,
    }


@pytest.mark.asyncio
async def test_words_that_name_no_class_read_no_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    async def best_tracks(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('no class is named, so no track is read')

    monkeypatch.setattr(reads, 'frames_matching', _no_words)
    monkeypatch.setattr(reads, 'cues_matching', _no_words)
    monkeypatch.setattr(object_reads, 'family_names_of', _no_class)
    monkeypatch.setattr(object_reads, 'best_tracks', best_tracks)
    arms = await moments.library_arms(
        SESSION, PROJECT, 'beach', vector=None, space=None, where=[], params={}, floor=_keep_all
    )
    assert [a.why for a in arms] == ['text', 'caption']


def test_a_video_the_object_arm_holds_opens_where_the_class_is_seen() -> None:
    """The picture arm ranks video 7 first for a frame at 4 s and a sign reads "dog" at 20 s; the tracker saw the
    dog best at 33 s. The person asked for the dog."""
    picture = Arm('picture', [7], {7: Span('picture', 4, 4, 6, 0.9)})
    text = Arm('text', [7], {7: Span('text', 20, 20, 22, 1)})
    found = Arm(
        'object', [8, 7], {8: Span('object', 1, 1, 3, 0.9), 7: Span('object', 33, 30, 40, 0.8)}
    )
    chosen = moments.pick([found, picture, text])
    assert (chosen[7].why, chosen[7].t_s) == ('object', 33)
    assert (chosen[8].why, chosen[8].t_s) == ('object', 1)
