"""The moment search: spans from consecutive frames, one hit per video, the best span of the arm that ranks a
video best, the filter that keeps hidden and locked videos out, and the moments route's answers.

The reads are fakes; the SQL and its plans are read against a database by ``tests/db/test_video_plans.py``
(V3, V5, V9, V12, V26) at the stage 2 wave.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import video_moment_reads as reads
from src.db.repos.vector_search import Hit
from src.domain.embedding_spaces import Target
from src.domain.video_analysis import SAMPLE_EVERY_S
from src.domain.video_words import MOMENT_WHY_WORDS
from src.services.library.video import moments
from src.services.library.video.moments import Arm, Span


if TYPE_CHECKING:
    from collections.abc import Sequence

PROJECT = uuid.uuid4()
SESSION: Any = None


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


def test_frames_at_40_and_41_seconds_are_one_span_from_40_to_41() -> None:
    spans = moments.spans_of_frames([(41.0, 0.30), (40.0, 0.35)], 'picture')
    assert spans == [Span('picture', 40.0, 40.0, 41.0, 0.35)]


def test_frames_further_apart_than_a_missed_sample_are_two_spans_and_a_lone_frame_stands_for_its_sample() -> (
    None
):
    spans = moments.spans_of_frames([(10.0, 0.3), (12.0, 0.4), (60.0, 0.5)], 'picture')
    assert [(s.start_s, s.end_s) for s in spans] == [(10.0, 12.0), (60.0, 60.0 + SAMPLE_EVERY_S)]
    assert all(s.end_s > s.start_s for s in spans), (
        'the wire refuses a span that does not end after it starts'
    )


def test_a_span_opens_at_its_best_frame() -> None:
    (span,) = moments.spans_of_frames([(40.0, 0.31), (41.0, 0.52), (42.0, 0.40)], 'picture')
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
        return {k: reads.FrameAt(k, *at[k]) for k in keys}

    monkeypatch.setattr(moments, 'search_space', search_space)
    monkeypatch.setattr(reads, 'frames_by_key', frames_by_key)
    arm = await moments.picture_arm(SESSION, PROJECT, SPACE, '[0.1]', _NoFilter, _keep_all)
    assert arm.keys == [70, 80], 'a video is one entry however many frames match, best video first'
    assert (arm.spans[70].start_s, arm.spans[70].end_s) == (40.0, 41.0)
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
        return {k: reads.FrameAt(k, 70 + k, 1.0) for k in keys}

    monkeypatch.setattr(moments, 'search_space', search_space)
    monkeypatch.setattr(reads, 'frames_by_key', frames_by_key)
    arm = await moments.picture_arm(SESSION, PROJECT, SPACE, '[0.1]', _NoFilter, _floor(0.28))
    assert arm.keys == [71]


@pytest.mark.asyncio
async def test_the_text_and_caption_arms_carry_their_why(monkeypatch: pytest.MonkeyPatch) -> None:
    async def frames_matching(*args: Any, **kwargs: Any) -> list[reads.FrameAt]:
        return [reads.FrameAt(1, 70, 12.0), reads.FrameAt(2, 70, 14.0), reads.FrameAt(3, 90, 3.0)]

    async def cues_matching(*args: Any, **kwargs: Any) -> list[reads.CueAt]:
        return [
            reads.CueAt(90, 30.0, 33.0, 0.2),
            reads.CueAt(90, 50.0, 52.0, 0.9),
            reads.CueAt(70, 8.0, 9.0, 0.1),
        ]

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
    assert chosen[1].why == 'picture'  # first place in picture, second in caption
    assert chosen[2].why == 'text'  # second place in picture, first in text
    assert chosen[3].why == 'caption'  # second place in text, first in caption
    assert chosen[4].why == 'picture'  # third place in both: the tie goes to the earlier arm
    assert set(chosen) == {1, 2, 3, 4}


def test_a_moment_is_served_with_its_words_and_clock() -> None:
    wire = moments.wire(Span('caption', 61.2, 60.0, 64.0, 0.5))
    assert (wire.why, wire.why_words, wire.time_words) == (
        'caption',
        MOMENT_WHY_WORDS['caption'],
        '1:01',
    )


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
    ) -> list:
        seen['text'] = where
        return []

    async def cues_matching(
        session: Any, project: Any, words: str, where: Any, params: Any, *, cap: int
    ) -> list:
        seen['caption'] = where
        return []

    monkeypatch.setattr(moments, 'picture_arm', picture_arm)
    monkeypatch.setattr(reads, 'frames_matching', frames_matching)
    monkeypatch.setattr(reads, 'cues_matching', cues_matching)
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
    async def none(*args: Any, **kwargs: Any) -> list:
        return []

    monkeypatch.setattr(reads, 'frames_matching', none)
    monkeypatch.setattr(reads, 'cues_matching', none)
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
    assert 's.photo_key = f.photo_key AND NOT s.locked' in frames
    assert 'public.op_video_cues_matching(' in cues
    assert 's.photo_key = cap.photo_key AND NOT s.locked' in cues
    assert all(':moment_words' in sql and 'OFFSET' not in sql for sql in (frames, cues))
