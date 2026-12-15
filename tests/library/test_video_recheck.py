"""An analysed video the analysis would refuse today goes back to waiting, so the next analysis refuses it in
plain words (w28: a clip of no duration was analysed before the facts check existed and still read done). The
statement is in ``tests/db/test_video_plans.py`` (V21b, pending the wave run)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _switch_sets import faces_switch
from _video_fakes import video_row
from jobs_fakes import FakeJobContext

from src.core.exceptions import RequestRejectedError
from src.db.repos import video_dispatch_reads as reads, video_prepare_reads as prepare_reads
from src.db.repos.video_reanalysis_reads import VideoChoiceRow
from src.domain import prepare_retry as retry
from src.domain.stage_choice import ChoiceError
from src.domain.video_analysis import (
    ANALYSIS_VERSION,
    MAX_DURATION_S,
    MAX_FRAME_SIDE_PX,
    STORYBOARD_VERSION,
    refusal_from_facts,
)
from src.domain.video_choice import VideoFacts, stored_video_choice
from src.domain.video_codec import facts_of_row
from src.services.curation.processing_store import StoredChoiceInvalidError
from src.services.library.video import recheck
from src.services.library.video.analyse_choice import ChoiceInputs
from tests._fake_args import fake_session


@pytest.mark.parametrize(
    ('duration', 'width', 'height', 'word'),
    [
        (0.0, 640, 360, 'video_unreadable'),
        (None, 640, 360, 'video_unreadable'),
        (MAX_DURATION_S + 1, 640, 360, 'video_too_long'),
        (2.0, MAX_FRAME_SIDE_PX + 1, 360, 'video_too_large'),
        (2.0, 360, MAX_FRAME_SIDE_PX + 1, 'video_too_large'),
        (2.0, MAX_FRAME_SIDE_PX, 360, None),
        (float(MAX_DURATION_S), 640, 360, None),
    ],
)
def test_the_facts_decide_the_refusal_without_the_engine(
    duration: float | None, width: int, height: int, word: str | None
) -> None:
    assert refusal_from_facts(duration, width, height) == word


def test_the_statement_selects_by_the_same_limits_the_check_uses() -> None:
    sql = ' '.join(reads.REFUSABLE_DONE_SQL.text.split())
    assert "l.state = 'done'" in sql
    assert 'COALESCE(v.duration_s, 0) <= 0' in sql
    assert 'v.duration_s > :max_duration' in sql
    assert 'greatest(p.width, p.height) > :max_side' in sql
    assert 'ORDER BY l.photo_key LIMIT :n' in sql


@pytest.mark.asyncio
async def test_the_videos_found_go_back_to_pending_a_page_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = {0: [5, 9], 9: [12], 12: []}
    asked: list[int] = []
    written: list[Any] = []

    async def page(_session: Any, _project: Any, after: int, _n: int) -> list[int]:
        asked.append(after)
        return pages[after]

    async def analyser(_session: Any) -> int:
        return 3

    async def record(_session: Any, _project: Any, entries: list[Any]) -> None:
        written.extend(entries)

    monkeypatch.setattr(recheck, 'refusable_done', page)
    monkeypatch.setattr(recheck, 'video_analyser', analyser)
    monkeypatch.setattr(recheck, 'record_ledger', record)
    ctx = FakeJobContext()
    assert await recheck.requeue_refusable(ctx, ctx.project_id, should_stop=lambda: False) == 3
    assert asked == [0, 9, 12]
    assert [(e.photo_key, e.kind, e.state, e.reason) for e in written] == [
        (5, 'video_analysis', 'pending', None),
        (9, 'video_analysis', 'pending', None),
        (12, 'video_analysis', 'pending', None),
    ]


@pytest.mark.asyncio
async def test_a_run_past_its_limit_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def page(*_a: Any) -> list[int]:
        raise AssertionError('read after the limit')

    monkeypatch.setattr(recheck, 'refusable_done', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_refusable(ctx, ctx.project_id, should_stop=lambda: True) == 0


def _refs(*keys: int) -> list[reads.VideoRef]:
    return [reads.VideoRef(k, uuid.UUID(int=k)) for k in keys]


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT, {DEFAULT: ('person',)}, frozenset(), pose_installed=False, segmenter_configured=False
)


def _choice_row(key: int, **kw: Any) -> VideoChoiceRow:
    base: dict[str, Any] = {
        'photo_key': key,
        'image_id': uuid.UUID(int=key),
        'requested_choice': None,
        'analysed_choice': None,
        'analysed_stages': ['detect', 'embed_frame', 'ocr'],
        'sample_every_s': None,
        'analysed_to_s': 90.0,
        'reanalyse_from_zero': False,
        'confirmed_losses': None,
        'refusal_basis': None,
        'reason': None,
    }
    return VideoChoiceRow(**{**base, **kw})


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[list[int]]]:
    """The videos flagged and the videos recorded as skipped, per transaction."""
    seen: dict[str, list[list[int]]] = {'flagged': [], 'skipped': []}

    async def inputs(_s: Any, _p: Any) -> ChoiceInputs:
        return ChoiceInputs(
            stored_video_choice(None, allowed=faces_switch(False), on=faces_switch(False)),
            faces_switch(False),
            FACTS,
        )

    async def choices_of(_s: Any, _p: Any, keys: Any) -> list[VideoChoiceRow]:
        return [_choice_row(k) for k in keys]

    async def flag(_s: Any, _p: Any, keys: Any) -> None:
        seen['flagged'].append(list(keys))

    async def skip(_s: Any, _p: Any, keys: Any) -> None:
        seen['skipped'].append(list(keys))

    monkeypatch.setattr(recheck, 'choice_inputs', inputs)
    monkeypatch.setattr(recheck, 'choices_of', choices_of)
    monkeypatch.setattr(recheck, 'flag_for_analysis', flag)
    monkeypatch.setattr(recheck, 'record_skipped', skip)
    return seen


@pytest.mark.asyncio
async def test_videos_an_older_method_analysed_are_flagged_to_start_again_a_page_at_a_time(
    monkeypatch: pytest.MonkeyPatch, opened: dict[str, list[list[int]]]
) -> None:
    pages = {0: _refs(5, 9), 9: _refs(12), 12: []}
    asked: list[tuple[str, int, int]] = []

    async def page(_s: Any, _p: Any, version: str, after: int, n: int) -> list[reads.VideoRef]:
        asked.append((version, after, n))
        return pages[after]

    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, should_stop=lambda: False) == 3
    assert asked == [
        (ANALYSIS_VERSION, 0, 20),
        (ANALYSIS_VERSION, 9, 20),
        (ANALYSIS_VERSION, 12, 20),
    ]
    assert opened['flagged'] == [[5, 9], [12]]
    assert opened['skipped'] == [[], []]


@pytest.mark.asyncio
async def test_a_night_looks_at_no_more_than_its_share_so_the_videos_stay_searchable(
    monkeypatch: pytest.MonkeyPatch, opened: dict[str, list[list[int]]]
) -> None:
    monkeypatch.setattr(recheck, 'OUTDATED_PER_NIGHT', 5)
    monkeypatch.setattr(recheck, 'OUTDATED_PAGE', 2)
    after_seen: list[int] = []

    async def page(_s: Any, _p: Any, _v: str, after: int, n: int) -> list[reads.VideoRef]:
        after_seen.append(n)
        return _refs(*range(after + 1, after + 1 + n))

    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, should_stop=lambda: False) == 5
    assert after_seen == [2, 2, 1]
    assert opened['flagged'] == [[1, 2], [3, 4], [5]]


@pytest.mark.asyncio
async def test_an_outdated_video_whose_new_run_would_drop_outputs_is_skipped_and_still_counts(
    monkeypatch: pytest.MonkeyPatch, opened: dict[str, list[list[int]]]
) -> None:
    async def choices_of(_s: Any, _p: Any, keys: Any) -> list[VideoChoiceRow]:
        # video 6 stored faces and the library has them off: a re-run would drop them
        return [
            _choice_row(k, analysed_stages=['detect', 'faces', 'ocr'] if k == 6 else None)
            for k in keys
        ]

    async def page(_s: Any, _p: Any, _v: str, after: int, _n: int) -> list[reads.VideoRef]:
        return _refs(5, 6) if after == 0 else []

    monkeypatch.setattr(recheck, 'choices_of', choices_of)
    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, should_stop=lambda: False) == 2
    assert opened['flagged'] == [[5]]
    assert opened['skipped'] == [[6]]


@pytest.mark.asyncio
async def test_a_run_past_its_limit_opens_no_older_analysis(
    monkeypatch: pytest.MonkeyPatch, opened: dict[str, list[list[int]]]
) -> None:
    async def page(*_a: Any) -> list[reads.VideoRef]:
        raise AssertionError('read after the limit')

    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, should_stop=lambda: True) == 0
    assert opened['flagged'] == []


@pytest.mark.asyncio
async def test_a_library_choice_that_cannot_be_read_opens_nothing_tonight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(_s: Any, _p: Any) -> ChoiceInputs:
        raise StoredChoiceInvalidError(ChoiceError('stored_malformed'), 3)

    async def page(*_a: Any) -> list[reads.VideoRef]:
        raise AssertionError('read although the choice cannot be read')

    monkeypatch.setattr(recheck, 'choice_inputs', broken)
    monkeypatch.setattr(recheck, 'outdated_videos', page)
    ctx = FakeJobContext()
    assert await recheck.requeue_outdated(ctx, ctx.project_id, should_stop=lambda: False) == 0


def test_the_outdated_statement_lists_analysed_videos_of_another_method_by_key() -> None:
    sql = ' '.join(reads.OUTDATED_SQL.text.split())
    assert 'v.analysed_at IS NOT NULL' in sql
    assert 'v.analysis_version IS DISTINCT FROM :version' in sql
    assert 'v.photo_key > :after' in sql
    assert 's.trashed_at IS NULL' in sql
    assert 'NOT v.reanalyse_from_zero' in sql, 'a flagged video is not opened twice'
    assert "l.kind = 'video_reanalysis'" in sql, (
        'a video an earlier night skipped is not scanned again'
    )
    assert 'ORDER BY v.photo_key LIMIT :n' in sql


@pytest.mark.asyncio
async def test_the_check_starts_the_motion_read_as_its_follow_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[Any] = []

    async def start_after_run(project: Any, run_id: Any) -> bool:
        started.append((project, run_id))
        return True

    monkeypatch.setattr(recheck.motion_photos, 'start_after_run', start_after_run)
    ctx = FakeJobContext()
    assert await recheck.start_motion_read(ctx, ctx.project_id)
    assert started == [(ctx.project_id, ctx.job_id)]


@pytest.mark.asyncio
async def test_a_motion_read_that_cannot_start_does_not_fail_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refused(*_a: Any) -> bool:
        raise RequestRejectedError(503, {'error': 'queue_unavailable'})

    monkeypatch.setattr(recheck.motion_photos, 'start_after_run', refused)
    ctx = FakeJobContext()
    assert not await recheck.start_motion_read(ctx, ctx.project_id)


# analysed videos with no storyboard


def _found(*keys: int) -> list[prepare_reads.Candidate]:
    facts = facts_of_row(video_row(duration_s=30.0))
    return [
        prepare_reads.Candidate(k, uuid.UUID(int=k), facts, frozenset(), False, 'video')
        for k in keys
    ]


@pytest.mark.asyncio
async def test_the_check_starts_the_storyboard_an_analysed_video_lacks_by_the_retry_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The storyboard follows the analysis once; a run that failed (w34c: the sidecar Sintel clips, before the
    NVDEC chain) left the video with none until it was analysed again. The nightly check walks the analysed
    videos with no storyboard and starts the attempt the retry rule allows: a first one, one whose wait is over;
    none for a live attempt or a failure final under the method in use."""
    pages = {0: _found(5, 9, 12), 12: _found(20), 20: []}
    digest = retry.storyboard_digest(_found(5)[0].facts)
    history = {
        retry.attempt_key(9, digest, 0): retry.Attempt(None, None),
        retry.attempt_key(12, digest, 0): retry.Attempt(1.0, 'unsupported_input'),
        retry.attempt_key(20, digest, 0): retry.Attempt(1.0, 'timeout'),
    }
    asked: list[int] = []
    started: list[tuple[int, str]] = []

    async def page(_s: Any, _p: Any, after: int, _n: int) -> list[prepare_reads.Candidate]:
        asked.append(after)
        return pages[after]

    async def attempts(_s: Any, _p: Any, found: list[prepare_reads.Candidate]) -> Any:
        return history

    async def start(_project: Any, found: prepare_reads.Candidate, key: str) -> bool:
        started.append((found.photo_key, key))
        return True

    monkeypatch.setattr(recheck, 'outdated_storyboard', page)
    monkeypatch.setattr(recheck.prepare_ahead, 'storyboard_attempts_of', attempts)
    monkeypatch.setattr(recheck.prepare_ahead, 'start_storyboard', start)
    ctx = FakeJobContext()
    got = await recheck.start_outdated_storyboards(
        ctx, ctx.project_id, should_stop=lambda: False, clock=lambda: 10.0**6
    )
    assert got == 2
    assert asked == [0, 12, 20]
    assert started == [(5, retry.attempt_key(5, digest, 0)), (20, retry.attempt_key(20, digest, 1))]


@pytest.mark.asyncio
async def test_a_night_starts_no_more_storyboards_than_its_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recheck, 'STORYBOARDS_PER_NIGHT', 2)
    started: list[int] = []

    async def page(_s: Any, _p: Any, after: int, n: int) -> list[prepare_reads.Candidate]:
        return _found(*range(after + 1, after + 1 + n))

    async def attempts(*_a: Any) -> Any:
        return {}

    async def start(_project: Any, found: prepare_reads.Candidate, _key: str) -> bool:
        started.append(found.photo_key)
        return True

    monkeypatch.setattr(recheck, 'outdated_storyboard', page)
    monkeypatch.setattr(recheck.prepare_ahead, 'storyboard_attempts_of', attempts)
    monkeypatch.setattr(recheck.prepare_ahead, 'start_storyboard', start)
    ctx = FakeJobContext()
    assert (
        await recheck.start_outdated_storyboards(ctx, ctx.project_id, should_stop=lambda: False)
        == 2
    )
    assert started == [1, 2]
    stopped = await recheck.start_outdated_storyboards(
        ctx, ctx.project_id, should_stop=lambda: True
    )
    assert stopped == 0


def test_the_storyboard_statement_lists_analysed_live_videos_with_none_by_key() -> None:
    sql = ' '.join(prepare_reads.OUTDATED_STORYBOARD_SQL.text.split())
    assert 'v.analysed_at IS NOT NULL' in sql
    assert "v.storyboard->>'version' IS DISTINCT FROM :version" in sql
    assert 'v.photo_key > :after' in sql
    assert 's.trashed_at IS NULL AND NOT s.locked' in sql
    assert 'ORDER BY v.photo_key LIMIT :n' in sql


@pytest.mark.asyncio
async def test_the_outdated_storyboard_read_binds_the_current_version() -> None:
    bound: dict[str, Any] = {}

    class Session:
        async def execute(self, statement: Any, params: dict[str, Any]) -> list[Any]:
            bound.update(statement=statement, **params)
            return []

    assert (
        await prepare_reads.outdated_storyboard(fake_session(Session()), uuid.uuid4(), 7, 3) == []
    )
    assert bound['statement'] is prepare_reads.OUTDATED_STORYBOARD_SQL
    assert (bound['after'], bound['n'], bound['version']) == (7, 3, STORYBOARD_VERSION)
