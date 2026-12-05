"""An analysed video the analysis would refuse today goes back to waiting, so the next analysis refuses it in
plain words (w28: a clip of no duration was analysed before the facts check existed and still read done). The
statement is in ``tests/db/test_video_plans.py`` (V21b, pending the wave run)."""

from __future__ import annotations

from typing import Any

import pytest
from jobs_fakes import FakeJobContext

from src.db.repos import video_dispatch_reads as reads
from src.domain.video_analysis import MAX_DURATION_S, MAX_FRAME_SIDE_PX, refusal_from_facts
from src.services.library.video import recheck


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
