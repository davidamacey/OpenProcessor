"""The start of a zip reads the copy state of its videos by set: the repository calls (one call is one statement, or one
statement per slice of its own) do not grow with the number of videos (database rules: read by set, never one query per
row of a result).

Offline: every repository function the start reaches is a recorder, and the same start runs over 10 and over 100 videos
(one slice of the set reads). The jobs that burn a missing copy are one per video by design and are counted apart; the
reads and the batch writes are the budget. The statements themselves and their plans are in
``tests/db/test_redact_box_plans.py`` and ``tests/db/test_outbound_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import outbound_copies, photo_reads, redact_box_reads as reads
from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.domain.redaction import Styles
from src.domain.redaction_track import FaceBox
from src.services.library import zip_redaction
from src.services.privacy import outbound


pytestmark = pytest.mark.usefixtures('outbound_covers_on')

PROJECT = uuid.UUID(int=3)
DIGEST = 'd' * 64
STYLES = Styles('blur', 'show')
BUDGET = 16
"""Repository calls one slice of videos may make: the ledger states, the videos, the frames, the faces, the best stills,
the ledger rows, the copy states and the batch insert, with room for the policy reads."""


def _video(key: int) -> PhotoSource:
    return PhotoSource(
        key, f'{key:032x}', f'store/v/{key}', 10, 'ab' * 8, 'cd' * 32, 640, 480, 'video'
    )


def _row(key: int, state: str, reason: str | None = None) -> CopyRow:
    return CopyRow(
        key, uuid.UUID(int=key), key, 'video', 1, STYLES.text, DIGEST, 1, state, reason, None, None,
        dt.datetime.now(dt.UTC), 'stamp', None,
    )  # fmt: skip


class World:
    """The repositories as recorders; ``ready`` says whether the copies exist."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, ready: bool) -> None:
        self.calls: Counter[str] = Counter()
        self.jobs = 0
        self.ready = ready
        self.unsettled = False
        self.failed = False
        self.keys: list[int] = []
        self._patch(monkeypatch)

    def _count(self, name: str, result: Any) -> Any:
        async def call(*_a: Any, **_k: Any) -> Any:
            self.calls[name] += 1
            return result(*_a, **_k) if callable(result) else result

        return call

    def _patch(self, mp: pytest.MonkeyPatch) -> None:
        face = FaceBox(0.0, (0.1, 0.1, 0.2, 0.2), 1, 1)
        video_row = reads.VideoRow(None, 5.0, (640, 480))

        def settled(_s: Any, _p: Any, keys: Any, kinds: Any) -> dict[int, dict[str, str]]:
            return {k: dict.fromkeys(kinds, 'running' if self.unsettled else 'done') for k in keys}

        def video_rows(_s: Any, _p: Any, keys: Any) -> dict[int, reads.VideoRow]:
            return dict.fromkeys(keys, video_row)

        def whole(_s: Any, _p: Any, keys: Any, *_a: Any, **_k: Any) -> Any:
            return {k: SimpleNamespace(faces=(face,), tracks=()) for k in keys}, []

        def states(_s: Any, _p: Any, keys: Any, **_k: Any) -> dict[tuple[int, str], CopyRow]:
            if self.failed:
                return {(k, DIGEST): _row(k, 'failed', 'timeout') for k in keys}
            return {(k, DIGEST): _row(k, 'ready') for k in keys} if self.ready else {}

        def created(_s: Any, _p: Any, wanted: Any, **_k: Any) -> list[CopyRow]:
            return [_row(k, 'pending') for k, _d, _s2 in wanted]

        def ledger_many(_s: Any, _p: Any, keys: Any) -> dict[int, list[Any]]:
            return {}

        def get_or_create(_s: Any, _p: Any, *, photo_key: int, **_k: Any) -> tuple[CopyRow, bool]:
            return (
                (_row(photo_key, 'ready'), False)
                if self.ready
                else (_row(photo_key, 'pending'), True)
            )

        def policy(*_a: Any) -> Any:
            return SimpleNamespace(
                actions=outbound.PrivacyValues(face_exports='blur'), revision=1, plate_mode='raw'
            )

        def sources(_s: Any, _p: Any, keys: Any) -> dict[int, PhotoSource]:
            return {k: _video(k) for k in keys}

        def kinds(_s: Any, keys: Any) -> dict[int, str]:
            return dict.fromkeys(keys, 'video')

        c = self._count
        mp.setattr(reads, 'ledger_states', c('ledger_states', settled))
        mp.setattr(reads, 'video_rows', c('video_rows', video_rows))
        mp.setattr(reads, 'whole_videos', c('whole_videos', whole), raising=False)
        mp.setattr(reads, 'best_stills', c('best_stills', {}))
        mp.setattr(reads, 'frame_times', c('frame_times', [0.0, 5.0]))
        mp.setattr(reads, 'frame_faces', c('frame_faces', [face]))
        mp.setattr(reads, 'video_tracks', c('video_tracks', []))
        mp.setattr(outbound_copies, 'copy_states', c('copy_states', states))
        mp.setattr(
            outbound_copies,
            'create_missing_videos',
            c('create_missing_videos', created),
            raising=False,
        )
        mp.setattr(
            outbound_copies, 'ledger_rows_many', c('ledger_rows_many', ledger_many), raising=False
        )
        mp.setattr(outbound_copies, 'ledger_rows', c('ledger_rows', []))
        mp.setattr(outbound_copies, 'get_or_create', c('get_or_create', get_or_create))
        for name in ('touch_used', 'touch_used_many', 'restart', 'restart_many'):
            mp.setattr(
                outbound_copies, name, c(name, None if 'many' not in name else {}), raising=False
            )
        mp.setattr(outbound.privacy_policies, 'read_policy', c('read_policy', policy))
        mp.setattr(outbound.settings, 'read_values', c('read_values', SimpleNamespace()))
        mp.setattr(outbound, 'faces_on', lambda _v: True)
        mp.setattr(outbound, 'video_box_digest', lambda *_a, **_k: DIGEST)
        mp.setattr(photo_reads, 'photo_sources_by_key', c('photo_sources_by_key', sources))
        mp.setattr(photo_reads, 'pin_media_kinds', c('pin_media_kinds', kinds))

        async def start_job(*_a: Any, **_k: Any) -> None:
            self.jobs += 1

        mp.setattr(outbound, 'start_job', start_job)

        @asynccontextmanager
        async def tx(*_a: Any) -> Any:
            yield

        @asynccontextmanager
        async def one() -> Any:
            yield object()

        async def send(_outbox: Any, _s: Any, _p: Any) -> None:
            return None

        mp.setattr(zip_redaction, 'project_tx', tx)
        mp.setattr(zip_redaction, 'async_session_factory', lambda: one)
        mp.setattr(zip_redaction.Outbox, 'send', send)

    async def start(self, n: int) -> bool:
        """Start a zip over ``n`` videos; whether it was refused."""
        self.calls.clear()
        self.jobs = 0
        try:
            await zip_redaction.refuse_while_pending(
                PROJECT, list(range(1, n + 1)), 'export', original_video=False
            )
        except RequestRejectedError:
            return True
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize('ready', [True, False])
async def test_the_repository_calls_of_a_zip_start_do_not_grow_with_the_videos(
    monkeypatch: pytest.MonkeyPatch, ready: bool
) -> None:
    world = World(monkeypatch, ready=ready)
    small_refused = await world.start(10)
    small = sum(world.calls.values()), dict(world.calls)
    small_jobs = world.jobs
    large_refused = await world.start(100)
    large = sum(world.calls.values()), dict(world.calls)
    assert small_refused is large_refused is (not ready)
    assert small == large, f'repository calls grow with the videos: {small} then {large}'
    assert small[0] <= BUDGET, small
    # a burn is one job per video, by design: the reads and the batch writes are what is bounded
    assert (small_jobs, world.jobs) == ((0, 0) if ready else (10, 100))


@pytest.mark.asyncio
async def test_every_video_of_a_longer_zip_start_is_still_asked_once_per_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, ready=True)
    await world.start(zip_redaction.START_SLICE + 1)
    assert world.calls['pin_media_kinds'] == 2
    assert world.calls['copy_states'] == 2


async def _sends(world: World, n: int, *, original_may_go: bool = False) -> dict[int, Any]:
    @asynccontextmanager
    async def tx() -> Any:
        yield object()

    async with tx() as session:
        return await outbound.video_sends_for(
            session,
            PROJECT,
            [_video(k) for k in range(1, n + 1)],
            'export',
            outbound.Outbox(),
            original_may_go=original_may_go,
        )


@pytest.mark.asyncio
async def test_a_ready_copy_is_ready_and_a_missing_one_is_made_and_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, ready=True)
    assert all(isinstance(s, outbound.Ready) for s in (await _sends(world, 3)).values())
    world = World(monkeypatch, ready=False)
    assert set((await _sends(world, 3)).values()) == {outbound.Pending('rendering')}
    assert world.jobs == 3
    assert world.calls['create_missing_videos'] == 1


@pytest.mark.asyncio
async def test_a_failed_copy_says_why_and_an_unsettled_analysis_makes_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, ready=True)
    world.failed = True
    assert set((await _sends(world, 2)).values()) == {outbound.Failed('timeout')}
    world.unsettled = True
    assert set((await _sends(world, 2)).values()) == {outbound.Pending('waiting_for_analysis')}
    assert world.jobs == 0


@pytest.mark.asyncio
async def test_with_every_style_show_a_video_that_may_go_is_its_own_file_and_nothing_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, ready=True)

    async def show(*_a: Any) -> tuple[Styles, int]:
        return Styles(), 0

    monkeypatch.setattr(outbound, 'send_styles', show)
    assert set((await _sends(world, 3, original_may_go=True)).values()) == {outbound.ORIGINAL}
    assert sum(world.calls.values()) == 0
