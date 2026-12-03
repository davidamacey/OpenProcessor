"""The prepare-ahead job (``services/library/video/prepare_ahead.py``) and its tick: which videos it makes versions
for, which versions, and where it stops. The registry, the sources, the lifecycle and the store are replaced by
fakes (no database); the statements the sources run are read for the locked-folder rule, and their plans are the
wave's ``tests/db/test_video_prepare_plans.py``."""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import pytest
from _video_fakes import video_row

from src.config.advisory_locks import LIBRARY_VIDEO_PREPARE
from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.db.repos import video_prepare_reads as reads
from src.domain.video_codec import facts_of_row
from src.domain.video_playback import universal_version
from src.services.library.video import lifecycle, prepare_ahead as ahead
from src.services.periodic import video_prepare


if TYPE_CHECKING:
    from src.domain.video_codec import VideoFacts

GB = 1024**3


def facts(**over: Any) -> VideoFacts:
    return facts_of_row(video_row(duration_s=60.0, **over))


H264: dict[str, Any] = {'codec': 'avc1', 'codec_string': 'avc1.640028', 'container': 'mp4'}


def candidate(
    key: int,
    *,
    made: tuple[str, ...] = (),
    storyboard: bool = True,
    kind: Literal['video', 'motion'] = 'video',
    **over: Any,
) -> reads.Candidate:
    return reads.Candidate(
        key, uuid.UUID(int=key), facts(**over), frozenset(made), storyboard, kind
    )


# --- which versions -----------------------------------------------------------------------------


def test_a_video_every_browser_plays_needs_only_its_preview() -> None:
    assert universal_version(facts(**H264)) == 'none'
    assert ahead.missing_modes(candidate(1, **H264), encoder=True) == ['preview']


def test_the_version_everyone_plays_comes_before_the_preview() -> None:
    assert ahead.missing_modes(candidate(1), encoder=True) == ['transcode', 'preview']
    odd_wrapper = {**H264, 'audio_codec': 'lpcm'}
    assert ahead.missing_modes(candidate(1, **odd_wrapper), encoder=True) == ['remux', 'preview']


def test_a_mode_that_has_a_row_is_not_made_again_whatever_state_the_row_is_in() -> None:
    assert ahead.missing_modes(candidate(1, made=('transcode',)), encoder=True) == ['preview']
    assert ahead.missing_modes(candidate(1, made=('transcode', 'preview')), encoder=True) == []


def test_a_server_without_an_encoder_makes_no_encoded_mode() -> None:
    assert ahead.missing_modes(candidate(1), encoder=False) == []
    assert ahead.missing_modes(candidate(1, **{**H264, 'audio_codec': 'lpcm'}), encoder=False) == [
        'remux'
    ]


def test_a_file_the_scan_could_not_read_gets_nothing() -> None:
    assert ahead.missing_modes(candidate(1, container=None), encoder=True) == []


HEVC_CLIP: dict[str, Any] = {
    'codec': 'hvc1',
    'codec_string': 'hvc1.2.4.L120.B0',
    'container': 'mov',
}


def test_a_live_clip_gets_only_the_version_everyone_plays_never_a_preview() -> None:
    clip = candidate(1, kind='motion', storyboard=False, **HEVC_CLIP)
    assert ahead.missing_modes(clip, encoder=True) == ['transcode']
    assert ahead.missing_modes(clip, encoder=False) == []
    plain = candidate(2, kind='motion', **H264)
    assert ahead.missing_modes(plain, encoder=True) == [], (
        'a clip every browser opens needs no copy'
    )


# --- the pass -----------------------------------------------------------------------------------


class World:
    """Two library projects, a workspace and a paused one; fake sources, a recording lifecycle."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.libraries = [
            SimpleNamespace(
                id=uuid.UUID(int=100 + i),
                lock_key=7 + i,
                slug=f'lib{i}',
                kind='library',
                paused_at=None,
            )
            for i in range(2)
        ]
        self.others = [
            SimpleNamespace(
                id=uuid.UUID(int=200), lock_key=20, slug='work', kind='workspace', paused_at=None
            ),
            SimpleNamespace(
                id=uuid.UUID(int=201), lock_key=21, slug='held', kind='library', paused_at='then'
            ),
        ]
        self.by_source: dict[str, dict[uuid.UUID, list[reads.Candidate]]] = {
            'pick': {},
            'best': {},
            'live': {},
        }
        self.prepared: list[tuple[uuid.UUID, int, str, str, int]] = []
        self.storyboards: list[int] = []
        self.in_use = 0

        registry = SimpleNamespace(
            ensure_fresh=self._fresh, active_projects=lambda: [*self.libraries, *self.others]
        )

        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield 'session'

        @contextlib.asynccontextmanager
        async def project_tx(_s: Any, _p: Any) -> Any:
            yield 'session'

        async def pick(_s: Any, project: uuid.UUID, _n: int) -> list[reads.Candidate]:
            return self.by_source['pick'].get(project, [])

        async def best(_s: Any, project: uuid.UUID, _n: int) -> list[reads.Candidate]:
            return self.by_source['best'].get(project, [])

        async def prepare(
            _f: Any, project: uuid.UUID, source: Any, mode: str, kind: str, **kw: Any
        ) -> Any:
            self.prepared.append((project, source.photo_key, mode, kind, kw['cap_bytes']))
            return lifecycle.PlayableView('preparing', 1)

        async def in_use(_f: Any) -> int:
            return self.in_use

        async def start_storyboard(_project: Any, found: reads.Candidate, _clock: float) -> bool:
            self.storyboards.append(found.photo_key)
            return True

        monkeypatch.setattr(ahead, 'get_project_registry', lambda: registry)
        monkeypatch.setattr(ahead, 'async_session_factory', lambda: lambda: session())
        monkeypatch.setattr(ahead, 'project_tx', project_tx)

        async def live(_s: Any, project: uuid.UUID, _n: int) -> list[reads.Candidate]:
            return self.by_source['live'].get(project, [])

        monkeypatch.setattr(ahead, 'SOURCES', (pick, best, live))
        monkeypatch.setattr(ahead.lifecycle, 'prepare', prepare)
        monkeypatch.setattr(ahead.cache, 'bytes_in_use', in_use)
        monkeypatch.setattr(ahead, '_start_storyboard', start_storyboard)
        monkeypatch.setattr(ahead, 'build_rooted_store', lambda _r: object())
        monkeypatch.setattr(ahead, 'storage_root_paths', lambda: None)

    async def _fresh(self) -> None:
        return None

    def give(self, source: str, library: int, *found: reads.Candidate) -> None:
        self.by_source[source][self.libraries[library].id] = list(found)

    async def run(self, **kw: Any) -> dict[str, int]:
        return await ahead.prepare_ahead(
            **{'cap_bytes': 50 * GB, 'encoder': True, 'clock': 0.0, **kw}
        )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


@pytest.mark.asyncio
async def test_only_the_listed_sources_of_the_active_library_projects_are_walked(
    world: World,
) -> None:
    world.give('pick', 0, candidate(1), candidate(2, **H264))
    world.give('best', 1, candidate(3, storyboard=False, **H264))
    done = await world.run()

    assert done == {'lib0': 3, 'lib1': 2}
    assert [(p, k, m) for p, k, m, _kind, _cap in world.prepared] == [
        (world.libraries[0].id, 1, 'transcode'),
        (world.libraries[0].id, 1, 'preview'),
        (world.libraries[0].id, 2, 'preview'),
        (world.libraries[1].id, 3, 'preview'),
    ]
    assert world.storyboards == [3]  # only the video with no storyboard


@pytest.mark.asyncio
async def test_each_mode_starts_in_its_own_job_kind_with_the_cap_the_tick_sent(
    world: World,
) -> None:
    world.give('pick', 0, candidate(1, **{**H264, 'audio_codec': 'lpcm'}), candidate(2))
    await world.run(cap_bytes=7 * GB)
    kinds = {(m, kind) for _p, _k, m, kind, _cap in world.prepared}
    assert kinds == {
        ('remux', 'library_video_remux'),
        ('preview', 'library_video_transcode'),
        ('transcode', 'library_video_transcode'),
    }
    assert {cap for *_x, cap in world.prepared} == {7 * GB}


@pytest.mark.asyncio
async def test_the_pass_stops_at_its_per_tick_cap(world: World) -> None:
    world.give('pick', 0, *[candidate(k, **H264) for k in range(1, 11)])
    world.give('best', 1, *[candidate(k, **H264) for k in range(20, 30)])
    done = await world.run(per_tick=4)
    assert sum(done.values()) == 4
    assert len(world.prepared) == 4


@pytest.mark.asyncio
async def test_the_pass_never_starts_a_version_that_would_take_the_cache_above_ninety_percent(
    world: World,
) -> None:
    cap = 10 * GB
    world.in_use = int(cap * 0.9) - 1  # one byte of room: nothing the size of a preview fits
    world.give('pick', 0, candidate(1), candidate(2, **H264))
    await world.run(cap_bytes=cap)
    assert world.prepared == []

    world.in_use = (
        int(cap * 0.9) - lifecycle.PREVIEW_BYTES_MAX
    )  # room for exactly one preview, not a transcode
    done = await world.run(cap_bytes=cap)
    assert [(k, m) for _p, k, m, *_r in world.prepared] == [(1, 'preview')]
    assert done['lib0'] == 1


@pytest.mark.asyncio
async def test_a_full_cache_still_lets_the_storyboard_of_a_video_start(world: World) -> None:
    world.in_use = 10 * GB
    world.give('pick', 0, candidate(1, storyboard=False))
    await world.run(cap_bytes=10 * GB)
    assert (world.prepared, world.storyboards) == ([], [1])


@pytest.mark.asyncio
async def test_a_refused_or_failed_attempt_is_not_counted(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refused(*_a: Any, **_k: Any) -> Any:
        return lifecycle.PlayableView('none', refused=True)

    monkeypatch.setattr(ahead.lifecycle, 'prepare', refused)
    world.give('pick', 0, candidate(1, **H264))
    assert (await world.run())['lib0'] == 0


@pytest.mark.asyncio
async def test_a_server_without_an_encoder_makes_a_remux_but_no_encoded_version(
    world: World,
) -> None:
    world.give('pick', 0, candidate(1), candidate(2, **{**H264, 'audio_codec': 'lpcm'}))
    await world.run(encoder=False)
    assert [(k, m) for _p, k, m, *_r in world.prepared] == [(2, 'remux')]


def test_every_source_leaves_the_locked_folder_and_the_trash_out() -> None:
    for statement in (reads.TODAYS_PICK_SQL, reads.BEST_HIGHLIGHTS_SQL, reads.TODAYS_LIVE_SQL):
        text = statement.text
        assert 'NOT s.locked' in text
        assert 's.trashed_at IS NULL' in text
        assert 's.project_id = :project' in text


def test_the_two_sources_of_today_are_the_pick_and_the_highlights() -> None:
    """The pick and the highlights read videos; the third source (the Live clips) is appended behind them."""
    assert [s.__name__ for s in ahead.SOURCES] == [
        'todays_pick',
        'best_highlights',
        'todays_live_clips',
    ]


def test_the_cache_bound_counts_what_the_estimate_of_a_version_says() -> None:
    f = facts()
    assert lifecycle.expected_bytes(f, 'preview') == lifecycle.PREVIEW_BYTES_MAX
    assert lifecycle.expected_bytes(f, 'remux') == f.size_bytes
    assert lifecycle.expected_bytes(f, 'transcode') == int(60.0 * lifecycle.TRANSCODE_BYTES_PER_S)


# --- the job kind and the tick -------------------------------------------------------------------


def test_the_prepare_ahead_kind_is_one_deployment_wide_maintenance_job_on_the_remux_queue() -> None:
    kind = KINDS[ahead.KIND]
    assert kind.queue == TaskQueues.MEDIA_REMUX
    assert (kind.project_scope, kind.exclusive_group, kind.maintenance) == (
        'deployment',
        ahead.KIND,
        True,
    )
    assert kind.soft_limit_s == 10 * 60


@pytest.mark.asyncio
async def test_the_tick_starts_one_job_per_slot_under_its_advisory_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[tuple[Any, ...]] = []
    locks: list[int] = []

    @contextlib.asynccontextmanager
    async def lock(number: int) -> Any:
        locks.append(number)
        yield True

    async def start(project: Any, kind: str, key: str, *, params: dict[str, str]) -> bool:
        started.append((project, kind, key, params))
        return True

    monkeypatch.setattr(video_prepare, 'tick_lock', lock)
    monkeypatch.setattr(video_prepare, 'start_job_or_busy', start)
    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', '5')
    monkeypatch.setenv('OP_MEDIA_TRANSCODE', 'nvenc')

    assert await video_prepare.tick(now=6_000.0)
    assert await video_prepare.tick(now=6_599.0)
    assert locks == [LIBRARY_VIDEO_PREPARE] * 2
    assert started[0] == (
        None,
        'library_video_prepare_ahead',
        'video_prepare:10',
        {'cap_bytes': str(5 * GB), 'transcode': 'nvenc'},
    )
    assert started[1][2] == 'video_prepare:10'  # the same slot: one job


@pytest.mark.asyncio
async def test_a_tick_that_does_not_hold_the_lock_starts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @contextlib.asynccontextmanager
    async def lock(_n: int) -> Any:
        yield False

    async def start(*_a: Any, **_k: Any) -> bool:
        raise AssertionError('started a job without the lock')

    monkeypatch.setattr(video_prepare, 'tick_lock', lock)
    monkeypatch.setattr(video_prepare, 'start_job_or_busy', start)
    assert await video_prepare.tick(now=0.0) is False


@pytest.mark.asyncio
async def test_a_featured_hevc_live_photo_is_prepared_by_one_pass_and_starts_no_storyboard(
    world: World,
) -> None:
    world.give(
        'live',
        0,
        candidate(1, kind='motion', storyboard=False, **HEVC_CLIP),
        candidate(2, kind='motion', storyboard=False, **H264),
    )
    done = await world.run()

    assert [(k, m, kind) for _p, k, m, kind, _cap in world.prepared] == [
        (1, 'transcode', 'library_video_transcode')
    ], 'the H.264 clip needs nothing, and no clip has a preview'
    assert world.storyboards == [], 'a clip has no scrubber'
    assert done['lib0'] == 1
