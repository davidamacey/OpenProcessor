"""A memory's timeline is cut on the beats of its track: the track is decided first (the default pick when
the person has chosen none), its analysed beat grid goes into ``build_timeline``, and the served
timeline names the track and its beats. The database reads are faked; the pick, the grid and the
builder are the real ones."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import memory_timeline_reads as reads, music_tracks as tracks
from src.db.repos.photo_reads import PictureRef
from src.services.library import timelines
from src.services.library.render import music


PROJECT = uuid.UUID(int=1)
TRACK = uuid.UUID(int=21)
BEATS_KEY = 'projects/home/library/music/a.beats.json'
STEP = 0.5  # 120 BPM: a shot is held for 4 beats, 2 s
BEATS = [round(0.37 + i * STEP, 6) for i in range(400)]
DOWNBEATS = BEATS[::4]
HALF_FRAME_S = 0.05
N_PHOTOS = 8


def _row(key: int, *, duration_s: float = 60.0, mood: str | None = 'calm') -> tracks.TrackRow:
    import datetime as dt

    return tracks.TrackRow(
        key,
        uuid.UUID(int=20 + key),
        f'Track {key}',
        'A. Dunn',
        mood,
        'CC BY 4.0',
        'https://example.org/licence',
        None,
        f'projects/home/library/music/{key}.mp3',
        duration_s,
        120.0,
        BEATS_KEY,
        dt.datetime(2026, 11, 1, tzinfo=dt.UTC),
    )


class World:
    def __init__(self) -> None:
        self.rows: list[tracks.TrackRow] = []
        self.stored: reads.StoredTimeline | None = None
        self.grid_reads: list[str] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    state = World()
    members = [
        reads.MemberRow(
            100 + i,
            uuid.UUID(int=500 + i),
            0 if i < 4 else 1,
            None if i not in (0, 4) else f'Chapter {i}',
            None,
        )
        for i in range(N_PHOTOS)
    ]

    async def member_rows(*_a: Any) -> list[reads.MemberRow]:
        return members

    async def eligible(_s: Any, _p: Any, _e: Any, keys: Any, _memory: Any = None) -> set[int]:
        return set(keys)

    async def subjects(*_a: Any) -> dict[str, Any]:
        return {}

    async def list_all(*_a: Any) -> list[tracks.TrackRow]:
        return state.rows

    async def memory(*_a: Any) -> reads.MemoryRow:
        return reads.MemoryRow(7, 'Summer', 'June', 'calm')

    async def stored(*_a: Any) -> reads.StoredTimeline | None:
        return state.stored

    async def beats_key_of(_s: Any, _p: Any, track: uuid.UUID) -> str | None:
        return BEATS_KEY if any(r.track_id == track for r in state.rows) else None

    async def rules(*_a: Any) -> str:
        return 'rules'

    def read_grid(key: str) -> music.BeatGrid:
        state.grid_reads.append(key)
        return music.BeatGrid(BEATS, DOWNBEATS)

    async def keys_by_id(_s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        return {m: 100 + i for i, m in enumerate(ids)}

    async def pictures(_s: Any, _p: Any, ids: list[str]) -> dict[str, PictureRef]:
        return {i: PictureRef(i, 'c' * 12) for i in ids}

    monkeypatch.setattr(timelines, 'photo_keys_by_image_id', keys_by_id)
    monkeypatch.setattr(timelines.photo_reads, 'pictures_by_image_id', pictures)
    monkeypatch.setattr(reads, 'member_rows', member_rows)
    monkeypatch.setattr(reads, 'stored_timeline', stored)
    monkeypatch.setattr(timelines, 'eligible_photo_keys', eligible)
    monkeypatch.setattr(timelines, '_subjects', subjects)
    monkeypatch.setattr(timelines, '_memory', memory)
    monkeypatch.setattr(timelines, 'eligibility', rules)
    monkeypatch.setattr(timelines, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(timelines, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(tracks, 'list_all', list_all)
    monkeypatch.setattr(tracks, 'beats_key_of', beats_key_of)
    monkeypatch.setattr(music, 'read_grid', read_grid)
    return state


def _served() -> Any:
    return asyncio.run(timelines.get_timeline(None, PROJECT, str(uuid.UUID(int=7))))  # type: ignore[arg-type]


def _distance_to_beat(t: float) -> float:
    return min(abs(t - b) for b in BEATS)


def test_the_default_tracks_beat_grid_cuts_the_built_timeline_on_beats(world: World) -> None:
    world.rows = [_row(1)]
    served = _served()
    starts = [s.start_s for s in served.timeline.items]
    assert len(starts) == N_PHOTOS
    assert all(_distance_to_beat(t) <= HALF_FRAME_S for t in starts)
    ends = [s.start_s + s.duration_s for s in served.timeline.items]
    assert all(_distance_to_beat(t) <= HALF_FRAME_S for t in ends)
    assert world.grid_reads == [BEATS_KEY, BEATS_KEY]  # the cut and the served beats


def test_the_served_timeline_names_the_default_track_and_its_beats(world: World) -> None:
    world.rows = [_row(1)]
    served = _served()
    assert served.timeline.music is not None
    assert served.timeline.music.track_id == str(world.rows[0].track_id)
    assert served.beats == BEATS
    assert served.timeline.end_card is not None
    assert served.timeline.end_card.lines == ['Music: Track 1 by A. Dunn, CC BY 4.0']


def test_the_default_track_is_the_one_of_the_memorys_mood_closest_to_the_length(
    world: World,
) -> None:
    world.rows = [_row(1, duration_s=300.0), _row(2, duration_s=40.0), _row(3, mood='upbeat')]
    served = _served()
    assert served.timeline.music is not None
    assert served.timeline.music.track_id == str(world.rows[1].track_id)


def test_no_analysed_track_leaves_the_cuts_by_duration_and_no_beats(world: World) -> None:
    served = _served()
    assert served.timeline.music is None
    assert served.beats == []
    assert {s.duration_s for s in served.timeline.items} == {2.4}


def test_a_stored_edit_keeps_the_persons_cuts_and_track(world: World) -> None:
    world.rows = [_row(1), _row(2)]
    built = _served().timeline.model_dump(mode='json', by_alias=True)
    built['music'] = {**built['music'], 'track_id': str(world.rows[1].track_id)}
    for i, item in enumerate(built['items']):
        item['start_s'] = round(i * 2.4 + 1.0, 6)
        item['duration_s'] = 2.4
    world.stored = reads.StoredTimeline(built, 3)
    again = _served()
    assert again.revision == 3
    assert [s.start_s for s in again.timeline.items] == [
        round(i * 2.4 + 1.0, 6) for i in range(N_PHOTOS)
    ]
    assert again.timeline.music is not None
    assert again.timeline.music.track_id == str(world.rows[1].track_id)


def test_a_render_asks_the_length_it_was_asked_for_when_it_picks_the_track(world: World) -> None:
    world.rows = [_row(1, duration_s=30.0), _row(2, duration_s=120.0)]

    async def go(length: str | None) -> Any:
        timeline, _key = await timelines.timeline_for_render(
            None,  # type: ignore[arg-type]
            PROJECT,
            str(uuid.UUID(int=7)),
            'landscape_1080p',
            length,
        )
        return timeline

    short = asyncio.run(go('short'))
    long = asyncio.run(go('long'))
    assert short.music.track_id == str(world.rows[0].track_id)
    assert long.music.track_id == str(world.rows[1].track_id)
    assert all(_distance_to_beat(s.start_s) <= HALF_FRAME_S for s in short.items)


def test_a_chosen_track_is_not_cut_again_for_a_render(world: World) -> None:
    world.rows = [_row(1), _row(2)]
    stored = _served().timeline.model_dump(mode='json', by_alias=True)
    stored['music']['track_id'] = str(world.rows[1].track_id)
    world.stored = reads.StoredTimeline(stored, 1)
    timeline, _key = asyncio.run(
        timelines.timeline_for_render(
            None,  # type: ignore[arg-type]
            PROJECT,
            str(uuid.UUID(int=7)),
            'landscape_1080p',
            'short',
        )
    )
    assert timeline.music is not None
    assert timeline.music.track_id == str(world.rows[1].track_id)
    assert SimpleNamespace(**stored['items'][0]).start_s == timeline.items[0].start_s
