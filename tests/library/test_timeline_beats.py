"""The beats of a served timeline come from the analysed track's beats file: ``music_tracks.beats_key``
names a file of the store, and what cannot be read is an empty list (cuts by duration only)."""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import music_tracks
from src.domain.memory_timeline import Music, Timeline
from src.services.library import timelines
from src.services.library.render import music
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from pathlib import Path

PROJECT = uuid.UUID(int=6)
KEY = 'projects/home/library/music/a.beats.json'


def _store(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    monkeypatch.setattr(music, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(
        music,
        'build_rooted_store',
        lambda _paths: SimpleNamespace(local_path_for=lambda k: folder / k),
    )


def _write(folder: Path, text: str) -> None:
    (folder / KEY).parent.mkdir(parents=True, exist_ok=True)
    (folder / KEY).write_text(text, encoding='utf-8')


def test_the_beat_times_are_read_from_the_beats_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(monkeypatch, tmp_path)
    _write(tmp_path, json.dumps({'version': 1, 'beats': [0.5, 1.0, 1.5], 'downbeats': [0.5]}))
    grid = music.read_grid(KEY)
    assert (grid.beats, grid.downbeats) == ([0.5, 1.0, 1.5], [0.5])


@pytest.mark.parametrize('text', [None, '', '{', '{"beats": "x"}', '{"downbeats": []}', '[]'])
def test_a_beats_file_that_cannot_be_read_gives_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str | None
) -> None:
    _store(monkeypatch, tmp_path)
    if text is not None:
        _write(tmp_path, text)
    assert music.read_grid(KEY) == music.BeatGrid([], [])


def _timeline(track_id: str | None) -> Timeline:
    return Timeline(
        preset='landscape_1080p',
        fps=30,
        music=None if track_id is None else Music(track_id, 0.0, -3.0, 1.0, 2.5),
        title_card=None,
        items=(),
        end_card=None,
    )


def _beats_key(
    monkeypatch: pytest.MonkeyPatch, timeline: Timeline, known: dict[uuid.UUID, str]
) -> Any:
    asked: list[uuid.UUID] = []

    async def beats_key_of(_s: Any, _p: Any, track: uuid.UUID) -> str | None:
        asked.append(track)
        return known.get(track)

    monkeypatch.setattr(music_tracks, 'beats_key_of', beats_key_of)
    found = asyncio.run(timelines._beats_key(fake_session(), PROJECT, timeline))
    return found, asked


def test_a_timeline_with_the_analysed_track_names_its_beats_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    track = uuid.UUID(int=3)
    found, asked = _beats_key(monkeypatch, _timeline(str(track)), {track: KEY})
    assert (found, asked) == (KEY, [track])


@pytest.mark.parametrize('track_id', [None, 'not-a-uuid', str(uuid.UUID(int=9))])
def test_no_track_a_bad_id_or_a_track_without_beats_names_no_file(
    monkeypatch: pytest.MonkeyPatch, track_id: str | None
) -> None:
    found, _asked = _beats_key(monkeypatch, _timeline(track_id), {})
    assert found is None


def test_the_served_answer_carries_the_beats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timelines, 'project_api_base', lambda: '/api')
    served = timelines._served(_timeline(None), 4, [0.5, 1.0], {})
    assert (served.beats, served.revision) == ([0.5, 1.0], 4)
