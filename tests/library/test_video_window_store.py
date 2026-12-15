"""The window store of the video analysis (``src/db/repos/video_frames.py``): what one window writes, in
which order, and that a repeated window writes the same rows. The writers it calls are replaced by recorders
(as ``test_video_register`` does), so the statements per table are counted without a database; the real
statements run in ``tests/library/test_video_window_store_db.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import video_frames
from src.db.repos.video_frames import (
    FaceWrite,
    FrameWrite,
    TrackWrite,
    WindowSpaces,
    WindowWrite,
    frame_time,
    store_window,
)
from tests._fake_args import fake_session, fake_space_row


PROJECT = uuid.uuid4()
PHOTO = 41
FRAME_SPACE = SimpleNamespace(id=uuid.uuid4(), target='video_frame', space_key='pe')
FACE_SPACE = SimpleNamespace(id=uuid.uuid4(), target='face', space_key='arcface')


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Session:
    """Records the raw statements the store sends itself; answers the key lookup of the frames."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self._log = log

    async def execute(self, statement: Any, params: Any = None) -> Any:
        sql = ' '.join(str(statement).split())
        self._log.append(('sql', sql))
        if 'FROM video_frames' in sql:
            return _Rows(
                [
                    SimpleNamespace(video_frame_key=100 + i, t_s=t)
                    for i, t in enumerate(params['times'])
                ]
            )
        return _Rows([])


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []

    async def upsert_distinct(_s: Any, model: Any, rows: Any, **kw: Any) -> int:
        calls.append(('upsert', (model.__tablename__, list(rows), kw['key'])))
        return len(rows)

    async def upsert_results(_s: Any, _p: Any, writes: Any) -> int:
        calls.append(('results', [(w.table, list(w.rows)) for w in writes]))
        return 0

    async def face_keys_by_id(_s: Any, _p: Any, ids: Any) -> dict[str, int]:
        return {i: 900 + n for n, i in enumerate(ids)}

    async def replace_vectors(_s: Any, _p: Any, _k: Any, space: Any, rows: Any) -> int:
        calls.append(
            ('vectors', (space.target, [(r.subject_key, list(r.embedding)) for r in rows]))
        )
        return len(rows)

    monkeypatch.setattr(video_frames, 'upsert_distinct', upsert_distinct)
    monkeypatch.setattr(video_frames, 'upsert_results', upsert_results)
    monkeypatch.setattr(video_frames, 'face_keys_by_id', face_keys_by_id)
    monkeypatch.setattr(video_frames, 'replace_vectors', replace_vectors)
    return calls


def _face(n: int, track: int | None) -> FaceWrite:
    return FaceWrite({'face_id': uuid.UUID(int=n), 'photo_key': PHOTO}, track, [float(n), 0.0])


def _window(**kw: Any) -> WindowWrite:
    frames = [
        FrameWrite(
            0.0,
            0,
            0.5,
            None,
            'derived/still_0.jpg',
            [1.0, 0.0],
            [_face(1, 3)],
            [{'text': 'EXIT', 'box_norm': [0.1, 0.1, 0.2, 0.2]}],
        ),
        FrameWrite(1.0, 0, 0.7, 0.01, None, [0.9, 0.1], [], []),
        FrameWrite(2.0, 1, None, None, None, None, [], []),
    ]
    tracks = [TrackWrite(5, 'car', 0.0, 2.0, 1.0, [0.1, 0.1, 0.5, 0.5], 0.9, 3)]
    return WindowWrite(kw.get('frames', frames), kw.get('tracks', tracks), kw.get('to', 3.0))


def _run(window: WindowWrite, log: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    stores: list[tuple[str, Any]] = []
    asyncio.run(
        store_window(
            fake_session(_Session(stores)),
            PROJECT,
            7,
            PHOTO,
            window,
            WindowSpaces(fake_space_row(FRAME_SPACE), fake_space_row(FACE_SPACE)),
            text_analyser=3,
        )
    )
    return stores


def test_every_frame_is_one_row_keyed_by_the_video_and_its_time(log: list[tuple[str, Any]]) -> None:
    _run(_window(), log)
    table, rows, key = next(c[1] for c in log if c[0] == 'upsert' and c[1][0] == 'video_frames')
    assert (table, key) == ('video_frames', ('photo_key', 't_s'))
    assert [r['t_s'] for r in rows] == [0.0, 1.0, 2.0]
    assert [r['faces'] for r in rows] == [1, 0, 0]
    assert [r['has_text'] for r in rows] == [True, False, False]
    assert [r['still_key'] for r in rows] == ['derived/still_0.jpg', None, None]
    assert {r['photo_key'] for r in rows} == {PHOTO}


def test_a_time_is_stored_as_the_real_column_holds_it() -> None:
    assert frame_time(0.1) != 0.1
    assert frame_time(frame_time(0.1)) == frame_time(0.1)


def test_the_vectors_go_to_their_frames_by_key_and_a_frame_without_one_gets_none(
    log: list[tuple[str, Any]],
) -> None:
    _run(_window(), log)
    vectors = [c[1] for c in log if c[0] == 'vectors']
    assert vectors[0] == ('video_frame', [(100, [1.0, 0.0]), (101, [0.9, 0.1])])


def test_a_face_carries_its_frame_and_track_and_no_face_state_is_written(
    log: list[tuple[str, Any]],
) -> None:
    _run(_window(), log)
    (face_write,) = [c[1] for c in log if c[0] == 'results']
    (table, (face,)) = face_write[0][0], face_write[0][1]
    assert table == 'faces'
    assert (face['video_frame_key'], face['track_no'], face['photo_key']) == (100, 3, PHOTO)
    assert ('face', [(900, [1.0, 0.0])]) in [c[1] for c in log if c[0] == 'vectors']
    assert 'face_state' not in repr(video_frames.__dict__.keys())


def test_text_lines_replace_the_windows_lines_by_frame_key(log: list[tuple[str, Any]]) -> None:
    sent = [s[1] for s in _run(_window(), log)]
    delete = next(i for i, sql in enumerate(sent) if sql.startswith('DELETE FROM text_lines'))
    insert = next(i for i, sql in enumerate(sent) if sql.startswith('INSERT INTO text_lines'))
    assert 'video_frame_key' in sent[delete]
    assert delete < insert


def test_ended_tracks_are_rows_of_the_video_keyed_by_their_number(
    log: list[tuple[str, Any]],
) -> None:
    _run(_window(), log)
    _, rows, key = next(c[1] for c in log if c[0] == 'upsert' and c[1][0] == 'video_object_tracks')
    assert key == ('photo_key', 'track_no')
    assert [(r['track_no'], r['class_name'], r['n_frames']) for r in rows] == [(5, 'car', 3)]


def test_the_resume_point_is_written_last_and_never_moves_back(log: list[tuple[str, Any]]) -> None:
    stores = _run(_window(to=3.0), log)
    assert stores[-1][1].startswith('UPDATE library_videos SET analysed_to_s = GREATEST(')
    assert 'GREATEST' in str(video_frames._RESUME)


def test_a_window_with_no_stills_still_moves_the_resume_point_and_stores_its_tracks(
    log: list[tuple[str, Any]],
) -> None:
    stores = _run(_window(frames=[]), log)
    assert [c[1][0] for c in log if c[0] == 'upsert'] == ['video_object_tracks']
    assert [s[1][:21] for s in stores] == ['UPDATE library_videos']


def test_the_same_window_twice_sends_the_same_rows(log: list[tuple[str, Any]]) -> None:
    _run(_window(), log)
    first = list(log)
    log.clear()
    _run(_window(), log)
    assert log == first
