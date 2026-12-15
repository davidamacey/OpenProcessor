"""The boxes of a video's kept stills as the window store writes them (plan 13, card VC7): per frame, one set per
source, replaced in the window's own transaction so a frame kept through a reset or a replayed window never holds two
sets; nothing at all while the choice does not keep stills. The statements are recorded without a database; the real
ones run in ``tests/library/test_video_window_store_db.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import video_frames, video_still_boxes
from src.db.repos.video_frames import FrameWrite, WindowSpaces, WindowWrite, store_window
from src.db.repos.video_still_boxes import BoxAnalysers, StillBoxWrite
from tests._fake_args import fake_session, fake_space_row


PROJECT = uuid.uuid4()
PHOTO = 41
SPACES = WindowSpaces(fake_space_row(SimpleNamespace(target='video_frame')), None)
CAR = StillBoxWrite('object', 0, 3, 'car', [0.1, 0.1, 0.5, 0.5], 0.9)
PERSON = StillBoxWrite(
    'pose', 0, None, 'person', [0.2, 0.2, 0.4, 0.8], 0.8, keypoints=[0.3, 0.3, 1.0]
)


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Session:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self._log = log

    async def execute(self, statement: Any, params: Any = None) -> Any:
        sql = ' '.join(str(statement).split())
        if sql.startswith('DELETE FROM video_still_boxes'):
            self._log.append(('delete', (sql, list(statement.compile().params.values()))))
            return _Rows([])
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
        calls.append(('upsert', (model.__tablename__, [dict(r) for r in rows], kw['key'])))
        return len(rows)

    async def replace_vectors(_s: Any, _p: Any, _k: Any, _space: Any, rows: Any) -> int:
        return len(rows)

    for module in (video_frames, video_still_boxes):
        monkeypatch.setattr(module, 'upsert_distinct', upsert_distinct)
    monkeypatch.setattr(video_frames, 'replace_vectors', replace_vectors)
    return calls


def _frames(*boxes: tuple[StillBoxWrite, ...]) -> list[FrameWrite]:
    return [
        FrameWrite(float(i), 0, 0.5, None, f'k{i}', None, [], [], 'a' * 64, found)
        for i, found in enumerate(boxes)
    ]


def _run(
    frames: list[FrameWrite], analysers: BoxAnalysers | None, log: list[tuple[str, Any]]
) -> None:
    async def run() -> None:
        await store_window(
            fake_session(_Session(log)),
            PROJECT,
            7,
            PHOTO,
            WindowWrite(frames, [], 9.0),
            SPACES,
            text_analyser=3,
            box_analysers=analysers,
        )

    asyncio.run(run())


def _stored(log: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for kind, call in log
        if kind == 'upsert' and call[0] == 'video_still_boxes'
        for row in call[1]
    ]


def test_every_box_is_a_row_of_its_frame_with_the_analyser_of_its_source(
    log: list[tuple[str, Any]],
) -> None:
    _run(_frames((CAR, PERSON), ()), BoxAnalysers({'object': 11, 'pose': 12}), log)
    rows = _stored(log)
    assert [
        (
            r['video_frame_key'],
            r['source'],
            r['ordinal'],
            r['track_no'],
            r['class_name'],
            r['analyser_id'],
        )
        for r in rows
    ] == [(100, 'object', 0, 3, 'car', 11), (100, 'pose', 0, None, 'person', 12)]
    assert (rows[1]['keypoints'], rows[0]['keypoints']) == ([0.3, 0.3, 1.0], None)
    assert {(r['project_id'], r['photo_key']) for r in rows} == {(PROJECT, PHOTO)}
    key = next(c[1][2] for c in log if c[0] == 'upsert' and c[1][0] == 'video_still_boxes')
    assert key == ('video_frame_key', 'source', 'ordinal')


def test_the_frames_boxes_of_the_sources_written_are_deleted_first_so_a_replay_holds_one_set(
    log: list[tuple[str, Any]],
) -> None:
    _run(_frames((CAR,), ()), BoxAnalysers({'object': 11}), log)
    kinds = [kind for kind, call in log if kind == 'delete' or call[0] == 'video_still_boxes']
    assert kinds == ['delete', 'upsert']
    (sql, params) = next(call for kind, call in log if kind == 'delete')
    assert 'video_frame_key' in sql
    assert 'source' in sql
    assert [100, 101] in params
    assert ['object'] in params


def test_a_source_the_run_does_not_write_is_neither_deleted_nor_inserted(
    log: list[tuple[str, Any]],
) -> None:
    _run(_frames((CAR, PERSON)), BoxAnalysers({'object': 11}), log)
    assert [r['source'] for r in _stored(log)] == ['object']


def test_nothing_is_written_or_deleted_while_the_choice_keeps_no_stills(
    log: list[tuple[str, Any]],
) -> None:
    _run(_frames((CAR,)), None, log)
    assert _stored(log) == []
    assert 'video_still_boxes' not in repr(log)


def test_the_same_window_twice_sends_the_same_rows(log: list[tuple[str, Any]]) -> None:
    _run(_frames((CAR,)), BoxAnalysers({'object': 11}), log)
    first = list(log)
    log.clear()
    _run(_frames((CAR,)), BoxAnalysers({'object': 11}), log)
    assert log == first


def test_the_kept_stills_hash_is_written_with_its_frame(log: list[tuple[str, Any]]) -> None:
    _run(_frames((CAR,)), None, log)
    rows = next(c[1][1] for c in log if c[0] == 'upsert' and c[1][0] == 'video_frames')
    assert [r['still_sha256'] for r in rows] == ['a' * 64]
