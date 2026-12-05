"""Analysing videos again (``services/library/video/reanalyse.py`` and ``reset_for_analysis``): the videos go back
to the start with their confirmed faces' frames kept, their ledger rows ``pending``, and the first one's job
starts. The reads and writes are replaced by recorders (no database); the real statements are in
``tests/library/test_video_window_store_db.py`` and the plan tests."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import video_dispatch_reads as reads, video_frames
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import to_wire
from src.services.library.video import reanalyse


PROJECT = uuid.uuid4()
SPACE_FRAME = SimpleNamespace(id=uuid.uuid4(), target='video_frame', space_key='pe')
SPACE_FACE = SimpleNamespace(id=uuid.uuid4(), target='face', space_key='arcface')


class _Rows:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Session:
    def __init__(self, log: list[str], droppable: list[int], faces: list[int]) -> None:
        self._log, self._droppable, self._faces = log, droppable, faces

    async def execute(self, statement: Any, params: Any = None) -> _Rows:
        sql = ' '.join(str(statement).split())
        self._log.append(
            sql.split(' WHERE ')[0].split(' FROM ')[0] + ' ' + sql.split(' FROM ')[-1].split()[0]
        )
        if sql.startswith('SELECT video_frame_key'):
            return _Rows([(k,) for k in self._droppable])
        if sql.startswith('SELECT face_key'):
            return _Rows([(k,) for k in self._faces])
        return _Rows([])


def test_a_frame_with_a_confirmed_face_is_the_one_frame_that_is_kept() -> None:
    sql = ' '.join(str(video_frames._DROPPABLE).split())
    assert 'NOT EXISTS' in sql
    assert "fs.person_state = 'confirmed'" in sql


def test_the_dropped_frames_take_their_faces_text_and_vectors_with_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[tuple[str, list[int]]] = []

    async def delete_vectors(_s: Any, _k: int, spaces: Any, keys: Any) -> int:
        deleted.append((spaces[0].target, sorted(keys)))
        return 0

    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)
    log: list[str] = []
    dropped = asyncio.run(
        video_frames.reset_for_analysis(
            _Session(log, [11, 12], [91]),  # type: ignore[arg-type]
            7,
            [5, 5, 6],
            video_frames.WindowSpaces(SPACE_FRAME, SPACE_FACE),  # type: ignore[arg-type]
        )
    )
    assert dropped == 2
    assert deleted == [('video_frame', [11, 12]), ('face', [91])]
    assert [entry.split()[0] for entry in log] == ['SELECT', 'SELECT', 'DELETE', 'DELETE', 'UPDATE']
    assert log[-1].startswith('UPDATE library_videos')


def test_a_reset_leaves_the_face_tracks_and_the_face_ledger_to_their_own_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A track of a kept frame (a confirmed face) stays: the reset touches neither ``video_face_tracks`` nor the
    ledger. The ledger is put back by ``reanalyse.start`` (``face_detector`` pending, ``face_grouping`` forgotten),
    and the people tick cannot read the kept track meanwhile because the video has no grouping row."""

    async def delete_vectors(_s: Any, _k: int, _spaces: Any, _keys: Any) -> int:
        return 0

    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)
    log: list[str] = []
    asyncio.run(
        video_frames.reset_for_analysis(
            _Session(log, [11], [91]),  # type: ignore[arg-type]
            7,
            [5],
            video_frames.WindowSpaces(SPACE_FRAME, SPACE_FACE),  # type: ignore[arg-type]
        )
    )
    assert not [
        entry for entry in log if 'video_face_tracks' in entry or 'analysis_ledger' in entry
    ]


def test_a_reset_of_nothing_writes_nothing() -> None:
    log: list[str] = []
    assert (
        asyncio.run(
            video_frames.reset_for_analysis(_Session(log, [], []), 7, [], None)  # type: ignore[arg-type]
        )
        == 0
    )
    assert log == []


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {
        'reset': [],
        'ledger': [],
        'forgotten': [],
        'jobs': [],
        'live': set(),
        'videos': [],
    }

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    async def selection_scope(*_a: Any) -> Any:
        return object()

    async def resolve(_s: Any, _scope: Any, _selection: Any) -> Any:
        yield SimpleNamespace(photo_keys=[v.photo_key for v in seen['videos']])

    async def videos_among(*_a: Any) -> list[reads.VideoRef]:
        return list(seen['videos'])

    async def live_images(*_a: Any) -> set[str]:
        return set(seen['live'])

    async def primary_spaces(*_a: Any) -> dict[Target, Any]:
        return {Target.VIDEO_FRAME: SPACE_FRAME, Target.FACE: SPACE_FACE}

    async def reset(_s: Any, _lock: int, photos: Any, spaces: Any) -> int:
        seen['reset'].append(list(photos))
        return 0

    async def analyser(_s: Any) -> int:
        return 4

    async def ledger(_s: Any, _p: Any, entries: Any) -> int:
        seen['ledger'] += [(e.photo_key, e.kind, e.state) for e in entries]
        return len(entries)

    async def detector(_s: Any, _spec: Any) -> int:
        return 5

    async def forget(_s: Any, _p: Any, keys: Any, kind: str) -> int:
        seen['forgotten'].append((list(keys), kind))
        return len(keys)

    async def start_job(_s: Any, kind: str, project: Any, **kw: Any) -> Any:
        seen['jobs'].append((kind, kw['params']))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=77)))

    class Factory:
        def __call__(self) -> Any:
            return session()

    monkeypatch.setattr(reanalyse, 'async_session_factory', lambda: Factory())
    monkeypatch.setattr(reanalyse, 'project_tx', project_tx)
    monkeypatch.setattr(reanalyse.photo_acts, 'selection_scope', selection_scope)
    monkeypatch.setattr(reanalyse.query, 'resolve_selection', resolve)
    monkeypatch.setattr(reanalyse.reads, 'videos_among', videos_among)
    monkeypatch.setattr(reanalyse.reads, 'live_images', live_images)
    monkeypatch.setattr(reanalyse, 'primary_spaces', primary_spaces)
    monkeypatch.setattr(reanalyse, 'reset_for_analysis', reset)
    monkeypatch.setattr(reanalyse, 'video_analyser', analyser)
    monkeypatch.setattr(reanalyse, 'record_ledger', ledger)
    monkeypatch.setattr(reanalyse, 'face_detector_analyser', detector)
    monkeypatch.setattr(reanalyse, 'forget_ledger', forget)
    monkeypatch.setattr(reanalyse, 'start_job', start_job)
    monkeypatch.setattr(
        reanalyse, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(lock_key=9))
    )
    return seen


def _ref(n: int) -> reads.VideoRef:
    return reads.VideoRef(n, uuid.UUID(int=n))


def _selection() -> Any:
    return SimpleNamespace()


@pytest.mark.asyncio
async def test_the_chosen_videos_are_reset_set_pending_and_the_first_is_started(
    started: dict[str, Any],
) -> None:
    started['videos'] = [_ref(3), _ref(4)]
    ref = await reanalyse.start(PROJECT, _selection())
    assert started['reset'] == [[3, 4]]
    assert sorted(started['ledger']) == [
        (3, 'face_detector', 'pending'),
        (3, 'video_analysis', 'pending'),
        (4, 'face_detector', 'pending'),
        (4, 'video_analysis', 'pending'),
    ]
    assert started['forgotten'] == [([3, 4], 'face_grouping')]
    assert started['jobs'] == [
        ('library_video_analyse', {'image_id': to_wire(uuid.UUID(int=3)), 'priority': 'fresh'})
    ]
    assert (ref.kind, ref.id) == ('library_video_analyse', str(uuid.UUID(int=77)))


@pytest.mark.asyncio
async def test_a_video_being_analysed_now_is_left_alone(started: dict[str, Any]) -> None:
    started['videos'] = [_ref(3), _ref(4)]
    started['live'] = {to_wire(uuid.UUID(int=3))}
    await reanalyse.start(PROJECT, _selection())
    assert started['reset'] == [[4]]


@pytest.mark.asyncio
async def test_no_video_to_analyse_is_a_refusal(started: dict[str, Any]) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(PROJECT, _selection())
    assert raised.value.status_code == 422
    assert raised.value.detail['error'] == 'no_video_to_analyse'
    assert raised.value.detail['message'] == 'The selection holds no video.'
    assert started['reset'] == []


@pytest.mark.asyncio
async def test_videos_that_all_have_a_live_analysis_say_they_are_already_waiting(
    started: dict[str, Any],
) -> None:
    started['videos'] = [_ref(3), _ref(4)]
    started['live'] = {to_wire(uuid.UUID(int=3)), to_wire(uuid.UUID(int=4))}
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(PROJECT, _selection())
    assert raised.value.status_code == 422
    assert raised.value.detail == {
        'error': 'videos_already_queued',
        'message': '2 videos are already waiting for analysis or being analyzed.',
    }
    assert started['reset'] == []


@pytest.mark.asyncio
async def test_one_video_with_a_live_analysis_is_named_in_the_singular(
    started: dict[str, Any],
) -> None:
    started['videos'] = [_ref(3)]
    started['live'] = {to_wire(uuid.UUID(int=3))}
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(PROJECT, _selection())
    assert raised.value.detail['message'] == (
        '1 video is already waiting for analysis or being analyzed.'
    )


@pytest.mark.asyncio
async def test_a_selection_of_more_than_the_limit_is_refused(
    started: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reanalyse, 'MAX_VIDEOS', 2)
    started['videos'] = [_ref(1), _ref(2), _ref(3)]
    with pytest.raises(RequestRejectedError):
        await reanalyse.start(PROJECT, _selection())
    assert started['reset'] == []
