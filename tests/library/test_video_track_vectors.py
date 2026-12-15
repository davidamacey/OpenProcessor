"""The appearance vector of an object track on its way into the database (plan 14 section 4.8, card TK11a): which
vectors the window store keeps, which it refuses and counts, what a reset and an erasure delete, and what the engine's
wire becomes. The writers it calls are replaced by recorders, so the statements are counted without a database; the
real statements and their plans run in ``tests/library/test_video_window_store_db.py`` and
``tests/db/test_video_track_vector_plans.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _video_analyse_fakes import ended

from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.db.repos import video_frames, video_track_vectors
from src.db.repos.video_frames import (
    StoredWindow,
    TrackWrite,
    WindowSpaces,
    WindowWrite,
    store_window,
    usable_appearance,
)
from src.services.library.video.analyse_job import _ended
from tests._fake_args import fake_session, fake_space_row


if TYPE_CHECKING:
    from src.services.library.video.analyse_job import Ports as JobPorts


PROJECT = uuid.uuid4()
PHOTO = 41
MODEL = 'pe_crop_encoder'
FRAME_SPACE = SimpleNamespace(id=uuid.uuid4(), target='video_frame', space_key='pe', dim=2)
TRACK_SPACE = SimpleNamespace(id=uuid.uuid4(), target='video_track', space_key='pe', dim=2)


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Session:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self._log = log

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self._log.append((' '.join(str(statement).split()), params))
        return _Rows([])


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    log: list[tuple[str, Any]] = []

    async def upsert_distinct(_s: Any, model: Any, rows: Any, **_kw: Any) -> int:
        log.append(('upsert', (model.__tablename__, [r['track_no'] for r in rows])))
        return len(rows)

    async def write_vectors(_s: Any, _p: Any, _k: Any, space: Any, photo: int, vectors: Any) -> int:
        log.append(
            ('track_vectors', (space.target, photo, {n: list(v) for n, v in vectors.items()}))
        )
        return len(vectors)

    monkeypatch.setattr(video_frames, 'upsert_distinct', upsert_distinct)
    monkeypatch.setattr(video_frames, 'write_vectors', write_vectors)
    return log


def _track(no: int, vector: list[float] | None, model: str | None = MODEL) -> TrackWrite:
    return TrackWrite(no, 'car', 0.0, 2.0, 1.0, [0.1, 0.1, 0.5, 0.5], 0.9, 3, vector, model)


def _store(tracks: list[TrackWrite], spaces: WindowSpaces) -> StoredWindow:
    return asyncio.run(
        store_window(
            fake_session(_Session([])),
            PROJECT,
            7,
            PHOTO,
            WindowWrite([], tracks, 3.0),
            spaces,
            text_analyser=3,
        )
    )


def _spaces(model: str | None = MODEL, *, track: Any = TRACK_SPACE) -> WindowSpaces:
    return WindowSpaces(fake_space_row(FRAME_SPACE), None, track, model)


def test_a_track_with_an_appearance_writes_one_video_track_vector(
    calls: list[tuple[str, Any]],
) -> None:
    stored = _store([_track(5, [1.0, 0.0]), _track(6, None, None)], _spaces())
    assert [c[1] for c in calls if c[0] == 'track_vectors'] == [
        ('video_track', PHOTO, {5: [1.0, 0.0]})
    ]
    assert stored.tracks_without_vector == 0


def test_the_vectors_are_written_after_their_tracks(calls: list[tuple[str, Any]]) -> None:
    _store([_track(5, [1.0, 0.0])], _spaces())
    assert [c[0] for c in calls] == ['upsert', 'track_vectors']


def test_a_vector_of_another_model_is_stored_without_a_vector_and_counted(
    calls: list[tuple[str, Any]],
) -> None:
    stored = _store([_track(5, [1.0, 0.0], 'other_encoder'), _track(6, [0.0, 1.0])], _spaces())
    assert [c[1][2] for c in calls if c[0] == 'track_vectors'] == [{6: [0.0, 1.0]}]
    assert stored.tracks_without_vector == 1
    assert ('upsert', ('video_object_tracks', [5, 6])) in calls, 'the track itself is stored'


def test_a_vector_that_does_not_say_its_model_is_refused() -> None:
    assert not usable_appearance(_track(5, [1.0, 0.0], None), _spaces())
    assert not usable_appearance(_track(5, [1.0, 0.0], ''), _spaces())


def test_a_vector_of_another_width_is_refused_before_the_column_would_refuse_it() -> None:
    assert not usable_appearance(_track(5, [1.0, 0.0, 0.0]), _spaces())
    assert usable_appearance(_track(5, [1.0, 0.0]), _spaces())


def test_a_library_with_no_track_space_stores_the_tracks_and_counts_the_vectors(
    calls: list[tuple[str, Any]],
) -> None:
    stored = _store([_track(5, [1.0, 0.0])], _spaces(None, track=None))
    assert not [c for c in calls if c[0] == 'track_vectors']
    assert stored.tracks_without_vector == 1


def test_a_track_with_no_vector_is_not_counted(calls: list[tuple[str, Any]]) -> None:
    stored = _store([_track(5, None, None)], _spaces())
    assert not [c for c in calls if c[0] == 'track_vectors']
    assert stored.tracks_without_vector == 0


def test_a_reset_deletes_the_track_vectors_before_the_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def delete_for_videos(_s: Any, _k: int, space: Any, photos: Any) -> int:
        order.append(f'vectors:{space.target}:{list(photos)}')
        return 0

    async def delete_vectors(*_a: Any) -> int:
        return 0

    monkeypatch.setattr(video_frames, 'delete_for_videos', delete_for_videos)
    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)

    class Session(_Session):
        async def execute(self, statement: Any, params: Any = None) -> Any:
            sql = ' '.join(str(statement).split())
            if sql.startswith('DELETE FROM video_object_tracks'):
                order.append('tracks')
            return await super().execute(statement, params)

    asyncio.run(
        video_frames.reset_for_analysis(
            fake_session(Session([])),
            7,
            [5, 5, 6],
            _spaces(),
        )
    )
    assert order == ['vectors:video_track:[5, 6]', 'tracks']


def test_a_reset_of_a_library_with_no_track_space_deletes_no_track_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(*_a: Any) -> int:
        raise AssertionError('no track space, nothing to delete')

    monkeypatch.setattr(video_frames, 'delete_for_videos', boom)
    asyncio.run(
        video_frames.reset_for_analysis(
            fake_session(_Session([])),
            7,
            [5],
            _spaces(None, track=None),
        )
    )


def test_the_wire_fields_become_the_tracks_vector_and_model() -> None:
    class Ports:
        async def class_names(self, names: list[str]) -> dict[str, str]:
            return {n: n for n in names}

    plain = ended(1)
    with_vector = ended(2)
    with_vector.appearance.extend([0.6, 0.8])
    with_vector.appearance_model = MODEL
    tracks = asyncio.run(_ended(cast('JobPorts', Ports()), [plain, with_vector]))
    assert (tracks[0].appearance, tracks[0].appearance_model) == (None, None)
    assert tracks[1].appearance_model == MODEL
    assert tracks[1].appearance == pytest.approx([0.6, 0.8])


def test_the_wire_message_has_the_two_fields_the_plan_names() -> None:
    fields = {f.name: f.number for f in pb.TrackEnded.DESCRIPTOR.fields}
    assert fields['appearance'] == 9
    assert fields['appearance_model'] == 10
    assert pb.TrackEnded.DESCRIPTOR.fields_by_name['appearance'].is_repeated


def test_nearest_is_bounded_and_refuses_a_k_outside_the_bound() -> None:
    space: Any = SimpleNamespace(vector_table='vec.v12_k_pe_v1')
    for k in (0, video_track_vectors.MAX_NEAREST + 1):
        with pytest.raises(ValueError, match='k must be'):
            asyncio.run(
                video_track_vectors.nearest_tracks(
                    fake_session(),  # refused before the session is touched
                    PROJECT,
                    space,
                    '[1,0]',
                    k=k,
                )
            )
