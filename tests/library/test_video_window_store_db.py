"""The window store against a real PostgreSQL (database tier, pending the wave run), for a PE library and a
MobileCLIP library.

Run: ``.venv/bin/python -m pytest tests/library/test_video_window_store_db.py -m db -q --no-cov``; passes when
every test passes. What is proved: a window stored twice holds every frame once; the frames' vectors land in
the library's video-frame space (a different width and model per encoder); a face keeps its frame and its
track, has a vector in the face space and no ``face_state`` row; the track base is the highest of the three
numberings and the next window's tracks start above it.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.config.settings import TritonModelConfig
from src.db import vector_ddl
from src.db.repos.analysers import face_detector_analyser, photo_text_analyser
from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.db.repos.video_frames import (
    FaceWrite,
    FrameWrite,
    TrackWrite,
    WindowSpaces,
    WindowWrite,
    store_window,
    track_base,
)
from src.domain.embedding_spaces import Role, Target
from src.services import engine_inference
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = pytest.mark.db


class Lab:
    def __init__(self, pg: Any, encoder: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', encoder)
        self.w: PeopleWorld = new_people_world(pg)
        self.frame_space = self._space(Target.VIDEO_FRAME)
        self.face_space = self._space(Target.FACE)
        self.video = self.w.photo(0)
        self.w.sql("UPDATE photos SET media_kind = 'video' WHERE photo_key = %s", self.video)
        self.w.sql(
            'INSERT INTO library_videos (project_id, content_key, path, size_bytes, photo_key) '
            "VALUES (%s, 'k', 'source/a.mp4', 10, %s)",
            self.w.project,
            self.video,
        )

    def _space(self, target: Target) -> SpaceRow:
        async def read() -> SpaceRow:
            spaces = await run_repo('read the spaces', list_spaces, self.w.project, target=target)
            return next(s for s in spaces if s.role == Role.PRIMARY.value)

        return asyncio.run(read())

    def vector(self, n: int) -> list[float]:
        v = [0.0] * int(self.frame_space.dim)
        v[n % len(v)] = 1.0
        return v

    def window(self, times: Sequence[float], *, base: int = 0, analyser: int = 0) -> WindowWrite:
        frames = []
        for t in times:
            faces = []
            if t == times[0]:
                face_vector = [0.0] * int(self.face_space.dim)
                face_vector[0] = 1.0
                faces = [
                    FaceWrite(
                        {
                            'face_id': uuid.uuid5(uuid.UUID(int=self.video), f'face:{t}'),
                            'analyser_id': analyser,
                            'bbox': [0.1, 0.1, 0.3, 0.3],
                            'landmarks': [0.1] * 10,
                            'det_score': 0.9,
                            'quality': 0.8,
                            'sharpness': 3.0,
                            'yaw_deg': 0.0,
                            'eyes_open': None,
                            'side_px': 80,
                            'person_item_key': None,
                        },
                        base + 3,
                        face_vector,
                    )
                ]
            frames.append(FrameWrite(t, 0, 0.5, None, None, self.vector(int(t)), faces, []))
        tracks = [TrackWrite(base + 9, 'car', 0.0, 2.0, 1.0, [0.1, 0.1, 0.5, 0.5], 0.9, 3)]
        return WindowWrite(frames, tracks, max(times) + 1.0)

    def store(self, window: WindowWrite) -> int:
        async def put(session: Any) -> int:
            face = await face_detector_analyser(
                session, engine_inference.face_spec(engine_inference.FACE_CONFIDENCE)
            )
            text = await photo_text_analyser(session, engine_inference.ocr_spec())
            rewritten = WindowWrite(
                [
                    FrameWrite(
                        f.t_s,
                        f.segment_no,
                        f.quality,
                        f.motion,
                        f.still_key,
                        f.vector,
                        [
                            FaceWrite({**g.row, 'analyser_id': face}, g.track_no, g.vector)
                            for g in f.faces
                        ],
                        f.text_lines,
                    )
                    for f in window.frames
                ],
                window.tracks,
                window.analysed_to_s,
            )
            assert self.w.record.lock_key is not None
            return await store_window(
                session,
                self.w.project,
                self.w.record.lock_key,
                self.video,
                rewritten,
                WindowSpaces(self.frame_space, self.face_space),
                text_analyser=text,
            )

        return self.w.run(put)

    def count(self, table: str) -> int:
        return int(
            self.w.sql(f'SELECT count(*) FROM {table} WHERE photo_key = %s', self.video)[0][0]
        )

    def vectors_in(self, space: SpaceRow) -> int:
        assert self.w.record.lock_key is not None
        table = vector_ddl.qualified_of(self.w.record.lock_key, space)
        return int(self.w.sql(f'SELECT count(*) FROM {table}')[0][0])


@pytest.fixture(params=['pe', 'mobileclip'])
def lab(request: pytest.FixtureRequest, pg: Any, bound_async_engine: Any, monkeypatch: Any) -> Lab:
    return Lab(pg, request.param, monkeypatch)


def test_a_window_stored_twice_holds_every_frame_once(lab: Lab) -> None:
    window = lab.window([0.0, 1.0, 2.0])
    assert lab.store(window) == 3
    assert lab.store(window) == 3
    assert lab.count('video_frames') == 3
    assert lab.count('video_object_tracks') == 1
    assert lab.w.sql(
        'SELECT analysed_to_s FROM library_videos WHERE photo_key = %s', lab.video
    ) == [(3.0,)]


def test_the_frame_vectors_land_in_the_libraries_video_frame_space(lab: Lab) -> None:
    lab.store(lab.window([0.0, 1.0, 2.0]))
    lab.store(lab.window([0.0, 1.0, 2.0]))
    assert lab.vectors_in(lab.frame_space) == 3


def test_a_face_keeps_its_frame_and_track_and_has_no_state_row(lab: Lab) -> None:
    lab.store(lab.window([0.0, 1.0]))
    ((frame_key, track),) = lab.w.sql(
        'SELECT video_frame_key, track_no FROM faces WHERE photo_key = %s', lab.video
    )
    assert track == 3
    assert (frame_key,) == lab.w.sql(
        'SELECT video_frame_key FROM video_frames WHERE photo_key = %s AND t_s = 0', lab.video
    )[0]
    assert lab.vectors_in(lab.face_space) == 1
    assert lab.w.sql(
        'SELECT count(*) FROM face_state s JOIN faces f ON f.face_key = s.face_key WHERE f.photo_key = %s',
        lab.video,
    ) == [(0,)]


def test_the_track_base_is_the_highest_of_the_three_numberings(lab: Lab) -> None:
    async def base(session: Any) -> int:
        return await track_base(session, lab.video)

    assert lab.w.run(base) == 0
    lab.store(lab.window([0.0, 1.0]))  # a face track 3 and an object track 9
    assert lab.w.run(base) == 9
    lab.store(lab.window([2.0, 3.0], base=9))  # the next window offsets the engine's numbers by 9
    assert lab.w.run(base) == 18
