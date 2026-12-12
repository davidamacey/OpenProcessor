"""The window store against a real PostgreSQL (database tier, pending the wave run), for a PE library and a
MobileCLIP library.

Run: ``.venv/bin/python -m pytest tests/library/test_video_window_store_db.py -m db -q --no-cov``; passes when
every test passes. What is proved (plan 13 VC6 adds the flag, the first window's reset and the isolation of the choice reads): a window stored twice holds every frame once; the frames' vectors land in
the library's video-frame space (a different width and model per encoder); a face keeps its frame and its
track, has a vector in the face space and no ``face_state`` row; the track base is the highest of the three
numberings and the next window's tracks start above it.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.config.settings import TritonModelConfig
from src.db import vector_ddl
from src.db.repos import video_frames, video_track_vectors
from src.db.repos.analysers import face_detector_analyser, photo_text_analyser
from src.db.repos.embedding_spaces import SpaceRow, get_model_version_by_id, list_spaces
from src.db.repos.video_frames import (
    FaceWrite,
    FrameWrite,
    RunStart,
    StoredWindow,
    TrackWrite,
    WindowSpaces,
    WindowWrite,
    flag_for_reanalysis,
    store_window,
    track_base,
)
from src.db.repos.video_reanalysis_reads import choices_of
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
        self.track_space = self._space(Target.VIDEO_TRACK)
        self.track_model = self._track_model()
        self.last = StoredWindow([], 0)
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

    def _track_model(self) -> str | None:
        async def read() -> str | None:
            version = await run_repo(
                'read the version', get_model_version_by_id, self.track_space.model_version_id
            )
            return None if version is None else version.triton_image_model

        return asyncio.run(read())

    def track_vector(self, n: int) -> list[float]:
        v = [0.0] * int(self.track_space.dim)
        v[n % len(v)] = 1.0
        return v

    def vector(self, n: int) -> list[float]:
        v = [0.0] * int(self.frame_space.dim)
        v[n % len(v)] = 1.0
        return v

    def window(
        self,
        times: Sequence[float],
        *,
        base: int = 0,
        analyser: int = 0,
        appearance: list[float] | None = None,
        model: str | None = None,
    ) -> WindowWrite:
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
        tracks = [
            TrackWrite(
                base + 9, 'car', 0.0, 2.0, 1.0, [0.1, 0.1, 0.5, 0.5], 0.9, 3, appearance, model
            )
        ]
        return WindowWrite(frames, tracks, max(times) + 1.0)

    def store(self, window: WindowWrite) -> list[str]:
        async def put(session: Any) -> StoredWindow:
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
                window.start,
            )
            assert self.w.record.lock_key is not None
            return await store_window(
                session,
                self.w.project,
                self.w.record.lock_key,
                self.video,
                rewritten,
                WindowSpaces(self.frame_space, self.face_space, self.track_space, self.track_model),
                text_analyser=text,
            )

        self.last = self.w.run(put)
        return self.last.dropped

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
    assert lab.store(window) == []
    assert lab.store(window) == []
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


def _start(*, reset: bool) -> RunStart:
    return RunStart(
        reset=reset,
        choice={'preset': 'custom', 'models': {'object': None}},
        stages=['embed_frame', 'ocr'],
        sample_every_s=5.0,
    )


def _video_row(lab: Lab) -> tuple[Any, ...]:
    return lab.w.sql(
        'SELECT analysed_choice, analysed_stages, sample_every_s, reanalyse_from_zero, analysed_to_s '
        'FROM library_videos WHERE photo_key = %s',
        lab.video,
    )[0]


def test_flagging_a_video_drops_nothing_and_the_first_window_of_the_new_run_drops_the_old_in_its_own_transaction(
    lab: Lab,
) -> None:
    """Pending the wave run: a flagged video keeps its frames, tracks and vectors until the first window of the
    run is stored; that window's transaction deletes them and writes the new window and the record together."""

    async def flag(session: Any) -> None:
        await flag_for_reanalysis(session, [lab.video])

    window = replace(
        lab.window([0.0, 1.0, 2.0]),
        frames=[
            replace(f, still_key=f'stills/old_{f.t_s}.jpg')
            for f in lab.window([0.0, 1.0, 2.0]).frames
        ],
    )
    lab.store(window)
    lab.w.run(flag)
    assert (lab.count('video_frames'), lab.count('video_object_tracks')) == (3, 1)
    assert _video_row(lab)[3] is True

    first = replace(lab.window([4.0]), start=_start(reset=True))
    dropped = lab.store(first)
    assert sorted(dropped) == ['stills/old_0.0.jpg', 'stills/old_1.0.jpg', 'stills/old_2.0.jpg']
    assert lab.count('video_frames') == 1
    choice, stages, step, flagged, _to = _video_row(lab)
    assert (stages, step, flagged) == (['embed_frame', 'ocr'], 5.0, False)
    assert choice['models'] == {'object': None}
    assert lab.vectors_in(lab.frame_space) == 1, 'the dropped frames took their vectors with them'


def test_a_first_window_that_fails_leaves_the_old_outputs_and_the_flag(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.store(lab.window([0.0, 1.0]))
    lab.w.run(lambda session: flag_for_reanalysis(session, [lab.video]))

    async def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError('the window failed after its reset')

    monkeypatch.setattr(video_frames, 'replace_vectors', boom)
    with pytest.raises(RuntimeError, match='after its reset'):
        lab.store(replace(lab.window([4.0]), start=_start(reset=True)))
    assert lab.count('video_frames') == 2
    assert _video_row(lab)[3] is True


def test_a_resumed_run_stores_no_start(lab: Lab) -> None:
    lab.store(replace(lab.window([0.0]), start=_start(reset=False)))
    lab.store(lab.window([2.0], base=9))
    assert lab.count('video_frames') == 2
    assert _video_row(lab)[1] == ['embed_frame', 'ocr']


def test_the_videos_of_another_project_are_not_read_or_flagged(lab: Lab) -> None:
    other = uuid.uuid4()

    async def read(session: Any) -> list[Any]:
        return await choices_of(session, other, [lab.video])

    assert lab.w.run(read) == []


def _with_vector(lab: Lab, **kw: Any) -> WindowWrite:
    return lab.window([0.0, 1.0], appearance=lab.track_vector(2), model=lab.track_model, **kw)


def test_a_track_vector_lands_once_in_the_video_track_space_however_often_the_window_is_stored(
    lab: Lab,
) -> None:
    """Pending the wave run (R9, R10): one row per track keyed by its ``track_key``."""
    lab.store(_with_vector(lab))
    lab.store(_with_vector(lab))
    assert lab.last.tracks_without_vector == 0
    assert lab.vectors_in(lab.track_space) == 1
    assert lab.w.sql(
        'SELECT count(*) FROM video_object_tracks WHERE photo_key = %s AND track_key IS NOT NULL',
        lab.video,
    ) == [(1,)]
    stored = lab.w.run(
        lambda session: video_track_vectors.read_vector(session, lab.track_space, lab.video, 9)
    )
    assert stored is not None


def test_a_vector_of_another_model_is_stored_without_a_vector_and_counted(lab: Lab) -> None:
    window = lab.window([0.0], appearance=lab.track_vector(2), model='some_other_encoder')
    lab.store(window)
    assert lab.last.tracks_without_vector == 1
    assert lab.count('video_object_tracks') == 1
    assert lab.vectors_in(lab.track_space) == 0


def test_a_flagged_videos_first_window_takes_the_track_vectors_with_the_tracks(lab: Lab) -> None:
    lab.store(_with_vector(lab))
    lab.w.run(lambda session: flag_for_reanalysis(session, [lab.video]))
    lab.store(replace(lab.window([4.0]), start=_start(reset=True)))
    assert lab.vectors_in(lab.track_space) == 0
