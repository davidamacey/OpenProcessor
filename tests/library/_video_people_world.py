"""A library with one analysed video whose faces carry the engine's track numbers (database tier).

The faces are written as the window store writes them (``video_frames.store_window``): a ``faces`` row with its
frame and track, a vector in the face space and **no** ``face_state`` row. The tracks job, the people reads and
the edits are then run on them by the tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from db._library_people_seed import PeopleWorld, new_people_world

from src.db.repos.vectors import VectorRow, insert_vectors


if TYPE_CHECKING:
    import numpy as np
    from sqlalchemy.ext.asyncio import AsyncSession


class VideoWorld:
    def __init__(self, pg: Any, name: str = 'a') -> None:
        self.w: PeopleWorld = new_people_world(pg)
        self.video = self.w.photo(0)
        self.w.sql("UPDATE photos SET media_kind = 'video' WHERE photo_key = %s", self.video)
        self.w.sql(
            'INSERT INTO library_videos (project_id, content_key, path, size_bytes, photo_key, analysed_at) '
            "VALUES (%s, %s, 'source/a.mp4', 10, %s, now())",
            self.w.project, name, self.video,
        )  # fmt: skip
        self.w.pending([self.video])
        self._frames: dict[tuple[float, int], int] = {}

    @property
    def image_id(self) -> Any:
        return self.w.sql('SELECT image_id FROM photos WHERE photo_key = %s', self.video)[0][0]

    def frame(self, t_s: float, segment: int = 0) -> int:
        if (t_s, segment) not in self._frames:
            self._frames[t_s, segment] = self.w.sql(
                'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, %s, %s) '
                'RETURNING video_frame_key',
                self.w.project, self.video, t_s, segment,
            )[0][0]  # fmt: skip
        return self._frames[t_s, segment]

    def face(
        self,
        t_s: float,
        look: np.ndarray,
        track: int | None,
        *,
        quality: float = 0.8,
        segment: int = 0,
    ) -> int:
        """A face of the video at ``t_s`` with its vector; its key."""
        analyser = self.w.sql(
            "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('face_detector', "
            "'people-test', '1', %s) ON CONFLICT DO NOTHING RETURNING analyser_id",
            'e' * 64,
        ) or self.w.sql("SELECT analyser_id FROM analysers WHERE name = 'people-test'")
        key = self.w.sql(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score, '
            "side_px, quality, video_frame_key, track_no) VALUES (%s, %s, gen_random_uuid(), %s, "
            "'{0.1,0.1,0.3,0.3}', %s::real[], 0.9, 80, %s, %s, %s) RETURNING face_key",
            self.w.project, self.video, analyser[0][0], [0.5] * 10, quality, self.frame(t_s, segment), track,
        )[0][0]  # fmt: skip

        async def vector(session: AsyncSession) -> None:
            assert self.w.record.lock_key is not None
            await insert_vectors(
                session,
                self.w.project,
                self.w.record.lock_key,
                self.w.space,
                [VectorRow(key, [float(x) for x in look])],
            )

        self.w.run(vector)
        return key

    def tracks(self) -> list[tuple[int, int, int]]:
        """``(track_no, exemplar_face_key, n_faces)`` of the video."""
        return [
            (r[0], r[1], r[2])
            for r in self.w.sql(
                'SELECT track_no, exemplar_face_key, n_faces FROM video_face_tracks WHERE photo_key = %s '
                'ORDER BY track_no',
                self.video,
            )
        ]

    def states(self) -> list[int]:
        """The faces of the video that have a ``face_state`` row."""
        return [
            r[0]
            for r in self.w.sql(
                'SELECT f.face_key FROM faces f JOIN face_state s ON s.face_key = f.face_key '
                'WHERE f.photo_key = %s ORDER BY 1',
                self.video,
            )
        ]


__all__ = ['VideoWorld']
