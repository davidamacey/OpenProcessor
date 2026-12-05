"""Fakes for the video analysis job: a recorded-stream engine, an in-memory video database, a store and a
job context. The job's flow (windows, resume, refusals, kept stills, retries) runs against them with no
database, no engine and no GPU; the real statements are tested apart."""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.clients import video_engine as client
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.db.repos.video_frames import VideoJobFacts, WindowWrite, frame_time
from src.services.library.video.analyse_job import CopyState, Ports
from src.services.library.video.analyse_stills import PosterResult, StillAnalysis, StillFailure


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Sequence

IMAGE_ID = uuid.UUID(int=0xABC)
PHOTO = 7


def facts(**kw: Any) -> VideoJobFacts:
    base: dict[str, Any] = {
        'photo_key': PHOTO, 'video_key': 3, 'image_id': IMAGE_ID, 'width': 1920, 'height': 1080,
        'size_bytes': 10_000, 'path': 'store/projects/1/a.mp4', 'source_state': 'present',
        'duration_s': 90.0, 'frame_rate': 30.0, 'rotation_deg': 0, 'analysed_to_s': None,
        'analysed_at': None, 'trashed': False,
    }  # fmt: skip
    return VideoJobFacts(**{**base, **kw})


def still_event(
    t_s: float,
    faces: Sequence[tuple[int, tuple[float, float, float, float]]] = (),
    objects: Sequence[tuple[int, str, tuple[float, float, float, float]]] = (),
) -> pb.AnalyseEvent:
    def box(b: tuple[float, float, float, float]) -> pb.Box:
        return pb.Box(x1=b[0], y1=b[1], x2=b[2], y2=b[3])

    return pb.AnalyseEvent(
        still=pb.Still(
            t_s=t_s,
            jpeg=f'jpeg-{t_s}'.encode(),
            width=640,
            height=360,
            faces=[
                pb.TrackedBox(track_no=n, class_name='face', box=box(b), score=0.9)
                for n, b in faces
            ],
            objects=[
                pb.TrackedBox(track_no=n, class_name=c, box=box(b), score=0.9)
                for n, c, b in objects
            ],
        )
    )


def end_event(
    no: int,
    start_s: float,
    end_s: float,
    *,
    done: bool = False,
    tracks: Sequence[pb.TrackEnded] = (),
) -> pb.AnalyseEvent:
    return pb.AnalyseEvent(
        window_end=pb.WindowEnd(
            window_no=no, start_s=start_s, end_s=end_s, done=done, tracks=list(tracks)
        )
    )


def ended(track_no: int, name: str = 'person') -> pb.TrackEnded:
    return pb.TrackEnded(
        track_no=track_no, class_name=name, start_s=0.0, end_s=2.0, best_t_s=1.0,
        best_box=pb.Box(x1=0.1, y1=0.1, x2=0.4, y2=0.4), score=0.8, n_frames=3,
    )  # fmt: skip


@dataclass
class Script:
    """One ``Analyse`` call: the events it plays, then an error it raises (or nothing)."""

    events: Sequence[pb.AnalyseEvent] = ()
    then: Exception | None = None


class FakeEngine:
    def __init__(
        self, scripts: Sequence[Script], *, slots_free: int = 3, ready: bool = True
    ) -> None:
        self.scripts = list(scripts)
        self.requests: list[pb.AnalyseRequest] = []
        self.urls: list[str] = []
        self.cancelled: list[str] = []
        self.event_waits: list[float] = []
        self._status = pb.EngineStatus(ready=ready, slots_total=16, slots_free=slots_free)

    def set_status(self, status: pb.EngineStatus) -> None:
        self._status = status

    async def statuses(self) -> list[client.ReplicaStatus]:
        return [client.ReplicaStatus('engine-a:50051', self._status)]

    async def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]:
        self.requests.append(request)
        self.urls.append(url)
        self.event_waits.append(event_wait_s)
        script = self.scripts.pop(0)
        for event in script.events:
            yield event
        if script.then is not None:
            raise script.then

    async def cancel(self, url: str, video_ref: str) -> None:
        self.cancelled.append(video_ref)

    async def close(self) -> None:
        return None


class FakeDb:
    """What the database would hold, with the upsert and offset rules of the real statements."""

    def __init__(self, video: VideoJobFacts | None = None) -> None:
        self.video = video or facts()
        self.frames: dict[float, Any] = {}
        self.faces: list[tuple[float, Any]] = []
        self.tracks: dict[int, Any] = {}
        self.windows = 0
        self.ledger: tuple[str, str | None] | None = None
        self.finished: tuple[float | None, PosterResult | None, str] | None = None
        self.copy_ready = False
        self.copy_requests = 0
        self.copy_ready_after_request = False
        self.copy_failed = False

    async def facts(self) -> VideoJobFacts | None:
        return self.video

    async def resume(self, photo_key: int) -> tuple[int, int]:
        numbers = list(self.tracks) + [f.track_no for _, f in self.faces if f.track_no]
        segments = [f.segment_no for f in self.frames.values()]
        return max(numbers, default=0), max(segments, default=-1) + 1

    async def write_window(self, photo_key: int, write: WindowWrite) -> None:
        self.windows += 1
        for frame in write.frames:
            self.frames[frame_time(frame.t_s)] = frame
            self.faces = [(t, f) for t, f in self.faces if t != frame_time(frame.t_s)]
            self.faces += [(frame_time(frame.t_s), f) for f in frame.faces]
        for track in write.tracks:
            self.tracks[track.track_no] = track
        self.video = facts(
            **{
                **self.video.__dict__,
                'analysed_to_s': max(self.video.analysed_to_s or 0.0, write.analysed_to_s),
            }
        )

    async def refuse(self, photo_key: int, code: str) -> None:
        self.ledger = ('failed', code)

    async def mark_waiting_for_copy(self, photo_key: int) -> None:
        self.ledger = ('pending', 'analysis_copy')

    async def analysis_copy_ready(self) -> bool:
        return self.copy_ready

    async def request_analysis_copy(self) -> CopyState:
        self.copy_requests += 1
        self.copy_ready = self.copy_ready_after_request
        if self.copy_failed:
            return 'failed'
        return 'ready' if self.copy_ready else 'preparing'

    async def finish_video(
        self, photo_key: int, poster_t_s: float | None, poster: PosterResult | None, route: str
    ) -> None:
        self.finished = (poster_t_s, poster, route)
        self.ledger = ('done', None)


class FakeBlobs:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.deleted: list[str] = []

    def write(self, key: str, data: bytes) -> None:
        self.files[key] = data

    def read(self, key: str) -> bytes:
        return self.files[key]

    def delete(self, key: str) -> None:
        self.deleted.append(key)
        self.files.pop(key, None)


class FakeCtx:
    """A job context whose control flags a test sets; the checkpoint is kept as written."""

    def __init__(self, resume_from: dict[str, Any] | None = None) -> None:
        self.resume_from = resume_from
        self.checkpoints: list[dict[str, Any]] = []
        self.pause_after: int | None = None
        self.slice_after: int | None = None
        self.cancel_after: int | None = None

    def _after(self, n: int | None) -> bool:
        return n is not None and len(self.checkpoints) >= n

    def cancelled(self) -> bool:
        return self._after(self.cancel_after)

    def paused(self) -> bool:
        return self._after(self.pause_after)

    def slice_due(self) -> bool:
        return self._after(self.slice_after)

    async def checkpoint(self, cursor: Any) -> None:
        self.checkpoints.append(dict(cursor))

    async def progress(self, *args: Any, **kw: Any) -> None:
        return None


def analysis(
    t_s: float,
    *,
    quality: float = 1.0,
    faces: Sequence[tuple[float, float, float, float]] = (),
    vector: Sequence[float] | None = None,
) -> StillAnalysis:
    from src.db.repos.video_frames import FaceWrite

    rows = [
        FaceWrite(
            {'face_id': uuid.uuid5(IMAGE_ID, f'{t_s}:{i}'), 'bbox': list(b)}, None, [1.0, 0.0]
        )
        for i, b in enumerate(faces)
    ]
    return StillAnalysis(
        vector=vector or [1.0, 0.0],
        quality=quality,
        faces=rows,
        face_boxes=list(faces),
        text_lines=[],
    )


@dataclass
class World:
    """Everything one test needs: the ports and the fakes behind them."""

    engine: FakeEngine
    db: FakeDb
    blobs: FakeBlobs = field(default_factory=FakeBlobs)
    sleeps: list[float] = field(default_factory=list)
    analyses: dict[float, StillAnalysis | StillFailure] = field(default_factory=dict)
    follow_ups_made: int = 0
    refused_follow_ups_made: int = 0
    paths: list[str] = field(default_factory=list)

    def ports(self) -> Ports:
        async def analyse_still(jpeg: bytes, t_s: float) -> StillAnalysis | StillFailure:
            return self.analyses.get(t_s, analysis(t_s))

        async def poster(jpeg: bytes) -> PosterResult | None:
            return PosterResult([0.5, 0.5], None, b'hash', 16 / 9, 'grid_360.jpg')

        async def follow_ups(analysed: bool) -> dict[str, list[str]]:
            if analysed:
                self.follow_ups_made += 1
            else:
                self.refused_follow_ups_made += 1
            return {'queued': [], 'not_registered': ['library_video_tracks']}

        async def class_names(names: Sequence[str]) -> dict[str, str]:
            return {n: n.title() for n in names}

        @contextlib.asynccontextmanager
        async def media_path(route: str) -> AsyncIterator[str]:
            self.paths.append(route)
            yield f'/data/{route}.mp4'

        async def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)

        return Ports(
            engine=self.engine,
            db=self.db,
            blobs=self.blobs,
            analyse_still=analyse_still,
            poster_call=poster,
            follow_ups=follow_ups,
            class_names=class_names,
            media_path=media_path,
            still_key=lambda t_s: f'stills/{t_s:06.1f}.jpg',
            face_analysis=True,
            sleep=sleep,
        )


def unavailable(detail: str = 'down', resume_at_s: float | None = None) -> Exception:
    return client.VideoEngineUnavailableError(detail, resume_at_s)
