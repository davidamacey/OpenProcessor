"""One analysis window turned into rows: the engine's stills and ended tracks plus what the photo engine
found in each still become the :class:`~src.db.repos.video_frames.WindowWrite` the store writes, and the
list of stills to keep on disk.

Pure of the database and the engines: the job gives it the analysed stills and it decides the segment and
motion of each frame (``still_shapes``), the track of each face (``join_faces``), which stills are kept and
which poster candidate falls. A still is kept when it holds a face or is the best-quality still so far in the
first third of the video (the poster candidate) or the best-quality still anywhere (the fallback, for a video
without a usable still early); every other still never reaches the store.

A poster candidate is never next to a scene cut: a cut lies between two sampled stills (a new segment starts at
the second), and the two stills on either side of it can show a dissolve, a fade or half of a flash. The candidate
is held as ``pending`` until the next still shows whether a cut follows it. When every candidate is next to a cut
the fallback is the poster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos.video_frames import FaceWrite, FrameWrite, TrackWrite, WindowWrite
from src.domain.video_analysis import StillShape, still_shapes
from src.domain.video_track_join import TrackedFace, join_faces
from src.services.library.video.analyse_stills import StillAnalysis, StillFailure


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.domain.video_track_join import Box

FIRST_THIRD: float = 1 / 3


@dataclass(frozen=True)
class EngineStill:
    """A still of the video engine with the faces it tracked in it (the engine's own numbers)."""

    t_s: float
    jpeg: bytes
    faces: Sequence[TrackedFace]
    analysis: StillAnalysis | StillFailure


@dataclass(frozen=True)
class EndedTrack:
    """A track the engine ended, with the class name as the registry spells it."""

    track_no: int
    class_name: str
    start_s: float
    end_s: float
    best_t_s: float
    best_box: Sequence[float]
    score: float
    n_frames: int


@dataclass
class Pick:
    """The best-quality still seen so far under one rule (``None`` time: none yet)."""

    t_s: float | None = None
    quality: float = float('-inf')
    key: str | None = None
    face: bool = False
    """The still is also kept for a face, so it is never deleted when a better candidate replaces it."""

    def beats(self, quality: float) -> bool:
        return self.t_s is None or quality > self.quality

    def take(self, t_s: float, quality: float, key: str, *, face: bool) -> None:
        self.t_s, self.quality, self.key, self.face = t_s, quality, key, face

    def wire(self) -> dict[str, object] | None:
        """``None`` for no still yet: its quality is -inf, which JSON (and jsonb) cannot hold."""
        if self.t_s is None:
            return None
        return {'t_s': self.t_s, 'quality': self.quality, 'key': self.key, 'face': self.face}

    @classmethod
    def load(cls, saved: Mapping[str, Any] | None) -> Pick:
        if not saved or saved.get('key') is None:
            return cls()
        return cls(
            float(saved['t_s']), float(saved['quality']), str(saved['key']), bool(saved['face'])
        )


@dataclass
class Carry:
    """What one window passes to the next: the last vector (for motion) and segment of the run, the poster
    candidate (the best still of the first third that has no cut next to it), the still that waits for the next
    still to say whether a cut follows it, the fallback (the best still anywhere, kept for a video whose first
    third had no usable still) and how many stills had no analysis."""

    last_vector: Sequence[float] | None = None
    segment_no: int = 0
    prev_segment: int | None = None
    """The segment of the last analysed still (``None`` before the first); a different one on the next still is a cut."""
    poster: Pick = field(default_factory=Pick)
    pending: Pick = field(default_factory=Pick)
    """A would-be poster candidate whose next still has not arrived: kept on disk until it is known to have no cut after it."""
    fallback: Pick = field(default_factory=Pick)
    failed_stills: int = 0

    def poster_pick(self) -> Pick:
        """The poster: the best usable still of the first third with no cut next to it, else the best still
        anywhere. Call :meth:`settle` first at the end of the video."""
        return self.poster if self.poster.key is not None else self.fallback

    def deletable(self, gone: Pick) -> list[str]:
        """The key of a pick that lost its place, unless a face keeps it or another pick still holds it."""
        held = {self.poster.key, self.fallback.key, self.pending.key}
        if gone.key is None or gone.face or gone.key in held:
            return []
        return [gone.key]

    def resolve_pending(self, *, cut_follows: bool) -> list[str]:
        """The next still has arrived: the pending still is a poster candidate when no cut follows it, else it is
        dropped. Returns the keys of the stills that lost their place (to delete after the commit)."""
        waiting = self.pending
        if waiting.t_s is None or waiting.key is None:
            return []
        self.pending = Pick()
        if cut_follows or not self.poster.beats(waiting.quality):
            return self.deletable(waiting)
        replaced = Pick(self.poster.t_s, self.poster.quality, self.poster.key, self.poster.face)
        self.poster.take(waiting.t_s, waiting.quality, waiting.key, face=waiting.face)
        return self.deletable(replaced)

    def settle(self) -> list[str]:
        """The video has ended: nothing follows the pending still, so no cut does."""
        return self.resolve_pending(cut_follows=False)


@dataclass(frozen=True)
class Assembled:
    write: WindowWrite
    to_write: Mapping[str, bytes]
    """Still keys to write before the transaction, with their JPEG bytes."""
    to_delete: Sequence[str]
    """Keys of poster candidates the window superseded: deleted after the commit."""


def _faces_with_tracks(still: EngineStill, base: int) -> list[FaceWrite]:
    analysis = still.analysis
    if not isinstance(analysis, StillAnalysis):
        return []
    boxes: list[Box] = [(b[0], b[1], b[2], b[3]) for b in analysis.face_boxes]
    tracks = join_faces(still.faces, boxes)
    return [
        FaceWrite(face.row, None if track is None else base + track, face.vector)
        for face, track in zip(analysis.faces, tracks, strict=True)
    ]


def assemble_window(
    stills: Sequence[EngineStill],
    ended: Sequence[EndedTrack],
    *,
    base: int,
    carry: Carry,
    duration_s: float,
    end_s: float,
    still_key: Callable[[float], str],
) -> Assembled:
    """The rows of a window and the stills it keeps; ``carry`` is updated for the next window.

    ``base`` offsets the engine's track numbers (``0`` for a first run, the stored maximum for a resume).
    """
    vectors = [
        s.analysis.vector
        for s in stills
        if isinstance(s.analysis, StillAnalysis) and s.analysis.vector is not None
    ]
    shapes = iter(still_shapes(vectors, first_segment=carry.segment_no, previous=carry.last_vector))
    frames: list[FrameWrite] = []
    to_write: dict[str, bytes] = {}
    to_delete: list[str] = []
    for still in stills:
        analysis = still.analysis
        if not isinstance(analysis, StillAnalysis):
            carry.failed_stills += 1
            frames.append(FrameWrite(still.t_s, carry.segment_no, None, None, None, None, [], []))
            continue
        # with no whole-frame vector (embed_frame off) a still has no motion and starts no segment, so no cut
        shape = next(shapes) if analysis.vector is not None else StillShape(carry.segment_no, None)
        cut_before = carry.prev_segment is not None and shape.segment_no != carry.prev_segment
        to_delete.extend(
            k for k in carry.resolve_pending(cut_follows=cut_before) if k not in to_delete
        )
        carry.segment_no = carry.prev_segment = shape.segment_no
        if analysis.vector is not None:
            carry.last_vector = analysis.vector
        faces = _faces_with_tracks(still, base)
        key = _keep(still, analysis, faces, cut_before, carry, duration_s, still_key, to_delete)
        if key is not None:
            to_write[key] = still.jpeg
        frames.append(
            FrameWrite(
                still.t_s,
                shape.segment_no,
                analysis.quality,
                shape.motion,
                key,
                analysis.vector,
                faces,
                analysis.text_lines,
            )
        )
    tracks = [
        TrackWrite(
            base + t.track_no, t.class_name, t.start_s, t.end_s, t.best_t_s, t.best_box, t.score,
            t.n_frames,
        )
        for t in ended
    ]  # fmt: skip
    return Assembled(WindowWrite(frames, tracks, end_s), to_write, to_delete)


def _keep(
    still: EngineStill,
    analysis: StillAnalysis,
    faces: Sequence[FaceWrite],
    cut_before: bool,
    carry: Carry,
    duration_s: float,
    still_key: Callable[[float], str],
    to_delete: list[str],
) -> str | None:
    """The key to keep this still under, or ``None``.

    A still is kept for a face, as the best usable still of the first third so far with no cut before it (the
    poster candidate, held as ``pending`` until the next still shows that no cut follows), or as the best still
    so far anywhere (the fallback: a dark or near-uniform still has a quality of zero or less, so it is only ever
    the fallback). A pick it replaces is deleted after the commit unless it was kept for a face too or another
    pick still holds it.
    """
    quality = analysis.quality
    candidate = (
        quality is not None
        and quality > 0.0
        and not cut_before
        and still.t_s <= duration_s * FIRST_THIRD
        and carry.poster.beats(quality)
    )
    fallback = quality is not None and carry.fallback.beats(quality)
    if not faces and not candidate and not fallback:
        return None
    key = still_key(still.t_s)
    if quality is not None:
        replaced = Pick(
            carry.fallback.t_s, carry.fallback.quality, carry.fallback.key, carry.fallback.face
        )
        if candidate:
            carry.pending.take(still.t_s, quality, key, face=bool(faces))
        if fallback:
            carry.fallback.take(still.t_s, quality, key, face=bool(faces))
            to_delete.extend(k for k in carry.deletable(replaced) if k not in to_delete)
    return key
