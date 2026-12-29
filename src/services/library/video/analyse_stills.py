"""One still of a video through the photo engine: the library's plan on the still's JPEG (the same models and
both encoders), the faces, text and quality read the way a photo's are (``ingest_library``).

The video engine decodes and samples; this module only sends each still it was given to the photo engine and
shapes the answer for the window store. Python opens no picture: the JPEG bytes go to the engine as they came.
A still whose analysis fails after the engine call's own retries (``frame_engine.process``) is a
:class:`StillFailure`: the window stores its frame without a vector, faces or text, and the job counts it. An
engine that is down is not a failed still: it raises :class:`PhotoEngineDownError` so the window is not stored
empty.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.clients import frame_engine
from src.clients.photo_path import get_photo_path_client
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.video_frames import FaceWrite, frame_time
from src.domain import colours, frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.derived_keys import POSTER_JPEG, RENDITIONS, rendition_file_name
from src.domain.video_choice import still_branches
from src.domain.wire_ids import to_wire
from src.services import engine_inference
from src.services.core_encoder import encoder_of
from src.services.curation.ingest_gpu_decode import GRID_RENDITION, EngineFailure, call_engine
from src.services.curation.ingest_library import (
    LibraryAnalysers,
    LibraryPhoto,
    library_answer,
    library_rows,
)
from src.services.curation.ingest_pose_items import pose_rows
from src.services.library.encoder_choice import chosen_key
from src.services.models.model_wait import naming_refused_sign_in
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.clients.model_pool import AsyncModelPool
    from src.domain.quality_signals import QualityValues
    from src.domain.video_choice import VideoChoice
    from src.domain.video_track_join import Box
    from src.services.core_encoder import CoreEncoder
    from src.services.library.settings import LibraryValues

logger = get_logger(__name__)

#: The photo engine's whole budget for one still: a worker's long default (``frame_engine.DEADLINE_SECONDS``).
STILL_DEADLINE_S = frame_engine.DEADLINE_SECONDS


class PhotoEngineDownError(RuntimeError):
    """Every still of a window failed because the photo engine did not answer: a retry can fix it."""


def still_plan(
    choice: VideoChoice, values: LibraryValues, *, pose: wire.PoseSpec | None = None
) -> wire.EnginePlan:
    """The plan of a still: the branches of the video's choice (``still_branches``: the whole-frame vector, the
    text, the faces with their vectors, the people's key points with ``pose`` the model's spec) and the quality
    signals the poster pick reads, with the encoder the library chose. No object detector: the objects come from the
    video engine's tracker. A video's text and vectors follow its own choice, not the library's photo choice."""
    return engine_inference.engine_plan(
        list(still_branches(choice)), encoder=encoder_of(chosen_key(values)), pose=pose
    )


#: A still whose dark or bright share is above this (run R5's "exposure bad"), whose Laplacian variance is below
#: :data:`POSTER_MIN_SHARPNESS` (a near-uniform frame) or whose black colour share is at or above
#: :data:`POSTER_MAX_BLACK` is never preferred as a poster to a usable one.
POSTER_MAX_EXPOSURE: Final = 0.25
POSTER_MIN_SHARPNESS: Final = 1.0
#: The strength of the colour ``black`` (``src/domain/colours.py``: the share of the picture, the centre counted
#: double) from which a still is mostly dark. The exposure share counts only pixels at grey 5 or below, so a dim
#: frame (mean luma 14 of 255, 0.17 of its pixels at grey 5 or below) passes it. Measured on the 240 photos of a gate
#: library against the mean luma of their 360 px thumbnail: all 9 photos of mean luma under 16 had a black strength
#: of at least 0.70, and the only others at or above it (3 photos) had a mean luma of at most 21; a photo below 0.70
#: had a mean luma of at least 21.5 and the lit ones had no black strength at all (under 0.35).
POSTER_MAX_BLACK: Final = 0.70


def frame_quality(sharpness: float, exposure: float, black: float = 0.0) -> float:
    """The quality of a still for choosing a poster. A usable still (lit, not near-uniform, not mostly black)
    scores its sharpness (Laplacian variance) less the larger of its dark or bright pixel share and its black
    colour share, always above zero; an unusable one scores below zero, ordered by the same product, so the best
    available is still known when no still is usable. Larger is better; only comparisons within a video matter."""
    exposure = min(max(exposure, 0.0), 1.0)
    black = min(max(black, 0.0), 1.0)
    raw = max(sharpness, 0.0) * (1.0 - max(exposure, black))
    if (
        exposure <= POSTER_MAX_EXPOSURE
        and sharpness >= POSTER_MIN_SHARPNESS
        and black < POSTER_MAX_BLACK
    ):
        return raw
    return raw / (1.0 + raw) - 1.0


def black_share(values: QualityValues) -> float:
    """The strength of the colour ``black`` in a still's colours (0.0 when it is not one of its colours, which
    means under :data:`~src.domain.colours.NEUTRAL_SHARE_MIN`, or when the engine counted none)."""
    black = colours.NAMES.index('black')
    return next((hit.strength for hit in values.colours or () if hit.index == black), 0.0)


def frame_image_id(video_image_id: uuid.UUID, t_s: float) -> str:
    """A 32-hex id for one frame of a video, derived from the video's id and the frame's time, so the face
    ids built from it (``ingest_library.face_id_of``) are the same on a repeated window and differ per frame."""
    return to_wire(uuid.uuid5(video_image_id, f'frame:{round(frame_time(t_s) * 1000)}'))


@dataclass(frozen=True)
class StillBox:
    """A box found in a still, normalized to the displayed frame: an object of the video engine's tracker
    (``track_no`` is the engine's own number, ``0`` for none) or a person of the pose model (with its key points).
    ``class_name`` is as the finder spelled it until the job gives the registry's."""

    source: Literal['object', 'pose']
    class_name: str
    box: tuple[float, float, float, float]
    score: float
    track_no: int = 0
    keypoints: tuple[float, ...] | None = None


@dataclass(frozen=True)
class StillAnalysis:
    """What the photo engine found in one still."""

    vector: Sequence[float] | None
    """The whole-frame vector; ``None`` while the video's choice has ``embed_frame`` off."""
    quality: float | None
    faces: Sequence[FaceWrite]
    face_boxes: Sequence[Box]
    text_lines: Sequence[dict[str, object]]
    pose: Sequence[StillBox] = ()
    """The people the pose model found; empty while the video's choice has ``pose`` off."""


@dataclass(frozen=True)
class StillFailure:
    """A still the photo engine could not analyse; its frame is stored with no analysis."""

    reason: str


class StillAnalyser:
    """Analyses the stills of one video with one plan and the analysers of one library, through ``pool`` (the
    photo engine's pool of this job's event loop: a worker has no app lifespan to hold one)."""

    def __init__(
        self,
        values: LibraryValues,
        choice: VideoChoice,
        *,
        pool: AsyncModelPool,
        video_image_id: uuid.UUID,
        photo_key: int,
        face_analyser: int,
        text_analyser: int,
        pose: wire.PoseSpec | None = None,
    ) -> None:
        self._pool = pool
        self._plan = still_plan(choice, values, pose=pose)
        self._pose = pose
        self._encoder = encoder_of(chosen_key(values))
        self._faces_on = choice.runs('faces')
        self._text_on = choice.runs('ocr')
        self._vector_on = choice.runs('embed_frame')
        self._video = video_image_id
        self._photo_key = photo_key
        self._analysers = LibraryAnalysers(face_analyser, text_analyser, grouping=0, signals=None)

    async def analyse(self, jpeg: bytes, t_s: float) -> StillAnalysis | StillFailure:
        """The still's analysis, or why it has none.

        Raises:
            PhotoEngineDownError: never from one still; :func:`raise_if_down` reads the window's failures.
            EngineCredentialsRefusedError: the engine refused this server's sign-in, which holds for every still.
        """
        try:
            with naming_refused_sign_in():
                eng = await engine_inference.run(
                    jpeg, self._plan, pool=self._pool, deadline_s=STILL_DEADLINE_S
                )
                vector = (
                    engine_inference.frame_vector(eng, self._encoder).tolist()
                    if self._vector_on
                    else None
                )
        except EngineUnavailableError as exc:
            return StillFailure(f'engine_unavailable: {exc}')
        except (engine_inference.ImageRejectedError, UpstreamError) as exc:
            logger.warning('video_still_failed', t_s=t_s, error=type(exc).__name__)
            return StillFailure(type(exc).__name__)
        answer = library_answer(
            eng.answer, eng.width, eng.height, faces_on=self._faces_on, text_on=self._text_on
        )
        values = answer.signals
        photo = LibraryPhoto(
            self._photo_key,
            frame_image_id(self._video, t_s),
            eng.width,
            eng.height,
            dataclasses.replace(answer, signals=None),
        )
        rows = library_rows([photo], self._analysers)
        boxes = [tuple(box) for box in (answer.faces or {}).get('face_boxes', [])]
        try:
            people = self._people(eng)
        except ValueError as exc:  # the pose model names no class for one of its boxes
            logger.warning('video_still_failed', t_s=t_s, error=str(exc))
            return StillFailure(str(exc))
        return StillAnalysis(
            vector=vector,
            quality=None
            if values is None
            else frame_quality(values.sharpness, values.exposure, black_share(values)),
            faces=[FaceWrite(row, None, rows.vectors[row['face_id']]) for row in rows.faces],
            face_boxes=boxes,
            text_lines=rows.text.get(self._photo_key, []),
            pose=people,
        )

    def _people(self, eng: engine_inference.Engine) -> list[StillBox]:
        if self._pose is None:
            return []
        return [
            StillBox('pose', row.label, row.box, row.score, keypoints=row.keypoints)
            for row in pose_rows(eng.outputs, self._pose)
        ]


@dataclass(frozen=True)
class PosterResult:
    """What the photo engine made of the poster still: its renditions are written to the store, and this is
    what the video's own rows keep: the whole-frame vector, the quality signals, the placeholder and the
    grid thumbnail's name."""

    vector: Sequence[float] | None
    """``None`` while the video's choice has ``embed_frame`` off."""
    signals: QualityValues | None
    thumbhash: bytes | None
    aspect: float
    grid_key: str | None


async def poster(
    jpeg: bytes,
    *,
    pool: AsyncModelPool,
    project_key: int,
    image_id: uuid.UUID,
    encoder: CoreEncoder,
    embed: bool,
    deadline_s: float = STILL_DEADLINE_S,
) -> PosterResult | None:
    """The poster still through the photo engine with the three renditions written under the video's id (the
    miss path of a thumbnail reads them back), its vector and its signals; ``None`` when the engine refused
    the picture.

    The engine leaves a rendition that is already in the store alone (a photo's renditions hold the same bytes
    whenever they are made), but a video's poster is picked again by every analysis: the old renditions are
    forgotten first, through the front, or a re-analysis would keep the first poster."""
    derived = wire.DerivedSpec(
        project_key=project_key,
        image_id=to_wire(image_id),
        renditions=tuple(r.name for r in RENDITIONS),
        jpeg_class=POSTER_JPEG,
    )
    plan = engine_inference.engine_plan(
        ['embed_frame', 'signals'] if embed else ['signals'], encoder=encoder
    )
    await get_photo_path_client().forget_derived(project_key, [to_wire(image_id)])
    answer = await call_engine(
        pool,
        jpeg,
        plan,
        caller='video_poster',
        derived=derived,
        tolerate=frozenset({'signals'}),
        deadline_s=deadline_s,
    )
    if isinstance(answer, EngineFailure):
        logger.warning('video_poster_failed', reason=answer.reason)
        return None
    width, height = (int(v) for v in answer.outputs[engine_out.SIZE])
    eng = engine_inference.Engine(answer, width, height)
    names = {bytes(n).decode() for n in answer.outputs.get(engine_out.DERIVED_NAMES, [])}
    grid = rendition_file_name(GRID_RENDITION)
    hashes = answer.outputs.get(engine_out.THUMBHASH)
    return PosterResult(
        vector=engine_inference.frame_vector(eng, encoder).tolist() if embed else None,
        signals=library_answer(answer, width, height, faces_on=False, text_on=False).signals,
        thumbhash=bytes(hashes[0]) if hashes is not None and len(hashes) else None,
        aspect=width / height,
        grid_key=grid if grid in names else None,
    )


def raise_if_down(results: Sequence[StillAnalysis | StillFailure]) -> None:
    """Raise :class:`PhotoEngineDownError` when the window had stills and every one failed because the photo
    engine was unavailable; a window of other failures (a bad JPEG) is stored without analysis."""
    down = [
        r.reason
        for r in results
        if isinstance(r, StillFailure) and r.reason.startswith('engine_unavailable')
    ]
    if results and len(down) == len(results):
        raise PhotoEngineDownError(down[0])
