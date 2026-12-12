"""The numbers of video analysis (chapter 14, ``INTERFACE.md`` D3, D5 and section 6).

Sampling is research run RV2's result (``docs/research/video_sampling.md``, option B). The engine
reads the same values through the request it is sent, so a value here is the one place it is
written in Python.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Sequence


#: A frame is sampled every this many seconds (D3). RV2 measured no gain from a scene-change sample
#: on either encoder, so there is none: no scene constant exists.
SAMPLE_EVERY_S: Final = 2.0
#: Two matching frames at most this many steps apart are one span: consecutive samples, with the room one missed
#: sample leaves.
GAP_STEPS: Final = 1.5
#: At most this many sampled frames per video (D3); a longer video widens the step.
MAX_FRAMES_PER_VIDEO: Final = 900

#: One storyboard tile every this many seconds, at most ``STORYBOARD_MAX_TILES`` tiles (D5).
STORYBOARD_EVERY_S: Final = 2.0
STORYBOARD_MAX_TILES: Final = 200
STORYBOARD_TILE_WIDTH_PX: Final = 160
#: Tiles are packed 10 x 10 into one JPEG sheet (D5).
STORYBOARD_SHEET_COLUMNS: Final = 10
STORYBOARD_SHEET_ROWS: Final = 10
STORYBOARD_SHEET_TILES: Final = STORYBOARD_SHEET_COLUMNS * STORYBOARD_SHEET_ROWS
#: The version of the storyboard job's method: part of a storyboard attempt's identity (``prepare_retry.storyboard_digest``),
#: so a failure the job filed as final under an older method is tried again after an upgrade, and recorded in the stored
#: storyboard (``library_videos.storyboard``), so the nightly check makes again every storyboard built under an older
#: method. Raised when the job changes how it writes a storyboard.
#: ``2``: key frames decoded on NVDEC on the remux worker (``unsupported_input`` of the first method was not final).
#: ``3``: the tile slots count from the file's start (``start_time=0``), so tile ``n`` is the frame at cue ``n``.
#: ``4``: a portrait clip's tiles keep its display shape (tall tiles, never padded to a landscape box), so a storyboard
#: made earlier for a portrait video is made again.
STORYBOARD_VERSION: Final = '4'

#: The ledger refusals of a video's analysis that a later night may re-open (the frozen list of migration 0075's
#: partial index ``ix_analysis_ledger_reopen``; a test pins the two equal).
REOPEN_REASONS: Final = (
    'video_choice_invalid',
    'model_missing',
    'video_engine_lacks_tasks',
    'video_tasks_rejected',
    'would_drop_outputs',
)

#: A window: at most this much media time and this many sampled frames per engine call (section 6).
WINDOW_MAX_S: Final = 60.0
WINDOW_MAX_FRAMES: Final = 64

#: Refusals of section 6: a video longer than this, a frame larger than this on a side, or a window
#: whose decode errors exceed this share of its frames.
MAX_DURATION_S: Final = 6 * 3600
MAX_FRAME_SIDE_PX: Final = 8192
CORRUPT_WINDOW_SHARE: Final = 0.01
#: The parameter the analysis copy job sets on the analysis it starts when the copy could not be made: the
#: analysis then refuses the video by the engine's own word instead of asking for the copy again.
COPY_FAILED_PARAM: Final = 'analysis_copy'
COPY_FAILED: Final = 'failed'

#: Face crops of a video face (section 6): at most this many per sampled frame, this wide.
FACE_CROPS_PER_FRAME: Final = 8
FACE_CROP_WIDTH_PX: Final = 160

#: The version of the analysis method: the analyser the ``video_analysis`` ledger rows name, and the value
#: ``library_videos.analysis_version`` keeps. The analysis lane raises it when what it writes for a video changes;
#: the nightly health check then opens every video analysed by an older one again (``recheck.requeue_outdated``).
#: ``2``: a poster is never a dark or near-uniform frame.
#: ``3``: nor a mostly black one (the black colour share), and a re-picked poster replaces the stored one.
#: ``4``: every time the engine stamps (frames, tracks, windows, stills, the poster) is stream time, not the raw
#: buffer time that ran late by the stream's reorder delay on a video with B-frames.
#: ``5``: the poster renditions are q90 4:4:4 (``derived_keys.POSTER_JPEG``), not the photos' q80 4:2:0.
#: ``6``: the engine's stills are cut to the container's frame size (no coding padding on the right or the
#: bottom of a GoPro-style 854-wide clip) and encoded at a higher JPEG quality.
#: ``7``: every time the engine stamps counts from the file's presentation start (FFmpeg's start_time), not from
#: stream time 0: a file whose streams all start late (a video-only MP4 with a leading empty edit) had every time
#: late by that start against ``ffmpeg -ss``, the HLS and remuxed copies and the player on them.
#: ``8``: the poster keeps off a scene cut: the two stills flanking a cut are not poster candidates (the best still
#: anywhere stays the fallback when every candidate is next to one).
ANALYSIS_VERSION: Final = '8'

#: A new segment starts when the cosine distance between a still's core vector and the previous still's passes
#: this. PROVISIONAL: research run RV2 has not decided the scene rule yet; its change note replaces the value
#: here, and nowhere else.
SEGMENT_COSINE_DISTANCE: Final = 0.35

#: The 4K bar of the gate: video hours analysed per wall hour per card. A window of ``WINDOW_MAX_S`` media seconds
#: must arrive within ``WINDOW_BAR_SHARE`` of that rate for each of the engine's slots sharing the card, plus
#: ``WINDOW_WAIT_MARGIN_S`` for a slow start and the photo engine's share of the stream.
FOUR_K_BAR_HOURS_PER_HOUR: Final = 8.0
WINDOW_BAR_SHARE: Final = 0.5
WINDOW_WAIT_MARGIN_S: Final = 120.0


def shown_span(start_s: float, end_s: float, step_s: float) -> tuple[float, float]:
    """The span to serve for measured times: ``end_s`` is at least one sample step (``step_s``, the video's own
    ``sample_every_s``) after ``start_s``, as a track seen in one sample, a cue with no length and a lone matching
    frame all stand for the sample's stretch (the wire needs a span that ends after it starts). The stores keep the
    measured times. Not clamped to the duration: a seek past the end lands on the end."""
    return start_s, max(end_s, start_s + step_s)


def gap_s(step_s: float) -> float:
    """The most two matching frames of a video sampled every ``step_s`` seconds may be apart and still be one span."""
    return step_s * GAP_STEPS


def window_wait_bound_s(slots_total: int) -> float:
    """The longest the analysis job waits for the next event of a window: ``WINDOW_MAX_S x slots / (0.5 x 8) +
    120 s``. At 16 slots a 60 s window is due within 360 s even when every slot decodes at half the bar."""
    return WINDOW_MAX_S * max(slots_total, 1) / (WINDOW_BAR_SHARE * FOUR_K_BAR_HOURS_PER_HOUR) + (
        WINDOW_WAIT_MARGIN_S
    )


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """One minus the cosine of the angle between two vectors (0 for the same direction, up to 2); 1.0 when either
    has no length."""
    dot = math.sumprod(a, b)
    norm = math.sqrt(math.sumprod(a, a) * math.sumprod(b, b))
    return 1.0 if norm == 0.0 else 1.0 - dot / norm


@dataclass(frozen=True)
class StillShape:
    """What consecutive still vectors say about one still: its scene segment and how far it moved."""

    segment_no: int
    motion: float | None
    """Cosine distance to the previous still; ``None`` for the first still of a run with no previous one."""


def still_shapes(
    vectors: Sequence[Sequence[float]],
    *,
    first_segment: int,
    previous: Sequence[float] | None = None,
) -> list[StillShape]:
    """The segment and motion of each still, in media order.

    A still starts a new segment when its vector is farther than :data:`SEGMENT_COSINE_DISTANCE` from the
    previous still's; the first still of a run takes ``first_segment`` (a resume passes the next number after the
    stored ones, because the vector before the resume point is not at hand: a resume starts a segment) and has no
    motion unless ``previous`` is given.
    """
    shapes: list[StillShape] = []
    segment = first_segment
    last = previous
    for vector in vectors:
        if last is None:
            shapes.append(StillShape(segment, None))
        else:
            distance = cosine_distance(last, vector)
            if distance > SEGMENT_COSINE_DISTANCE:
                segment += 1
            shapes.append(StillShape(segment, distance))
        last = vector
    return shapes


def analysis_state(
    *,
    on: bool,
    analysed: bool,
    started: bool,
    ledger_state: str | None,
) -> str:
    """The state word of a video's analysis (``VideoAnalysisState``): ``done`` once analysed; ``refused`` when the
    ledger row is ``failed`` (the reason is the refusal code); ``off`` when analysis is off on this server;
    ``analysing`` once a window is stored; else ``waiting``."""
    if analysed:
        return 'done'
    if ledger_state == 'failed':
        return 'refused'
    if not on:
        return 'off'
    return 'analysing' if started else 'waiting'


def windows_of(seconds: float | None) -> int:
    """How many windows cover ``seconds`` of media (``WINDOW_MAX_S`` each, the last may be short)."""
    return 0 if not seconds or seconds <= 0 else math.ceil(seconds / WINDOW_MAX_S)


def refusal_from_facts(duration_s: float | None, width: int, height: int) -> str | None:
    """The refusal the registered facts already decide, with no call to the engine: no duration (nothing to
    sample, so unreadable), too long, or a frame too large. ``None``: the engine may be asked."""
    if (duration_s or 0.0) <= 0.0:
        return 'video_unreadable'
    if (duration_s or 0.0) > MAX_DURATION_S:
        return 'video_too_long'
    if max(width, height) > MAX_FRAME_SIDE_PX:
        return 'video_too_large'
    return None
