"""Plan 05 F0: attribute every missed judged face of the video gate to a cause (no GPU, no engine code).

Research script, ships no product code. It reads the per-frame dump of an arm (the format of run RV6: the native
engine's ``analyse_clips_to_a_dump`` or the private DeepStream spike) and the judged truth of RV6, and for every
judged face of at least ``MIN_FACE_PX`` that the arm's reported face boxes miss at IoU 0.5 (the scorer's own hit,
``trackers_eval.score_clip``) says why. The causes, in the order they are tried:

* ``tracker_lifecycle``: a face box overlaps the judged face at IoU 0.5 or more on the judged frame or on a detector
  frame next to it, yet no *reported* (tracked) box does. The detector saw the face, the tracker did not report it
  (probation, termination, a target born later).
* ``localization``: the best face box on those frames overlaps the judged face at under 0.5 but over
  ``LOCALIZATION_IOU_MIN``.
* ``detector_miss``: no face box overlaps the judged face at all on those frames.
* ``no_frame``: the dump has no frame within a frame time of the judged moment.

The detector runs on every ``interval + 1``-th frame (the run line of the result file); a dump frame at an even
index is a detector frame for interval 1. The dump lists a tracked box once (with its track) and a detection no track
took as a box with track -1, so on a detector frame every box is a detection, apart from a track the detector did not
confirm on that frame (the dump cannot tell the two apart; the count is small and is stated in the report).

Splits per cause: the face's short side in the frame, in the SCRFD input (the whole frame letterboxed to a square of
``--scrfd-input``), the frame orientation, and the frame resolution (longest side).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final

from scripts.research.video import trackers_eval as te


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

Box = te.Box

LOCALIZATION_IOU_MIN: Final = 0.1
LIFECYCLE_WINDOW: Final = 12  # frames each side searched for a reported box of the same face
HIT: Final = 'hit'
MISS: Final = 'miss'
CAUSES: Final = ('detector_miss', 'tracker_lifecycle', 'localization', 'no_frame')
SCRFD_INPUT: Final = 640
FRAME_SIZE_EDGES: Final = (40.0, 64.0, 96.0, 160.0)
INPUT_SIZE_EDGES: Final = (8.0, 12.0, 16.0, 24.0, 32.0)
SPLITS: Final = ('frame_size', 'input_size', 'orientation', 'resolution')


@dataclass(frozen=True)
class FaceBox:
    """One face box of a dump frame, normalised ``x1 y1 x2 y2``; ``track`` is -1 for a detection no track took."""

    box: Box
    track: int
    score: float


def frame_faces(frame: Mapping[str, Any]) -> list[FaceBox]:
    """Every face box of a dumped frame, tracked or not (``trackers_eval.face_boxes`` keeps only the tracked)."""
    w, h = float(frame['w']), float(frame['h'])
    return [
        FaceBox((o[4] / w, o[5] / h, o[6] / w, o[7] / h), int(o[1]), float(o[8]))
        for o in frame['o']
        if o[0] == te.FACES_GIE and o[3] == te.FACE_CLASS
    ]


def nearest_index(frames: Sequence[Mapping[str, Any]], t_s: float) -> int | None:
    """Index of the dumped frame ``trackers_eval.nearest_frame`` picks for ``t_s``, or ``None``."""
    frame = te.nearest_frame(frames, t_s)
    if frame is None:
        return None
    return next(i for i, f in enumerate(frames) if f is frame)


def _best_iou(box: Box, faces: Sequence[FaceBox]) -> float:
    return max((te.iou(box, f.box) for f in faces), default=0.0)


def attribute(
    frames: Sequence[Mapping[str, Any]], t_s: float, truth: Box, step: int
) -> tuple[str, str | None]:
    """``('hit', None)`` or ``('miss', cause)`` for one judged face at one judged moment."""
    index = nearest_index(frames, t_s)
    if index is None:
        return MISS, 'no_frame'
    here = frame_faces(frames[index])
    if any(f.track >= 0 and te.iou(truth, f.box) >= te.BARS['iou_min'] for f in here):
        return HIT, None
    start = index - index % step
    seen = list(here)
    for k in {start, start + step} - {index}:
        if 0 <= k < len(frames):
            seen += frame_faces(frames[k])
    best = _best_iou(truth, seen)
    if best >= te.BARS['iou_min']:
        return MISS, 'tracker_lifecycle'
    if best >= LOCALIZATION_IOU_MIN:
        return MISS, 'localization'
    return MISS, 'detector_miss'


def lifecycle_detail(frames: Sequence[Mapping[str, Any]], index: int, truth: Box) -> str:
    """Why a detected face went unreported: ``born_later`` (reported only on later frames: probation),
    ``ended_early`` (only on earlier ones), ``between`` (before and after: a gap) or ``never_reported`` (on none of
    the ``LIFECYCLE_WINDOW`` frames each side)."""

    def reported(k: int) -> bool:
        return 0 <= k < len(frames) and any(
            f.track >= 0 and te.iou(truth, f.box) >= te.BARS['iou_min']
            for f in frame_faces(frames[k])
        )

    before = any(reported(index - k) for k in range(1, LIFECYCLE_WINDOW + 1))
    after = any(reported(index + k) for k in range(1, LIFECYCLE_WINDOW + 1))
    if before and after:
        return 'between'
    return 'ended_early' if before else 'born_later' if after else 'never_reported'


# ---------------------------------------------------------------------------------------------- splits


def _bucket(value: float, edges: Sequence[float]) -> str:
    if value < edges[0]:
        return f'<{edges[0]:g}'
    for lo, hi in pairwise(edges):
        if value < hi:
            return f'{lo:g}-{hi:g}'
    return f'{edges[-1]:g}+'


def frame_size_bucket(short_px: float) -> str:
    """The face's short side in decoded-frame pixels, bucketed."""
    return _bucket(short_px, FRAME_SIZE_EDGES)


def input_px(short_px: float, w: int, h: int, side: int) -> float:
    """The face's short side after the whole frame is letterboxed to a ``side`` square."""
    return short_px * side / max(w, h, 1)


def input_size_bucket(px: float) -> str:
    """A face's short side in the detector input, bucketed."""
    return _bucket(px, INPUT_SIZE_EDGES)


def orientation(w: int, h: int) -> str:
    """Portrait, landscape or square, from the shown frame size."""
    return 'portrait' if h > w else 'landscape' if w > h else 'square'


def resolution_label(w: int, h: int) -> str:
    """The longest frame side, the resolution class of a clip."""
    return str(max(w, h))


def short_side_px(box: Box, w: int, h: int) -> float:
    """The short side of a normalised box in frame pixels (the product's face size)."""
    return min((box[2] - box[0]) * w, (box[3] - box[1]) * h)


# ---------------------------------------------------------------------------------------------- one arm


@dataclass(frozen=True)
class FaceRecord:
    """One judged face and what an arm did with it."""

    clip: str
    t_s: float
    identity: str
    box: Box
    size_px: float
    w: int
    h: int
    outcome: str
    cause: str | None
    detail: str | None = None

    def splits(self, scrfd_input: int) -> dict[str, str]:
        return {
            'frame_size': frame_size_bucket(self.size_px),
            'input_size': input_size_bucket(input_px(self.size_px, self.w, self.h, scrfd_input)),
            'orientation': orientation(self.w, self.h),
            'resolution': resolution_label(self.w, self.h),
        }


@dataclass
class ArmReport:
    """The attribution of one arm: every judged face, and the counts by cause and by split."""

    records: list[FaceRecord] = field(default_factory=list)
    scrfd_input: int = SCRFD_INPUT

    @property
    def misses(self) -> list[FaceRecord]:
        return [r for r in self.records if r.outcome == MISS]

    @property
    def totals(self) -> dict[str, int]:
        n_miss = len(self.misses)
        return {'faces': len(self.records), 'hit': len(self.records) - n_miss, 'miss': n_miss}

    @property
    def by_cause(self) -> dict[str, int]:
        return dict(Counter(str(r.cause) for r in self.misses))

    @property
    def lifecycle_detail(self) -> dict[str, int]:
        return dict(Counter(str(r.detail) for r in self.misses if r.cause == 'tracker_lifecycle'))

    @property
    def by_split(self) -> dict[str, dict[str, dict[str, int]]]:
        out: dict[str, dict[str, dict[str, int]]] = {s: {} for s in SPLITS}
        for r in self.records:
            for split, bucket in r.splits(self.scrfd_input).items():
                cell = out[split].setdefault(bucket, {'faces': 0, 'miss': 0})
                cell['faces'] += 1
                cell['miss'] += r.outcome == MISS
        return out

    @property
    def cause_by_split(self) -> dict[str, dict[str, dict[str, int]]]:
        out: dict[str, dict[str, dict[str, int]]] = {s: {} for s in SPLITS}
        for r in self.misses:
            for split, bucket in r.splits(self.scrfd_input).items():
                cell = out[split].setdefault(bucket, {})
                cell[str(r.cause)] = cell.get(str(r.cause), 0) + 1
        return out

    def as_json(self) -> dict[str, Any]:
        return {
            'totals': self.totals, 'by_cause': self.by_cause, 'lifecycle_detail': self.lifecycle_detail,
            'by_split': self.by_split,
            'cause_by_split': self.cause_by_split, 'scrfd_input': self.scrfd_input,
        }  # fmt: skip


@dataclass(frozen=True)
class ArmDump:
    """One arm's dump on the container clock: the run line, each clip's frames sorted by time and the clip clocks.

    With a ``correction`` (``trackers_eval.ClockCorrection``) the judged moments are read at the container time, as
    the scorer does; an arm on the truth clock (``arm_on_truth_clock``) has its frame times moved back first."""

    run: Mapping[str, Any]
    frames: Mapping[str, list[Mapping[str, Any]]]
    clocks: Mapping[str, te.ClipClock]

    @classmethod
    def load(
        cls,
        dump: Path,
        result: Path,
        correction: te.ClockCorrection | None = None,
        *,
        arm_on_truth_clock: bool = False,
    ) -> ArmDump:
        clips, run = te.read_result(result)
        by_source = te.load_dump(dump)
        clocks = {
            clip: te.ClipClock(correction.lag(clip), arm_on_truth_clock)
            if correction
            else te.NO_CLOCK
            for clip in clips.values()
        }
        frames = {
            clip: clocks[clip].frames(by_source.get(index, []))
            for index, clip in sorted(clips.items())
        }
        return cls(run, frames, clocks)

    @property
    def step(self) -> int:
        """Frames per detector run: the run line's interval plus one."""
        return max(int(self.run.get('interval', 0)), 0) + 1

    def when(self, clip: str, t_s: float) -> float:
        """The container time at which the judged moment ``t_s`` is read."""
        return self.clocks[clip].moment(t_s, self.frames[clip])

    def frame_at(self, clip: str, t_s: float) -> Mapping[str, Any] | None:
        """The dumped frame of the judged moment ``t_s`` (``trackers_eval.nearest_frame`` of the aligned time)."""
        return te.nearest_frame(self.frames.get(clip, []), self.when(clip, t_s))


def attribute_arm(
    arm: ArmDump,
    *,
    truth_by_clip: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, Mapping[float, Mapping[str, Box]]],
    scrfd_input: int = SCRFD_INPUT,
) -> ArmReport:
    """Attribute every judged face in ``identities`` (already at the size floor) of one arm."""
    report = ArmReport(scrfd_input=scrfd_input)
    for clip, frames in arm.frames.items():
        per_t = identities.get(clip, {})
        for jf in truth_by_clip[clip]['frames']:
            t_s = float(jf['t_s'])
            when = arm.when(clip, t_s)
            at = nearest_index(frames, when)
            shown = frames[at] if at is not None else frames[0] if frames else None
            w, h = (int(shown['w']), int(shown['h'])) if shown else (0, 0)
            for name, box in sorted(per_t.get(t_s, {}).items()):
                outcome, cause = attribute(frames, when, box, arm.step)
                size = short_side_px(box, w, h)
                detail = (
                    lifecycle_detail(frames, at, box)
                    if cause == 'tracker_lifecycle' and at is not None
                    else None
                )
                report.records.append(
                    FaceRecord(clip, t_s, name, box, size, w, h, outcome, cause, detail)
                )
    return report


# ---------------------------------------------------------------------------------------------- candidates


def unmatched_boxes(
    boxes: Sequence[FaceBox],
    known: Sequence[Box],
    w: int,
    h: int,
    *,
    min_px: float,
    match_iou: float,
) -> list[FaceBox]:
    """Boxes of at least ``min_px`` that overlap no judged crop at ``match_iou``; a box within another kept box of a
    higher score at IoU 0.5 is the same face and is dropped."""
    kept: list[FaceBox] = []
    for fb in sorted(boxes, key=lambda b: -b.score):
        if short_side_px(fb.box, w, h) < min_px:
            continue
        if any(te.iou(fb.box, k) >= match_iou for k in known):
            continue
        if any(te.iou(fb.box, o.box) >= te.BARS['iou_min'] for o in kept):
            continue
        kept.append(fb)
    return kept


def crop_id(source: str, clip: str, t_s: float, box: Box) -> str:
    """A stable id of one candidate crop: the source arm, the clip, the moment and the box (4 decimals)."""
    key = f'{source}|{clip}|{t_s:.3f}|' + ','.join(f'{v:.4f}' for v in box)
    return f'{source[:1]}{hashlib.sha256(key.encode()).hexdigest()[:12]}'


def read_crop_boxes(truth_json: Path) -> dict[str, dict[float, list[Box]]]:
    """Every crop of DV14c round 2 by clip and moment, whatever its label: these faces were already judged."""
    doc = json.loads(truth_json.read_text())
    out: dict[str, dict[float, list[Box]]] = defaultdict(lambda: defaultdict(list))
    for row in doc['faces']:
        x1, y1, x2, y2 = row['box']
        out[row['clip']][float(row['t_s'])].append((x1, y1, x2, y2))
    return out
