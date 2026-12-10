"""Run RV6: trackers, face path, detection interval and precision of the video engine (chapter 14).

Research script, ships no product code. It scores the per-frame dumps of the private DeepStream spike (the bundle
under ``artifacts_local/research_runs/RV6/``) against set V's judged people truth and COCO val.

Definitions fixed at registration (never changed after a score is seen):

* A *judged face box* is a DV14c proposal (SCRFD, path F, FP16, score at least 0.5, every judged frame of a set V
  clip) that the judges gave an identity of their own naming (``P1``, ``P2``, ... , consistent within the clip; the
  names mean nothing across clips, so every identity measure here is permutation-invariant). Only proposals of at
  least ``MIN_FACE_PX`` (the product's minimum face size) are scored. A box the judges called ``not_face`` is a
  false positive when an arm reports it. A box under ``MIN_FACE_PX`` or called ``too_small_or_blurred`` is an
  *ignore region*: an arm box that overlaps one and no judged face is neither right nor wrong and leaves the
  hypotheses (the usual MOT practice for distractors). The shares of each class above and below the minimum are
  reported with the arm.
* An arm's *face boxes* at a judged frame are the faces of the dump frame nearest that time. Their track is the face's
  own track (path F) or its parent person's track (path P).
* A hypothesis box *takes the identity* of the judged face box it overlaps with IoU of at least 0.5 (best overlap);
  with none it is *unlabelled* and stays out of purity.
* Purity: over all tracks, the labelled boxes that carry their track's majority identity, divided by all labelled
  boxes; the minimum over tracks is reported too.
* An *appearance* is a judged identity's span of a clip that holds at least one judged face box.
  It is *covered* when at least half of its judged frames with a judged face box have an arm box with IoU of at least
  0.5 to it. Tracks per appearance: the distinct arm tracks among the boxes covering it, averaged over covered
  appearances.
* *Clock correction* (``clock_correction.json``): the judged moments and the DeepStream dumps run on a clock that is
  ``lag`` frame times ahead of the container's presentation clock (the H.264 clips carry two B-frame reorder frames and
  the DeepStream pipeline labels each frame two frame times late; the judged JPEG labelled ``t`` shows the container
  frame at ``t`` minus two frame times, checked pixel by pixel against ffmpeg). With a correction a judged moment is
  read at ``t - lag * frame_time`` (never before the clip's first frame), an arm on the truth clock (DeepStream) has
  its frame times moved back by the same, and an arm on the container clock (the native engine) is read as is. Without
  one the moment is matched by time as it stands, as registered.
* Rank: purity bar first, then identity recall (IDR), then the detector cost, a count of frames inferred per second
  of media (never a timing).

Methods: CLEAR MOT (Bernardin and Stiefelhagen 2008, https://doi.org/10.1155/2008/246309) and identity measures
(Ristani et al. 2016, https://arxiv.org/abs/1609.01775) through ``motmetrics`` 1.4.0 as the private grader does
(``MOTAccumulator(auto_id=True)``, distance 1 - IoU, NaN below IoU 0.5, ``update()`` on every judged frame);
object recall by ``pycocotools`` 2.0.11 (https://github.com/cocodataset/cocoapi, ``COCOeval``).
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


REPO_ROOT: Final = Path(__file__).resolve().parents[3]
sys.path.insert(
    0, str(REPO_ROOT)
)  # python -I leaves the path bare; the repo's own interval helper lives here

from scripts.research.judge_stats import wilson_interval


if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Mapping, Sequence

    import motmetrics as mm

Box = tuple[float, float, float, float]

#: The bars of the retired RV3 (face tracks) and of the rescope's section 7.2 for INT8, fixed at step 1, and the two
#: matching constants. The SCRFD graph of L-VM applies the photo engine's FACE_CONFIDENCE itself
#: (export/scrfd_end2end.py SCORE_MIN), so no box below 0.5 exists in any arm: the card's 0.3 for the DV14c proposals is
#: not reachable without a second export.
BARS: Final = {
    'purity': 0.99,
    'coverage': 0.90,
    'tracks_per_appearance_max': 2.0,
    'int8_recall_drop_max': 0.01,
    'int8_speedup_min': 1.2,
    'path_p_miss_max': 0.05,
    'iou_min': 0.5,
    'proposal_score_min': 0.5,
}
COVER_SHARE_MIN: Final = 0.5
# the product's minimum face size: the short side of the box in decoded-frame pixels
MIN_FACE_PX: Final = 40.0
TRUTH_SCHEMA: Final = 2
NOT_FACE: Final = 'not_face'
TOO_SMALL: Final = 'too_small_or_blurred'
CLASSES: Final = ('identity', NOT_FACE, TOO_SMALL)
FACE_CLASS: Final = (
    80  # the spike's face parser writes this class id (bundle src/op_yolo26_parser.cpp)
)
FACES_GIE: Final = 2
FRAME_TOLERANCE_S: Final = (
    0.034  # nearest dumped frame of a judged moment: about one frame at 30 fps
)
EPS: Final = 1e-9
METRICS: Final = (
    'idf1', 'idp', 'idr', 'recall', 'precision', 'num_switches', 'num_fragmentations', 'num_false_positives',
    'num_misses', 'num_objects', 'num_predictions', 'mota', 'motp',
)  # fmt: skip


# ---------------------------------------------------------------------------------------------- clock correction

CLOCK_CORRECTION_FILE: Final = Path(__file__).with_name('clock_correction.json')
CLOCK_SCHEMA: Final = 1


@dataclass(frozen=True)
class ClockCorrection:
    """Frames by which the truth's clock runs ahead of the container's, a default and per-clip overrides."""

    default_lag_frames: int = 0
    per_clip: Mapping[str, int] = field(default_factory=dict)

    def lag(self, clip: str) -> int:
        return int(self.per_clip.get(clip, self.default_lag_frames))

    @classmethod
    def load(cls, path: Path = CLOCK_CORRECTION_FILE) -> ClockCorrection:
        doc = json.loads(path.read_text())
        if doc.get('schema') != CLOCK_SCHEMA:
            raise ValueError(
                f'{path}: clock schema {doc.get("schema")!r}, this scorer reads {CLOCK_SCHEMA}'
            )
        return cls(
            int(doc['truth_lag_frames']), {str(k): int(v) for k, v in doc.get('clips', {}).items()}
        )


@dataclass(frozen=True)
class ClipClock:
    """One clip's clock correction: the lag in frames and which clock the arm's frame times are on."""

    lag_frames: int = 0
    arm_on_truth_clock: bool = False

    def frames(self, rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """The arm's frames on the container clock: an arm on the truth clock has its times moved back."""
        if not (self.lag_frames and self.arm_on_truth_clock):
            return list(rows)
        shift = self.lag_frames * _frame_time(rows)
        return [{**r, 'pts': r['pts'] - shift} for r in rows]

    def moment(self, t_s: float, rows: Sequence[Mapping[str, Any]]) -> float:
        """The container-clock time at which the judged moment ``t_s`` is read (``rows`` on the container clock)."""
        if not self.lag_frames or not rows:
            return t_s
        return float(max(t_s - self.lag_frames * _frame_time(rows), rows[0]['pts']))


NO_CLOCK: Final = ClipClock()


def _frame_time(rows: Sequence[Mapping[str, Any]]) -> float:
    return (rows[-1]['pts'] - rows[0]['pts']) / (len(rows) - 1) if len(rows) > 1 else 0.0


# ---------------------------------------------------------------------------------------------- geometry


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two ``x1 y1 x2 y2`` boxes."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def iou_distance(gt: Sequence[Box], hyp: Sequence[Box]) -> list[list[float]]:
    """1 - IoU, NaN where IoU is below the bar: motmetrics' "do not pair" (the private grader's matrix)."""
    out: list[list[float]] = []
    for g in gt:
        row = []
        for h in hyp:
            d = 1.0 - iou(g, h)
            row.append(math.nan if d > 1.0 - BARS['iou_min'] + EPS else d)
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------- purity


@dataclass(frozen=True)
class PurityResult:
    """Track purity over labelled boxes: overall share, worst track, and how many tracks hold two identities."""

    overall: float
    minimum: float
    n_labelled: int
    n_tracks: int
    impure_tracks: int


def track_purity(boxes: Iterable[tuple[Hashable, str | None]]) -> PurityResult:
    """Purity of ``(track, identity)`` boxes; a box without an identity stays out. 1.0 when nothing is labelled.

    A track number is only unique within one clip, so callers key a track by ``(clip, track)``.
    """
    by_track: dict[Hashable, Counter[str]] = defaultdict(Counter)
    for track, identity in boxes:
        if identity is not None:
            by_track[track][identity] += 1
    labelled = sum(sum(c.values()) for c in by_track.values())
    if not labelled:
        return PurityResult(1.0, 1.0, 0, 0, 0)
    majority = sum(max(c.values()) for c in by_track.values())
    worst = min(max(c.values()) / sum(c.values()) for c in by_track.values())
    impure = sum(1 for c in by_track.values() if len(c) > 1)
    return PurityResult(majority / labelled, worst, labelled, len(by_track), impure)


def take_identities(hyps: Mapping[int, Box], judged: Mapping[str, Box]) -> dict[int, str | None]:
    """Each hypothesis (keyed by its track) takes the identity of the judged face it overlaps best, IoU 0.5 or more."""
    out: dict[int, str | None] = {}
    for track, box in hyps.items():
        best, identity = 0.0, None
        for name, jbox in judged.items():
            v = iou(box, jbox)
            if v >= BARS['iou_min'] and v > best:
                best, identity = v, name
        out[track] = identity
    return out


# ---------------------------------------------------------------------------------------------- appearances


@dataclass(frozen=True)
class AppearanceStats:
    """Judged appearances found: covered share, tracks per covered appearance, share above the track limit."""

    n_appearances: int
    n_covered: int
    coverage: float
    tracks_mean: float
    share_over_limit: float


def appearance_stats(
    frames_by_appearance: Mapping[tuple[str, str], Sequence[int | None]],
) -> AppearanceStats:
    """Per appearance ``(clip, identity)``: the arm's track at each judged face frame, ``None`` where it has no box."""
    covered_tracks: list[int] = []
    for tracks in frames_by_appearance.values():
        hit = [t for t in tracks if t is not None]
        if tracks and len(hit) / len(tracks) >= COVER_SHARE_MIN - EPS:
            covered_tracks.append(len(set(hit)))
    n = len(frames_by_appearance)
    mean = sum(covered_tracks) / len(covered_tracks) if covered_tracks else 0.0
    over = sum(1 for t in covered_tracks if t > BARS['tracks_per_appearance_max'])
    return AppearanceStats(
        n, len(covered_tracks), len(covered_tracks) / n if n else 0.0, mean,
        over / len(covered_tracks) if covered_tracks else 0.0,
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- identity metrics


@dataclass(frozen=True)
class JudgedFrame:
    """One judged moment of a clip: the judged faces by identity, the arm's face boxes by track and the ignore regions."""

    clip: str
    t_s: float
    truth: dict[str, Box] = field(default_factory=dict)
    hyps: dict[int, Box] = field(default_factory=dict)
    ignore: tuple[Box, ...] = ()


def accumulate_clip(frames: Sequence[JudgedFrame]) -> mm.MOTAccumulator:
    """One motmetrics accumulator per clip, ``update()`` on every judged frame, empty ones included."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=True)
    # an identity keeps one object id for the whole clip; the id is its rank among the clip's names, so any
    # renaming of the judges' P-numbers gives the same scores
    object_id = {name: i for i, name in enumerate(sorted({n for f in frames for n in f.truth}))}
    for f in frames:
        names = sorted(f.truth)
        tracks = sorted(f.hyps)
        acc.update(
            [object_id[x] for x in names],
            tracks,
            iou_distance([f.truth[x] for x in names], [f.hyps[t] for t in tracks]),
        )
    return acc


def identity_scores(accs: Sequence[mm.MOTAccumulator]) -> dict[str, float]:
    """The overall CLEAR MOT and identity measures of all clips (motmetrics ``compute_many`` overall row)."""
    import motmetrics as mm

    handler = mm.metrics.create()
    names = [f'clip{i}' for i in range(len(accs))]
    summary = handler.compute_many(
        list(accs), metrics=list(METRICS), names=names, generate_overall=True
    )
    row = summary.loc['OVERALL'].to_dict()
    return {
        k: (int(v) if k.startswith('num_') else float(v))
        for k, v in row.items()
        if not math.isnan(v)
    }


# ---------------------------------------------------------------------------------------------- rules


def precision_rule(*, recall_fp16: float, recall_int8: float, speedup: float | None) -> str:
    """INT8 only if recall drops at most 0.01 and the stage is at least 1.2 times faster (rescope 7.2)."""
    if speedup is None:
        return 'fp16'
    drop_ok = recall_fp16 - recall_int8 <= BARS['int8_recall_drop_max'] + EPS
    return 'int8' if drop_ok and speedup >= BARS['int8_speedup_min'] - EPS else 'fp16'


def face_path_rule(*, recall_p: float, recall_f: float, f_keeps_bars: bool) -> str:
    """F replaces P only if P misses more than 0.05 of the judged faces F finds and F keeps every bar."""
    return 'F' if recall_f - recall_p > BARS['path_p_miss_max'] + EPS and f_keeps_bars else 'P'


def arm_keeps_bars(purity: float, coverage: float, tracks_mean: float) -> bool:
    """The three face-track bars of RV3."""
    return (
        purity >= BARS['purity'] - EPS
        and coverage >= BARS['coverage'] - EPS
        and tracks_mean <= BARS['tracks_per_appearance_max'] + EPS
    )


def rank_key(arm: Mapping[str, Any]) -> tuple[int, float, float]:
    """Sort key, best first: purity bar met, then identity recall, then fewer frames inferred per media second."""
    return (
        0 if arm['purity'] >= BARS['purity'] - EPS else 1,
        -float(arm['idr']),
        float(arm['cost_per_s']),
    )


# ---------------------------------------------------------------------------------------------- inputs


def load_dump(path: Path) -> dict[int, list[dict[str, Any]]]:
    """Frames of a spike dump by source index, sorted by pts."""
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with open_text(path) as fh:
        for line in fh:
            row = json.loads(line)
            out[int(row['s'])].append(row)
    for frames in out.values():
        frames.sort(key=lambda r: r['pts'])
    return out


def nearest_frame(frames: Sequence[Mapping[str, Any]], t_s: float) -> Mapping[str, Any] | None:
    """The dumped frame closest to ``t_s``, if within a frame."""
    pts = [f['pts'] for f in frames]
    i = bisect.bisect_left(pts, t_s)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(frames) and (best is None or abs(pts[j] - t_s) < abs(best['pts'] - t_s)):
            best = frames[j]
    return best if best is not None and abs(best['pts'] - t_s) <= FRAME_TOLERANCE_S else None


def face_boxes(frame: Mapping[str, Any], path: str) -> dict[int, Box]:
    """The arm's face boxes of a dumped frame by track: a path-P face carries its person's track."""
    w, h = float(frame['w']), float(frame['h'])
    out: dict[int, Box] = {}
    for gie, tid, ptid, cls, x1, y1, x2, y2, *_ in frame['o']:
        if gie != FACES_GIE or cls != FACE_CLASS:
            continue
        track = ptid if path == 'P' else tid
        if track < 0:
            continue  # a face of a person the tracker never confirmed has no track to score
        out[int(track)] = (x1 / w, y1 / h, x2 / w, y2 / h)
    return out


def open_text(path: Path) -> Any:
    """Plain or gzip text, by suffix."""
    if path.suffix == '.gz':
        import gzip

        return gzip.open(path, 'rt')
    return path.open()


def read_result(path: Path) -> tuple[dict[int, str], dict[str, Any]]:
    """Clip stem by source index from the ``file`` lines of a spike result, and the ``run`` line."""
    clips: dict[int, str] = {}
    run: dict[str, Any] = {}
    with open_text(path) as fh:
        for line in fh:
            row = json.loads(line)
            if row.get('type') == 'file':
                clips[int(row['index'])] = Path(row['path']).stem
            elif row.get('type') == 'run':
                run = row
    return clips, run


@dataclass(frozen=True)
class JudgedTruth:
    """The DV14c round 2 truth: scored identity boxes and ignore regions by clip and moment, and the class shares."""

    identities: dict[str, dict[float, dict[str, Box]]]
    ignore: dict[str, dict[float, list[Box]]]
    classes: dict[str, Any]


def _class_of(label: str) -> str:
    return 'identity' if label not in (NOT_FACE, TOO_SMALL) else label


def class_shares(sizes_labels: Iterable[tuple[float, str]], min_px: float) -> dict[str, Any]:
    """Per class: crops at ``min_px`` or more, crops below, and the share of each size group the class makes."""
    rows = list(sizes_labels)
    big = [lab for size, lab in rows if size >= min_px]
    small = [lab for size, lab in rows if size < min_px]
    out: dict[str, Any] = {
        'min_face_px': min_px,
        'crops': len(rows),
        'ge_min': len(big),
        'lt_min': len(small),
    }
    for name in CLASSES:
        nb = sum(_class_of(lab) == name for lab in big)
        ns = sum(_class_of(lab) == name for lab in small)
        out[name] = {
            'ge_min': nb, 'lt_min': ns,
            'share_of_ge_min': nb / len(big) if big else 0.0, 'share_of_lt_min': ns / len(small) if small else 0.0,
        }  # fmt: skip
    return out


def read_truth(path: Path, min_px: float = MIN_FACE_PX) -> JudgedTruth:
    """DV14c round 2 ``truth.json``: each crop has a ``label`` (``P<n>``, ``not_face``, ``too_small_or_blurred``) and
    a ``size_px``. A crop of ``min_px`` or more with an identity is a judged face; one identity names one face per
    frame, and when it is on two boxes the larger box stays. Every other crop of ``min_px`` or more with a
    ``not_face`` label is simply absent from the truth (an arm box there is a false positive); a crop under
    ``min_px`` or called ``too_small_or_blurred`` is an ignore region.
    """
    doc = json.loads(path.read_text())
    if doc.get('schema') != TRUTH_SCHEMA:
        raise ValueError(
            f'{path}: truth schema {doc.get("schema")!r}, this scorer reads {TRUTH_SCHEMA}'
        )
    identities: dict[str, dict[float, dict[str, Box]]] = defaultdict(lambda: defaultdict(dict))
    ignore: dict[str, dict[float, list[Box]]] = defaultdict(lambda: defaultdict(list))
    for row in doc['faces']:
        clip, t = row['clip'], float(row['t_s'])
        identities[clip][t]  # a judged moment with only unscored crops stays listed
        label = row['label']
        if label == NOT_FACE and row['size_px'] >= min_px:
            continue
        x1, y1, x2, y2 = row['box']
        box: Box = (x1, y1, x2, y2)
        if row['size_px'] < min_px or label == TOO_SMALL:
            ignore[clip][t].append(box)
            continue
        slot = identities[clip][t]
        old = slot.get(label)
        if old is None or _area(box) > _area(old):
            slot[label] = box
    classes = class_shares(((r['size_px'], r['label']) for r in doc['faces']), min_px)
    return JudgedTruth(identities, ignore, classes)


def _area(b: Box) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def drop_ignored(
    hyps: Mapping[int, Box], truth: Mapping[str, Box], ignore: Sequence[Box]
) -> dict[int, Box]:
    """Arm boxes without the ones that overlap an ignore region at IoU 0.5 or more and match no judged face."""
    return {
        track: box
        for track, box in hyps.items()
        if not (
            any(iou(box, r) >= BARS['iou_min'] for r in ignore)
            and not any(iou(box, g) >= BARS['iou_min'] for g in truth.values())
        )
    }


def judged_frames_of_clip(
    clip: str,
    truth: Mapping[str, Any],
    identities: Mapping[float, Mapping[str, Box]],
    ignore: Mapping[float, Sequence[Box]],
    frames: Sequence[Mapping[str, Any]],
    path: str,
    clock: ClipClock = NO_CLOCK,
) -> list[JudgedFrame]:
    """The judged moments of one clip with the judged faces and the arm's face boxes of the nearest dumped frame.

    ``frames`` are on the container clock (``ClipClock.frames``); the judged moment is read at ``clock.moment``."""
    out: list[JudgedFrame] = []
    for jf in truth['frames']:
        t = float(jf['t_s'])
        frame = nearest_frame(frames, clock.moment(t, frames))
        judged = dict(identities.get(t, {}))
        regions = tuple(ignore.get(t, ()))
        hyps = drop_ignored(face_boxes(frame, path), judged, regions) if frame else {}
        out.append(JudgedFrame(clip, t, judged, hyps, regions))
    return out


@dataclass
class ArmScore:
    """Everything one arm reports (private numbers; the public note gets pass or fail per bar)."""

    identity: dict[str, float]
    purity: PurityResult
    appearances: AppearanceStats
    face_recall: tuple[int, int]
    missing_frames: int
    cost_per_s: float
    run: dict[str, Any]
    classes: dict[str, Any]
    ignore_regions: int

    def as_json(self) -> dict[str, Any]:
        lo, hi = wilson_interval(*self.face_recall)
        return {
            'tracker': self.run.get('tracker'), 'face_path': self.run.get('face_path'),
            'interval': self.run.get('interval'), 'detector_precision': self.run.get('precision'),
            **self.identity,
            'purity': self.purity.overall, 'purity_min': self.purity.minimum, 'purity_n': self.purity.n_labelled,
            'impure_tracks': self.purity.impure_tracks, 'tracks': self.purity.n_tracks,
            'coverage': self.appearances.coverage, 'appearances': self.appearances.n_appearances,
            'covered': self.appearances.n_covered, 'tracks_per_appearance': self.appearances.tracks_mean,
            'share_over_two': self.appearances.share_over_limit,
            'face_recall': self.face_recall[0] / self.face_recall[1] if self.face_recall[1] else 0.0,
            'face_recall_n': self.face_recall[1], 'face_recall_ci95': [lo, hi],
            'missing_frames': self.missing_frames, 'cost_per_s': self.cost_per_s,
            'truth_classes': self.classes, 'ignore_regions': self.ignore_regions,
            'keeps_bars': arm_keeps_bars(
                self.purity.overall, self.appearances.coverage, self.appearances.tracks_mean
            ),
        }  # fmt: skip


def cost_per_media_second(
    frames_by_source: Mapping[int, Sequence[Mapping[str, Any]]], run: Mapping[str, Any]
) -> float:
    """Frames inferred per second of media, a count: the object detector on every (interval + 1)th frame, plus the
    face detector on the same frames (path F) or on every person box (path P)."""
    n_frames = sum(len(v) for v in frames_by_source.values())
    media = float(run.get('media_s') or 0.0)
    if not media:
        return 0.0
    step = max(int(run.get('interval', 0)), 0) + 1
    cost = n_frames / step
    if run.get('face_path') == 'F':
        cost += n_frames / step
    elif run.get('face_path') == 'P':
        cost += sum(
            1
            for v in frames_by_source.values()
            for f in v
            for o in f['o']
            if o[0] == 1 and o[3] == 0
        )
    return cost / media


@dataclass
class ClipScore:
    """What one clip adds to an arm's score: its accumulator, the labelled boxes, the appearance hits and the counts."""

    acc: mm.MOTAccumulator
    purity_boxes: list[tuple[tuple[str, int], str | None]]
    appearances: dict[tuple[str, str], list[int | None]]
    matched: int
    total: int
    missing: int


def score_clip(
    clip: str,
    truth: Mapping[str, Any],
    identities: Mapping[float, Mapping[str, Box]],
    ignore: Mapping[float, Sequence[Box]],
    frames: Sequence[Mapping[str, Any]],
    path: str,
    clock: ClipClock = NO_CLOCK,
) -> ClipScore:
    """Score one clip of an arm against its judged moments and identities."""
    frames = clock.frames(frames)
    jframes = judged_frames_of_clip(clip, truth, identities, ignore, frames, path, clock)
    purity_boxes: list[tuple[tuple[str, int], str | None]] = []
    appearances: dict[tuple[str, str], list[int | None]] = defaultdict(list)
    matched = total = 0
    for f in jframes:
        taken = take_identities(f.hyps, f.truth)
        purity_boxes += [((clip, track), identity) for track, identity in taken.items()]
        for name, jbox in f.truth.items():
            total += 1
            best = max(((iou(jbox, b), t) for t, b in f.hyps.items()), default=(0.0, None))
            hit = best[1] if best[0] >= BARS['iou_min'] else None
            matched += hit is not None
            appearances[(clip, name)].append(hit)
    missing = sum(1 for f in jframes if nearest_frame(frames, clock.moment(f.t_s, frames)) is None)
    return ClipScore(accumulate_clip(jframes), purity_boxes, appearances, matched, total, missing)


def score_arm(
    dump: Path,
    result: Path,
    truth_path: Path,
    truth_dir: Path,
    min_px: float = MIN_FACE_PX,
    correction: ClockCorrection | None = None,
    arm_on_truth_clock: bool = False,
) -> ArmScore:
    """Score one arm's dump against the judged moments and the DV14c round 2 identities."""
    clips, run = read_result(result)
    path = str(run['face_path'])
    by_source = load_dump(dump)
    truth_ids = read_truth(truth_path, min_px)
    accs: list[mm.MOTAccumulator] = []
    purity_boxes: list[tuple[tuple[str, int], str | None]] = []
    appearances: dict[tuple[str, str], list[int | None]] = {}
    matched = total = missing = 0
    for index, clip in sorted(clips.items()):
        truth = json.loads((truth_dir / f'{clip}.json').read_text())
        part = score_clip(
            clip,
            truth,
            truth_ids.identities.get(clip, {}),
            truth_ids.ignore.get(clip, {}),
            by_source.get(index, []),
            path,
            ClipClock(correction.lag(clip), arm_on_truth_clock) if correction else NO_CLOCK,
        )
        accs.append(part.acc)
        purity_boxes += part.purity_boxes
        appearances.update(part.appearances)
        matched, total, missing = matched + part.matched, total + part.total, missing + part.missing
    regions = sum(
        len(boxes) for per_clip in truth_ids.ignore.values() for boxes in per_clip.values()
    )
    return ArmScore(
        identity_scores(accs), track_purity(purity_boxes), appearance_stats(appearances), (matched, total), missing,
        cost_per_media_second(by_source, run), run, truth_ids.classes, regions,
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- COCO recall


def coco_recall(dump: Path, result: Path, annotations: Path, labels: Path) -> dict[str, Any]:
    """Object recall at IoU 0.5 and 100 detections (pycocotools COCOeval) of a one-frame-per-photo dump."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    clips, _ = read_result(result)
    names = labels.read_text().split('\n')
    gt = COCO(str(annotations))
    cat_by_name = {c['name']: c['id'] for c in gt.loadCats(gt.getCatIds())}
    image_ids = sorted({int(clips[i]) for i in clips})
    dets = []
    for index, frames in load_dump(dump).items():
        image_id = int(clips[index])
        for f in frames[:1]:
            for gie, _tid, _p, cls, x1, y1, x2, y2, score, *_ in f['o']:
                if gie == 1 and 0 <= cls < len(names) and names[cls] in cat_by_name:
                    dets.append(
                        {'image_id': image_id, 'category_id': cat_by_name[names[cls]],
                         'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': score}
                    )  # fmt: skip
    ev = COCOeval(gt, gt.loadRes(dets) if dets else COCO(), 'bbox')
    # the documented way to restrict COCOeval (cocoapi evaluation usage) is assigning these Params fields
    vars(ev.params).update(imgIds=image_ids, maxDets=[1, 10, 100])
    ev.evaluate()
    ev.accumulate()
    recall = ev.eval['recall'][0, :, 0, 2]  # IoU 0.5, every class, all areas, 100 detections
    valid = recall[recall > -1]
    return {
        'recall_iou50': float(valid.mean()) if len(valid) else 0.0, 'classes': len(valid),
        'images': len(image_ids), 'detections': len(dets),
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------- command line


def _cmd_score(args: argparse.Namespace) -> int:
    arm = score_arm(
        Path(args.dump),
        Path(args.result),
        Path(args.identities),
        Path(args.truth_dir),
        args.min_face_px,
        ClockCorrection.load(Path(args.clock_correction)) if args.clock_correction else None,
        args.arm_clock == 'truth',
    )
    Path(args.out).write_text(json.dumps(arm.as_json(), indent=1) + '\n')
    return 0


def _cmd_coco(args: argparse.Namespace) -> int:
    out = coco_recall(Path(args.dump), Path(args.result), Path(args.annotations), Path(args.labels))
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    arms = [json.loads(Path(p).read_text()) | {'file': Path(p).name} for p in args.arms]
    for arm in sorted(arms, key=rank_key):
        sys.stdout.write(
            f'{arm["file"]}\tpurity {arm["purity"]:.4f}\tidr {arm["idr"]:.4f}\tcoverage {arm["coverage"]:.3f}'
            f'\ttracks/app {arm["tracks_per_appearance"]:.2f}\tcost {arm["cost_per_s"]:.2f}\tbars {arm["keeps_bars"]}\n'
        )
    return 0


def _cmd_decide(args: argparse.Namespace) -> int:
    out: dict[str, str] = {}
    if args.recall_fp16 is not None:
        out['precision'] = precision_rule(
            recall_fp16=args.recall_fp16, recall_int8=args.recall_int8, speedup=args.speedup
        )
    if args.recall_p is not None:
        out['face_path'] = face_path_rule(
            recall_p=args.recall_p, recall_f=args.recall_f, f_keeps_bars=args.f_keeps_bars
        )
    sys.stdout.write(json.dumps(out) + '\n')
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser(
        'score', help='score one arm against the judged moments and the DV14c round 2 identities'
    )
    for name in ('dump', 'result', 'identities', 'truth-dir', 'out'):
        s.add_argument(f'--{name}', required=True)
    s.add_argument('--min-face-px', type=float, default=MIN_FACE_PX)
    s.add_argument(
        '--clock-correction',
        help=f'clock_correction.json ({CLOCK_CORRECTION_FILE.name}): score on the container clock',
    )
    s.add_argument(
        '--arm-clock',
        choices=('container', 'truth'),
        default='truth',
        help='the clock the dump runs on: truth (DeepStream) or container (the native engine)',
    )
    s.set_defaults(func=_cmd_score)
    c = sub.add_parser('coco', help='object recall of a one-frame-per-photo COCO dump')
    for name in ('dump', 'result', 'annotations', 'labels', 'out'):
        c.add_argument(f'--{name}', required=True)
    c.set_defaults(func=_cmd_coco)
    r = sub.add_parser('rank', help='rank scored arms: purity bar, identity recall, detector cost')
    r.add_argument('arms', nargs='+')
    r.set_defaults(func=_cmd_rank)
    d = sub.add_parser('decide', help='the INT8 rule and the face-path rule on measured numbers')
    for name in ('recall-fp16', 'recall-int8', 'speedup', 'recall-p', 'recall-f'):
        d.add_argument(f'--{name}', type=float)
    d.add_argument('--f-keeps-bars', action='store_true')
    d.set_defaults(func=_cmd_decide)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
