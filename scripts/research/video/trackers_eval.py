"""Run RV6: trackers, face path, detection interval and precision of the video engine (chapter 14).

Research script, ships no product code. It scores the per-frame dumps of the private DeepStream spike (the bundle
under ``artifacts_local/research_runs/RV6/``) against set V's judged people truth and COCO val.

Definitions fixed at registration (never changed after a score is seen):

* A *judged face box* is a DV14c proposal (SCRFD, path F, FP16, score at least 0.5, every judged frame of a set V
  clip with judged people) that the DV14c judges gave one of that frame's judged letters. A box the judges called
  ``none`` is a non-person and is a false positive when an arm reports it.
* An arm's *face boxes* at a judged frame are the faces of the dump frame nearest that time. Their track is the face's
  own track (path F) or its parent person's track (path P).
* A hypothesis box *takes the letter* of the judged face box it overlaps with IoU of at least 0.5 (best overlap);
  with none it is *unlettered* and stays out of purity.
* Purity: over all tracks, the lettered boxes that carry their track's majority letter, divided by all lettered
  boxes; the minimum over tracks is reported too.
* An *appearance* is a judged letter's span of a clip (``people_spans``) that holds at least one judged face box.
  It is *covered* when at least half of its judged frames with a judged face box have an arm box with IoU of at least
  0.5 to it. Tracks per appearance: the distinct arm tracks among the boxes covering it, averaged over covered
  appearances.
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
    from collections.abc import Iterable, Mapping, Sequence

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
    """Track purity over lettered boxes: overall share, worst track, and how many tracks hold two letters."""

    overall: float
    minimum: float
    n_lettered: int
    n_tracks: int
    impure_tracks: int


def track_purity(boxes: Iterable[tuple[int, str | None]]) -> PurityResult:
    """Purity of ``(track, letter)`` boxes; a box without a letter stays out. 1.0 when nothing is lettered."""
    by_track: dict[int, Counter[str]] = defaultdict(Counter)
    for track, letter in boxes:
        if letter is not None:
            by_track[track][letter] += 1
    lettered = sum(sum(c.values()) for c in by_track.values())
    if not lettered:
        return PurityResult(1.0, 1.0, 0, 0, 0)
    majority = sum(max(c.values()) for c in by_track.values())
    worst = min(max(c.values()) / sum(c.values()) for c in by_track.values())
    impure = sum(1 for c in by_track.values() if len(c) > 1)
    return PurityResult(majority / lettered, worst, lettered, len(by_track), impure)


def take_letters(hyps: Mapping[int, Box], judged: Mapping[str, Box]) -> dict[int, str | None]:
    """Each hypothesis (keyed by its track) takes the letter of the judged face it overlaps best, IoU 0.5 or more."""
    out: dict[int, str | None] = {}
    for track, box in hyps.items():
        best, letter = 0.0, None
        for name, jbox in judged.items():
            v = iou(box, jbox)
            if v >= BARS['iou_min'] and v > best:
                best, letter = v, name
        out[track] = letter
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
    """Per appearance ``(clip, letter)``: the arm's track at each judged face frame, ``None`` where it has no box."""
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
    """One judged moment of a clip: the judged faces by letter and the arm's face boxes by track."""

    clip: str
    t_s: float
    truth: dict[str, Box] = field(default_factory=dict)
    hyps: dict[int, Box] = field(default_factory=dict)


def accumulate_clip(frames: Sequence[JudgedFrame]) -> mm.MOTAccumulator:
    """One motmetrics accumulator per clip, ``update()`` on every judged frame, empty ones included."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=True)
    for f in frames:
        letters = sorted(f.truth)
        tracks = sorted(f.hyps)
        acc.update(
            [letters.index(x) for x in letters],
            tracks,
            iou_distance([f.truth[x] for x in letters], [f.hyps[t] for t in tracks]),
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
    with path.open() as fh:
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


def read_letters(path: Path) -> dict[str, dict[float, dict[str, Box]]]:
    """DV14c judge output: ``{clip: {judged t_s: {letter: box}}}`` of the faces that got a letter.

    One letter names one face per frame; when a letter is on two boxes the larger box stays.
    """
    out: dict[str, dict[float, dict[str, Box]]] = defaultdict(lambda: defaultdict(dict))
    for row in json.loads(path.read_text())['faces']:
        out[row['clip']][float(row['t_s'])]  # a judged moment with only 'none' crops stays listed
        if row['letter'] == 'none':
            continue
        box = tuple(row['box'])
        slot = out[row['clip']][float(row['t_s'])]
        old = slot.get(row['letter'])
        if old is None or _area(box) > _area(old):
            slot[row['letter']] = box
    return out


def _area(b: Box) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def judged_frames_of_clip(
    clip: str,
    truth: Mapping[str, Any],
    letters: Mapping[float, Mapping[str, Box]],
    frames: Sequence[Mapping[str, Any]],
    path: str,
) -> list[JudgedFrame]:
    """The judged moments of one clip with the judged faces and the arm's face boxes of the nearest dumped frame."""
    out: list[JudgedFrame] = []
    for jf in truth['frames']:
        t = float(jf['t_s'])
        frame = nearest_frame(frames, t)
        out.append(
            JudgedFrame(clip, t, dict(letters.get(t, {})), face_boxes(frame, path) if frame else {})
        )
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

    def as_json(self) -> dict[str, Any]:
        lo, hi = wilson_interval(*self.face_recall)
        return {
            'tracker': self.run.get('tracker'), 'face_path': self.run.get('face_path'),
            'interval': self.run.get('interval'), 'detector_precision': self.run.get('precision'),
            **self.identity,
            'purity': self.purity.overall, 'purity_min': self.purity.minimum, 'purity_n': self.purity.n_lettered,
            'impure_tracks': self.purity.impure_tracks, 'tracks': self.purity.n_tracks,
            'coverage': self.appearances.coverage, 'appearances': self.appearances.n_appearances,
            'covered': self.appearances.n_covered, 'tracks_per_appearance': self.appearances.tracks_mean,
            'share_over_two': self.appearances.share_over_limit,
            'face_recall': self.face_recall[0] / self.face_recall[1] if self.face_recall[1] else 0.0,
            'face_recall_n': self.face_recall[1], 'face_recall_ci95': [lo, hi],
            'missing_frames': self.missing_frames, 'cost_per_s': self.cost_per_s,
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


def score_arm(dump: Path, result: Path, letters_path: Path, truth_dir: Path) -> ArmScore:
    """Score one arm's dump against the judged truth and the DV14c letters."""
    clips, run = read_result(result)
    path = str(run['face_path'])
    by_source = load_dump(dump)
    letters = read_letters(letters_path)
    accs: list[mm.MOTAccumulator] = []
    purity_boxes: list[tuple[int, str | None]] = []
    appearances: dict[tuple[str, str], list[int | None]] = defaultdict(list)
    matched = total = missing = 0
    for index, clip in sorted(clips.items()):
        truth = json.loads((truth_dir / f'{clip}.json').read_text())
        frames = by_source.get(index, [])
        jframes = judged_frames_of_clip(clip, truth, letters.get(clip, {}), frames, path)
        missing += sum(1 for f in jframes if nearest_frame(frames, f.t_s) is None)
        accs.append(accumulate_clip(jframes))
        for f in jframes:
            taken = take_letters(f.hyps, f.truth)
            purity_boxes += [(track, letter) for track, letter in taken.items()]
            for name, jbox in f.truth.items():
                total += 1
                best = max(((iou(jbox, b), t) for t, b in f.hyps.items()), default=(0.0, None))
                hit = best[1] if best[0] >= BARS['iou_min'] else None
                matched += hit is not None
                appearances[(clip, name)].append(hit)
    return ArmScore(
        identity_scores(accs), track_purity(purity_boxes), appearance_stats(appearances), (matched, total), missing,
        cost_per_media_second(by_source, run), run,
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
    arm = score_arm(Path(args.dump), Path(args.result), Path(args.letters), Path(args.truth_dir))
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
    s = sub.add_parser('score', help='score one arm against the judged truth and the DV14c letters')
    for name in ('dump', 'result', 'letters', 'truth-dir', 'out'):
        s.add_argument(f'--{name}', required=True)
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
