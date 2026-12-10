"""The video gate's scoring: the native engine against DeepStream (plan 00_plan.md section 9.3, "Video gate").

Research script, ships no product code. The native engine's figures come from
``engine/crates/frame_engine/tests/video_gate_device.rs`` (JSONL); DeepStream's come from the private tracker
capture and the private RV6 bundle. This script only reads files it is given, and prints JSON.

Rows:

* ``replay``: IDF1 and ID switches of the native tracks against DeepStream's tracks on the same detections.
  Reference and hypothesis are frame by frame, objects of a class matched by IoU of at least 0.5 (face tracks
  carry their own class). ID switches are counted both ways: native tracks against DeepStream's as reference,
  and DeepStream's against the native as reference, so "not above DeepStream's" compares two like quantities.
* ``detections``: precision, recall and F1 of the native detections against DeepStream's ``nvinfer`` detections at
  the same frames (class equal, IoU of at least 0.5, one to one by the assignment that maximises the summed IoU).
* ``judged``: purity, judged-appearance coverage and tracks per appearance of the native face tracks and of a
  DeepStream arm against the judged truth of run RV6, with a paired bootstrap over clips (10,000 resamples,
  seed 14, as RV6 registered). A metric is *significantly worse* when the 95 percent interval of the native
  minus DeepStream difference lies wholly on the worse side.

Methods: CLEAR MOT (Bernardin and Stiefelhagen 2008) and identity measures (Ristani et al. 2016) through
``motmetrics`` 1.4.0 (https://github.com/cheind/py-motmetrics, ``MOTAccumulator``, ``metrics.create``);
``scipy.optimize.linear_sum_assignment`` (SciPy 1.18) for the one-to-one detection match.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.research.video import trackers_eval as te


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import motmetrics as mm

IOU_MIN: Final = 0.5
FACE_CLASS: Final = 80
BOOTSTRAP_RESAMPLES: Final = 10_000
BOOTSTRAP_SEED: Final = 14
EPS: Final = 1e-9

Box = tuple[float, float, float, float]
#: one tracked box: (track id, class, x1, y1, x2, y2)
TrackBox = tuple[int, int, float, float, float, float]


def ltwh_to_xyxy(b: Sequence[float]) -> Box:
    return (float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3]))


def iou_matrix(a: Sequence[Box], b: Sequence[Box]) -> list[list[float]]:
    return [[te.iou(x, y) for y in b] for x in a]


# ------------------------------------------------------------------------------------------------ tracks


def class_distance(ref: Sequence[TrackBox], hyp: Sequence[TrackBox]) -> list[list[float]]:
    """1 - IoU, NaN below the IoU bar or between boxes of different classes."""
    out: list[list[float]] = []
    for r in ref:
        row = []
        for h in hyp:
            d = 1.0 - te.iou(r[2:], h[2:]) if r[1] == h[1] else math.inf
            row.append(math.nan if d > 1.0 - IOU_MIN + EPS else d)
        out.append(row)
    return out


def accumulate_tracks(
    ref_frames: Sequence[Sequence[TrackBox]], hyp_frames: Sequence[Sequence[TrackBox]]
) -> mm.MOTAccumulator:
    """One clip: ``update()`` on every frame, empty ones included."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=True)
    for ref, hyp in zip(ref_frames, hyp_frames, strict=True):
        acc.update([r[0] for r in ref], [h[0] for h in hyp], class_distance(ref, hyp))
    return acc


def track_scores(accs: Sequence[mm.MOTAccumulator]) -> dict[str, float]:
    return te.identity_scores(accs)


def read_frames(path: Path, key: str = 'objects') -> dict[int, list[list[TrackBox]]]:
    """Per ``ref``, per frame, the tracked boxes of a capture or a native tracks file (boxes with no id are left out)."""
    out: dict[int, list[list[TrackBox]]] = defaultdict(list)
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            boxes: list[TrackBox] = []
            for o in row[key]:
                if o.get('id') is None:
                    continue
                cls = FACE_CLASS if o.get('gie') == 2 else int(o['class'])
                x1, y1, x2, y2 = ltwh_to_xyxy(o['ltwh'])
                boxes.append((int(o['id']), cls, x1, y1, x2, y2))
            out[int(row['ref'])].append(boxes)
    return out


def replay_scores(capture: Path, native: Path) -> dict[str, Any]:
    """The replay row: the native tracks against DeepStream's, both ways round."""
    ds = read_frames(capture)
    nat = read_frames(native)
    if set(ds) != set(nat):
        raise ValueError(f'clips differ: capture {sorted(ds)}, native {sorted(nat)}')
    forward, backward = [], []
    for ref in sorted(ds):
        if len(ds[ref]) != len(nat[ref]):
            raise ValueError(
                f'clip {ref}: {len(ds[ref])} capture frames, {len(nat[ref])} native frames'
            )
        forward.append(accumulate_tracks(ds[ref], nat[ref]))
        backward.append(accumulate_tracks(nat[ref], ds[ref]))
    fwd, bwd = track_scores(forward), track_scores(backward)
    return {
        'clips': len(forward),
        'frames': sum(len(v) for v in ds.values()),
        'ds_boxes': int(fwd['num_objects']),
        'native_boxes': int(bwd['num_objects']),
        'idf1': fwd['idf1'], 'idp': fwd['idp'], 'idr': fwd['idr'],
        'native_id_switches_vs_ds': int(fwd['num_switches']),
        'ds_id_switches_vs_native': int(bwd['num_switches']),
        'native_fragmentations': int(fwd['num_fragmentations']),
        'ds_fragmentations': int(bwd['num_fragmentations']),
        'mota': fwd['mota'],
    }  # fmt: skip


# ------------------------------------------------------------------------------------------ detections


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else 1.0


def match_detections(ref: Sequence[tuple[int, Box]], hyp: Sequence[tuple[int, Box]]) -> Counts:
    """One frame: detections of the same class pair one to one at IoU of at least 0.5, maximising the summed IoU."""
    from scipy.optimize import linear_sum_assignment

    tp = 0
    for cls in {c for c, _ in ref} | {c for c, _ in hyp}:
        r = [b for c, b in ref if c == cls]
        h = [b for c, b in hyp if c == cls]
        if r and h:
            gain = iou_matrix(r, h)
            rows, cols = linear_sum_assignment([[-v for v in row] for row in gain], maximize=False)
            tp += sum(1 for i, j in zip(rows, cols, strict=True) if gain[i][j] >= IOU_MIN - EPS)
    return Counts(tp, len(hyp) - tp, len(ref) - tp)


def read_detections(path: Path, native: bool) -> dict[tuple[int, int], list[tuple[int, Box]]]:
    """Detections by ``(ref, frame index)``. A capture line has no frame number: its position in the clip is it."""
    out: dict[tuple[int, int], list[tuple[int, Box]]] = {}
    seen: Counter[int] = Counter()
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            ref = int(row['ref'])
            k = int(row['frame']) if native else seen[ref]
            seen[ref] += 1
            if native:
                out[(ref, k)] = [
                    (int(d['class']), (d['xyxy'][0], d['xyxy'][1], d['xyxy'][2], d['xyxy'][3]))
                    for d in row['detections']
                ]
            elif row['inferred']:
                out[(ref, k)] = [
                    (FACE_CLASS if d['gie'] == 2 else int(d['class']), ltwh_to_xyxy(d['ltwh']))
                    for d in row['detections']
                ]
    return out


def detection_scores(capture: Path, native: Path) -> dict[str, Any]:
    ds = read_detections(capture, native=False)
    nat = read_detections(native, native=True)
    if set(ds) != set(nat):
        raise ValueError(f'frames differ: {len(ds)} capture frames, {len(nat)} native frames')
    total = {'objects': Counts(), 'faces': Counts()}
    for key in sorted(ds):
        for name, is_face in (('objects', False), ('faces', True)):
            ref = [d for d in ds[key] if (d[0] == FACE_CLASS) == is_face]
            hyp = [d for d in nat[key] if (d[0] == FACE_CLASS) == is_face]
            total[name] += match_detections(ref, hyp)
    both = total['objects'] + total['faces']
    out: dict[str, Any] = {'frames': len(ds)}
    for name, c in {**total, 'all': both}.items():
        out[name] = {
            'tp': c.tp,
            'fp': c.fp,
            'fn': c.fn,
            'precision': c.precision,
            'recall': c.recall,
            'f1': c.f1,
        }
    return out


# ---------------------------------------------------------------------------------------------- judged


@dataclass(frozen=True)
class ClipFacts:
    """What one clip of an arm contributes to the three face-track measures."""

    majority: int  # labelled boxes carrying their track's majority identity
    labelled: int
    covered: tuple[int, ...]  # per covered appearance, the distinct tracks that cover it
    appearances: int


def clip_facts(part: te.ClipScore) -> ClipFacts:
    by_track: dict[Any, Counter[str]] = defaultdict(Counter)
    for track, identity in part.purity_boxes:
        if identity is not None:
            by_track[track][identity] += 1
    covered = []
    for tracks in part.appearances.values():
        hit = [t for t in tracks if t is not None]
        if tracks and len(hit) / len(tracks) >= te.COVER_SHARE_MIN - EPS:
            covered.append(len(set(hit)))
    return ClipFacts(
        sum(max(c.values()) for c in by_track.values()),
        sum(sum(c.values()) for c in by_track.values()),
        tuple(covered),
        len(part.appearances),
    )


def arm_clip_facts(
    dump: Path,
    result: Path,
    truth_path: Path,
    truth_dir: Path,
    min_px: float,
    correction: te.ClockCorrection | None = None,
    arm_on_truth_clock: bool = False,
) -> dict[str, ClipFacts]:
    clips, run = te.read_result(result)
    path = str(run['face_path'])
    by_source = te.load_dump(dump)
    truth_ids = te.read_truth(truth_path, min_px)
    out: dict[str, ClipFacts] = {}
    for index, clip in sorted(clips.items()):
        truth = json.loads((truth_dir / f'{clip}.json').read_text())
        part = te.score_clip(
            clip, truth, truth_ids.identities.get(clip, {}), truth_ids.ignore.get(clip, {}),
            by_source.get(index, []), path,
            te.ClipClock(correction.lag(clip), arm_on_truth_clock) if correction else te.NO_CLOCK,
        )  # fmt: skip
        out[clip] = clip_facts(part)
    return out


def measures(facts: Iterable[ClipFacts]) -> dict[str, float]:
    facts = list(facts)
    labelled = sum(f.labelled for f in facts)
    appearances = sum(f.appearances for f in facts)
    covered = [t for f in facts for t in f.covered]
    return {
        'purity': sum(f.majority for f in facts) / labelled if labelled else 1.0,
        'coverage': len(covered) / appearances if appearances else 0.0,
        'tracks_per_appearance': sum(covered) / len(covered) if covered else 0.0,
    }


def paired_bootstrap(
    native: Mapping[str, ClipFacts],
    ds: Mapping[str, ClipFacts],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Native minus DeepStream on each measure, resampling clips together (paired), with a 95 percent interval."""
    clips = sorted(set(native) & set(ds))
    if not clips:
        raise ValueError('no clip in common')
    rng = random.Random(seed)
    diffs: dict[str, list[float]] = {k: [] for k in ('purity', 'coverage', 'tracks_per_appearance')}
    for _ in range(resamples):
        pick = [clips[rng.randrange(len(clips))] for _ in clips]
        a, b = measures(native[c] for c in pick), measures(ds[c] for c in pick)
        for k, series in diffs.items():
            series.append(a[k] - b[k])
    point_n, point_d = measures(native[c] for c in clips), measures(ds[c] for c in clips)
    out: dict[str, Any] = {'clips': len(clips)}
    for k, values in diffs.items():
        values.sort()
        lo, hi = values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]
        higher_is_better = k != 'tracks_per_appearance'
        worse = hi < -EPS if higher_is_better else lo > EPS
        out[k] = {
            'native': point_n[k], 'deepstream': point_d[k], 'diff': point_n[k] - point_d[k],
            'ci95': [lo, hi], 'significantly_worse': worse,
            'point_worse': (point_n[k] < point_d[k] - EPS) if higher_is_better else (point_n[k] > point_d[k] + EPS),
        }  # fmt: skip
    return out


def judged_scores(
    native: tuple[Path, Path],
    ds: tuple[Path, Path],
    truth_path: Path,
    truth_dir: Path,
    min_px: float,
    correction: te.ClockCorrection | None = None,
) -> dict[str, Any]:
    """Both arms' face tracks on the judged truth at ``min_px``, whole-arm scores and the paired bootstrap.

    With a ``correction`` both arms are scored on the container clock: the native arm runs on it, DeepStream's on the
    truth clock."""
    a = arm_clip_facts(*native, truth_path, truth_dir, min_px, correction, False)
    b = arm_clip_facts(*ds, truth_path, truth_dir, min_px, correction, True)
    full = {
        'native': te.score_arm(*native, truth_path, truth_dir, min_px, correction, False).as_json(),
        'deepstream': te.score_arm(*ds, truth_path, truth_dir, min_px, correction, True).as_json(),
    }
    return {'min_face_px': min_px, 'bootstrap': paired_bootstrap(a, b), 'arms': full}


# ----------------------------------------------------------------------------------------------- cli


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('replay', help="native tracks against the capture's tracks")
    r.add_argument('--capture', required=True)
    r.add_argument('--native', required=True)
    d = sub.add_parser(
        'detections', help="native detections against the capture's nvinfer detections"
    )
    d.add_argument('--capture', required=True)
    d.add_argument('--native', required=True)
    j = sub.add_parser(
        'judged', help='face tracks of the native engine and a DeepStream arm on the judged truth'
    )
    for name in ('native-dump', 'native-result', 'ds-dump', 'ds-result', 'identities', 'truth-dir'):
        j.add_argument(f'--{name}', required=True)
    j.add_argument('--min-face-px', type=float, default=te.MIN_FACE_PX)
    j.add_argument(
        '--clock-correction', help='clock_correction.json: score both arms on the container clock'
    )
    args = parser.parse_args(argv)
    if args.cmd == 'replay':
        out = replay_scores(Path(args.capture), Path(args.native))
    elif args.cmd == 'detections':
        out = detection_scores(Path(args.capture), Path(args.native))
    else:
        out = judged_scores(
            (Path(args.native_dump), Path(args.native_result)),
            (Path(args.ds_dump), Path(args.ds_result)),
            Path(args.identities), Path(args.truth_dir), args.min_face_px,
            te.ClockCorrection.load(Path(args.clock_correction)) if args.clock_correction else None,
        )  # fmt: skip
    sys.stdout.write(json.dumps(out, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
