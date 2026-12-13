"""Writes modes.json: the oracle of tests/modes_bytetrack.rs and tests/modes_botsort.rs.

Usage: python -I modes_gen.py <ByteTrack checkout> <BoT-SORT checkout> <output json>

Three short synthetic sequences are run through the reference implementations and the ids (and boxes)
they report are recorded beside the detections:

- ByteTrack (Zhang et al., ECCV 2022, arXiv 2110.06864), https://github.com/ifzhang/ByteTrack, MIT,
  commit d1bf0191adff59bc8fcfeaa0b33d3d1642552a99: `yolox/tracker/byte_tracker.py`;
- BoT-SORT (Aharon et al., arXiv 2206.14651), https://github.com/NirAharon/BoT-SORT, MIT,
  commit 251985436d6712aaf682aaaf5f71edb4987224bd: `tracker/bot_sort.py`.

The checkouts are kept out of this tree and run unmodified; only their imports are satisfied here:

- `np.float` (removed from numpy) is set to `float`;
- `lap.lapjv(cost, extend_cost=True, cost_limit=...)` is rebuilt from scipy's `linear_sum_assignment`
  on the same extended matrix `lap` builds (limit / 2 borders, zero corner);
- `cython_bbox.bbox_overlaps` is its +1 pixel convention in numpy;
- BoT-SORT's camera motion compensation is the reference's own `none` method (the identity), its
  `fast_reid` encoder is replaced by the features this script puts in the sequence, and `matplotlib`
  (imported, never used) is a stub.

Reported boxes and ids are those of the tracks with `is_activated` (ByteTrack's own output filter,
and the commented-out filter in BoT-SORT's `update`: its live line also reports a new track before
it is confirmed, which no other mode here does).
"""

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.optimize


np.float = float  # the reference code predates numpy 2

FEATURE_DIM = 8
IMAGE = (720, 1280)


def install_shims(bytetrack_dir, botsort_dir):
    lap = types.ModuleType('lap')

    def lapjv(cost, extend_cost=True, cost_limit=np.inf):
        if not extend_cost:
            raise ValueError('the references only call lapjv with extend_cost=True')
        n, m = cost.shape
        size = n + m
        extended = np.full((size, size), cost_limit / 2.0)
        extended[n:, m:] = 0.0
        extended[:n, :m] = cost
        rows, cols = scipy.optimize.linear_sum_assignment(extended)
        x = np.full(n, -1, dtype=int)
        y = np.full(m, -1, dtype=int)
        for r, c in zip(rows, cols, strict=True):
            if r < n and c < m and cost[r, c] <= cost_limit:
                x[r] = c
                y[c] = r
        return 0.0, x, y

    lap.lapjv = lapjv
    sys.modules['lap'] = lap

    bbox = types.ModuleType('cython_bbox')

    def bbox_overlaps(boxes, query):
        out = np.zeros((len(boxes), len(query)))
        for i, a in enumerate(boxes):
            for j, b in enumerate(query):
                iw = min(a[2], b[2]) - max(a[0], b[0]) + 1
                ih = min(a[3], b[3]) - max(a[1], b[1]) + 1
                if iw > 0 and ih > 0:
                    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
                    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
                    out[i, j] = iw * ih / (area_a + area_b - iw * ih)
        return out

    bbox.bbox_overlaps = bbox_overlaps
    sys.modules['cython_bbox'] = bbox

    for name, path in (
        ('yolox', bytetrack_dir / 'yolox'),
        ('yolox.tracker', bytetrack_dir / 'yolox' / 'tracker'),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    package = types.ModuleType('tracker')
    package.__path__ = [str(botsort_dir / 'tracker')]
    sys.modules['tracker'] = package

    fast_reid = types.ModuleType('fast_reid')
    fast_reid.__path__ = []
    interface = types.ModuleType('fast_reid.fast_reid_interfece')
    # the tracker builds it with (config, weights, device); run_botsort replaces it per frame

    class FastReIDInterface:
        def __init__(self, *_args, **_kwargs):
            pass

    interface.FastReIDInterface = FastReIDInterface
    sys.modules['fast_reid'] = fast_reid
    sys.modules['fast_reid.fast_reid_interfece'] = interface
    matplotlib = types.ModuleType('matplotlib')
    matplotlib.pyplot = types.ModuleType('matplotlib.pyplot')
    sys.modules['matplotlib'] = matplotlib
    sys.modules['matplotlib.pyplot'] = matplotlib.pyplot


def feature(rng, base):
    vector = base + rng.normal(0.0, 0.05, FEATURE_DIM)
    return (vector / np.linalg.norm(vector)).tolist()


def unit_vector(rng):
    vector = rng.normal(0.0, 1.0, FEATURE_DIM)
    return vector / np.linalg.norm(vector)


def jitter(rng, box):
    return [float(v + rng.normal(0.0, 1.0)) for v in box]


def sequences():
    rng = np.random.default_rng(7)
    out = []

    # 1. A person whose score drops under the high threshold for five frames, a person who crosses it,
    # a late arrival, a faint false positive and a one-frame ghost that starts a track no frame confirms.
    frames = []
    base = {name: unit_vector(rng) for name in 'ABCG'}
    for t in range(60):
        dets = []
        a_score = 0.35 if 15 <= t < 20 else 0.9
        for name, box, score in (
            ('A', [100 + 6 * t, 200, 60, 120], a_score),
            ('B', [600 - 5 * t, 210, 64, 128], 0.88),
        ):
            dets.append((name, jitter(rng, box), score))
        if t >= 8:
            dets.append(('C', jitter(rng, [400, 400, 80, 60]), 0.95))
        if t == 8:
            dets.append(('G', [900.0, 100.0, 40.0, 40.0], 0.3))
        if t == 30:
            dets.append(('G', [1000.0, 500.0, 50.0, 50.0], 0.65))
        frames.append(
            [
                {
                    'ltwh': box,
                    'score': score,
                    'class': 0,
                    'feat': feature(rng, base[name if name in base else 'G']),
                }
                for name, box, score in dets
            ]
        )
    out.append({'name': 'low_score_dip', 'frames': frames})

    # 2. A target missing for ten frames (found again) and another for forty (a new id past the
    # buffer); a static box scoring 0.75 for forty frames and 0.55 after.
    frames = []
    base = {name: unit_vector(rng) for name in 'DEF'}
    for t in range(80):
        dets = []
        if not 20 <= t < 30:
            dets.append(('D', jitter(rng, [200 + 3 * t, 150, 50, 100]), 0.9))
        if t < 25 or t >= 65:
            dets.append(('E', jitter(rng, [800 - 2 * t, 300, 90, 60]), 0.9))
        dets.append(('F', jitter(rng, [500, 500, 70, 70]), 0.75 if t < 40 else 0.55))
        frames.append(
            [
                {'ltwh': box, 'score': score, 'class': 0, 'feat': feature(rng, base[name])}
                for name, box, score in dets
            ]
        )
    out.append({'name': 'lost_and_found', 'frames': frames})

    # 3. Two people of nearly one size cross at frame 30 (the first drops under the high threshold while
    # they overlap), one walks down the frame, one arrives at frame 20; every box carries a feature.
    frames = []
    base = {name: unit_vector(rng) for name in 'GHIJ'}
    for t in range(60):
        dets = [
            ('G', jitter(rng, [100 + 7 * t, 300, 60, 120]), 0.4 if 28 <= t < 33 else 0.9),
            ('H', jitter(rng, [520 - 7 * t, 305, 62, 122]), 0.9),
            ('I', jitter(rng, [900, 100 + 4 * t, 50, 100]), 0.9),
        ]
        if t >= 20:
            dets.append(('J', jitter(rng, [300, 500, 70, 70]), 0.92))
        frames.append(
            [
                {'ltwh': box, 'score': score, 'class': 0, 'feat': feature(rng, base[name])}
                for name, box, score in dets
            ]
        )
    out.append({'name': 'crossing_with_features', 'frames': frames})
    return out


def as_tlbr(frame):
    rows = [
        [
            d['ltwh'][0],
            d['ltwh'][1],
            d['ltwh'][0] + d['ltwh'][2],
            d['ltwh'][1] + d['ltwh'][3],
            d['score'],
        ]
        for d in frame
    ]
    return np.array(rows, dtype=float).reshape(-1, 5)


def run_bytetrack(module, frames, params):
    args = SimpleNamespace(
        track_thresh=params['track_thresh'],
        track_buffer=params['track_buffer'],
        match_thresh=params['match_thresh'],
        mot20=False,
    )
    # ids come from a class counter this reference never resets; each run starts from 1
    module.BaseTrack._count = 0
    tracker = module.BYTETracker(args, frame_rate=30)
    result = []
    for frame in frames:
        online = tracker.update(as_tlbr(frame), IMAGE, IMAGE)
        result.append(sorted(report(t) for t in online))
    return result


def run_botsort(module, frames, params, with_reid):
    module.BaseTrack.clear_count()
    args = SimpleNamespace(
        track_high_thresh=params['track_high_thresh'],
        track_low_thresh=params['track_low_thresh'],
        new_track_thresh=params['new_track_thresh'],
        track_buffer=params['track_buffer'],
        match_thresh=params['match_thresh'],
        proximity_thresh=params['proximity_thresh'],
        appearance_thresh=params['appearance_thresh'],
        with_reid=with_reid,
        fast_reid_config='',
        fast_reid_weights='',
        device='cpu',
        cmc_method='none',
        name='',
        ablation=False,
        mot20=False,
    )
    tracker = module.BoTSORT(args, frame_rate=30)
    result = []
    for frame in frames:
        dets = as_tlbr(frame)
        if with_reid:
            # the reference encodes the boxes that pass the high threshold, in the frame's order
            kept = [d['feat'] for d in frame if d['score'] > params['track_high_thresh']]
            tracker.encoder = SimpleNamespace(
                inference=lambda _img, _boxes, kept=kept: [np.array(f) for f in kept]
            )
        # five columns: with a sixth the reference multiplies the score by it (`update` reads
        # `output_results[:, 4] * output_results[:, 5]`), which here would zero every score
        online = tracker.update(dets, None)
        result.append(sorted(report(t) for t in online if t.is_activated))
    return result


def report(track):
    left, top, width, height = (float(v) for v in track.tlwh)
    return (int(track.track_id), [left, top, width, height])


def main():
    bytetrack_dir, botsort_dir, output = (Path(a) for a in sys.argv[1:4])
    install_shims(bytetrack_dir, botsort_dir)
    byte = importlib.import_module('yolox.tracker.byte_tracker')
    bot = importlib.import_module('tracker.bot_sort')

    byte_params = {'track_thresh': 0.5, 'track_buffer': 30, 'match_thresh': 0.8}
    bot_params = {
        'track_high_thresh': 0.6,
        'track_low_thresh': 0.1,
        'new_track_thresh': 0.7,
        'track_buffer': 30,
        'match_thresh': 0.8,
        'proximity_thresh': 0.5,
        'appearance_thresh': 0.25,
    }
    seqs = sequences()
    runs = []
    for seq in seqs:
        runs.append({'sequence': seq['name'], 'mode': 'bytetrack', 'params': byte_params})
        runs[-1]['frames'] = run_bytetrack(byte, seq['frames'], byte_params)
        for reid in (False, True):
            runs.append(
                {
                    'sequence': seq['name'],
                    'mode': 'botsort_reid' if reid else 'botsort',
                    'params': bot_params,
                }
            )
            runs[-1]['frames'] = run_botsort(bot, seq['frames'], bot_params, reid)
    document = {
        'provenance': {
            'bytetrack': {
                'repository': 'https://github.com/ifzhang/ByteTrack',
                'licence': 'MIT',
                'commit': 'd1bf0191adff59bc8fcfeaa0b33d3d1642552a99',
            },
            'botsort': {
                'repository': 'https://github.com/NirAharon/BoT-SORT',
                'licence': 'MIT',
                'commit': '251985436d6712aaf682aaaf5f71edb4987224bd',
            },
            'generator': 'tests/fixtures/modes_gen.py',
            'seed': 7,
            'feature_dim': FEATURE_DIM,
        },
        'sequences': seqs,
        'runs': [
            {
                **run,
                'frames': [[{'id': i, 'ltwh': box} for i, box in frame] for frame in run['frames']],
            }
            for run in runs
        ],
    }
    output.write_text(json.dumps(document, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
