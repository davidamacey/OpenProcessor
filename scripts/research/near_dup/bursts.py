"""Run R4: the capture-time chain and the burst grouping, scored against Apple burst ids (metadata truth).

Registration: ``docs/research/near_duplicate_detection.md`` section 9. No picture is ever viewed: the truth is the
private burst map and the capture times of the raw tag table, the vectors are written by ``encode.py``.
Subcommands:

* ``select``: choose the photos to encode (the burst photos and every same-camera photo a chain of the largest
  window joins to one of them) and write ``items.private.json`` and the encode path list;
* ``score``: chain by time, group by similarity inside each chain, score purity and completeness.

Private inputs and outputs stay under ``artifacts_local/research/R4/``; the scored output holds counts and rates only.
"""

from __future__ import annotations

import argparse
import calendar
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.research.near_dup import group


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.heic')
ENCODABLE_EXTENSIONS = ('.jpg', '.jpeg')
WINDOWS = (2.0, 5.0, 10.0)
CUTS = (0.80, 0.85, 0.88, 0.90, 0.92)
PURITY_BAR = 0.95
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20261120
RAW_FIELDS = (
    'Directory',
    'FileName',
    'BurstUUID',
    'ContentIdentifier',
    'DateTimeOriginal',
    'CreationDate',
    'Make',
    'Model',
    'ImageCaptureType',
)
MAX_ITEMS = 40_000


def parse_time(value: str | None) -> float | None:
    """Seconds of an EXIF ``YYYY:MM:DD HH:MM:SS`` (any suffix ignored); ``None`` when absent or unreadable."""
    if not value or value == '-':
        return None
    try:
        return float(calendar.timegm(time.strptime(value[:19], '%Y:%m:%d %H:%M:%S')))
    except ValueError:
        return None


def read_rows(raw_tags: Path) -> list[dict]:
    """Image rows of the raw tag table: ``{path, time, camera}`` (``time`` is ``None`` when unplaced)."""
    rows = []
    with raw_tags.open(encoding='utf-8', errors='replace') as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) != len(RAW_FIELDS):
                continue
            tags = {k: v for k, v in zip(RAW_FIELDS, parts, strict=True) if v not in {'', '-'}}
            name = tags.get('FileName', '')
            if not name.lower().endswith(IMAGE_EXTENSIONS) or 'Directory' not in tags:
                continue
            rows.append(
                {
                    'path': f'{tags["Directory"]}/{name}',
                    'time': parse_time(tags.get('DateTimeOriginal')),
                    'camera': f'{tags.get("Make", "")}|{tags.get("Model", "")}',
                }
            )
    return rows


def read_burst_truth(path: Path) -> dict[str, str]:
    """``{file path: burst id}`` of the private burst map."""
    groups = json.loads(path.read_text())['groups']
    return {f: g['burst_id'] for g in groups for f in g['files']}


def chain_by_time(
    times: list[float | None], cameras: list[str], window: float
) -> tuple[np.ndarray, int]:
    """Chain id per item: within one camera, sorted by time, a gap above ``window`` seconds starts a new chain.

    A photo with no capture time joins no chain: it gets a chain of its own and is counted as unplaced.
    """
    labels = np.full(len(times), -1, dtype=np.int64)
    placed = sorted(
        (i for i, t in enumerate(times) if t is not None),
        key=lambda i: (cameras[i], times[i]),
    )
    chain = -1
    previous = None
    for i in placed:
        t = times[i]
        if previous is None or cameras[i] != cameras[previous] or t - times[previous] > window:  # type: ignore[operator]
            chain += 1
        labels[i] = chain
        previous = i
    unplaced = np.flatnonzero(labels < 0)
    labels[unplaced] = chain + 1 + np.arange(len(unplaced))
    return labels, len(unplaced)


def group_in_chains(x: np.ndarray, chains: np.ndarray, cut: float) -> np.ndarray:
    """Group id per item: single linkage above ``cut`` between photos of the same chain only."""
    ei, ej = [], []
    order = np.argsort(chains, kind='stable')
    bounds = np.flatnonzero(np.diff(chains[order])) + 1
    for members in np.split(order, bounds):
        if len(members) < 2:
            continue
        edges = group.edges_from_vectors(x[members], floor=cut)
        i, j = edges.at(cut)
        ei.append(members[i])
        ej.append(members[j])
    if not ei:
        return np.arange(len(chains), dtype=np.int64)
    return group.components(len(chains), np.concatenate(ei), np.concatenate(ej))


def purity_completeness(labels: np.ndarray, truth: list[str | None]) -> dict:
    """Per-group purity and per-burst completeness against the burst ids.

    A group is two or more photos. Its purity is the share of its photos of its most common burst id, a photo
    with no burst id counting as wrong. A burst's completeness is the share of its photos in its largest group.
    """
    purity: list[float] = []
    sizes = Counter(labels.tolist())
    by_group: dict[int, list[str | None]] = {}
    for label, t in zip(labels.tolist(), truth, strict=True):
        if sizes[label] >= 2:
            by_group.setdefault(label, []).append(t)
    correct = 0
    total = 0
    for members in by_group.values():
        top = Counter(t for t in members if t is not None).most_common(1)
        hit = top[0][1] if top else 0
        purity.append(hit / len(members))
        correct += hit
        total += len(members)
    per_burst: dict[str, Counter] = {}
    for label, t in zip(labels.tolist(), truth, strict=True):
        if t is not None:
            per_burst.setdefault(t, Counter())[label] += 1
    complete = [c.most_common(1)[0][1] / sum(c.values()) for c in per_burst.values()]
    return {
        'groups': len(purity),
        'photos_in_groups': total,
        'purity': _mean_ci(purity),
        'purity_photo_weighted': correct / total if total else None,
        'pure_groups': sum(1 for p in purity if p == 1.0),
        'bursts': len(complete),
        'completeness': _mean_ci(complete),
        'complete_bursts': sum(1 for c in complete if c == 1.0),
    }


def _mean_ci(values: list[float]) -> dict:
    """Mean and 95 % percentile bootstrap interval over the values (10,000 resamples, fixed seed)."""
    if not values:
        return {'n': 0, 'mean': None, 'ci': None}
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOTSTRAP)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'n': len(v), 'mean': float(v.mean()), 'ci': [float(lo), float(hi)]}


def select_items(
    rows: list[dict], burst_of: dict[str, str], window: float, limit_groups: int = 0
) -> tuple[list[dict], dict]:
    """Burst photos and every photo of a window chain holding one; counts only in the second value."""
    if limit_groups:
        keep_ids = sorted(set(burst_of.values()))[:limit_groups]
        burst_of = {f: b for f, b in burst_of.items() if b in keep_ids}
    by_path = {r['path']: i for i, r in enumerate(rows)}
    missing = [f for f in burst_of if f not in by_path]
    if missing:
        raise SystemExit(f'{len(missing)} burst files are not in the raw tag table: stop')
    chains, _ = chain_by_time([r['time'] for r in rows], [r['camera'] for r in rows], window)
    wanted = {int(chains[by_path[f]]) for f in burst_of}
    items = []
    for i, r in enumerate(rows):
        if int(chains[i]) in wanted or r['path'] in burst_of:
            items.append(
                {
                    **r,
                    'burst': burst_of.get(r['path']),
                    'encodable': r['path'].lower().endswith(ENCODABLE_EXTENSIONS),
                }
            )
    stats = {
        'burst_photos': len(burst_of),
        'items': len(items),
        'encodable': sum(1 for it in items if it['encodable']),
    }
    return items, stats


def score(
    items: list[dict], x: np.ndarray, windows: tuple[float, ...], cuts: tuple[float, ...]
) -> dict:
    """Time-only arm and every (window, cut) arm over the selected items; ``x`` has a zero row per unencodable item."""
    times = [it['time'] for it in items]
    cameras = [it['camera'] for it in items]
    truth = [it['burst'] for it in items]
    out: dict = {'items': len(items), 'unplaced': sum(1 for t in times if t is None), 'windows': {}}
    for w in windows:
        chains, _ = chain_by_time(times, cameras, w)
        arms = {'time_only': purity_completeness(chains, truth)}
        for cut in cuts:
            arms[f'cut_{cut}'] = purity_completeness(group_in_chains(x, chains, cut), truth)
        for arm in arms.values():
            arm['meets_purity_bar'] = (arm['purity']['mean'] or 0.0) >= PURITY_BAR
        out['windows'][str(w)] = arms
    return out


def _select(args: argparse.Namespace) -> int:
    rows = read_rows(args.raw_tags)
    items, stats = select_items(
        rows, read_burst_truth(args.bursts), max(args.windows), args.limit_groups
    )
    if stats['items'] > args.max_items:
        raise SystemExit(f'{stats["items"]} items are above the bound {args.max_items}: stop')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'items.private.json').write_text(json.dumps(items))
    (args.out_dir / 'paths.private.txt').write_text(
        '\n'.join(it['path'] for it in items if it['encodable']) + '\n'
    )
    sys.stdout.write(json.dumps(stats) + '\n')
    return 0


def _score(args: argparse.Namespace) -> int:
    items = json.loads(args.items.read_text())
    meta = json.loads(args.vectors.with_suffix('.json').read_text())
    vec = np.load(args.vectors.with_suffix('.npy'))
    encodable = [it['path'] for it in items if it['encodable']]
    if meta['paths'] != encodable:
        raise SystemExit('vector order does not match the selected items')
    x = np.zeros((len(items), vec.shape[1]), dtype=np.float32)
    x[[i for i, it in enumerate(items) if it['encodable']]] = vec
    result = score(items, x, tuple(args.windows), tuple(args.cuts))
    result['space'] = meta['space']
    result['unencodable'] = sum(1 for it in items if not it['encodable'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + '\n')
    sys.stdout.write(f'wrote {args.out}\n')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select', help='choose the photos to encode')
    s.add_argument('--raw-tags', type=Path, required=True)
    s.add_argument('--bursts', type=Path, required=True)
    s.add_argument('--out-dir', type=Path, required=True)
    s.add_argument('--windows', type=float, nargs='*', default=list(WINDOWS))
    s.add_argument('--max-items', type=int, default=MAX_ITEMS)
    s.add_argument('--limit-groups', type=int, default=0, help='dry run: first N burst ids only')
    s.set_defaults(fn=_select)
    r = sub.add_parser('score', help='chain, group and score')
    r.add_argument('--items', type=Path, required=True)
    r.add_argument('--vectors', type=Path, required=True, help='encode.py output prefix')
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--windows', type=float, nargs='*', default=list(WINDOWS))
    r.add_argument('--cuts', type=float, nargs='*', default=list(CUTS))
    r.set_defaults(fn=_score)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == '__main__':
    raise SystemExit(main())
