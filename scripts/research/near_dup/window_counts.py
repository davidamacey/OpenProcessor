"""Run R4: time-gap counts of the burst photos on the raw tag table (aggregates only).

Registration: ``docs/research/near_duplicate_detection.md`` section 9. For each window, the share of burst photos
within the window of the photo before them (in their camera's timeline, and inside their own burst) and how many
window chains that hold a burst photo also hold photos of no burst. Nothing here names a file or a burst id.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from scripts.research.near_dup import bursts


def gap_shares(rows: list[dict], burst_of: dict[str, str], windows: tuple[float, ...]) -> dict:
    """Counts and shares for each window; ``rows`` as ``bursts.read_rows``."""
    times = [r['time'] for r in rows]
    cameras = [r['camera'] for r in rows]
    is_burst = np.array([r['path'] in burst_of for r in rows])
    placed = [i for i, t in enumerate(times) if t is not None]
    placed_time: dict[int, float] = {i: t for i, t in enumerate(times) if t is not None}
    order = sorted(placed, key=lambda i: (cameras[i], placed_time[i]))
    prev_gap: dict[int, float] = {}
    for a, b in itertools.pairwise(order):
        if cameras[a] == cameras[b]:
            prev_gap[b] = placed_time[b] - placed_time[a]
    in_burst: dict[int, float] = {}
    members: dict[str, list[int]] = {}
    for i in placed:
        if is_burst[i]:
            members.setdefault(burst_of[rows[i]['path']], []).append(i)
    for idx in members.values():
        idx.sort(key=lambda i: placed_time[i])
        for a, b in itertools.pairwise(idx):
            in_burst[b] = placed_time[b] - placed_time[a]
    n_burst = int(is_burst.sum())
    out: dict = {
        'burst_photos': n_burst,
        'burst_photos_without_time': n_burst - sum(1 for i in placed if is_burst[i]),
        'bursts': len(members),
        'windows': {},
    }
    for w in windows:
        chains, _ = bursts.chain_by_time(times, cameras, w)
        holding = {int(chains[i]) for i in np.flatnonzero(is_burst)}
        size = np.bincount(chains)
        other = np.bincount(chains[~is_burst], minlength=len(size))
        mixed = sum(1 for c in holding if other[c] > 0)
        out['windows'][str(w)] = {
            'burst_photos_within_of_camera_previous': sum(
                1 for i in np.flatnonzero(is_burst) if prev_gap.get(int(i), np.inf) <= w
            ),
            'burst_photos_within_of_burst_previous': sum(1 for g in in_burst.values() if g <= w),
            'burst_photos_with_burst_previous': len(in_burst),
            'chains_holding_a_burst': len(holding),
            'chains_holding_a_burst_and_other_photos': mixed,
            'largest_chain_holding_a_burst': int(max((size[c] for c in holding), default=0)),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-tags', type=Path, required=True)
    ap.add_argument('--bursts', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--windows', type=float, nargs='*', default=list(bursts.WINDOWS))
    ap.add_argument('--limit-rows', type=int, default=0, help='dry run: first N image rows only')
    args = ap.parse_args(argv)
    rows = bursts.read_rows(args.raw_tags)
    burst_of = bursts.read_burst_truth(args.bursts)
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    result = gap_shares(rows, burst_of, tuple(args.windows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + '\n')
    sys.stdout.write(f'wrote {args.out}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
