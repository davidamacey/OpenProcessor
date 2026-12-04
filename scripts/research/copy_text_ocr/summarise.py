"""R5: the result tables (markdown on stdout) from ``results/*.json``.

Per arm: kit lines and words on T100, T300, T400 (T100 + T300) and C400; the bootstrap 95 % interval of the
T400 line-share difference against ``--base``; the C400 word difference; over-merge rate; served lines per
photo; the plan's decision test (5.9 rule 1) as a column. ``timing.json`` (from ``time_arms.py``) adds latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score


BETTER_MIN = 0.02
WORDS_C400_MAX_DROP = 0.01
OVER_MERGE_ALLOWANCE = 0.02


def load(results: Path) -> dict[str, dict[str, dict[str, Any]]]:
    arms: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(results.glob('*_*.json')):
        if path.name in {'timing.json', 'ceiling.json'}:
            continue
        arm, _, name = path.stem.rpartition('_')
        arms.setdefault(arm, {})[name] = json.loads(path.read_text())
    return arms


def t400(arm: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
    if 'T100' not in arm or 'T300' not in arm:
        return None
    return {**arm['T100']['per_photo'], **arm['T300']['per_photo']}


def pooled(arm: dict[str, dict[str, Any]], set_name: str) -> dict[str, dict[str, Any]] | None:
    if set_name == 'T400':
        return t400(arm)
    return arm[set_name]['per_photo'] if set_name in arm else None


def share(totals: dict[str, Any] | None, key: str = 'lines_share') -> str:
    return '-' if totals is None else f'{totals[key]:.3f}'


def decision(name: str, arms: dict[str, Any], base: str) -> tuple[str, str]:
    """(cell text, verdict) of arm ``name`` against ``base`` by the plan's rule 1."""
    a, b = t400(arms[name]), t400(arms[base])
    if a is None or b is None:
        return 'n/a', 'n/a'
    boot = score.bootstrap_diff(a, b, 'lines_found', 'lines_total')
    cell = f'{boot["diff"]:+.3f} [{boot["lo"]:+.3f}, {boot["hi"]:+.3f}]'
    ta, tb = score.total(a), score.total(b)
    ok = boot['diff'] >= BETTER_MIN and boot['lo'] > 0
    if 'C400' in arms[name] and 'C400' in arms[base]:
        drop = (
            arms[base]['C400']['totals']['words_share']
            - arms[name]['C400']['totals']['words_share']
        )
        ok = ok and drop <= WORDS_C400_MAX_DROP
    ok = ok and ta['over_merge_rate'] <= tb['over_merge_rate'] + OVER_MERGE_ALLOWANCE
    return cell, 'better' if ok else 'no'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--base', default='A')
    ap.add_argument('--intervals', action='store_true', help='per-set line and word intervals')
    args = ap.parse_args()
    arms = load(args.results)
    timing = {}
    if (args.results / 'timing.json').exists():
        timing = json.loads((args.results / 'timing.json').read_text())
    print(f'Base for the differences: {args.base}\n')
    print(
        '| Arm | T100 lines | T100 words | T300 lines | T300 words | T400 lines | T400 diff vs base [95% CI] '
        '| C400 lines | C400 words | over-merge T400 | served/photo T400 | overflow T400 | rule 1 |'
    )
    print('|' + '---|' * 13)
    for name in sorted(arms, key=lambda n: (n.split('+')[0], n)):
        a = arms[name]
        p = t400(a)
        tot = score.total(p) if p else None
        cell, verdict = decision(name, arms, args.base) if args.base in arms else ('n/a', 'n/a')
        overflow = sum(x['overflow'] for x in p.values()) if p else 0
        print(
            f'| {name} | {share(a.get("T100", {}).get("totals"))} | '
            f'{share(a.get("T100", {}).get("totals"), "words_share")} | '
            f'{share(a.get("T300", {}).get("totals"))} | {share(a.get("T300", {}).get("totals"), "words_share")} | '
            f'{share(tot)} | {cell} | {share(a.get("C400", {}).get("totals"))} | '
            f'{share(a.get("C400", {}).get("totals"), "words_share")} | '
            f'{"-" if tot is None else f"{tot['over_merge_rate']:.3f}"} | '
            f'{"-" if tot is None else f"{tot['served_per_photo']:.1f}"} | {overflow} | {verdict} |'
        )
    if args.intervals:
        print(
            f'\nDifference against {args.base} with a bootstrap 95 % interval (1,000 resamples over photos, seed 0)\n'
        )
        print('| Arm | set | lines diff [95% CI] | words diff [95% CI] |')
        print('|---|---|---|---|')
        for name in sorted(arms, key=lambda n: (n.split('+')[0], n)):
            if name == args.base or args.base not in arms:
                continue
            for set_name in ('T100', 'T300', 'T400', 'C400'):
                pa, pb = pooled(arms[name], set_name), pooled(arms[args.base], set_name)
                if pa is None or pb is None:
                    continue
                lines = score.bootstrap_diff(pa, pb, 'lines_found', 'lines_total')
                words = score.bootstrap_diff(pa, pb, 'words_found', 'words_total')
                print(
                    f'| {name} | {set_name} | {lines["diff"]:+.3f} [{lines["lo"]:+.3f}, {lines["hi"]:+.3f}] | '
                    f'{words["diff"]:+.3f} [{words["lo"]:+.3f}, {words["hi"]:+.3f}] |'
                )
    if timing:
        print(
            '\n| Arm | p50 s | p95 s | mean s | det s | ori s | rec s | 100k photos (h, single stream) | peak VRAM allocated MB | reserved MB | process MB (nvidia-smi) |'
        )
        print('|' + '---|' * 11)
        for name, t in timing.items():
            print(
                f'| {name} | {t["p50"]:.3f} | {t["p95"]:.3f} | {t["mean"]:.3f} | {t["stage"].get("det", 0):.3f} | '
                f'{t["stage"].get("ori", 0):.3f} | {t["stage"].get("rec", 0):.3f} | '
                f'{t["mean"] * 100000 / 3600:.1f} | {t["vram_allocated_mb"]:.0f} | {t["vram_reserved_mb"]:.0f} | {t["vram_process_mb"]:.0f} |'
            )


if __name__ == '__main__':
    main()
