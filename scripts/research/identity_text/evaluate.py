"""Score the predictions of ``read_plates.py`` into one aggregate file (numbers and identifiers only).

    python -I evaluate.py openalpr <run_dir>                    # reads truth_openalpr.jsonl, preds_openalpr_*.jsonl
    python -I evaluate.py setp <run_dir> --cuts <run_dir>/aggregates_openalpr.json

``openalpr`` writes ``aggregates_openalpr.json``: per reader the accuracy (overall, by region, by half), the
confident tier on the test half with the cut fitted on the dev half, and each dedicated reader against
today's reader (paired). ``setp`` writes ``aggregates_setp.json``: the same accuracy and tiers with the
cut carried over from the public dev half, and, when at least 30 groups of at least 3 photos share a
settled text, the vote against the best single frame; otherwise the vote is recorded as not measured.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.identity_text import score, vote


TARGET_PRECISION = 0.99
COVERAGE_BAR = 0.30
READER_BAR_POINTS = 0.02
TODAYS = 'todays'
CURVE_POINTS = 25


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _rate(flags: list[bool]) -> dict[str, float | int]:
    lo, hi = score.wilson(sum(flags), len(flags)) if flags else (float('nan'), float('nan'))
    return {
        'n': len(flags),
        'k': sum(flags),
        'rate': sum(flags) / len(flags) if flags else float('nan'),
        'lo': lo,
        'hi': hi,
    }


def _accuracy(rows: list[dict[str, Any]], truth: dict[str, str]) -> dict[str, Any]:
    pairs = [(r['text'], truth[r['id']]) for r in rows]
    return {
        'n': len(rows),
        'char_accuracy': score.char_accuracy(pairs),
        'exact': _rate([score.exact(p, t) for p, t in pairs]),
        'exact_folded': _rate([score.exact(p, t, folded=True) for p, t in pairs]),
        'no_reading': sum(1 for r in rows if not r['text']),
    }


def _tier_block(
    rows: list[dict[str, Any]], truth: dict[str, str], cut: float | None
) -> dict[str, Any]:
    kept = [
        (r['conf_min'], score.exact(r['text'], truth[r['id']]))
        for r in rows
        if r['text'] and r['conf_min'] is not None
    ]
    points = score.risk_coverage(kept)
    step = max(1, len(points) // CURVE_POINTS)
    block: dict[str, Any] = {
        'n_plates': len(rows),
        'cut': cut,
        'curve': [
            {
                'threshold': p.threshold,
                'coverage_of_plates': p.n_kept / len(rows),
                'precision': p.precision,
                'n_kept': p.n_kept,
            }
            for p in points[::step]
        ],
    }
    if cut is not None:
        tiers = [score.assign_tier(r['text'], r['conf_min'], cut) for r in rows]
        sel = [
            score.exact(r['text'], truth[r['id']])
            for r, tier in zip(rows, tiers, strict=True)
            if tier == score.TIER_CONFIDENT
        ]
        lo, hi = score.clopper_pearson(sum(sel), len(sel)) if sel else (float('nan'), float('nan'))
        coverage = len(sel) / len(rows)
        block.update(
            {
                'tier_counts': {
                    t: tiers.count(t)
                    for t in (score.TIER_CONFIDENT, score.TIER_PARTIAL, score.TIER_NONE)
                },
                'n_confident': len(sel),
                'n_correct': sum(sel),
                'precision_lo': lo,
                'precision_hi': hi,
                'coverage': coverage,
                'bar_met': bool(sel) and lo >= TARGET_PRECISION and coverage >= COVERAGE_BAR,
            }
        )
    return block


def _compare(
    a: list[dict[str, Any]], b: list[dict[str, Any]], truth: dict[str, str]
) -> dict[str, Any]:
    ca = [float(score.exact(r['text'], truth[r['id']])) for r in a]
    cb = [float(score.exact(r['text'], truth[r['id']])) for r in b]
    diff, lo, hi = score.paired_bootstrap(ca, cb)
    only_a = sum(1 for x, y in zip(ca, cb, strict=True) if x > y)
    only_b = sum(1 for x, y in zip(ca, cb, strict=True) if y > x)
    return {
        'n': len(ca),
        'diff': diff,
        'lo': lo,
        'hi': hi,
        'only_candidate_right': only_a,
        'only_todays_right': only_b,
        'mcnemar_p': score.mcnemar_exact(only_a, only_b),
        'bar_met': diff >= READER_BAR_POINTS and lo > 0,
    }


def _only(rows: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
    return [r for r in rows if r['id'] in ids]


def _preds(run_dir: Path, dataset: str) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for f in sorted(run_dir.glob(f'preds_{dataset}_*.jsonl')):
        rows = _load(f)
        out[rows[0]['reader']] = sorted(rows, key=lambda r: r['id'])
    return out


def run_openalpr(run_dir: Path) -> None:
    truth_rows = _load(run_dir / 'truth_openalpr.jsonl')
    truth = {r['id']: r['truth'] for r in truth_rows}
    by_region: dict[str, list[str]] = {}
    for r in truth_rows:
        by_region.setdefault(r['region'], []).append(r['id'])
    half = score.split_dev_test(by_region)
    region = {r['id']: r['region'] for r in truth_rows}
    preds = _preds(run_dir, 'openalpr')
    agg: dict[str, Any] = {
        'seed': score.SEED,
        'n_plates': len(truth),
        'readers': {},
        'vs_todays': {},
    }
    for name, rows in preds.items():
        dev = [r for r in rows if half[r['id']] == 'dev']
        test = [r for r in rows if half[r['id']] == 'test']
        cut = score.fit_cut(
            [
                (r['conf_min'], score.exact(r['text'], truth[r['id']]))
                for r in dev
                if r['text'] and r['conf_min'] is not None
            ],
            TARGET_PRECISION,
        )
        agg['readers'][name] = {
            'all': _accuracy(rows, truth),
            'dev': _accuracy(dev, truth),
            'test': _accuracy(test, truth),
            'by_region': {
                g: _accuracy([r for r in rows if region[r['id']] == g], truth)
                for g in sorted(by_region)
            },
            'confidence_kind': rows[0]['conf_kind'],
            'tier_test': _tier_block(test, truth, cut),
        }
    if TODAYS in preds:
        for name, rows in preds.items():
            if name == TODAYS:
                continue
            test_ids = {i for i, h in half.items() if h == 'test'}
            agg['vs_todays'][name] = {
                'all': _compare(rows, preds[TODAYS], truth),
                'test': _compare(_only(rows, test_ids), _only(preds[TODAYS], test_ids), truth),
            }
    score.write_aggregates(run_dir / 'aggregates_openalpr.json', agg)
    print(json.dumps({k: v for k, v in agg.items() if k != 'readers'}, indent=1))


def _readings(rows: list[dict[str, Any]]) -> list[vote.Reading]:
    return [
        vote.Reading(
            r['text'],
            r['conf_min'],
            r['conf_mean'],
            tuple(r['char_probs']) if r['char_probs'] else None,
        )
        for r in rows
        if r['text'] and r['conf_min'] is not None
    ]


def _vote_block(
    groups: dict[str, list[str]], rows: dict[str, dict[str, Any]], k: int | None
) -> dict[str, Any]:
    rng = random.Random(score.SEED)
    names: list[str] = []
    vote_ok: list[float] = []
    best_ok: list[float] = []
    mean_ok: list[float] = []
    for text, photos in sorted(groups.items()):
        chosen = sorted(rng.sample(photos, k)) if k and k < len(photos) else photos
        rd = _readings([rows[p] for p in chosen if p in rows])
        if not rd:
            continue
        names.append(f'g{len(names)}')
        vote_ok.append(float(vote.confidence_weighted_vote(rd).text == text))
        best_ok.append(float(vote.best_single_frame(rd).text == text))
        mean_ok.append(sum(r.text == text for r in rd) / len(rd))
    diff, lo, hi = score.paired_bootstrap(vote_ok, best_ok, clusters=names)
    mean_diff, mlo, mhi = score.paired_bootstrap(vote_ok, mean_ok, clusters=names)
    return {
        'groups': len(names),
        'k': k,
        'vote_exact': sum(vote_ok) / len(names),
        'best_frame_exact': sum(best_ok) / len(names),
        'mean_single_frame_exact': sum(mean_ok) / len(names),
        'gain_over_best': diff,
        'lo': lo,
        'hi': hi,
        'gain_over_mean': mean_diff,
        'mean_lo': mlo,
        'mean_hi': mhi,
        'bar_met': diff >= READER_BAR_POINTS and lo > 0,
    }


def run_setp(run_dir: Path, cuts_file: Path | None) -> None:
    truth_rows = _load(run_dir / 'truth_setp.jsonl')
    truth = {r['id']: r['truth'] for r in truth_rows if r['truth']}
    preds = _preds(run_dir, 'setp')
    cuts = json.loads(cuts_file.read_text())['readers'] if cuts_file else {}
    groups = score.same_plate_groups(truth)
    measured = score.vote_measurable(len(groups))
    agg: dict[str, Any] = {
        'n_plates': len(truth),
        'groups_of_3_or_more': len(groups),
        'vote_measured': measured,
        'readers': {},
        'vs_todays': {},
        'vote': {},
    }
    for name, all_rows in preds.items():
        rows = [r for r in all_rows if r['id'] in truth]
        cut = cuts.get(name, {}).get('tier_test', {}).get('cut')
        agg['readers'][name] = {
            'all': _accuracy(rows, truth),
            'tier': _tier_block(rows, truth, cut),
        }
        if measured:
            by_id = {r['id']: r for r in rows}
            agg['vote'][name] = [_vote_block(groups, by_id, k) for k in (None, 5, 3)]
    if TODAYS in preds:
        base = [r for r in preds[TODAYS] if r['id'] in truth]
        for name, rows in preds.items():
            if name != TODAYS:
                agg['vs_todays'][name] = _compare(
                    [r for r in rows if r['id'] in truth], base, truth
                )
    score.write_aggregates(run_dir / 'aggregates_setp.json', agg)
    print(json.dumps({k: v for k, v in agg.items() if k not in ('readers', 'vote')}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('mode', choices=['openalpr', 'setp'])
    ap.add_argument('run_dir')
    ap.add_argument(
        '--cuts',
        default=None,
        help='setp: aggregates_openalpr.json holding the cuts fitted on the dev half',
    )
    args = ap.parse_args(argv)
    if args.mode == 'openalpr':
        run_openalpr(Path(args.run_dir))
    else:
        run_setp(Path(args.run_dir), Path(args.cuts) if args.cuts else None)


if __name__ == '__main__':
    main()
