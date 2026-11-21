"""Run R5: per-photo signals and vectors of the judge groups, then the 5 splits of every arm.

    run.py extract --work DIR --tree TREE --model M.task [--limit-groups N] [--threads 6]
    run.py vectors --work DIR --tree TREE --laion-weights W.pth [--device cuda] [--limit-groups N]
    run.py splits  --work DIR --cew CEW.json --genki GENKI.json

``DIR`` holds ``groups.private.json`` and ``truth.private.json`` (``judge_groups.py``) and receives
``signals.private.jsonl``, ``pe.npy``, ``aesthetic.npy``, ``pair.npy`` and ``results.json``.
Photos are addressed ``<group id>:<position>``; no path is written to a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.photo_quality import score, signals


CHUNK = 16


def load_groups(work: Path, limit: int | None) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = json.loads((work / 'groups.private.json').read_text())
    return dict(sorted(groups.items())[:limit])


def photo_order(groups: dict[str, list[str]]) -> list[tuple[str, int, str]]:
    """``(group id, position, relative path)`` in the order the vector files use."""
    return [(g, k, rel) for g, rels in groups.items() for k, rel in enumerate(rels)]


def _decode(item: tuple[str, int, str], tree: Path) -> tuple[Any, ...]:
    gid, k, rel = item
    rgb, original = signals.load_rgb(tree / rel)
    return gid, k, rgb, original, signals.photo_signals(rgb)


def extract(args: argparse.Namespace) -> int:
    from scripts.research.photo_quality.eyes import Landmarker

    work, tree = args.work, args.tree
    items = photo_order(load_groups(work, args.limit_groups))
    lm = Landmarker(args.model)
    try:
        with (
            (work / 'signals.private.jsonl').open('w') as fh,
            ThreadPoolExecutor(args.threads) as pool,
        ):
            for start in range(0, len(items), CHUNK):
                for gid, k, rgb, original, sig in pool.map(
                    lambda it: _decode(it, tree), items[start : start + CHUNK]
                ):
                    scale = max(original) / max(rgb.shape[:2])
                    faces = lm.detect(rgb, scale)
                    for f in faces:
                        f.pop('scores')
                        f['photo_short'] = min(original)
                    fh.write(json.dumps({'gid': gid, 'k': k, **sig, 'faces': faces}) + '\n')
    finally:
        lm.close()
    sys.stdout.write(f'{len(items)} photos\n')
    return 0


def vectors(args: argparse.Namespace) -> int:
    from scripts.research.near_dup import encode
    from scripts.research.photo_quality import head, prompt_pair

    work, tree = args.work, args.tree
    paths = [str(tree / rel) for _, _, rel in photo_order(load_groups(work, args.limit_groups))]
    pe = encode.encode_paths(paths, 'pe_frame', batch=32, threads=8, device=args.device)
    np.save(work / 'pe.npy', pe)
    good, bad, scale = prompt_pair.encode_pairs(args.device)
    pair = prompt_pair.photo_scores(pe, good, bad, scale)
    np.save(work / 'pair.npy', pair)
    (work / 'pair_scale.json').write_text(json.dumps({'logit_scale': scale}))
    np.save(work / 'aesthetic.npy', head.scores(paths, args.laion_weights, args.device))
    sys.stdout.write(f'{len(paths)} photos, logit scale {scale:.3f}\n')
    return 0


def build_groups(
    work: Path, cuts: dict[str, float | None], limit: int | None
) -> dict[str, list[score.Photo]]:
    groups = load_groups(work, limit)
    rows = [json.loads(ln) for ln in (work / 'signals.private.jsonl').read_text().splitlines()]
    by_key = {(r['gid'], r['k']): r for r in rows}
    order = photo_order(groups)
    aesthetic = np.load(work / 'aesthetic.npy') if (work / 'aesthetic.npy').exists() else None
    pair = np.load(work / 'pair.npy') if (work / 'pair.npy').exists() else None
    out: dict[str, list[score.Photo]] = {g: [] for g in groups}
    for i, (gid, k, _) in enumerate(order):
        r = by_key[(gid, k)]
        face = signals.face_summary(r['faces'], closed_cut=cuts['closed'], smile_cut=cuts['smile'])
        out[gid].append(
            score.Photo(
                key=f'{gid}:{k}',
                lap_var=r['lap_var'],
                exposure_bad=r['exposure_bad'],
                n_frontal=int(face['n_frontal']),
                largest_face=face['largest_face'],
                n_closed=int(face['n_closed']),
                n_smiling=int(face['n_smiling']),
                aesthetic=float(aesthetic[i]) if aesthetic is not None else 0.0,
                pair=float(pair[i]) if pair is not None else 0.0,
            )
        )
    return out


def run_splits(
    groups: dict[str, list[score.Photo]], truth: dict[str, int]
) -> dict[str, dict[str, Any]]:
    ids = sorted(g for g in truth if g in groups)
    per_arm: dict[str, dict[str, Any]] = {}
    for arm in score.ARMS:
        accs, taus = [], []
        seen: dict[str, list[float]] = {}
        for seed in range(score.N_SPLITS):
            fit, held = score.split_ids(ids, seed)
            tau = score.fit_tau(groups, truth, fit, arm)
            correct = score.correct_picks(groups, truth, held, arm, tau)
            accs.append(score.pick_accuracy(correct))
            taus.append(tau)
            for g, c in zip(held, correct, strict=True):
                seen.setdefault(g, []).append(float(c))
        per_arm[arm.name] = {
            'accuracy_per_split': accs,
            'tau_per_split': taus,
            'mean': float(np.mean(accs)),
            'spread': score.spread(accs),
            'per_group': {g: float(np.mean(v)) for g, v in seen.items()},
        }
    return per_arm


BARS = (('T2', 'S'), ('T1', 'S'), ('T2+H', 'T2'), ('T2+P', 'T2'), ('T2+E', 'T2'))


def compare(
    per_arm: dict[str, dict[str, Any]], groups: dict[str, list[score.Photo]], subset: str
) -> list[dict[str, Any]]:
    """Each bar (arm B against arm A) on all groups or on groups with a usable face."""
    rows = []
    for b, a in BARS:
        keys = sorted(per_arm[a]['per_group'])
        if subset == 'faces':
            keys = [g for g in keys if any(p.n_frontal for p in groups[g])]
        if not keys:
            continue
        av = [per_arm[a]['per_group'][g] for g in keys]
        bv = [per_arm[b]['per_group'][g] for g in keys]
        diff, lo, hi = score.paired_bootstrap(av, bv)
        gain, sd, passed = score.beats(
            per_arm[a]['accuracy_per_split'], per_arm[b]['accuracy_per_split']
        )
        rows.append(
            {
                'arm': b,
                'against': a,
                'subset': subset,
                'groups': len(keys),
                'bootstrap_diff': diff,
                'ci95': [lo, hi],
                'split_gain': gain,
                'spread': sd,
                'passes_bar': bool(passed),
            }
        )
    return rows


def splits(args: argparse.Namespace) -> int:
    work = args.work
    cew = json.loads(args.cew.read_text())
    genki = json.loads(args.genki.read_text())
    cuts = {'closed': cew['full_threshold'], 'smile': genki['full_threshold']}
    groups = build_groups(work, cuts, args.limit_groups)
    truth = {g: int(v) for g, v in json.loads((work / 'truth.private.json').read_text()).items()}
    per_arm = run_splits(groups, truth)
    chance = float(np.mean([1 / len(groups[g]) for g in truth if g in groups]))
    comparisons = compare(per_arm, groups, 'all') + compare(per_arm, groups, 'faces')
    result = {
        'groups_scored': len(truth),
        'chance': chance,
        'cuts': cuts,
        'arms': {k: {m: v for m, v in d.items() if m != 'per_group'} for k, d in per_arm.items()},
        'comparisons': comparisons,
    }
    (work / 'results.json').write_text(json.dumps(result, indent=1, sort_keys=True))
    sys.stdout.write(json.dumps(result, indent=1, sort_keys=True) + '\n')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('extract', 'vectors', 'splits'):
        p = sub.add_parser(name)
        p.add_argument('--work', type=Path, required=True)
        p.add_argument('--limit-groups', type=int, default=None)
        if name != 'splits':
            p.add_argument('--tree', type=Path, required=True)
        if name == 'extract':
            p.add_argument('--model', type=Path, required=True)
            p.add_argument('--threads', type=int, default=6)
        if name == 'vectors':
            p.add_argument('--laion-weights', type=Path, required=True)
            p.add_argument('--device', default='cuda')
        if name == 'splits':
            p.add_argument('--cew', type=Path, required=True)
            p.add_argument('--genki', type=Path, required=True)
    args = ap.parse_args(argv)
    return {'extract': extract, 'vectors': vectors, 'splits': splits}[args.cmd](args)


if __name__ == '__main__':
    raise SystemExit(main())
