"""Run RQ9: does the area of read text, beside the meanings, keep more utility photos out of created outputs?

Two steps, so the database read is separate from the arithmetic (the pattern of
``scripts/research/utility_probe/replay.py``, whose connection, project binding and library read it reuses).

    # dry run on the judged truth alone: counts per kind and per half; no database, no model
    score.py dry-run --truth truth.json

    # needs the research stack under its own compose project (the coordinator starts it); one run per library
    # and encoder; reads as the application role, writes nothing
    score.py read --project SLUG --space-key KEY --out dump.npz

    # CPU only: fit the cuts on the tune half, apply them unchanged to the held-out half
    score.py score --dump dump.npz --truth truth.json --phrases phrases.npz --model-key KEY --out report.json \\
        [--phrase-cut S] [--max-extra 0.005]

The rule (no model): beyond what the library keeps out today, a photo is kept out when its whole-photo text area
is at least ``a`` and its best utility phrase score is at least ``s_low``. A photo with no whole-photo text line
has area 0 and is never kept out by the rule. ``a`` and ``s_low`` are fitted on the tune half for the highest
recall whose extra keep-outs among the ordinary photos kept in today stay within ``--max-extra``. The text area
is the product's own sum (``guard_facts`` in ``src/db/repos/meaning_reads.py``, so no SQL of this script);
the intervals are Wilson 95 % (``scripts/bench/_eval_stats.wilson``); the split and the truth reader are the
repo's (``scripts/bench/utility_rule.split_photos``, ``library_eval_utility.load_truth``).
Documentation read: https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html (async sessions),
https://www.psycopg.org/psycopg3/docs/ (the driver under the product's session),
https://arxiv.org/abs/1502.07058 (text density as a document-image feature).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import library_eval_utility, utility_rule
from scripts.research.utility_probe import fit, replay


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_EXTRA = 0.005
BAR_GAIN = 0.05
GRID = 200  # candidate cuts per axis: every distinct value, or this many quantiles of them
BLOCK = 5000


class Half(TypedDict):
    """One entry per photo: text area, best utility phrase score, utility truth, kept out today."""

    area: np.ndarray
    best: np.ndarray
    utility: np.ndarray
    today: np.ndarray


class Hits(Protocol):
    def __call__(
        self, area: np.ndarray, best: np.ndarray, a: float, s_low: float | None
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class Cuts:
    a: float
    s_low: float | None


# ------------------------------------------------------------------ the rule


def area_of(keys: Sequence[int], found: Mapping[int, float]) -> np.ndarray:
    """Text area per photo key; a photo with no whole-photo line is 0."""
    return np.array([min(max(found.get(k, 0.0), 0.0), 1.0) for k in keys], dtype=np.float64)


def rule_hits(area: np.ndarray, best: np.ndarray, a: float, s_low: float | None) -> np.ndarray:
    """Photos the rule keeps out: text present (area > 0), area >= ``a`` and, when given, best score >= ``s_low``."""
    hit = (area > 0.0) & (area >= a)
    if s_low is not None:
        hit &= best >= s_low
    return np.asarray(hit, dtype=bool)


# ------------------------------------------------------------------ the fit (tune half only)


def _candidates(values: np.ndarray) -> np.ndarray:
    uniq = np.unique(values)
    if len(uniq) <= GRID:
        return uniq
    return np.unique(np.quantile(uniq, np.linspace(0.0, 1.0, GRID)))


def fit_cuts(
    area: np.ndarray,
    best: np.ndarray,
    utility: np.ndarray,
    today: np.ndarray,
    *,
    max_extra: float,
    with_phrase: bool,
    fixed_s: float | None = None,
) -> Cuts | None:
    """The cuts with the most utility photos newly kept out whose extra ordinary keep-outs stay within ``max_extra``.

    The share is over the ordinary photos kept in today. Ties go to the stricter cut. ``None``: no cut gains a
    photo within the limit. ``fixed_s`` pins the phrase cut (a value from an earlier run) and fits ``a`` alone.
    """
    ordinary_in = ~utility & ~today
    limit = max_extra * int(ordinary_in.sum())
    utility_in = utility & ~today
    texted = area > 0.0
    a_grid = _candidates(area[texted]) if texted.any() else np.empty(0)
    if not with_phrase:
        s_grid: list[float | None] = [None]
    elif fixed_s is not None:
        s_grid = [fixed_s]
    else:
        s_grid = [float(v) for v in _candidates(best[texted])] if texted.any() else []
    chosen: tuple[int, float, float | None] | None = None
    for a in a_grid:
        for s in s_grid:
            hit = rule_hits(area, best, float(a), s)
            gain = int((hit & utility_in).sum())
            if gain == 0 or int((hit & ordinary_in).sum()) > limit:
                continue
            key = (gain, float(a), -np.inf if s is None else s)
            if chosen is None or key > (
                chosen[0],
                chosen[1],
                -np.inf if chosen[2] is None else chosen[2],
            ):
                chosen = (gain, float(a), s)
    return None if chosen is None else Cuts(chosen[1], chosen[2])


# ------------------------------------------------------------------ the measure


def measure_arm(extra: np.ndarray, today: np.ndarray, utility: np.ndarray) -> dict[str, Any]:
    """Recall of today and of today plus the rule, and the extra ordinary keep-outs, each with a Wilson 95 % interval."""
    out = today | extra
    n_utility = int(utility.sum())
    ordinary_in = ~utility & ~today
    return {
        'today_recall': fit.rate(int((today & utility).sum()), n_utility),
        'recall': fit.rate(int((out & utility).sum()), n_utility),
        'extra_ordinary': fit.rate(int((extra & ordinary_in).sum()), int(ordinary_in.sum())),
        'extra_utility': int((extra & utility & ~today).sum()),
    }


def _bar(block: Mapping[str, Any], max_extra: float, gain: float) -> dict[str, Any]:
    delta = block['recall']['rate'] - block['today_recall']['rate'] if block['recall']['n'] else 0.0
    cost = block['extra_ordinary']['rate'] or 0.0
    return {
        'recall_gain': delta,
        'gain_needed': gain,
        'extra_rate': cost,
        'extra_limit': max_extra,
        'met': bool(delta >= gain and cost <= max_extra),
    }


def evaluate(
    *,
    tune: Half,
    held: Half,
    phrase_cut: float | None,
    max_extra: float = MAX_EXTRA,
    gain: float = BAR_GAIN,
    hits: Hits = rule_hits,
) -> dict[str, Any]:
    """Fit on ``tune`` and score ``held``, per arm; the cuts are applied to the held-out half unchanged."""
    arms: dict[str, Any] = {}
    curve: list[dict[str, Any]] = []
    for name, with_phrase in (('area', False), ('area_phrase', True)):
        cuts = fit_cuts(
            tune['area'],
            tune['best'],
            tune['utility'],
            tune['today'],
            max_extra=max_extra,
            with_phrase=with_phrase,
            fixed_s=phrase_cut if with_phrase else None,
        )
        entry: dict[str, Any] = {
            'cuts': None if cuts is None else {'a': cuts.a, 's_low': cuts.s_low}
        }
        for half_name, half in (('tune', tune), ('held', held)):
            extra = (
                np.zeros(len(half['area']), bool)
                if cuts is None
                else hits(half['area'], half['best'], cuts.a, cuts.s_low)
            )
            block = measure_arm(extra, half['today'], half['utility'])
            block['bar'] = _bar(block, max_extra, gain)
            if half_name == 'held':
                block['rule'] = 'fitted on tune, applied unchanged'
            entry[half_name] = block
        arms[name] = entry
        if with_phrase and cuts is None:
            continue
        s_fixed = None if cuts is None else cuts.s_low
        for a in _candidates(held['area'][held['area'] > 0.0]):
            point = measure_arm(
                rule_hits(held['area'], held['best'], float(a), s_fixed),
                held['today'],
                held['utility'],
            )
            curve.append(
                {
                    'arm': name,
                    'a': float(a),
                    's_low': s_fixed,
                    'recall': point['recall']['rate'],
                    'extra_ordinary': point['extra_ordinary']['rate'],
                    'extra_ordinary_high95': point['extra_ordinary']['high95'],
                }
            )
    arms['today'] = {
        'held': measure_arm(np.zeros(len(held['area']), bool), held['today'], held['utility'])
    }
    return {
        'arms': arms,
        'curve': curve,
        'phrase_cut': 'given' if phrase_cut is not None else 'fitted on tune',
    }


# ------------------------------------------------------------------ the truth, the dry run


def _split_counts(photos: Sequence[utility_rule.Photo], ids: set[str]) -> dict[str, int]:
    half = [p for p in photos if p.image_id in ids]
    return {
        'photos': len(half),
        'utility': sum(bool(p.classes) for p in half),
        'ordinary': sum(not p.classes for p in half),
    }


def dry_run(truth_path: Path) -> dict[str, Any]:
    """Counts of the judged truth alone: per kind and per half. No database, no model."""
    photos = library_eval_utility.load_truth(truth_path)
    tune, held = utility_rule.split_photos(photos)
    by_class: dict[str, int] = {}
    for p in photos:
        for c in sorted(p.classes):
            by_class[c] = by_class.get(c, 0) + 1
    by_set: dict[str, int] = {}
    for p in photos:
        by_set[p.set] = by_set.get(p.set, 0) + 1
    return {
        'photos': len(photos),
        'utility': sum(bool(p.classes) for p in photos),
        'ordinary': sum(not p.classes for p in photos),
        'by_class': dict(sorted(by_class.items())),
        'by_set': dict(sorted(by_set.items())),
        'tune': _split_counts(photos, tune),
        'held': _split_counts(photos, held),
    }


# ------------------------------------------------------------------ the read (needs the stack window)


async def read_dump(session: AsyncSession, project: Any, space_key: str) -> dict[str, np.ndarray]:
    """RQ10's library read plus the text area of each photo, in blocks of ``BLOCK`` photo keys (no query per photo)."""
    from src.db.repos.meaning_reads import GuardNeeds, guard_facts

    dump = await replay.read_library(session, project, space_key)
    keys = [int(k) for k in dump['photo_keys']]
    needs = GuardNeeds(class_names=[], camera_make=False, text_area=True, faces=False)
    found: dict[int, float] = {}
    for start in range(0, len(keys), BLOCK):
        facts = await guard_facts(session, project, keys[start : start + BLOCK], needs)
        found.update({k: f.text_area for k, f in facts.items()})
    dump['area'] = area_of(keys, found)
    return dump


async def _read(args: argparse.Namespace) -> int:
    from src.config.project_context import current_project_id
    from src.db.session import async_session_factory, project_tx
    from src.services.projects.script_binding import abind_script_project

    await abind_script_project(args.project)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        dump = await read_dump(session, project, args.space_key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = dict(dump)
    np.savez(args.out, **arrays)
    texted = int((dump['area'] > 0).sum())
    sys.stdout.write(f'{len(dump["photo_keys"])} photos, {texted} with text -> {args.out}\n')
    return 0


# ------------------------------------------------------------------ the score


def halves(
    dump: Mapping[str, np.ndarray], truth: Path, phrases: np.ndarray
) -> tuple[Half, Half, dict[str, int]]:
    """Tune and held-out arrays of the photos that are in both the library and the truth."""
    photos = {p.image_id: p for p in library_eval_utility.load_truth(truth)}
    tune_ids, held_ids = utility_rule.split_photos(photos.values())
    best = fit.phrase_scores(dump['vectors'].astype(np.float64), phrases.astype(np.float64))
    today = replay.kept_out_today(dump)
    ids = [str(i) for i in dump['image_ids']]
    out: dict[str, Half] = {}
    for name, wanted in (('tune', tune_ids), ('held', held_ids)):
        rows = [i for i, image_id in enumerate(ids) if image_id in wanted]
        out[name] = Half(
            area=np.asarray(dump['area'], dtype=np.float64)[rows],
            best=best[rows],
            utility=np.array([bool(photos[ids[i]].classes) for i in rows], dtype=bool),
            today=today[rows],
        )
    counts = {
        'truth': len(photos),
        'in_library': sum(i in photos for i in ids),
        'missing_from_library': len(set(photos) - set(ids)),
    }
    return out['tune'], out['held'], counts


def _score(args: argparse.Namespace) -> int:
    with np.load(args.dump) as f:
        dump = {k: f[k] for k in f.files}
    with np.load(args.phrases) as f:
        phrases = f['shipped']
    tune, held, counts = halves(dump, args.truth, phrases)
    report = evaluate(
        tune=tune, held=held, phrase_cut=args.phrase_cut, max_extra=args.max_extra, gain=args.gain
    )
    report |= {'model_key': args.model_key, 'counts': counts, 'seed': utility_rule.SEED}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    sys.stdout.write(json.dumps({k: report[k] for k in ('arms', 'counts')}, indent=1) + '\n')
    return 0


def _dry_run(args: argparse.Namespace) -> int:
    sys.stdout.write(json.dumps(dry_run(args.truth), indent=1) + '\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('dry-run', help='counts of the judged truth alone (no database)')
    p.add_argument('--truth', type=Path, required=True)
    p.set_defaults(func=_dry_run)
    p = sub.add_parser(
        'read', help="read vectors, today's keep-out facts and the text area (needs the stack)"
    )
    p.add_argument('--project', required=True)
    p.add_argument('--space-key', required=True, help='the frame space of the encoder')
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(func=lambda a: asyncio.run(_read(a)))
    p = sub.add_parser('score', help='fit on the tune half, score the held-out half (CPU)')
    p.add_argument('--dump', type=Path, required=True)
    p.add_argument('--truth', type=Path, required=True)
    p.add_argument(
        '--phrases',
        type=Path,
        required=True,
        help="npz with the utility phrase vectors as 'shipped'",
    )
    p.add_argument('--model-key', required=True, choices=[m.key for m in fit.MODELS])
    p.add_argument(
        '--phrase-cut', type=float, help="RQ7's Part P cut; default: fitted on the tune half"
    )
    p.add_argument('--max-extra', type=float, default=MAX_EXTRA)
    p.add_argument('--gain', type=float, default=BAR_GAIN)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(func=_score)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
