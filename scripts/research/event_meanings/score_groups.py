"""Run RQ7, part E: the group number of each event meaning, fitted and scored per event, on both encoders.

The unit is the event (one Commons group: one uploader, one day). An event matches a meaning the way the
product decides it (``src/domain/meanings.py``: ``score_photos`` and ``matches`` for the photos that match alone,
then ``group_matches`` for the mean vector and ``min_share``); this script copies none of that rule.

    score_groups.py dry-run --groups G [--root R] [--seed N]            # counts, missing files, halves; CPU only
    score_groups.py sweep --groups G --vectors-dir V --truth T --out report.json [--pec-groups P --pec-vectors-dir W]
    score_groups.py table --report report.json [--part-p FILE ...]       # the note's table, as Markdown

Method (registered in ``docs/research/event_meanings_thresholds.md`` before any score was read). The repo's rule
(``scripts/research/title_model/score.py:pick_threshold``, ``scripts/bench/utility_rule.py``): the lowest cosine
whose hits reach precision 0.90 on the tune half, applied once to the held-out half, every rate with a Wilson 95%
interval. One number ``t`` serves as the photo number and the group number (the shipped entries have
``photo == group``). An event matches at ``t`` exactly when ``t <= match_ceiling`` (the smaller of its mean
vector's cosine and the cosine of its ``ceil(min_share * n)``-th best photo that beats the contrast), which
``tests/research_scripts/test_event_meanings.py`` proves equal to ``group_matches`` on random events; the sweep
reads the ceilings, every reported number is counted through ``group_matches`` itself. The split is by uploader
(the seeded hash of ``eval_split``, balanced by group count), so one uploader's groups never straddle the halves. Truth: ``judge_sheets.py merge``
(two judges and the coordinator), or ``--provisional`` (the Commons category alone; never for a result).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.event_meanings import vectors as ev
from scripts.research.title_model.score import pick_threshold
from scripts.research.utility_probe import fit
from src.domain.meanings import (
    GroupResult,
    Limits,
    group_matches,
    matches,
    resolve_limits,
    score_photos,
)
from src.domain.search_floor import phrase_floor


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

SEED = 20261129
PRECISION = 0.90
MIN_HELD_POSITIVES = 20
PARK_BELOW_GROUPS = 40
POOR_FLOOR_PRECISION = 0.50
REPORT_SCHEMA = 'event-meanings/1'
EVENT_MEANINGS = (
    'beach_day',
    'winter_sport',
    'dinner',
    'graduation',
    'christmas',
    'fireworks',
    'festival',
    'picnic',
    'swimming',
    'party',
    'sports_match',
    'sightseeing',
)
PEC_CLASSES: dict[str, tuple[str, ...]] = {
    'christmas': ('Christmas',),
    'graduation': ('Graduation',),
    'winter_sport': ('Skiing',),
    'party': ('Birthday', "Children's Birthday"),
    'concert': ('Concert',),
    'birthday': ('Birthday', "Children's Birthday"),
    'wedding': ('Wedding',),
    'hiking': ('Hiking',),
}
"""The card's mapping (first four) and the four measured meanings checked beside them; the class names of the
last four are the obvious ones and are confirmed against PEC's own list when the data is in hand."""
PENDING_PEC = 'the PEC licence request is with the owner and no PEC album is on disk; this step runs when it is'
DECISIONS = ('adopted', 'floor_kept', 'parked')


# ------------------------------------------------------------------ events, truth, split


@dataclass(frozen=True)
class Event:
    id: str
    kind: str
    uploader: str
    vectors: np.ndarray


@dataclass(frozen=True)
class Verdict:
    status: str
    """``confirmed``, ``rejected`` or ``unsettled`` (the judges' merge of ``judge_sheets.py``)."""
    named_kind: str | None


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int
    tn: int


def provisional_truth(groups: Sequence[ev.Group]) -> dict[str, Verdict]:
    """The category alone as truth: every group is its kind. For a dry run; never for a result."""
    return {g.id: Verdict('confirmed', None) for g in groups}


def read_truth(path: Path) -> dict[str, Verdict]:
    doc = json.loads(path.read_text())
    return {gid: Verdict(v['status'], v.get('named_kind')) for gid, v in doc['groups'].items()}


def pool_for(
    kind: str, groups: Sequence[ev.Group], truth: Mapping[str, Verdict]
) -> dict[str, bool]:
    """The events scored for the meaning ``kind``: group id -> is it an event of that kind.

    Positives are the groups of ``kind`` the judges confirmed; negatives are those they rejected and every
    confirmed group of another kind. A group still unsettled, never judged, or rejected for another kind (it
    may be an event of ``kind``: unknown) is left out.
    """
    pool: dict[str, bool] = {}
    for g in groups:
        v = truth.get(g.id)
        if v is None or v.status == 'unsettled':
            continue
        if g.kind == kind:
            pool[g.id] = v.status == 'confirmed'
        elif v.status == 'confirmed':
            pool[g.id] = False
    return pool


def _rank(seed: int, key: str) -> str:
    """The seeded hash order of ``eval_split`` (its private ``_rank``): the same key, seed and order."""
    return hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()


def split_by_uploader(groups: Sequence[ev.Group], seed: int = SEED) -> tuple[list[str], list[str]]:
    """``(tune, held)`` group ids: each uploader, with all groups on every day and kind, goes whole to one half.

    ``scripts/bench/eval_split.split_groups`` halves a list of units by count, but an uploader holds 1 to 10 or more groups,
    so halving uploaders leaves a kind with 8 tune and 22 held groups. The seeded hash of ``eval_split`` orders the
    uploaders instead, largest first, and each goes to the half that is behind on its kinds (ties by the hash),
    which keeps every kind close to half and half without ever splitting an uploader.
    """
    kinds: dict[str, Counter[str]] = {}
    for g in groups:
        kinds.setdefault(g.uploader, Counter())[g.kind] += 1
    order = sorted(kinds, key=lambda u: (-sum(kinds[u].values()), _rank(seed, u)))
    ahead: Counter[str] = Counter()  # per kind: tune groups minus held groups so far
    tune_up: set[str] = set()
    for u in order:
        lead = sum(n * ahead[k] for k, n in kinds[u].items())
        to_tune = lead < 0 or (lead == 0 and int(_rank(seed, u), 16) % 2 == 0)
        sign = 1 if to_tune else -1
        for k, n in kinds[u].items():
            ahead[k] += sign * n
        if to_tune:
            tune_up.add(u)
    return (
        sorted(g.id for g in groups if g.uploader in tune_up),
        sorted(g.id for g in groups if g.uploader not in tune_up),
    )


# ------------------------------------------------------------------ the product's rule


def floor_limits(model: str) -> Limits | None:
    """What the product uses for a meaning with no entry: the encoder's phrase floor for both numbers."""
    return resolve_limits(None, floor=phrase_floor(model))


def today_limits(thresholds: Mapping[str, Mapping[str, Any]], model: str) -> Limits | None:
    """The limits the product applies now: the meaning's own entry for ``model``, else the phrase floor."""
    own = thresholds.get(model)
    return resolve_limits(
        None if own is None else (own['photo'], own.get('group')), floor=phrase_floor(model)
    )


def event_match(
    vectors: np.ndarray,
    phrases: np.ndarray,
    contrast: np.ndarray | None,
    *,
    photo: float,
    group: float,
    min_share: float,
) -> GroupResult:
    """One event against one group meaning, by the product's functions."""
    alone = matches(score_photos(vectors, phrases, contrast), photo)
    return group_matches(vectors, phrases, alone, group_threshold=group, min_share=min_share)


def match_ceiling(
    vectors: np.ndarray, phrases: np.ndarray, contrast: np.ndarray | None, min_share: float
) -> float:
    """The highest ``t`` at which the event still matches with ``photo == group == t`` (``-inf``: never).

    The event's mean-vector cosine is read from ``group_matches`` itself; the photo side is the cosine of the
    ``need``-th best photo that beats its contrast, ``need`` being the fewest photos whose share reaches
    ``min_share`` (compared as the product compares it: ``count / n`` against ``min_share``).
    """
    n = len(vectors)
    whole = group_matches(
        vectors, phrases, np.ones(n, dtype=bool), group_threshold=-np.inf, min_share=min_share
    )
    scores = score_photos(vectors, phrases, contrast)
    own = scores.score
    if scores.contrast is not None:
        own = np.where(scores.score > scores.contrast, scores.score, -np.inf)
    need = next(c for c in range(1, n + 1) if c / n >= min_share)
    kth = float(np.sort(own)[::-1][need - 1])
    return min(whole.score, kth)


def fit_group_threshold(ceilings: Sequence[float], truth: Sequence[bool]) -> float | None:
    """The lowest ``t`` whose matched events (ceiling at or above ``t``) have precision >= 0.90, else ``None``."""
    pairs = [(c, t) for c, t in zip(ceilings, truth, strict=True) if np.isfinite(c)]
    if not pairs:
        return None
    return pick_threshold([c for c, _ in pairs], [t for _, t in pairs], PRECISION)


def count_events(
    events: Sequence[Event],
    pool: Mapping[str, bool],
    phrases: np.ndarray,
    contrast: np.ndarray | None,
    *,
    photo: float,
    group: float,
    min_share: float,
) -> Counts:
    """True and false matches among the events of ``pool``; every event counts once, whatever its photos."""
    tp = fp = fn = tn = 0
    for e in events:
        if e.id not in pool:
            continue
        hit = event_match(
            e.vectors, phrases, contrast, photo=photo, group=group, min_share=min_share
        ).matched
        if pool[e.id]:
            tp, fn = tp + hit, fn + (not hit)
        else:
            fp, tn = fp + hit, tn + (not hit)
    return Counts(tp, fp, fn, tn)


# ------------------------------------------------------------------ blocks and the decision


def block(counts: Counts) -> dict[str, Any]:
    """Counts, precision per event and recall per event, each with its Wilson 95% interval."""
    return {
        'tp': counts.tp,
        'fp': counts.fp,
        'fn': counts.fn,
        'tn': counts.tn,
        'matched': counts.tp + counts.fp,
        'precision': fit.rate(counts.tp, counts.tp + counts.fp),
        'recall': fit.rate(counts.tp, counts.tp + counts.fn),
    }


def decide(fitted_held: Mapping[str, Any] | None, *, held_positives: int, kind_groups: int) -> str:
    """The registered bar: parked below 40 groups; adopted at held-out precision 0.90 on 20 positive events."""
    if kind_groups < PARK_BELOW_GROUPS:
        return 'parked'
    if fitted_held is None or held_positives < MIN_HELD_POSITIVES:
        return 'floor_kept'
    precision = fitted_held['precision']['rate']
    return 'adopted' if precision is not None and precision >= PRECISION else 'floor_kept'


def floor_is_poor(floor_held: Mapping[str, Any]) -> bool:
    """The phrase floor fires on this meaning with a held-out precision under 0.50 (a switch-off candidate)."""
    precision = floor_held['precision']['rate']
    return precision is not None and precision < POOR_FLOOR_PRECISION


def _limits_json(limits: Limits | None) -> dict[str, Any] | None:
    return (
        None
        if limits is None
        else {'photo': limits.photo, 'group': limits.group, 'source': limits.source}
    )


def _blocks(
    limits: Limits,
    halves: Mapping[str, Sequence[Event]],
    pool: Mapping[str, bool],
    phrases: np.ndarray,
    contrast: np.ndarray | None,
    min_share: float,
) -> dict[str, Any]:
    group = limits.photo if limits.group is None else limits.group
    out: dict[str, Any] = {'limits': _limits_json(limits)}
    for name, events in halves.items():
        out[name] = block(
            count_events(
                events,
                pool,
                phrases,
                contrast,
                photo=limits.photo,
                group=group,
                min_share=min_share,
            )
        )
    return out


def measure_meaning(
    name: str,
    phrases: np.ndarray,
    contrast: np.ndarray | None,
    min_share: float,
    tune: Sequence[Event],
    held: Sequence[Event],
    pool: Mapping[str, bool],
    *,
    thresholds: Mapping[str, Mapping[str, Any]],
    model: str,
    kind_groups: int,
) -> dict[str, Any]:
    """Fit on the tune events, score the held-out events once, against the phrase floor and today's entry."""
    tune_in = [e for e in tune if e.id in pool]
    ceilings = [match_ceiling(e.vectors, phrases, contrast, min_share) for e in tune_in]
    fitted_t = fit_group_threshold(ceilings, [pool[e.id] for e in tune_in])
    halves = {'tune': tune, 'held': held, 'all': [*tune, *held]}
    floor = floor_limits(model)
    result: dict[str, Any] = {
        'meaning': name,
        'model': model,
        'min_share': min_share,
        'kind_groups': kind_groups,
        'tune_positives': sum(pool[e.id] for e in tune_in),
        'held_positives': sum(pool[e.id] for e in held if e.id in pool),
        'fitted_threshold': fitted_t,
        'fitted': None,
        'floor': None
        if floor is None
        else _blocks(floor, halves, pool, phrases, contrast, min_share),
        'today': None,
    }
    if fitted_t is not None:
        result['fitted'] = _blocks(
            Limits(fitted_t, fitted_t, 'measured'), halves, pool, phrases, contrast, min_share
        )
    if model in thresholds:
        own = today_limits(thresholds, model)
        result['today'] = (
            None if own is None else _blocks(own, halves, pool, phrases, contrast, min_share)
        )
    held_block = None if result['fitted'] is None else result['fitted']['held']
    result['status'] = decide(
        held_block, held_positives=result['held_positives'], kind_groups=kind_groups
    )
    result['floor_poor'] = result['floor'] is not None and floor_is_poor(result['floor']['held'])
    return result


# ------------------------------------------------------------------ PEC (numbers only)


def pec_report(
    pec_events: Mapping[str, Sequence[Event]] | None,
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    specs: Mapping[str, Mapping[str, Spec]],
) -> dict[str, Any]:
    """Precision per event of the Commons-fitted number, the floor and today's entry on PEC albums.

    PEC is numbers only (its licence forbids a fitted value): nothing here fits, and without albums the
    report says so instead of inventing a number. An album's ``kind`` is its PEC class; the mapped classes
    are the positives of a meaning and every other album a negative.
    """
    if not pec_events:
        return {'status': 'pending', 'reason': PENDING_PEC}
    out: dict[str, Any] = {'status': 'measured', 'models': {}}
    for model, events in pec_events.items():
        per_meaning: dict[str, Any] = {}
        for meaning, classes in PEC_CLASSES.items():
            spec = specs.get(model, {}).get(meaning)
            if spec is None:
                continue
            pool = {e.id: e.kind in classes for e in events}
            fitted_t = results.get(model, {}).get(meaning, {}).get('fitted_threshold')
            halves = {'albums': events}
            entry: dict[str, Any] = {
                'floor': _blocks_for(floor_limits(model), halves, pool, spec),
                'today': _blocks_for(today_limits(spec.thresholds, model), halves, pool, spec)
                if model in spec.thresholds
                else None,
                'fitted': None
                if fitted_t is None
                else _blocks_for(Limits(fitted_t, fitted_t, 'measured'), halves, pool, spec),
            }
            per_meaning[meaning] = entry
        out['models'][model] = per_meaning
    return out


def _blocks_for(
    limits: Limits | None,
    halves: Mapping[str, Sequence[Event]],
    pool: Mapping[str, bool],
    spec: Spec,
) -> dict[str, Any] | None:
    if limits is None:
        return None
    return _blocks(limits, halves, pool, spec.phrases, spec.contrast, spec.min_share)


# ------------------------------------------------------------------ part P (the existing tools' reports)


def part_p_row(entry: Mapping[str, Any]) -> dict[str, Any]:
    """One meaning of a ``meaning-eval/1`` or ``utility-eval/1`` report against the registered bar.

    The tools fit on the tune half and report ``heldout_at_tuning_threshold`` (the out-of-sample number);
    the bar is its precision >= 0.90 on at least 20 held-out positive photos.
    """
    threshold = entry['tuning']['threshold']
    held = entry['heldout_at_tuning_threshold']
    precision = held['precision']['rate'] if held.get('precision') else None
    adopted = (
        threshold is not None
        and precision is not None
        and precision >= PRECISION
        and held['n_positive'] >= MIN_HELD_POSITIVES
    )
    return {
        'status': 'adopted' if adopted else 'floor_kept',
        'threshold': threshold,
        'held_precision': held.get('precision'),
        'held_positives': held['n_positive'],
    }


def part_p_rows(report: Mapping[str, Any], variant: str | None = None) -> dict[str, dict[str, Any]]:
    """The rows of every meaning of one tool report; a utility report also yields its ``keep_out`` cut."""
    variants = report['variants']
    if isinstance(variants, dict):  # meaning-eval/1
        name = variant or next(iter(variants))
        return {m: part_p_row(e) for m, e in variants[name].items() if 'tuning' in e}
    chosen = next(v for v in variants if variant is None or v['name'] == variant)
    rows = {m: part_p_row(e) for m, e in chosen['meanings'].items() if 'tuning' in e}
    keep = chosen['union']['keep_out']
    held = keep['heldout_at_tuning_threshold']
    rows['_keep_out'] = {
        'status': 'fitted' if keep['tuning']['threshold'] is not None else 'floor_kept',
        'threshold': keep['tuning']['threshold'],
        'held_recall': held.get('recall'),
        'negatives_kept_out': held.get('negatives_at_or_above'),
        'target_recall': keep['target_recall'],
    }
    return rows


# ------------------------------------------------------------------ the sweep driver


@dataclass(frozen=True)
class Spec:
    """A meaning as the product holds it: its phrase vectors, contrast vectors, ``min_share`` and entries."""

    name: str
    phrases: np.ndarray
    contrast: np.ndarray | None
    min_share: float
    thresholds: Mapping[str, Mapping[str, Any]]


def build_events(
    groups: Sequence[ev.Group], vectors: Mapping[str, np.ndarray]
) -> tuple[list[Event], int]:
    """An event per group whose photos all have vectors; the count of groups left out for a missing one."""
    events, dropped = [], 0
    for g in groups:
        if not g.files or any(f not in vectors for f in g.files):
            dropped += 1
            continue
        events.append(Event(g.id, g.kind, g.uploader, np.stack([vectors[f] for f in g.files])))
    return events, dropped


def _specs(
    model: str, phrase_dir: Path, names: Collection[str], meanings_path: Path
) -> dict[str, Spec]:
    shipped = {m['name']: m for m in json.loads(meanings_path.read_text())['meanings']}
    vectors = ev.load_meaning_phrases(phrase_dir, model)
    return {
        n: Spec(
            n,
            vectors[n][0],
            vectors[n][1],
            float(shipped[n]['min_share']),
            shipped[n].get('thresholds', {}),
        )
        for n in names
    }


def run_sweep(
    groups: Sequence[ev.Group],
    truth: Mapping[str, Verdict],
    vector_dir: Path,
    phrase_dir: Path,
    meanings_path: Path,
    names: Sequence[str],
    seed: int,
    pec: tuple[list[ev.Group], Path] | None = None,
) -> dict[str, Any]:
    tune_ids, held_ids = split_by_uploader(groups, seed)
    tune_set, held_set = set(tune_ids), set(held_ids)
    by_kind = Counter(g.kind for g in groups)
    report: dict[str, Any] = {
        'schema': REPORT_SCHEMA,
        'seed': seed,
        'precision_bar': PRECISION,
        'min_held_positives': MIN_HELD_POSITIVES,
        'park_below_groups': PARK_BELOW_GROUPS,
        'models': {},
    }
    all_specs: dict[str, dict[str, Spec]] = {}
    for model in ev.MODEL_KEYS:
        events, dropped = build_events(groups, ev.load_image_vectors(vector_dir, model))
        tune = [e for e in events if e.id in tune_set]
        held = [e for e in events if e.id in held_set]
        specs = _specs(model, phrase_dir, names, meanings_path)
        all_specs[model] = specs
        kind_of = {g.id: g.kind for g in groups}
        meanings = {}
        for n, s in specs.items():
            pool = pool_for(n, groups, truth)
            meanings[n] = measure_meaning(
                n, s.phrases, s.contrast, s.min_share, tune, held, pool,
                thresholds=s.thresholds, model=model, kind_groups=by_kind[n],
            )  # fmt: skip
        report['models'][model] = {
            'groups_without_vectors': dropped,
            'events': {'tune': len(tune), 'held': len(held)},
            'held_by_kind': dict(sorted(Counter(kind_of[e.id] for e in held).items())),
            'meanings': meanings,
        }
    report['floor_poor'] = sorted(
        f'{n}@{m}'
        for m, body in report['models'].items()
        for n, r in body['meanings'].items()
        if r['status'] != 'adopted' and r['floor_poor']
    )
    report['pec'] = _pec(pec, report, all_specs)
    return report


def _pec(
    pec: tuple[list[ev.Group], Path] | None, report: Mapping[str, Any], specs: Mapping[str, Any]
) -> dict[str, Any]:
    if pec is None:
        return pec_report(None, {}, specs)
    groups, directory = pec
    events = {
        m: build_events(groups, ev.load_image_vectors(directory, m))[0] for m in ev.MODEL_KEYS
    }
    results = {m: body['meanings'] for m, body in report['models'].items()}
    return pec_report(events, results, specs)


# ------------------------------------------------------------------ dry run and the table


def dry_run_counts(groups: Sequence[ev.Group], root: Path, seed: int = SEED) -> dict[str, Any]:
    """Counts of the pin as the sweep will see it: groups, photos, missing files, the halves per kind."""
    tune, held = split_by_uploader(groups, seed)
    in_tune, in_held = set(tune), set(held)
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({g.kind for g in groups}):
        mine = [g for g in groups if g.kind == kind]
        by_kind[kind] = {
            'groups': len(mine),
            'photos': sum(len(g.files) for g in mine),
            'tune_groups': sum(g.id in in_tune for g in mine),
            'held_groups': sum(g.id in in_held for g in mine),
            'parked': len(mine) < PARK_BELOW_GROUPS,
        }
    return {
        'groups': len(groups),
        'photos': sum(len(g.files) for g in groups),
        'unique_photos': len(ev.photo_names(groups)),
        'uploaders': len({g.uploader for g in groups}),
        'missing_files': len(ev.missing_files(groups, root)),
        'unique_group_ids': len({g.id for g in groups}),
        'split': {'tune_groups': len(tune), 'held_groups': len(held)},
        'by_kind': by_kind,
    }


def unmeasured(meanings_path: Path = ev.DEFAULT_MEANINGS) -> dict[str, list[str]]:
    """Per encoder, the meanings of the shipped file that have no entry (the floor applies)."""
    doc = json.loads(meanings_path.read_text())['meanings']
    return {
        k: sorted(m['name'] for m in doc if k not in m.get('thresholds', {})) for k in ev.MODEL_KEYS
    }


def _precision_text(b: Mapping[str, Any] | None) -> str:
    if b is None or b['precision']['rate'] is None:
        return 'no event matches'
    p = b['precision']
    return (
        f'precision {p["rate"]:.2f} ({p["k"]}/{p["n"]}, Wilson {p["low95"]:.2f}-{p["high95"]:.2f})'
    )


def cell(result: Mapping[str, Any]) -> str:
    """One table cell: the value, or "floor kept" or "parked" with the floor's held-out precision."""
    floor = _precision_text(result['floor']['held'] if result['floor'] else None)
    if result['status'] == 'adopted':
        return f'{result["fitted_threshold"]:.4f}, held-out {_precision_text(result["fitted"]["held"])}'
    if result['status'] == 'parked':
        return f'parked (not measurable on public data); floor held-out {floor}'
    return f'floor kept; floor held-out {floor}' + (' [under 0.50]' if result['floor_poor'] else '')


def table_markdown(report: Mapping[str, Any]) -> str:
    models = list(report['models'])
    names = sorted({n for body in report['models'].values() for n in body['meanings']})
    lines = ['| Meaning | ' + ' | '.join(models) + ' |', '|---|' + '---|' * len(models)]
    for n in names:
        cells = [cell(report['models'][m]['meanings'][n]) for m in models]
        lines.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ command line


def _cmd_dry_run(args: argparse.Namespace) -> int:
    groups = ev.read_groups(args.groups)
    counts = dry_run_counts(groups, ev.data_root(args.root), args.seed)
    counts['unmeasured_in_shipped_file'] = unmeasured(args.meanings)
    sys.stdout.write(json.dumps(counts, indent=1) + '\n')
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    groups = ev.read_groups(args.groups)
    if args.provisional:
        truth, kind = provisional_truth(groups), 'provisional'
    elif args.truth:
        truth, kind = read_truth(args.truth), 'judged'
    else:
        raise SystemExit("give --truth (the judges' merge) or --provisional (never for a result)")
    pec = (ev.read_groups(args.pec_groups), args.pec_vectors_dir) if args.pec_groups else None
    report = run_sweep(
        groups, truth, args.vectors_dir, args.vectors_dir, args.meanings, args.meaning or EVENT_MEANINGS,
        args.seed, pec,
    )  # fmt: skip
    report['truth'] = kind
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    sys.stdout.write(table_markdown(report))
    return 0


def _cmd_table(args: argparse.Namespace) -> int:
    report = json.loads(args.report.read_text())
    sys.stdout.write(table_markdown(report))
    for path in args.part_p:
        rows = part_p_rows(json.loads(path.read_text()), args.variant)
        sys.stdout.write(f'\n{path.name}\n{json.dumps(rows, indent=1)}\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('dry-run', help='counts of the groups file; no vectors, no GPU')
    d.add_argument('--groups', type=Path, required=True)
    d.add_argument('--root', type=Path, help='photos folder (default: $EVENT_MEANINGS_DATA)')
    d.add_argument('--meanings', type=Path, default=ev.DEFAULT_MEANINGS)
    d.add_argument('--seed', type=int, default=SEED)
    d.set_defaults(func=_cmd_dry_run)
    s = sub.add_parser(
        'sweep', help='fit on the tune events, score the held-out events, write the report'
    )
    s.add_argument('--groups', type=Path, required=True)
    s.add_argument(
        '--vectors-dir', type=Path, required=True, help='image and phrase vectors (vectors.py)'
    )
    s.add_argument('--truth', type=Path, help='event_truth.json of judge_sheets.py merge')
    s.add_argument(
        '--provisional', action='store_true', help='category-only truth; not for a result'
    )
    s.add_argument('--meanings', type=Path, default=ev.DEFAULT_MEANINGS)
    s.add_argument(
        '--meaning', action='append', help='a meaning to score (default: the 12 event meanings)'
    )
    s.add_argument('--seed', type=int, default=SEED)
    s.add_argument(
        '--pec-groups', type=Path, help='PEC albums as an event-groups/1 file (kind = PEC class)'
    )
    s.add_argument('--pec-vectors-dir', type=Path, help='vectors.py output for the PEC albums')
    s.add_argument('--out', type=Path, required=True)
    s.set_defaults(func=_cmd_sweep)
    t = sub.add_parser(
        'table', help="the note's table from a sweep report, and the Part P tool reports"
    )
    t.add_argument('--report', type=Path, required=True)
    t.add_argument('--part-p', type=Path, action='append', default=[])
    t.add_argument('--variant')
    t.set_defaults(func=_cmd_table)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    sys.exit(main())
