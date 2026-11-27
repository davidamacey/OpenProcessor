#!/usr/bin/env python3
"""Measure the threshold of a scenic or setting meaning the way the product applies it, against caption truth.

Why: a threshold measured for one phrase and applied to the best of three phrases lets the other phrases
leak false matches (measured 2026-11-26: snow). This tool scores a meaning as the product does
(``src/domain/meanings.py``): the best cosine over the meaning's phrases, a photo counts only when that is
strictly above its best contrast-phrase cosine; then it applies the repo's rule (``utility_rule.py``: the
lowest cosine whose hits reach precision 0.90 on a seeded tuning half, reported on the held-out half, every
rate with a Wilson 95 % interval). Guards (``require_classes`` and the like) read detector facts that no
route serves, so the cosine sweeps do not apply them: a meaning with guards is flagged ``cosine_only`` and its
shipped threshold is measured on the photos the product serves for it instead (below).

Two steps. First the truth file; then the score. Truth is COCO caption truth (``meaning_truth.py``) over the
photos of a meanings-bench ``library.json`` (COCO val2017 + utility photos, ``library_eval_meanings.py
--ingest``); the utility photos are negatives.

    R8_ANNOTATIONS_DIR=<dir with annotations_trainval2017/> R8_RUN_DIR=<dir with data/captions_val2017.json> \
    python -I scripts/bench/library_eval_meaning_threshold.py truth --library <work>/library.json --out truth.json

    python -I scripts/bench/library_eval_meaning_threshold.py score --api http://127.0.0.1:4703 \
        --project <slug> --truth truth.json --profile now=examples/meanings/default.json \
        [--profile cand=candidate.json] [--meaning snow ...] [--model-key pe_core_l14_336@1] \
        [--at snow=0.14 ...] [--seed N] [--bar 0.90] [--bar-profile NAME ...] [--out report.json]

``--profile NAME=FILE`` is a meaning-set document (the ``meanings`` list of ``examples/meanings/default.json``);
a candidate file has the same shape with only the meanings to try. Every phrase is sent once to
``GET {L}/library/search`` (the cosines the product serves; ``library_eval_utility.collect``). A photo the
search does not serve is below the search floor and counts as no hit; a list that reaches the depth bound
hides lower scores, so no threshold at or below it can be judged (``at_depth_bound``).

Truth file: ``{"schema": "meaning-truth/1", "definitions": {meaning: sentence}, "photos": [{"image_id",
"file", "set", "positives": [meaning]}]}``. The report (``meaning-eval/1``) holds per variant and meaning
``tuning``, ``heldout`` and ``heldout_at_tuning_threshold`` blocks (see ``utility_rule.fit_report``), the
shipped threshold measured on the held-out half and on all photos, each ``--at`` value the same way, and
the phrase contributions at the tuning threshold. A meaning with guards also holds ``guarded``, ``cosine_only``
and ``cosine_note``, and ``served`` (``all`` and ``heldout`` blocks of ``utility_rule.measure``), ``served_n`` and
``served_precision``: the precision of the photos of ``GET {L}/library/meanings/{meaning_id}/photos`` (the
product's own guard-filtered answer at the shipped threshold) against the same truth.

Bar (exit code): for every meaning that has a shipped threshold, the held-out precision at that threshold
(``at.shipped.heldout.precision``, or ``served_precision`` for a meaning with guards) must be at least ``--bar`` (default 0.90, ``utility_rule.PRECISION``).
The bar covers every ``--profile`` unless ``--bar-profile`` names the ones to judge. A meaning with no shipped
threshold has no verdict (the phrase floor applies, nothing to judge); a threshold with no held-out hit is
``too_few``. Exit 0 all pass, 1 a meaning below the bar, 3 nothing could be judged.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import meaning_truth, utility_rule as ur
from scripts.bench._eval_api import EXIT_TOO_FEW, Bar, HttpApi, Reader, exit_code, judge
from scripts.bench.library_eval_meanings import listed_meanings, matches_of
from scripts.bench.library_eval_utility import SEARCH_DEPTH, EvalInputError, collect


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

TRUTH_SCHEMA = 'meaning-truth/1'
REPORT_SCHEMA = 'meaning-eval/1'
NO_CONTRAST = float('-inf')


@dataclass(frozen=True)
class MeaningSpec:
    """What the product scores a meaning by: its phrases, contrast phrases, threshold for a model, guards."""

    name: str
    phrases: list[str]
    contrast_phrases: list[str]
    threshold: float | None
    guards: list[str]


# ------------------------------------------------------------------ truth


def coco_id_of(file: str) -> int:
    """The COCO image id of ``val2017/000000000139.jpg``."""
    return int(Path(file).stem)


def truth_from_library(
    library: Mapping[str, Any], coco_truth: Mapping[str, Collection[int]]
) -> list[ur.Photo]:
    """Photos of a meanings-bench ``library.json``: a COCO photo is positive for the meanings whose caption
    truth holds it, every utility photo is negative for all of them."""
    photos = []
    for entry in library['photos']:
        if not entry.get('image_id'):
            raise EvalInputError(f'{entry.get("file")}: no image_id (ingest the library first)')
        file, kind = str(entry['file']), str(entry['set'])
        positives = (
            frozenset(m for m, ids in coco_truth.items() if coco_id_of(file) in ids)
            if kind == 'coco'
            else frozenset()
        )
        photos.append(ur.Photo(str(entry['image_id']), file, kind, positives))
    return photos


def write_truth(path: Path, photos: list[ur.Photo]) -> None:
    rows = [
        {'image_id': p.image_id, 'file': p.file, 'set': p.set, 'positives': sorted(p.classes)}
        for p in photos
    ]
    definitions = {n: d.sentence for n, d in meaning_truth.DEFINITIONS.items()}
    path.write_text(
        json.dumps({'schema': TRUTH_SCHEMA, 'definitions': definitions, 'photos': rows})
    )


def load_truth(path: Path) -> list[ur.Photo]:
    doc = json.loads(path.read_text())
    if doc.get('schema') != TRUTH_SCHEMA:
        raise EvalInputError(f'{path}: not a {TRUTH_SCHEMA} file')
    seen: set[str] = set()
    photos = []
    for row in doc['photos']:
        if row['image_id'] in seen:
            raise EvalInputError(f'{path}: photo {row["image_id"]} is listed twice')
        seen.add(row['image_id'])
        photos.append(
            ur.Photo(row['image_id'], row['file'], row['set'], frozenset(row['positives']))
        )
    return photos


# ------------------------------------------------------------------ profiles


def load_meanings(path: Path, model_key: str) -> dict[str, MeaningSpec]:
    """The photo-mode meanings of a meaning-set document, by name."""
    meanings = json.loads(path.read_text()).get('meanings')
    if not isinstance(meanings, list) or not meanings:
        raise EvalInputError(f'{path}: no "meanings" list')
    specs = {}
    for m in meanings:
        phrases = m.get('phrases')
        if (
            not isinstance(phrases, list)
            or not phrases
            or not all(isinstance(p, str) for p in phrases)
        ):
            raise EvalInputError(f'{m.get("name")}: phrases must be a non-empty list of strings')
        own = m.get('thresholds', {}).get(model_key)
        guards = [f'{key}={m[key]}' for key in ('require_classes', 'forbid_classes') if m.get(key)]
        guards += [f'data_guard:{g}' for g in m.get('data_guards', [])]
        specs[m['name']] = MeaningSpec(
            m['name'],
            list(phrases),
            list(m.get('contrast_phrases', [])),
            None if own is None else float(own['photo']),
            guards,
        )
    return specs


# ------------------------------------------------------------------ scoring as the product applies it


def applied_scores(
    phrase_scores: Mapping[str, Mapping[str, float]],
    cuts: Mapping[str, float],
    spec: MeaningSpec,
) -> tuple[dict[str, float], float | None]:
    """Per photo the score the product matches on, and the depth floor that score is complete above.

    The score is the best phrase cosine (``ur.best_scores``); a photo whose best contrast cosine is not
    below it is out (``meanings.matches``: ``score > contrast``). A contrast phrase the search did not
    serve for a photo scored below its lowest served cosine, so such a photo stays in while its score is
    above that cut; a score below the cut is dropped, like one below a phrase's cut.
    """
    best = ur.best_scores(phrase_scores, spec.phrases, cuts)
    floor = ur.depth_floor(spec.phrases, cuts)
    if not spec.contrast_phrases:
        return best, floor
    contrast: dict[str, float] = {}
    for phrase in spec.contrast_phrases:
        for image_id, score in phrase_scores[phrase].items():
            contrast[image_id] = max(score, contrast.get(image_id, NO_CONTRAST))
    contrast_floor = ur.depth_floor(spec.contrast_phrases, cuts)
    kept = {
        i: s
        for i, s in best.items()
        if s > contrast.get(i, NO_CONTRAST) and (contrast_floor is None or s >= contrast_floor)
    }
    floors = [f for f in (floor, contrast_floor) if f is not None]
    return kept, max(floors) if floors else None


def _meaning_photos(photos: list[ur.Photo], name: str) -> list[ur.Photo]:
    """The photos with only ``name`` as class, so the split halves that meaning's positives."""
    return [ur.Photo(p.image_id, p.file, p.set, p.classes & {name}) for p in photos]


def _meaning_report(
    spec: MeaningSpec,
    phrase_scores: Mapping[str, Mapping[str, float]],
    cuts: Mapping[str, float],
    photos: list[ur.Photo],
    seed: int,
    at: Collection[float],
    served: Collection[str] | None = None,
) -> dict[str, Any]:
    own = _meaning_photos(photos, spec.name)
    positives = {p.image_id for p in own if p.classes}
    ids = {p.image_id for p in own}
    tuning, held = ur.split_photos(own, seed)
    scores, floor = applied_scores(phrase_scores, cuts, spec)
    report: dict[str, Any] = {
        'phrases': spec.phrases,
        'contrast_phrases': spec.contrast_phrases,
        'guards_not_applied': spec.guards,
        'guarded': bool(spec.guards),
        'split': {
            'tuning': {'n': len(tuning), 'positives': len(tuning & positives)},
            'heldout': {'n': len(held), 'positives': len(held & positives)},
        },
        **ur.fit_report(scores, positives, tuning, held, floor),
    }
    thresholds = {'shipped': spec.threshold, **{f'at_{t}': t for t in at}}
    report['at'] = {
        label: None
        if t is None
        else {
            'threshold': t,
            'tuning': ur.measure(scores, tuning, positives, t),
            'heldout': ur.measure(scores, held, positives, t),
            'all': ur.measure(scores, ids, positives, t),
        }
        for label, t in thresholds.items()
    }
    if served is not None:
        report.update(_served_report(served, own, positives, ids, held))
    tuned = report['tuning']['threshold']
    report['phrase_contributions'] = (
        ur.phrase_contributions(phrase_scores, spec.phrases, positives, tuning, tuned)
        if tuned is not None
        else []
    )
    return report


def _served_report(
    served: Collection[str],
    own: list[ur.Photo],
    positives: Collection[str],
    ids: Collection[str],
    held: Collection[str],
) -> dict[str, Any]:
    """The precision of the photos the product serves for a guarded meaning (its guard applied), among
    the truth photos; ``measure`` at a threshold of 1.0 over a score of 1.0 per served photo."""
    known = {p.image_id for p in own}
    hit = {i: 1.0 for i in served if i in known}
    blocks = {
        'all': ur.measure(hit, ids, positives, 1.0),
        'heldout': ur.measure(hit, held, positives, 1.0),
    }
    return {
        'cosine_only': True,
        'cosine_note': 'the guard is not applied to the cosine sweeps; see served_precision',
        'served': blocks,
        'served_n': len(hit),
        'served_precision': blocks['heldout']['precision'],
    }


def _served_photos(api: Reader, specs: Mapping[str, MeaningSpec]) -> dict[str, list[str]]:
    """Per guarded meaning of ``specs`` the image ids the product serves for it."""
    guarded = [n for n, s in specs.items() if s.guards]
    if not guarded:
        return {}
    ids = listed_meanings(api, guarded)
    missing = [n for n in guarded if n not in ids]
    if missing:
        raise EvalInputError(f'guarded meanings not listed by the library: {", ".join(missing)}')
    return {n: matches_of(api, ids[n]) for n in guarded}


def run_score(
    api: Reader,
    photos: list[ur.Photo],
    profiles: Mapping[str, Mapping[str, MeaningSpec]],
    names: list[str],
    at: Mapping[str, list[float]],
    seed: int = ur.SEED,
) -> dict[str, Any]:
    """The report of every meaning of ``names`` in every profile over the photos of the truth file."""
    known = {p.image_id for p in photos}
    wanted: dict[str, dict[str, MeaningSpec]] = {
        pname: {n: specs[n] for n in names if n in specs} for pname, specs in profiles.items()
    }
    phrases = sorted(
        {
            ph
            for specs in wanted.values()
            for s in specs.values()
            for ph in (*s.phrases, *s.contrast_phrases)
        }
    )
    served, cuts = collect(api, phrases)
    ignored = {i for sc in served.values() for i in sc if i not in known}
    phrase_scores = {ph: {i: s for i, s in sc.items() if i in known} for ph, sc in served.items()}
    guarded_served = {pname: _served_photos(api, specs) for pname, specs in wanted.items()}
    return {
        'schema': REPORT_SCHEMA,
        'seed': seed,
        'precision_bar': ur.PRECISION,
        'search_depth': SEARCH_DEPTH,
        'photos': len(photos),
        'positives': {n: sum(n in p.classes for p in photos) for n in names},
        'phrases': {ph: {'hits': len(phrase_scores[ph]), 'cut_at': cuts.get(ph)} for ph in phrases},
        'ignored_hits': len(ignored),
        'variants': {
            pname: {
                n: _meaning_report(
                    s,
                    phrase_scores,
                    cuts,
                    photos,
                    seed,
                    at.get(n, []),
                    guarded_served[pname].get(n),
                )
                for n, s in specs.items()
            }
            for pname, specs in wanted.items()
        },
    }


def summary_lines(report: Mapping[str, Any]) -> list[str]:
    """Per variant and meaning: the held-out threshold, recall and precision with Wilson bounds; a guarded
    meaning adds the precision of the photos the product serves."""
    lines = []
    for pname, meanings in report['variants'].items():
        for name, m in meanings.items():
            block = m['heldout']
            if block['threshold'] is None:
                lines.append(
                    f'{pname}/{name}: no threshold reaches precision {report["precision_bar"]}'
                )
            else:
                rec, pre = block['recall'], block['precision']
                lines.append(
                    f'{pname}/{name}: threshold {block["threshold"]:.4f}, '
                    f'recall {rec["k"]}/{rec["n"]}, precision {pre["k"]}/{pre["n"]} '
                    f'({pre["low95"]:.3f}-{pre["high95"]:.3f})'
                    + (' [at the depth bound]' if block['at_depth_bound'] else '')
                )
            if m.get('cosine_only'):
                pre = m['served_precision']
                lines.append(
                    f'{pname}/{name}: guarded, the numbers above are cosine only; the product serves '
                    f'{m["served_n"]} photos, held-out precision {pre["k"]}/{pre["n"]}'
                )
    return lines


# ------------------------------------------------------------------ the bar


def bar_rows(
    report: Mapping[str, Any], bar: float, profiles: Collection[str] | None = None
) -> list[dict[str, Any]]:
    """One verdict row per meaning with a shipped threshold: held-out precision there against ``bar``."""
    rows = []
    for pname, meanings in report['variants'].items():
        if profiles is not None and pname not in profiles:
            continue
        for name, m in meanings.items():
            shipped = m['at'].get('shipped')
            if shipped is None:
                continue
            precision = m['served_precision'] if m['guarded'] else shipped['heldout']['precision']
            row = judge(
                Bar(f'{pname}/{name}_heldout_precision', bar, 0.0, 'lower', 1),
                precision['k'],
                precision['n'],
                0,
            )
            row['threshold'] = shipped['threshold']
            rows.append(row)
    return rows


# ------------------------------------------------------------------ command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)
    truth = sub.add_parser('truth', help='write the caption truth file of a bench library')
    truth.add_argument(
        '--library', type=Path, required=True, help='library.json of library_eval_meanings.py'
    )
    truth.add_argument('--out', type=Path, required=True)
    score = sub.add_parser('score', help='measure meanings against a truth file')
    score.add_argument('--api', default='http://localhost:4603')
    score.add_argument('--project', required=True)
    score.add_argument('--truth', type=Path, required=True)
    score.add_argument('--profile', action='append', required=True, metavar='NAME=FILE')
    score.add_argument(
        '--meaning', action='append', help='a meaning to measure (default: every one with truth)'
    )
    score.add_argument('--model-key', default='pe_core_l14_336@1')
    score.add_argument('--at', action='append', default=[], metavar='MEANING=THRESHOLD')
    score.add_argument('--seed', type=int, default=ur.SEED)
    score.add_argument('--bar', type=float, default=ur.PRECISION, help='held-out precision bar')
    score.add_argument(
        '--bar-profile', action='append', metavar='NAME', help='profile to judge (default: all)'
    )
    score.add_argument('--out', type=Path)
    return ap


def _split_spec(spec: str, option: str) -> tuple[str, str]:
    name, _, value = spec.partition('=')
    if not name or not value:
        raise EvalInputError(f'{option} {spec!r}: expected NAME=VALUE')
    return name, value


def _at_values(specs: list[str]) -> dict[str, list[float]]:
    at: dict[str, list[float]] = {}
    for spec in specs:
        name, value = _split_spec(spec, '--at')
        at.setdefault(name, []).append(float(value))
    return at


def _write_truth(args: argparse.Namespace) -> int:
    from scripts.research.title_model import memories as mem

    coco = mem.load_coco()
    shares = meaning_truth.category_shares(json.loads(mem.instances_path().read_text()))
    truth = meaning_truth.caption_truth(coco.captions, coco.categories, coco.all_ids, shares)
    photos = truth_from_library(json.loads(args.library.read_text()), truth)
    write_truth(args.out, photos)
    print(
        json.dumps(
            {'photos': len(photos), **{n: sum(n in p.classes for p in photos) for n in truth}}
        )
    )
    return 0


def main(argv: list[str] | None = None, api: Reader | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'truth':
            return _write_truth(args)
        photos = load_truth(args.truth)
        profiles: dict[str, dict[str, MeaningSpec]] = {}
        for spec in args.profile:
            name, file = _split_spec(spec, '--profile')
            if name in profiles:
                raise EvalInputError(f'--profile name {name!r} is used twice')
            profiles[name] = load_meanings(Path(file), args.model_key)
        names = args.meaning or sorted({c for p in photos for c in p.classes})
        report = run_score(
            api or HttpApi(args.api, args.project),
            photos,
            profiles,
            names,
            _at_values(args.at),
            args.seed,
        )
    except EvalInputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    print('\n'.join(summary_lines(report)))
    rows = bar_rows(report, args.bar, args.bar_profile)
    for row in rows:
        print(f'bar {row["bar"]} >= {args.bar}: {row["k"]}/{row["n"]} {row["verdict"]}')
    return exit_code(rows) if rows else EXIT_TOO_FEW


if __name__ == '__main__':
    sys.exit(main())
