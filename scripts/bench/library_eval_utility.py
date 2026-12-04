#!/usr/bin/env python3
"""Measure the utility meanings (screenshot, document, receipt, whiteboard, slide) on a library of public photos.

Why: memories must keep utility photos out, and the shipped phrases recognise only part of a public
utility set (measured 2026-11-26). Phrases and thresholds come from a measurement on held-out photos, not
from a guess. The rule is the repo's (``utility_rule.py``): the threshold is the lowest cosine whose hits
have a precision of at least 0.90; the photos are split by photo, seeded, into a tuning half (judge the
phrases there) and a held-out half (the reported threshold, recall and precision come from there); every
rate has a Wilson 95 % interval. The union of the five meanings also gets its keep-out limit
(``utility_rule.keep_out_report``): the highest cosine that still holds ``--recall`` of the utility photos
on the tuning half, measured on the held-out half with the share of negative photos it would keep out of
created outputs (``union.keep_out``). With ``--text-areas`` the report also holds ``union.keep_out_bands``: the
product's per-meaning bands (``utility_rule.fit_band_limits``, fitted on the tuning half) with and without the
text gate ``--text-min`` (default 0.01), and the held-out recall and share of ordinary photos kept out of each.

Two steps. First a truth file (photo id, class labels, set) for the library project; then the score.

    # truth from the meanings bench's library.json (COCO val2017 + utility photos, ``library_eval_meanings.py --ingest``)
    python -I scripts/bench/library_eval_utility.py truth --utility <utility_photos dir> \
        --library <work>/library.json --out truth.json
    # truth from the understand kit's understand_manifest.json, once ingested (``library_eval_understand.py --build``
    # writes the same file as <work>/utility_truth.json when it is given --utility)
    python -I scripts/bench/library_eval_utility.py truth --utility <utility_photos dir> \
        --understand-manifest <work>/understand_manifest.json --out <work>/utility_truth.json
    # truth from the memories library's manifest.json (portraits + utility photos)
    python -I scripts/bench/library_eval_utility.py truth --utility <utility_photos dir> \
        --memories-manifest <work>/manifest.json --out truth.json

    python -I scripts/bench/library_eval_utility.py score --api http://127.0.0.1:4703 --project <slug> \
        --truth truth.json --profile now=examples/meanings/default.json \
        --profile cand=examples/meanings/candidates/utility.json [--seed N] [--out report.json] \
        [--whiteboard-verified verified.json [--unverified-whiteboards drop|negative]] [--recall 0.98] \
        [--text-areas areas.json [--text-min 0.01]]

The cosines are the ones the product serves: every phrase is sent once to ``GET {L}/library/search?q=<phrase>``
(the library's own text tower against the stored frame vectors; no route serves the stored vectors
themselves, and ``/embed/text`` is another model), ``collapse_stacks=false``, ``limit=500``. A photo the
search does not serve is below the search floor and counts as no hit; a list that reaches the depth bound
(500) hides lower scores, so no threshold at or below that phrase's lowest served score can be judged
(``at_depth_bound`` in the report, and ``cut_at`` per phrase). Served photos that are not in the truth file
are ignored and counted (``ignored_hits``).

``--profile NAME=FILE`` is a variant of the phrases: a meaning-set document (the utility meanings of
``examples/meanings/default.json``) or a candidate file ``{"meanings": {"<name>": {"phrases": [...],
"flagged": {"<group>": [...]}}}}``. A flagged group is a set of phrases that needs an owner call: the
profile is measured without it (``NAME``) and with each group added (``NAME+<group>``).

The Open Images "Whiteboard" class is noisy (a room with people and a board behind them). A vision check
writes ``verified.json``, a JSON list of the ``file`` values (the ``path`` of ``labels.csv``, as in the truth
file) that really are whiteboard photos; every other photo labelled Whiteboard loses that label. Its other
labels stay; a photo left with no label is dropped from the evaluation (``--unverified-whiteboards drop``,
the default) or becomes a negative photo (``negative``, which charges room scenes to the phrases). A file
that is not a labelled whiteboard of the truth file stops the run. The report's ``whiteboard_truth`` counts them.

``areas.json`` is ``{"<image id>": <text area>}``: the share of the frame the whole-photo OCR lines cover (the
sum of their box areas, the number the ``text_area_min`` guard reads). A photo missing from it was not read and
keeps the band, as in the product.

Truth file: ``{"schema": "utility-truth/1", "photos": [{"image_id", "file", "set", "classes"}]}``; ``classes``
are of ``screenshot, document, receipt, whiteboard`` (empty: a negative photo). The report (JSON, schema
``utility-eval/1``) holds per variant the ``union`` of the five meanings and every ``meanings`` entry:
``tuning``, ``heldout`` and ``heldout_at_tuning_threshold`` blocks with ``threshold``, ``n_positive``,
``n_negative``, ``hits``, ``recall`` and ``precision`` (each ``k``, ``n``, ``rate``, ``low95``, ``high95``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import utility_rule as ur
from scripts.bench._eval_api import HttpApi, Reader, paged
from scripts.lib import api_auth


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


SEARCH_DEPTH = 500  # ``src.services.library.search.SEARCH_DEPTH``: a test pins the two together
TRUTH_SCHEMA = 'utility-truth/1'
REPORT_SCHEMA = 'utility-eval/1'


class EvalInputError(Exception):
    """A truth, profile or label file is unusable; the message names what to fix."""


# ------------------------------------------------------------------ truth


def utility_classes(root: Path) -> dict[str, frozenset[str]]:
    """Path under ``root`` to the classes of ``root/labels.csv`` (lower case); a photo with two classes lists both."""
    found: dict[str, set[str]] = {}
    with (root / 'labels.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            found.setdefault(row['path'], set()).add(row['class'].lower())
    return {path: frozenset(classes) for path, classes in found.items()}


def _require_id(entry: dict[str, Any]) -> str:
    if not entry.get('image_id'):
        raise EvalInputError(f'{entry.get("file")}: no image_id (ingest the library first)')
    return str(entry['image_id'])


def truth_from_library(
    library: dict[str, Any], classes: dict[str, frozenset[str]]
) -> list[ur.Photo]:
    """Photos of a meanings-bench ``library.json``: the ``utility`` set is labelled, every other set is negative."""
    photos = []
    for entry in library['photos']:
        file = str(entry['file'])
        if entry['set'] == 'utility':
            if file not in classes:
                raise EvalInputError(f'{file}: utility photo with no row in labels.csv')
            photos.append(ur.Photo(_require_id(entry), file, 'utility', classes[file]))
        else:
            photos.append(ur.Photo(_require_id(entry), file, str(entry['set']), frozenset()))
    return photos


def truth_from_memories(
    manifest: dict[str, Any], utility: list[str], classes: dict[str, frozenset[str]]
) -> list[ur.Photo]:
    """Photos of a memories-bench ``manifest.json``: portraits are negative; the utility copy of series ``k``,
    ``j``-th in manifest order, is ``utility[k + j * series]`` (``plan_library``: ``utility[k::series]``)."""
    series = int(manifest['series'])
    seen: dict[int, int] = {}
    photos = []
    for entry in manifest['photos']:
        if entry['kind'] != 'utility':
            photos.append(ur.Photo(_require_id(entry), str(entry['file']), 'portrait', frozenset()))
            continue
        k = int(entry['series'])
        index = k + seen.get(k, 0) * series
        seen[k] = seen.get(k, 0) + 1
        if index >= len(utility):
            raise EvalInputError(
                f'series {k} holds more utility photos than the label list gives it'
            )
        path = utility[index]
        photos.append(ur.Photo(_require_id(entry), path, 'utility', classes.get(path, frozenset())))
    for k, count in seen.items():
        if count != len(utility[k::series]):
            raise EvalInputError(
                f'series {k} has {count} utility photos, the label list gives it {len(utility[k::series])}: '
                'the manifest is not from this utility folder'
            )
    return photos


def truth_from_understand(
    manifest: dict[str, Any], classes: dict[str, frozenset[str]]
) -> list[ur.Photo]:
    """Photos of an understand kit's ``understand_manifest.json`` once ingested: a ``utility`` photo is labelled
    by the ``source_path`` it was copied from (the ``labels.csv`` path), every other kind is negative."""
    photos = []
    for entry in manifest['photos']:
        image_id = _require_id(entry)
        if entry['kind'] != 'utility':
            photos.append(ur.Photo(image_id, str(entry['file']), str(entry['kind']), frozenset()))
            continue
        path = str(entry['source_path'])
        if path not in classes:
            raise EvalInputError(f'{path}: utility photo with no row in labels.csv')
        photos.append(ur.Photo(image_id, path, 'utility', classes[path]))
    return photos


def write_truth(path: Path, photos: list[ur.Photo]) -> None:
    rows = [
        {'image_id': p.image_id, 'file': p.file, 'set': p.set, 'classes': sorted(p.classes)}
        for p in photos
    ]
    path.write_text(json.dumps({'schema': TRUTH_SCHEMA, 'photos': rows}))


def load_truth(path: Path) -> list[ur.Photo]:
    doc = json.loads(path.read_text())
    if doc.get('schema') != TRUTH_SCHEMA:
        raise EvalInputError(f'{path}: not a {TRUTH_SCHEMA} file')
    photos: list[ur.Photo] = []
    seen: set[str] = set()
    for row in doc['photos']:
        unknown = set(row['classes']) - set(ur.UTILITY_CLASSES)
        if unknown:
            raise EvalInputError(f'{path}: unknown class {sorted(unknown)} of {row["image_id"]}')
        if row['image_id'] in seen:
            raise EvalInputError(f'{path}: photo {row["image_id"]} is listed twice')
        seen.add(row['image_id'])
        photos.append(ur.Photo(row['image_id'], row['file'], row['set'], frozenset(row['classes'])))
    return photos


def load_text_areas(path: Path) -> dict[str, float]:
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or not all(isinstance(v, int | float) for v in doc.values()):
        raise EvalInputError(f'{path}: expected {{"<image id>": <text area>}}')
    return {str(k): float(v) for k, v in doc.items()}


def load_verified(path: Path) -> set[str]:
    """The files of a verified-whiteboard file: a JSON list of strings."""
    doc = json.loads(path.read_text())
    if not isinstance(doc, list) or not all(isinstance(f, str) for f in doc):
        raise EvalInputError(f'{path}: expected a JSON list of photo files')
    return set(doc)


def apply_verified_whiteboards(
    photos: list[ur.Photo], verified: set[str], policy: str
) -> tuple[list[ur.Photo], dict[str, Any]]:
    """Drop the Whiteboard label from every labelled whiteboard whose file is not in ``verified``.

    A photo left with no class is removed (``drop``) or kept as a negative (``negative``).
    """
    labelled = {p.file for p in photos if 'whiteboard' in p.classes}
    unknown = sorted(verified - labelled)
    if unknown:
        raise EvalInputError(
            f'verified whiteboards that are not a photo labelled Whiteboard in the truth file: {unknown[:5]}'
        )
    kept: list[ur.Photo] = []
    for p in photos:
        if 'whiteboard' not in p.classes or p.file in verified:
            kept.append(p)
            continue
        rest = p.classes - {'whiteboard'}
        if rest or policy == 'negative':
            kept.append(ur.Photo(p.image_id, p.file, p.set, rest))
    summary = {
        'labelled': len(labelled),
        'verified': len(verified),
        'unverified': len(labelled) - len(verified),
        'policy': policy,
    }
    return kept, summary


# ------------------------------------------------------------------ profiles


@dataclass(frozen=True)
class Variant:
    """One set of phrases to measure: its name and the phrases of each utility meaning."""

    name: str
    phrases: dict[str, list[str]]


def _phrase_list(name: str, value: Any) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(p, str) and p for p in value):
        raise EvalInputError(f'{name}: phrases must be a non-empty list of non-empty strings')
    return list(value)


def load_profile(path: Path) -> dict[str, dict[str, Any]]:
    """Meaning name to ``{"phrases": [...], "flagged": {group: [...]}}`` of a meaning-set document or a candidate file."""
    doc = json.loads(path.read_text())
    meanings = doc.get('meanings')
    if isinstance(meanings, list):
        return {
            m['name']: {'phrases': _phrase_list(m['name'], m['phrases']), 'flagged': {}}
            for m in meanings
            if m['kind'] == 'utility'
        }
    if not isinstance(meanings, dict) or not meanings:
        raise EvalInputError(f'{path}: no "meanings"')
    return {
        name: {
            'phrases': _phrase_list(name, entry.get('phrases')),
            'flagged': {
                group: _phrase_list(f'{name}.{group}', words)
                for group, words in entry.get('flagged', {}).items()
            },
        }
        for name, entry in meanings.items()
    }


def variants_of(name: str, profile: dict[str, dict[str, Any]]) -> list[Variant]:
    """The profile without its flagged groups, then with each flagged group added (``name+group``)."""
    base = {m: list(e['phrases']) for m, e in profile.items()}
    out = [Variant(name, base)]
    for group in sorted({g for e in profile.values() for g in e['flagged']}):
        extended = {m: base[m] + list(profile[m]['flagged'].get(group, [])) for m in base}
        out.append(Variant(f'{name}+{group}', extended))
    return out


# ------------------------------------------------------------------ scores from the API


def collect(
    api: Reader, phrases: list[str]
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Per phrase the served cosine of each photo, and the lowest served cosine of every phrase whose list was cut."""
    scores: dict[str, dict[str, float]] = {}
    cuts: dict[str, float] = {}
    for phrase in phrases:
        hits = {
            t['image_id']: float(t['score'])
            for t in paged(
                api,
                '/library/search',
                'photos',
                limit=SEARCH_DEPTH,
                q=phrase,
                collapse_stacks=False,
            )
            if t['score'] > 0  # a zero is a photo of the words list, not a cosine
        }
        scores[phrase] = hits
        if len(hits) >= SEARCH_DEPTH:
            cuts[phrase] = min(hits.values())
    return scores, cuts


# ------------------------------------------------------------------ the report


def _variant_report(
    variant: Variant,
    phrase_scores: dict[str, dict[str, float]],
    cuts: dict[str, float],
    photos: list[ur.Photo],
    tuning: set[str],
    held: set[str],
    recall: float,
    at: Mapping[str, Sequence[float]] | None = None,
    text: TextGate | None = None,
) -> dict[str, Any]:
    union_positives = {p.image_id for p in photos if p.classes}
    by_class = {c: {p.image_id for p in photos if c in p.classes} for c in ur.UTILITY_CLASSES}
    every = list(dict.fromkeys(ph for words in variant.phrases.values() for ph in words))
    union_scores = ur.best_scores(phrase_scores, every, cuts)
    union = ur.fit_report(
        union_scores,
        union_positives,
        tuning,
        held,
        ur.depth_floor(every, cuts),
        per_class=by_class,
    )
    union['keep_out'] = ur.keep_out_report(
        union_scores, union_positives, tuning, held, recall, per_class=by_class
    )
    threshold = union['tuning']['threshold']
    union['phrases'] = (
        ur.phrase_contributions(phrase_scores, every, union_positives, tuning, threshold)
        if threshold is not None
        else []
    )
    meanings: dict[str, Any] = {}
    for name, words in variant.phrases.items():
        if not by_class.get(name):
            meanings[name] = {'status': 'no_truth', 'phrases': words}
            continue
        scores = ur.best_scores(phrase_scores, words, cuts)
        meanings[name] = {
            'phrases': words,
            **ur.fit_report(
                scores,
                by_class[name],
                tuning,
                held,
                ur.depth_floor(words, cuts),
                extra_positives=union_positives,
            ),
        }
        if at and name in at:
            ids = {p.image_id for p in photos}
            meanings[name]['at'] = {
                f'at_{t}': {
                    half: ur.measure(
                        scores, members, by_class[name], t, extra_positives=union_positives
                    )
                    for half, members in (('tuning', tuning), ('heldout', held), ('all', ids))
                }
                for t in at[name]
            }
    if text is not None:
        union['keep_out_bands'] = _band_report(
            variant, phrase_scores, cuts, photos, tuning, held, recall, meanings, text
        )
    return {'name': variant.name, 'phrases': variant.phrases, 'union': union, 'meanings': meanings}


@dataclass(frozen=True)
class TextGate:
    """The whole-photo text area per photo (a missing photo was not read) and the gate's minimum."""

    area: dict[str, float]
    minimum: float


def _kept_block(kept: set[str], ids: set[str], positives: set[str]) -> dict[str, Any]:
    pos = ids & positives
    neg = ids - positives
    return {
        'recall': ur.rate(len(kept & pos), len(pos)),
        'negatives_kept_out': ur.rate(len(kept & neg), len(neg)),
    }


def _band_report(
    variant: Variant,
    phrase_scores: dict[str, dict[str, float]],
    cuts: dict[str, float],
    photos: list[ur.Photo],
    tuning: set[str],
    held: set[str],
    recall: float,
    meanings: dict[str, Any],
    text: TextGate,
) -> dict[str, Any]:
    """The product's per-meaning bands fitted on the tuning half, with and without the text gate."""
    positives = {p.image_id for p in photos if p.classes}
    by_meaning = {
        name: ur.best_scores(phrase_scores, words, cuts)
        for name, words in variant.phrases.items()
        if name in ur.UTILITY_CLASSES
    }
    # a meaning with no listing threshold on the tuning half has no band to fit: it is left out
    photo_limits = {
        name: meanings[name]['tuning']['threshold']
        for name in by_meaning
        if meanings[name].get('tuning', {}).get('threshold') is not None
    }
    report: dict[str, Any] = {'target_recall': recall, 'text_min': text.minimum}
    for label, gate in (('no_gate', None), ('gated', text)):
        limits = ur.fit_band_limits(
            by_meaning,
            photo_limits,
            tuning,
            positives,
            recall,
            text_area=gate.area if gate else None,
            text_min=gate.minimum if gate else None,
        )
        applied = {n: (photo_limits[n], limits[n]) for n in photo_limits}
        blocks = {}
        for half, ids in (('tuning', tuning), ('heldout', held)):
            kept = ur.kept_out_ids(
                by_meaning,
                applied,
                ids,
                text_area=gate.area if gate else None,
                text_min=gate.minimum if gate else None,
            )
            blocks[half] = _kept_block(kept, ids, positives)
        report[label] = {'limits': limits, **blocks}
    return report


def run_score(
    api: Reader,
    photos: list[ur.Photo],
    profiles: dict[str, dict[str, dict[str, Any]]],
    seed: int = ur.SEED,
    recall: float = ur.RECALL,
    at: Mapping[str, Sequence[float]] | None = None,
    text: TextGate | None = None,
) -> dict[str, Any]:
    """The report of every variant of ``profiles`` over the photos of the truth file.

    ``at`` asks for extra thresholds per meaning (``--at``); each lands in that meaning's ``at`` block."""
    unknown = sorted(set(at or {}) - set(ur.UTILITY_CLASSES))
    if unknown:
        raise EvalInputError(f'--at: not a utility meaning: {", ".join(unknown)}')
    tuning, held = ur.split_photos(photos, seed)
    known = {p.image_id for p in photos}
    variants = [v for name, profile in profiles.items() for v in variants_of(name, profile)]
    phrases = sorted({ph for v in variants for words in v.phrases.values() for ph in words})
    served, cuts = collect(api, phrases)
    ignored = {i for scores in served.values() for i in scores if i not in known}
    phrase_scores = {ph: {i: s for i, s in sc.items() if i in known} for ph, sc in served.items()}
    positives = {p.image_id for p in photos if p.classes}
    negative_sets: dict[str, int] = {}
    for p in photos:
        if not p.classes:
            negative_sets[p.set] = negative_sets.get(p.set, 0) + 1
    return {
        'schema': REPORT_SCHEMA,
        'seed': seed,
        'precision_bar': ur.PRECISION,
        'keep_out_recall': recall,
        'split': {
            'tuning': {'n': len(tuning), 'positives': len(tuning & positives)},
            'heldout': {'n': len(held), 'positives': len(held & positives)},
        },
        'photos': {
            'positives_by_class': {
                c: sum(c in p.classes for p in photos) for c in ur.UTILITY_CLASSES
            },
            'negatives_by_set': negative_sets,
        },
        'search_depth': SEARCH_DEPTH,
        'phrases': {ph: {'hits': len(phrase_scores[ph]), 'cut_at': cuts.get(ph)} for ph in phrases},
        'ignored_hits': len(ignored),
        'variants': [
            _variant_report(v, phrase_scores, cuts, photos, tuning, held, recall, at, text)
            for v in variants
        ],
    }


def summary_lines(report: dict[str, Any]) -> list[str]:
    """One line per variant: the union's held-out threshold, recall and precision with their Wilson bounds."""
    lines = []
    for v in report['variants']:
        block = v['union']['heldout']
        if block['threshold'] is None:
            lines.append(f'{v["name"]}: no threshold reaches precision {report["precision_bar"]}')
            continue
        rec, pre = block['recall'], block['precision']
        lines.append(
            f'{v["name"]}: threshold {block["threshold"]:.4f}, recall {rec["k"]}/{rec["n"]} '
            f'({rec["low95"]:.3f}-{rec["high95"]:.3f}), precision {pre["k"]}/{pre["n"]} '
            f'({pre["low95"]:.3f}-{pre["high95"]:.3f})'
            + (' [at the depth bound]' if block['at_depth_bound'] else '')
        )
        lines.append(_keep_out_line(v['union']['keep_out']))
        if 'keep_out_bands' in v['union']:
            lines += _band_lines(v['union']['keep_out_bands'])
    return lines


def _band_lines(report: dict[str, Any]) -> list[str]:
    lines = []
    for label in ('no_gate', 'gated'):
        held = report[label]['heldout']
        rec, neg = held['recall'], held['negatives_kept_out']
        lines.append(
            f'  bands {label} (text gate {report["text_min"]}): held-out recall '
            f'{rec["k"]}/{rec["n"]}, ordinary photos kept out {neg["k"]}/{neg["n"]}'
        )
    return lines


def _keep_out_line(report: dict[str, Any]) -> str:
    block = report['heldout_at_tuning_threshold']
    if block['threshold'] is None:
        return (
            f'  keep-out: no served cosine holds recall {report["target_recall"]} on the tuning half '
            '(it needs photos below the search floor)'
        )
    rec, neg = block['recall'], block['negatives_at_or_above']
    return (
        f'  keep-out {block["threshold"]:.4f} (recall {report["target_recall"]} on tuning): held-out '
        f'recall {rec["k"]}/{rec["n"]} ({rec["low95"]:.3f}-{rec["high95"]:.3f}), negatives kept out '
        f'{neg["k"]}/{neg["n"]} ({neg["low95"]:.3f}-{neg["high95"]:.3f})'
    )


# ------------------------------------------------------------------ command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)
    truth = sub.add_parser('truth', help='write a truth file from a bench manifest')
    truth.add_argument('--utility', type=Path, required=True, help='the utility_photos folder')
    source = truth.add_mutually_exclusive_group(required=True)
    source.add_argument('--library', type=Path, help='library.json of library_eval_meanings.py')
    source.add_argument(
        '--memories-manifest', type=Path, help='manifest.json of library_eval_memories.py'
    )
    source.add_argument(
        '--understand-manifest',
        type=Path,
        help='understand_manifest.json of library_eval_understand.py, after --build',
    )
    truth.add_argument('--out', type=Path, required=True)
    score = sub.add_parser('score', help='measure phrase variants against a truth file')
    score.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(score)
    score.add_argument('--project', required=True)
    score.add_argument('--truth', type=Path, required=True)
    score.add_argument('--profile', action='append', required=True, metavar='NAME=FILE')
    score.add_argument('--seed', type=int, default=ur.SEED)
    score.add_argument(
        '--at',
        action='append',
        default=[],
        metavar='MEANING=THRESHOLD',
        help='also measure that meaning at this threshold (tuning, held-out and all photos); repeatable',
    )
    score.add_argument(
        '--recall',
        type=float,
        default=ur.RECALL,
        help='the keep-out target: the share of utility photos a created output keeps out',
    )
    score.add_argument(
        '--whiteboard-verified',
        type=Path,
        metavar='FILE',
        help='JSON list of the photo files (labels.csv paths) that are real utility whiteboards; '
        'the other photos labelled Whiteboard lose that label (see the tool help)',
    )
    score.add_argument(
        '--text-areas',
        type=Path,
        metavar='FILE',
        help='JSON {image id: whole-photo text area}; adds the per-meaning bands with a text gate',
    )
    score.add_argument(
        '--text-min',
        type=float,
        default=0.01,
        help='the text gate of the bands: a read photo with less text is let out of them',
    )
    score.add_argument('--unverified-whiteboards', choices=('drop', 'negative'), default='drop')
    score.add_argument('--out', type=Path)
    return ap


def split_spec(spec: str, option: str) -> tuple[str, str]:
    name, _, value = spec.partition('=')
    if not name or not value:
        raise EvalInputError(f'{option} {spec!r}: expected NAME=VALUE')
    return name, value


def at_values(specs: list[str]) -> dict[str, list[float]]:
    """``--at MEANING=THRESHOLD`` options as the thresholds asked per meaning."""
    at: dict[str, list[float]] = {}
    for spec in specs:
        name, value = split_spec(spec, '--at')
        at.setdefault(name, []).append(float(value))
    return at


def _profiles(specs: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    profiles: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in specs:
        name, _, file = spec.partition('=')
        if not name or not file:
            raise EvalInputError(f'--profile {spec!r}: expected NAME=FILE')
        if name in profiles:
            raise EvalInputError(f'--profile name {name!r} is used twice')
        profiles[name] = load_profile(Path(file))
    return profiles


def main(argv: list[str] | None = None, api: Reader | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'truth':
            classes = utility_classes(args.utility)
            if args.library:
                photos = truth_from_library(json.loads(args.library.read_text()), classes)
            elif args.understand_manifest:
                photos = truth_from_understand(
                    json.loads(args.understand_manifest.read_text()), classes
                )
            else:
                photos = truth_from_memories(
                    json.loads(args.memories_manifest.read_text()),
                    sorted(classes),
                    classes,
                )
            write_truth(args.out, photos)
            print(
                json.dumps({'photos': len(photos), 'utility': sum(bool(p.classes) for p in photos)})
            )
            return 0
        photos = load_truth(args.truth)
        whiteboards = None
        if args.whiteboard_verified:
            photos, whiteboards = apply_verified_whiteboards(
                photos, load_verified(args.whiteboard_verified), args.unverified_whiteboards
            )
        report = run_score(
            api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args)),
            photos,
            _profiles(args.profile),
            args.seed,
            args.recall,
            at=at_values(args.at),
            text=None
            if args.text_areas is None
            else TextGate(load_text_areas(args.text_areas), args.text_min),
        )
        if whiteboards:
            report['whiteboard_truth'] = whiteboards
    except EvalInputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    print('\n'.join(summary_lines(report)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
