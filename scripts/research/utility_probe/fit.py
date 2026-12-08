"""Run RQ10: a linear probe on frozen frame vectors against the utility phrases, per label and per encoder.

One script for every utility label (run RQ8 reuses it for ``whiteboard`` and ``slide``): the label is a
:class:`KindSpec`, the data is a rows file (:class:`Row`), the vectors are the product's two spaces
(``pe_core_l14_336@1``, ``mobileclip2_s2@2``). The note is ``docs/research/screenshot_probe_eval.md``.

    fit.py rows screenshot --out rows.json [--oi-dir ...]   # the screenshot rows from the pins and the judges
    fit.py dry-run --rows rows.json --kind screenshot       # counts and missing files; no model, no GPU
    fit.py vectors --rows rows.json --out-dir D --device cuda:0   # image vectors per encoder (cached)
    fit.py phrases --kind screenshot --out-dir D --device cuda:0   # phrase vectors per encoder
    fit.py phrases --meanings document,screenshot,whiteboard,receipt --out-dir D --device cuda:0   # RQ9's union
    fit.py fit --rows rows.json --vectors-dir D --kind screenshot --out-dir D2

Method (registered in the note before any score was read): ``LogisticRegressionCV`` (L2, stratified 5-fold
log-loss, fixed ``C`` grid) on the tune half, the cut for recall 0.95 chosen on that half's out-of-fold scores by
``scripts/bench/utility_rule.fit_recall_threshold``, one application to the held-out half. Documentation read:
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegressionCV.html,
https://scikit-learn.org/stable/modules/classification_threshold.html,
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html (paired bootstrap), and the
CLIP paper, section 3.2 (linear-probe evaluation), https://arxiv.org/abs/2103.00020.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import bootstrap
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import eval_split, utility_rule
from scripts.bench._eval_stats import wilson


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

SEED = 20261129
RECALL_TARGET = 0.95
MAX_FALSE_KEEP_OUT = 0.01
MIN_POSITIVES = 300
RESAMPLES = 10_000
FOLDS = 5
C_GRID = tuple(float(c) for c in np.logspace(-2, 3, 11))
ROWS_SCHEMA = 'utility-probe-rows/1'
RESTRICTIONS = ('fit', 'numbers_only', 'stack_library')
"""``fit``: may train a shipped weight. ``numbers_only``: its terms forbid a shipped weight (decision D7).
``stack_library``: a photo of the stack window's libraries, held out so the replay scores no trained photo."""
HARD_NEGATIVE_LABELS = ('Television', 'Computer monitor', 'Poster', 'Arcade game')
DEFAULT_MEANINGS = _REPO_ROOT / 'examples' / 'meanings' / 'default.json'


@dataclass(frozen=True)
class Model:
    key: str
    space: str
    """The frame space of ``scripts/research/near_dup/encode.py`` (the product's preprocessing)."""


MODELS = (
    Model('pe_core_l14_336@1', 'pe_frame'),
    Model('mobileclip2_s2@2', 'mobileclip_frame'),
)


class TrainingLeakError(Exception):
    """A photo that may not train a weight is in the training half."""


class TooFewPositivesError(Exception):
    """The training half holds too few trainable positives; the card says stop and report."""


# ------------------------------------------------------------------ kinds


@dataclass(frozen=True)
class KindSpec:
    """One utility label: its meaning in ``default.json``, the phrases the leak note proposed, its kinds."""

    name: str
    meaning: str
    added_phrases: tuple[str, ...] = ()
    subkinds: tuple[str, ...] = ()


KINDS: dict[str, KindSpec] = {}


def register(spec: KindSpec) -> None:
    KINDS[spec.name] = spec


register(
    KindSpec(
        'screenshot',
        'screenshot',
        added_phrases=(
            'a screenshot of a video game with a HUD',
            'a video game scene',
            'a screenshot of a social media post with likes and comments',
            'a phone screenshot with a status bar',
            'a computer desktop with application windows',
        ),
        subkinds=('game', 'social', 'desktop', 'chat', 'web', 'phone'),
    )
)


def shipped_meaning(name: str, path: Path = DEFAULT_MEANINGS) -> dict[str, Any]:
    """The shipped entry (phrases and thresholds per model key) of the meaning ``name``."""
    for entry in json.loads(path.read_text())['meanings']:
        if entry['name'] == name:
            return dict(entry)
    raise KeyError(f'no meaning named {name!r} in {path}')


# ------------------------------------------------------------------ rows


@dataclass(frozen=True)
class Row:
    id: str
    path: str
    set: str
    role: str
    """``positive``, ``hard_negative``, ``judged_ordinary`` or ``ordinary`` (reporting only)."""
    positive_for: frozenset[str]
    restriction: str = 'fit'
    subkind: str = ''

    def to_json(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'path': self.path,
            'set': self.set,
            'role': self.role,
            'positive_for': sorted(self.positive_for),
            'restriction': self.restriction,
            'subkind': self.subkind,
        }


def write_rows(path: Path, rows: Iterable[Row]) -> None:
    doc = {'schema': ROWS_SCHEMA, 'rows': [r.to_json() for r in rows]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))


def read_rows(path: Path) -> list[Row]:
    doc = json.loads(path.read_text())
    if doc.get('schema') != ROWS_SCHEMA:
        raise ValueError(f'{path}: schema is not {ROWS_SCHEMA}')
    rows = []
    for r in doc['rows']:
        if r['restriction'] not in RESTRICTIONS:
            raise ValueError(
                f'{r["id"]}: restriction {r["restriction"]!r} is not one of {RESTRICTIONS}'
            )
        rows.append(Row(**{**r, 'positive_for': frozenset(r['positive_for'])}))
    return rows


def split_rows(rows: Sequence[Row], seed: int = SEED) -> tuple[list[str], list[str]]:
    """``(tune, held)`` row ids: each stratum (set, role, labels) halved by photo, the odd photo to held.

    A row that may not train a weight, or that stands in the stack window's libraries, goes to the held-out
    half whole: the probe never sees it and the replay scores no trained photo.
    """
    free = {r.id: r for r in rows if r.restriction == 'fit'}
    strata = {i: f'{r.set}:{r.role}:{",".join(sorted(r.positive_for))}' for i, r in free.items()}
    tune, held = eval_split.split_groups(free, seed, strata)
    held += sorted(r.id for r in rows if r.restriction != 'fit')
    return sorted(tune), sorted(held)


def check_training_half(rows: Mapping[str, Row], tune: Iterable[str]) -> None:
    for i in tune:
        if rows[i].restriction != 'fit':
            raise TrainingLeakError(f'{i}: {rows[i].restriction} photo in the training half')


def require_positives(
    rows: Mapping[str, Row], tune: Iterable[str], kind: str, minimum: int = MIN_POSITIVES
) -> int:
    n = sum(1 for i in tune if kind in rows[i].positive_for)
    if n < minimum:
        raise TooFewPositivesError(
            f'{kind}: {n} trainable positives in the training half, fewer than {minimum}'
        )
    return n


def count_rows(rows: Sequence[Row], kind: str, seed: int = SEED) -> dict[str, Any]:
    tune, held = split_rows(rows, seed)
    by_id = {r.id: r for r in rows}

    def half(ids: list[str]) -> dict[str, Any]:
        return {
            'n': len(ids),
            'positives': sum(kind in by_id[i].positive_for for i in ids),
            'restricted': sum(by_id[i].restriction != 'fit' for i in ids),
            'by_set': _tally(f'{by_id[i].set}:{by_id[i].role}' for i in ids),
        }

    return {
        'rows': len(rows),
        'positives': sum(kind in r.positive_for for r in rows),
        'by_restriction': _tally(r.restriction for r in rows),
        'tune': half(tune),
        'held': half(held),
    }


def _tally(items: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return dict(sorted(out.items()))


def missing_files(rows: Iterable[Row]) -> list[str]:
    return [r.id for r in rows if not Path(r.path).is_file()]


# ------------------------------------------------------------------ the screenshot rows


def _load(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def assemble_screenshot(
    *,
    oi_pin: Path,
    oi_dir: Path,
    rico_pin: Path,
    rico_dir: Path,
    judged_truth: Path,
    truth_oi_dir: Path,
    truth_coco_dir: Path,
    verdicts: Path | None,
    coco_dir: Path,
    coco_n: int,
    seed: int,
    kinds: Path | None = None,
    excluded: Path | None = None,
) -> list[Row]:
    """The rows of the registered screenshot data (section 1.3 of the note).

    Open Images ``Screenshot`` photos are positives; photos of the hard-negative labels count only when the
    judges' ``verdicts`` call them ``ordinary``. The chapter 7 judged truth adds its screenshots and its
    ordinary photos, all held out whole (the stack window's libraries); where the truth and the pin both name a
    photo the truth wins. RICO is held out as numbers only. The COCO sample is seeded and skips the truth's names.
    """
    truth = _load(judged_truth)['photos']
    stack_oi = {Path(p['file']).stem for p in truth if p['set'] == 'utility'}
    stack_coco = {Path(p['file']).name for p in truth if p['set'] == 'coco'}
    verdict = _load(verdicts) if verdicts else {}
    subkind = _load(kinds) if kinds else {}
    not_screenshots = set(_load(excluded)) if excluded else set()
    rows: dict[str, Row] = {}

    def add(
        i: str, path: Path, set_: str, role: str, positive: bool, restriction: str, stem: str
    ) -> None:
        rows[i] = Row(
            i, str(path), set_, role,
            frozenset({'screenshot'}) if positive else frozenset(),
            restriction, subkind.get(stem, '') if positive else '',
        )  # fmt: skip

    for p in _load(oi_pin)['photos']:
        labels, stem = set(p['labels']), p['image_id']
        restriction = 'stack_library' if stem in stack_oi else 'fit'
        if stem in not_screenshots:
            continue
        if 'Screenshot' in labels:
            add(
                f'oi:{stem}',
                oi_dir / f'{stem}.jpg',
                'openimages',
                'positive',
                True,
                restriction,
                stem,
            )
        elif labels & set(HARD_NEGATIVE_LABELS) and verdict.get(stem) == 'ordinary':
            add(
                f'oi:{stem}',
                oi_dir / f'{stem}.jpg',
                'openimages',
                'hard_negative',
                False,
                restriction,
                stem,
            )
    for p in truth:
        stem = Path(p['file']).stem
        if p['set'] == 'coco':
            add(f'coco:truth:{Path(p["file"]).name}', truth_coco_dir / p['file'], 'truth_coco',
                'ordinary', False, 'stack_library', stem)  # fmt: skip
        elif 'screenshot' in p['classes']:
            add(
                f'oi:{stem}',
                truth_oi_dir / p['file'],
                'truth',
                'positive',
                True,
                'stack_library',
                stem,
            )
        elif not p['classes']:
            add(
                f'oi:{stem}',
                truth_oi_dir / p['file'],
                'truth',
                'judged_ordinary',
                False,
                'stack_library',
                stem,
            )
    for p in _load(rico_pin)['photos']:
        add(
            f'rico:{p["file"]}',
            rico_dir / p['file'],
            'rico',
            'positive',
            True,
            'numbers_only',
            p['file'],
        )
    names = sorted(n for n in (q.name for q in Path(coco_dir).iterdir()) if n not in stack_coco)
    for name in random.Random(seed).sample(names, min(coco_n, len(names))):
        add(f'coco:{name}', Path(coco_dir) / name, 'coco', 'ordinary', False, 'fit', name)
    return sorted(rows.values(), key=lambda r: r.id)


# ------------------------------------------------------------------ cuts


def cut_for_recall(
    scores: np.ndarray, truth: np.ndarray, target: float = RECALL_TARGET
) -> float | None:
    """The highest cut whose hits hold ``target`` of the positives (the repo's rule, ``utility_rule``).

    No floor: the probe's scores are decision values, which the cosine floor of ``utility_rule`` would refuse.
    """
    ids = [str(i) for i in range(len(scores))]
    by_id = {i: float(s) for i, s in zip(ids, scores, strict=True)}
    positives = {i for i, t in zip(ids, truth, strict=True) if t}
    return utility_rule.fit_recall_threshold(by_id, ids, positives, target, floor=None)


def cut_for_cost(scores: np.ndarray, truth: np.ndarray, max_share: float) -> float:
    """The lowest cut at which at most ``max_share`` of the negatives are at or above it (ties never split)."""
    neg = scores[~truth]
    allowed = int(np.floor(max_share * len(neg) + 1e-9))
    best = float(np.nextafter(neg.max(), np.inf)) if len(neg) else float('inf')
    for v in sorted(set(neg.tolist()), reverse=True):
        if int((neg >= v).sum()) > allowed:
            break
        best = float(v)
    return best


# ------------------------------------------------------------------ the probe and the phrase arm


@dataclass(frozen=True)
class Probe:
    coef: np.ndarray
    intercept: float
    c: float
    oof: np.ndarray
    """Out-of-fold decision values of the tune half (the cut is read off these, never off fitted scores)."""

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x @ self.coef + self.intercept, dtype=np.float64)


def fit_probe(x: np.ndarray, y: np.ndarray, seed: int = SEED) -> Probe:
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    chosen = LogisticRegressionCV(
        Cs=list(C_GRID), l1_ratios=(0.0,), cv=folds, scoring='neg_log_loss',
        class_weight='balanced', max_iter=2000, use_legacy_attributes=False,
    ).fit(x, y)  # fmt: skip
    c = float(chosen.C_)
    spec = {'C': c, 'class_weight': 'balanced', 'max_iter': 2000}
    final = LogisticRegression(**spec).fit(x, y)
    oof = cross_val_predict(LogisticRegression(**spec), x, y, cv=folds, method='decision_function')
    return Probe(final.coef_[0].astype(np.float64), float(final.intercept_[0]), c, np.asarray(oof))


def phrase_scores(image_vectors: np.ndarray, phrase_vectors: np.ndarray) -> np.ndarray:
    """The meaning's score of a photo: the best cosine of its phrases (both sides unit length)."""
    return np.asarray((image_vectors @ phrase_vectors.T).max(axis=1), dtype=np.float64)


# ------------------------------------------------------------------ metrics


def rate(k: int, n: int) -> dict[str, Any]:
    low, high = wilson(k, n)
    return {'k': int(k), 'n': int(n), 'rate': k / n if n else None, 'low95': low, 'high95': high}


def arm_block(
    scores: np.ndarray,
    truth: np.ndarray,
    cut: float | None,
    subkind: np.ndarray | None = None,
    hard: np.ndarray | None = None,
) -> dict[str, Any]:
    """Recall and the share of ordinary photos kept out at ``cut``, Wilson 95%, recall per screenshot kind.

    ``hard`` marks the hard negatives (photos with the object somewhere in them); their keep-out is reported
    on its own as well as inside ``false_keep_out``.
    """
    if cut is None:
        return {'cut': None}
    hit = scores >= cut
    block: dict[str, Any] = {
        'cut': float(cut),
        'recall': rate(int((hit & truth).sum()), int(truth.sum())),
        'false_keep_out': rate(int((hit & ~truth).sum()), int((~truth).sum())),
    }
    if hard is not None and hard.any():
        block['hard_negative_keep_out'] = rate(int((hit & hard).sum()), int(hard.sum()))
    if subkind is not None:
        labels = np.where(subkind[truth] == '', 'unlabelled', subkind[truth])
        block['recall_by_kind'] = {
            k: rate(int(hit[truth][labels == k].sum()), int((labels == k).sum()))
            for k in sorted(set(labels.tolist()))
        }
    return block


def bar(block: Mapping[str, Any], phrase_block: Mapping[str, Any] | None) -> dict[str, bool]:
    """The registered bar on point estimates (intervals are reported beside, never used to pass)."""
    if 'recall' not in block:
        return dict.fromkeys(_BAR_KEYS, False)
    clauses = {
        'recall_at_least_0.95': block['recall']['rate'] >= RECALL_TARGET,
        'false_keep_out_at_most_1pct': block['false_keep_out']['rate'] <= MAX_FALSE_KEEP_OUT,
        'recall_above_phrases': phrase_block is not None
        and 'recall' in phrase_block
        and block['recall']['rate'] > phrase_block['recall']['rate'],
    }
    return {**clauses, 'passes': all(clauses.values())}


_BAR_KEYS = (
    'recall_at_least_0.95',
    'false_keep_out_at_most_1pct',
    'recall_above_phrases',
    'passes',
)


def paired_difference(a_hits: np.ndarray, b_hits: np.ndarray, seed: int = SEED) -> dict[str, float]:
    """Mean of ``a - b`` over the same photos with a paired percentile bootstrap (10,000 resamples)."""
    a, b = a_hits.astype(np.float64), b_hits.astype(np.float64)
    delta = float((a - b).mean())
    if np.ptp(a - b) == 0:
        return {'delta': delta, 'low95': delta, 'high95': delta}
    res = bootstrap(
        (a, b), lambda x, y, axis: np.mean(x - y, axis=axis), paired=True, vectorized=True,
        n_resamples=RESAMPLES, method='percentile', rng=seed,
    )  # fmt: skip
    ci = res.confidence_interval
    return {'delta': delta, 'low95': float(ci.low), 'high95': float(ci.high)}


# ------------------------------------------------------------------ one kind, one encoder


@dataclass(frozen=True)
class KindResult:
    report: dict[str, Any]
    probe: Probe


def run_kind(
    rows: Sequence[Row],
    kind: str,
    vectors: Mapping[str, np.ndarray],
    phrases: Mapping[str, np.ndarray],
    *,
    shipped_cut: float | None,
    seed: int = SEED,
    min_positives: int = MIN_POSITIVES,
    phrase_cut: float | None = None,
) -> KindResult:
    """Fit on the tune half, cut on the tune half, score the held-out half; every arm of the note.

    ``phrases`` holds ``shipped`` (the meaning's phrase vectors) and ``added`` (the coverage-fix phrases);
    ``shipped_cut`` is the shipped keep-out of this encoder (``None``: none shipped); ``phrase_cut`` replaces
    the phrase arm's own fitted cut (RQ7's Part P cut).
    """
    by_id = {r.id: r for r in rows}
    tune, held = split_rows(rows, seed)
    check_training_half(by_id, tune)
    require_positives(by_id, tune, kind, min_positives)
    numbers = [i for i in held if by_id[i].restriction == 'numbers_only']
    held_main = [i for i in held if by_id[i].restriction != 'numbers_only']

    def pack(ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.stack([vectors[i] for i in ids]).astype(np.float64)
        y = np.array([kind in by_id[i].positive_for for i in ids], dtype=bool)
        return x, y, np.array([by_id[i].subkind for i in ids])

    xt, yt, _ = pack(tune)
    xh, yh, kh = pack(held_main)
    hh = np.array([by_id[i].role == 'hard_negative' for i in held_main])
    probe = fit_probe(xt, yt, seed)
    shipped = np.asarray(phrases['shipped'], dtype=np.float64)
    plus = np.vstack([shipped, np.asarray(phrases['added'], dtype=np.float64)])

    def arm_scores(name: str, x: np.ndarray, *, tune_half: bool) -> np.ndarray:
        if name == 'probe':
            return probe.oof if tune_half else probe.score(x)
        return phrase_scores(x, plus if name == 'phrases_plus' else shipped)

    cuts: dict[str, float | None] = {}
    for name in ('probe', 'phrases', 'phrases_plus'):
        cuts[name] = cut_for_recall(arm_scores(name, xt, tune_half=True), yt, RECALL_TARGET)
    if phrase_cut is not None:
        cuts['phrases'] = phrase_cut
    cuts['today'] = shipped_cut

    def share(name: str) -> float | None:
        cut = cuts[name]
        return (
            None
            if cut is None
            else float((arm_scores(name, xt, tune_half=True)[~yt] >= cut).mean())
        )

    arms: dict[str, Any] = {}
    held_scores: dict[str, np.ndarray] = {}
    for name in ('today', 'phrases', 'phrases_plus', 'probe'):
        base = 'phrases' if name == 'today' else name
        held_scores[name] = arm_scores(base, xh, tune_half=False)
        tune_scores = arm_scores(base, xt, tune_half=True)
        arms[name] = {
            'tune': arm_block(tune_scores, yt, cuts[name]),
            'held': arm_block(held_scores[name], yh, cuts[name], kh, hh),
        }
    comparisons: dict[str, Any] = {}
    for name in ('probe', 'phrases_plus'):
        limit = share(name)
        if limit is None:
            continue
        matched = cut_for_cost(phrase_scores(xt, shipped), yt, limit)
        block = arm_block(phrase_scores(xh, shipped), yh, matched, hard=hh)
        comparisons[name] = {
            'phrases_at_matched_cost': block,
            'recall_difference_vs_phrases': paired_difference(
                held_scores[name][yh] >= cuts[name], phrase_scores(xh, shipped)[yh] >= matched, seed
            ),
            'bar': bar(arms[name]['held'], block),
        }
    report = {
        'kind': kind,
        'seed': seed,
        'n_tune': len(tune),
        'n_held': len(held_main),
        'held_positives': int(yh.sum()),
        'tune_positives': int(yt.sum()),
        'probe': {'dim': int(probe.coef.shape[0]), 'c': probe.c, 'cut': cuts['probe']},
        'arms': arms,
        'comparisons': comparisons,
        'numbers_only': _numbers_only(numbers, by_id, kind, vectors, probe, shipped, plus, cuts),
    }
    return KindResult(report, probe)


def _numbers_only(
    ids: Sequence[str],
    by_id: Mapping[str, Row],
    kind: str,
    vectors: Mapping[str, np.ndarray],
    probe: Probe,
    shipped: np.ndarray,
    plus: np.ndarray,
    cuts: Mapping[str, float | None],
) -> dict[str, Any]:
    """Recall of each arm on the numbers-only positives (RICO): published as numbers, never trained on."""
    pos = [i for i in ids if kind in by_id[i].positive_for]
    if not pos:
        return {'n': 0}
    x = np.stack([vectors[i] for i in pos]).astype(np.float64)
    scores = {
        'probe': probe.score(x),
        'phrases': phrase_scores(x, shipped),
        'phrases_plus': phrase_scores(x, plus),
    }
    scores['today'] = scores['phrases']
    out: dict[str, Any] = {'n': len(pos)}
    for name, s in scores.items():
        cut = cuts[name]
        out[name] = None if cut is None else rate(int((s >= cut).sum()), len(pos))
    return out


# ------------------------------------------------------------------ vectors (needs the research venv and a GPU)


def vector_path(directory: Path, model_key: str) -> Path:
    return directory / f'vectors_{model_key.replace("@", "_at_")}.npz'


UNION_LABEL = 'union'


def phrase_path(directory: Path, model_key: str, kind: str) -> Path:
    return directory / f'phrases_{kind}_{model_key.replace("@", "_at_")}.npz'


def load_vectors(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path) as f:
        return dict(zip(f['ids'].tolist(), f['vectors'], strict=True))


def extract_vectors(
    rows: Sequence[Row], directory: Path, device: str, batch: int, threads: int
) -> None:
    """Stored vectors first: only the rows a cache file lacks are encoded; both encoders, one file each."""
    from scripts.research.near_dup.encode import encode_paths

    directory.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        out = vector_path(directory, model.key)
        have = load_vectors(out)
        todo = [r for r in rows if r.id not in have]
        if todo:
            new = encode_paths(
                [r.path for r in todo], model.space, batch=batch, threads=threads, device=device
            )
            have.update(zip((r.id for r in todo), new, strict=True))
        ids = sorted(have)
        np.savez(out, ids=np.array(ids), vectors=np.stack([have[i] for i in ids]))
        sys.stdout.write(f'{model.key}: {len(have)} vectors ({len(todo)} new) -> {out}\n')


def encode_phrases(model_key: str, phrases: Sequence[str], device: str) -> np.ndarray:
    """Unit-length text vectors from the tower that pairs with the image tower, via the export scripts' loaders."""
    import os

    import torch

    sys.path.insert(0, str(_REPO_ROOT / 'export'))
    with torch.inference_mode():
        if model_key.startswith('pe_core'):
            from export_pe_text_encoder import load_pe_clip

            clip, tokenizer = load_pe_clip(
                checkpoint_path=Path(os.environ['PE_CHECKPOINT'])
                if 'PE_CHECKPOINT' in os.environ
                else None
            )
            clip = clip.to(device)
            tokens = tokenizer(list(phrases)).to(device)
            out = clip.encode_text(tokens, normalize=True)
        else:
            import open_clip
            from export_mobileclip_text_encoder import load_mobileclip_model

            model: Any = load_mobileclip_model(
                'MobileCLIP2-S2', os.environ['FG_MOBILECLIP_CKPT']
            ).to(device)
            tokens = open_clip.get_tokenizer('MobileCLIP2-S2')(list(phrases)).to(device)
            out = model.encode_text(tokens, normalize=True)
    return np.asarray(out.float().cpu().numpy(), dtype=np.float32)


# ------------------------------------------------------------------ command line


PATH_KEYS = (
    'oi_pin',
    'oi_dir',
    'rico_pin',
    'rico_dir',
    'judged_truth',
    'truth_oi_dir',
    'truth_coco_dir',
    'coco_dir',
)


def default_path(key: str) -> Path:
    """The default of one path argument: the pins sit in the repo; the files and the truth come from the
    environment (``UTILITY_PROBE_DATA``: the folder of the fetched sets, ``UTILITY_PROBE_TRUTH``: the folder of the
    chapter 7 judged truth), so the tree holds no machine path."""
    from scripts.research.fine_grained.data import env_path

    manifests = _REPO_ROOT / 'scripts' / 'datasets' / 'manifests'
    layout = {
        'oi_pin': lambda: manifests / 'utility_kinds_openimages.json',
        'rico_pin': lambda: manifests / 'utility_kinds_rico.json',
        'oi_dir': lambda: env_path('UTILITY_PROBE_DATA') / 'utility_kinds_openimages' / 'images',
        'rico_dir': lambda: env_path('UTILITY_PROBE_DATA') / 'utility_kinds_rico' / 'images',
        'truth_oi_dir': lambda: env_path('UTILITY_PROBE_DATA') / 'utility_photos',
        'truth_coco_dir': lambda: env_path('UTILITY_PROBE_DATA') / 'coco_val2017',
        'coco_dir': lambda: env_path('UTILITY_PROBE_DATA') / 'coco_train2017_100k',
        'judged_truth': lambda: (
            env_path('UTILITY_PROBE_TRUTH') / 'truth_mean_judged_2026-11-27.json'
        ),
    }
    return layout[key]()


def _cmd_rows(args: argparse.Namespace) -> int:
    if args.kind != 'screenshot':
        raise SystemExit(f'{args.kind}: rows for this kind come from its own module (run RQ8)')
    paths = {k: getattr(args, k) or default_path(k) for k in PATH_KEYS}
    rows = assemble_screenshot(
        **paths, verdicts=args.verdicts, coco_n=args.coco_n, seed=args.seed, kinds=args.kinds,
        excluded=args.excluded,
    )  # fmt: skip
    write_rows(args.out, rows)
    counts = count_rows(rows, args.kind, args.seed)
    if args.excluded:
        have = {r.id for r in rows}
        counts['excluded_not_screenshot'] = sum(f'oi:{i}' not in have for i in _load(args.excluded))
    sys.stdout.write(json.dumps(counts, indent=1) + '\n')
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    rows = read_rows(args.rows)
    counts = count_rows(rows, args.kind, args.seed)
    counts['missing_files'] = len(missing_files(rows))
    counts['models'] = [m.key for m in MODELS]
    counts['shipped_thresholds'] = shipped_meaning(KINDS[args.kind].meaning).get('thresholds', {})
    sys.stdout.write(json.dumps(counts, indent=1) + '\n')
    return 0


def _cmd_vectors(args: argparse.Namespace) -> int:
    extract_vectors(read_rows(args.rows), args.out_dir, args.device, args.batch, args.threads)
    return 0


def union_phrases(meanings: Sequence[str], path: Path = DEFAULT_MEANINGS) -> list[str]:
    """The shipped phrases of every named meaning, in order, each phrase once."""
    return list(dict.fromkeys(p for m in meanings for p in shipped_meaning(m, path)['phrases']))


def _cmd_union_phrases(args: argparse.Namespace) -> int:
    """RQ9's input: one ``shipped`` array holding the phrases of all the named meanings, per encoder."""
    phrases = union_phrases([m for m in args.meanings.split(',') if m])
    for model in MODELS:
        out = phrase_path(args.out_dir, model.key, UNION_LABEL)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, shipped=encode_phrases(model.key, phrases, args.device))
        sys.stdout.write(f'{model.key}: {len(phrases)} phrases of {args.meanings} -> {out}\n')
    return 0


def _cmd_phrases(args: argparse.Namespace) -> int:
    if args.meanings:
        return _cmd_union_phrases(args)
    spec = KINDS[args.kind]
    shipped = list(shipped_meaning(spec.meaning)['phrases'])
    for model in MODELS:
        vec = encode_phrases(model.key, shipped + list(spec.added_phrases), args.device)
        out = phrase_path(args.out_dir, model.key, args.kind)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, shipped=vec[: len(shipped)], added=vec[len(shipped) :])
        sys.stdout.write(
            f'{model.key}: {len(shipped)} shipped + {len(spec.added_phrases)} added -> {out}\n'
        )
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    rows = read_rows(args.rows)
    spec = KINDS[args.kind]
    thresholds = shipped_meaning(spec.meaning).get('thresholds', {})
    overrides = dict(item.split('=') for item in args.phrase_cut or [])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {'schema': 'utility-probe-report/1', 'kind': args.kind, 'models': {}}
    for model in MODELS:
        vectors = load_vectors(vector_path(args.vectors_dir, model.key))
        with np.load(phrase_path(args.vectors_dir, model.key, args.kind)) as f:
            phrases = {'shipped': f['shipped'], 'added': f['added']}
        usable = [r for r in rows if r.id in vectors]
        result = run_kind(
            usable, args.kind, vectors, phrases,
            shipped_cut=thresholds.get(model.key, {}).get('keep_out'),
            seed=args.seed,
            min_positives=args.min_positives,
            phrase_cut=float(overrides[model.key]) if model.key in overrides else None,
        )  # fmt: skip
        report['models'][model.key] = {
            **result.report,
            'rows_without_vectors': len(rows) - len(usable),
        }
        weights = args.out_dir / f'probe_{args.kind}_{model.key.replace("@", "_at_")}.npz'
        np.savez(
            weights, coef=result.probe.coef, intercept=result.probe.intercept, c=result.probe.c
        )
    (args.out_dir / f'report_{args.kind}.json').write_text(json.dumps(report, indent=1))
    sys.stdout.write(f'report -> {args.out_dir / f"report_{args.kind}.json"}\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)

    def common(p: argparse.ArgumentParser, *, rows: bool = True) -> None:
        if rows:
            p.add_argument('--rows', type=Path, required=True)
        p.add_argument('--kind', default='screenshot', help=f'one of {sorted(KINDS)}')
        p.add_argument('--seed', type=int, default=SEED)

    p = sub.add_parser(
        'rows', help='write the screenshot rows file from the pins, truth and verdicts'
    )
    common(p, rows=False)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument(
        '--verdicts', type=Path, help='JSON {open images id: "ordinary"|...} from the judges'
    )
    p.add_argument(
        '--kinds', type=Path, help='JSON {open images id: game|social|desktop|chat|web|phone}'
    )
    p.add_argument(
        '--excluded', type=Path, help='JSON [open images id] the judges settled as not_screenshot'
    )
    p.add_argument('--coco-n', type=int, default=3000)
    for key in PATH_KEYS:
        p.add_argument(f'--{key.replace("_", "-")}', dest=key, type=Path)
    p.set_defaults(func=_cmd_rows)

    p = sub.add_parser('dry-run', help='counts, splits and missing files; no model, no GPU')
    common(p)
    p.set_defaults(func=_cmd_dry_run)

    p = sub.add_parser('vectors', help='image vectors per encoder, cached (GPU)')
    common(p)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--threads', type=int, default=8)
    p.set_defaults(func=_cmd_vectors)

    p = sub.add_parser('phrases', help='phrase vectors per encoder (GPU)')
    common(p, rows=False)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument(
        '--meanings',
        help=f"comma list: write the union of these shipped meanings' phrases as 'shipped' "
        f"(phrases_{UNION_LABEL}_<model>.npz, RQ9's --phrases) instead of one kind's file",
    )
    p.set_defaults(func=_cmd_phrases)

    p = sub.add_parser('fit', help='fit, cut, score every arm, write the report (CPU)')
    common(p)
    p.add_argument('--vectors-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument(
        '--phrase-cut', action='append', metavar='MODEL_KEY=CUT',
        help="RQ7's Part P cut for the phrase arm of that encoder (otherwise fitted here)",
    )  # fmt: skip
    p.add_argument(
        '--min-positives', type=int, default=MIN_POSITIVES,
        help='stop if the tune half holds fewer trainable positives (the card of each run sets it)',
    )  # fmt: skip
    p.set_defaults(func=_cmd_fit)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
