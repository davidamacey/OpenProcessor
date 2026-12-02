"""Run RQ4: text-to-image recall at 1, 5 and 10 per language, encoder and arm, with intervals, and the bar.

The note is ``docs/research/multilingual_search_eval.md``. Reads the files ``vectors.py``, ``translate.py`` and
``distil.py`` wrote under one output folder and writes ``scores.json`` and ``tables.md`` beside them.

    score.py run --out-dir O --languages es,fr,de,pt,zh [--references siglip2,metaclip2]

Folder layout (``vectors.qvec_path``): ``qvec/<arm>/<encoder>/<lang>.npz``. Arms: ``today`` (English, today's tower),
``A_madlad`` and ``A_vlm`` (translated to English, today's tower), ``B`` (the distilled student, English and the
languages), ``C_<name>`` (a reference encoder, with its own photo vectors under ``ref/``).

Statistics, as ``chapters/3_lanes/RULES.md`` section 5: a rate has its sample size and a Wilson 95 percent interval
(``scripts/bench/_eval_stats.wilson``); a difference or ratio to English is a paired percentile bootstrap, 10,000
resamples, over the same photos (https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import bootstrap


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_stats import wilson
from scripts.research.multilingual import vectors


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SEED = 4
RESAMPLES = 10_000
KS = (1, 5, 10)
ENGLISH_TOLERANCE = 0.02
LANGUAGE_RATIO = 0.80
STUDENT_ENGLISH_STOP = 0.05
ARMS_A = ('A_madlad', 'A_vlm')


# ------------------------------------------------------------------ recall


def ranks_from_similarities(sims: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per query the number of photos scoring strictly higher than its photo: rank 0 is a hit at 1."""
    true_sim = sims[np.arange(len(truth)), truth][:, None]
    return np.asarray((sims > true_sim).sum(axis=1), dtype=np.int64)


def ranks(
    queries: np.ndarray, gallery: np.ndarray, truth: np.ndarray, chunk: int = 1024
) -> np.ndarray:
    """``ranks_from_similarities`` of ``queries @ gallery.T``, a block of queries at a time."""
    parts = [
        ranks_from_similarities(queries[i : i + chunk] @ gallery.T, truth[i : i + chunk])
        for i in range(0, len(queries), chunk)
    ]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def recall_at(r: np.ndarray, k: int) -> float:
    return float((r < k).mean()) if len(r) else 0.0


def recall_block(r: np.ndarray, ks: Sequence[int] = KS) -> dict[str, Any]:
    """Recall at each k with its count and Wilson 95 percent interval."""
    n = len(r)
    block: dict[str, Any] = {'n': n}
    for k in ks:
        hits = int((r < k).sum())
        low, high = wilson(hits, n)
        block[f'recall_at_{k}'] = {
            'k': hits,
            'n': n,
            'rate': hits / n if n else 0.0,
            'wilson95': [low, high],
        }
    return block


# ------------------------------------------------------------------ the paired bootstrap


def paired_per_photo(
    a_ids: Sequence[str], a_hits: np.ndarray, b_ids: Sequence[str], b_hits: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Hit rate per photo of two systems, on the photos both have, in photo order (a photo's captions averaged)."""

    def per_photo(ids: Sequence[str], hits: np.ndarray) -> dict[str, float]:
        sums: dict[str, list[float]] = {}
        for i, h in zip(ids, hits, strict=True):
            sums.setdefault(i, []).append(float(h))
        return {i: sum(v) / len(v) for i, v in sums.items()}

    a, b = per_photo(a_ids, a_hits), per_photo(b_ids, b_hits)
    common = sorted(a.keys() & b.keys())
    return np.array([a[i] for i in common]), np.array([b[i] for i in common])


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, statistic: str, resamples: int = RESAMPLES, seed: int = SEED
) -> dict[str, float]:
    """Point estimate and percentile 95 percent interval of ``mean(a) - mean(b)`` or ``mean(a) / mean(b)``, paired."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    if statistic == 'difference':
        point = float(a.mean() - b.mean())

        def stat(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
            return np.mean(x, axis=axis) - np.mean(y, axis=axis)
    elif statistic == 'ratio':
        if b.mean() == 0:
            return {'point': float('nan'), 'low95': float('nan'), 'high95': float('nan')}
        point = float(a.mean() / b.mean())

        def stat(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
            return np.mean(x, axis=axis) / np.mean(y, axis=axis)
    else:
        raise ValueError(f'statistic is difference or ratio, not {statistic!r}')
    if np.array_equal(a, b):
        return {'point': point, 'low95': point, 'high95': point}
    res = bootstrap(
        (a, b), stat, paired=True, vectorized=True, n_resamples=resamples,
        method='percentile', rng=seed,
    )  # fmt: skip
    ci = res.confidence_interval
    return {'point': point, 'low95': float(ci.low), 'high95': float(ci.high)}


# ------------------------------------------------------------------ the bar


def evaluate_bar(
    today_english: float, english_route: float, ratios: Mapping[str, float]
) -> dict[str, Any]:
    """English recall at 10 within 0.02 of today's tower (absolute) and each language at least 0.80 of English."""
    english_ok = abs(english_route - today_english) <= ENGLISH_TOLERANCE + 1e-12
    languages = {lang: bool(ratio >= LANGUAGE_RATIO) for lang, ratio in ratios.items()}
    return {
        'english_ok': english_ok,
        'languages': languages,
        'passes': bool(english_ok and languages and all(languages.values())),
    }


def choose_arm(passes: Mapping[str, bool]) -> str | None:
    """Arm B when it passes (no model call in a search), else arm A when it passes, else none; C is never adopted."""
    for arm in ('B', 'A'):
        if passes.get(arm):
            return arm
    return None


def student_stop(today_english: float, student_english: float) -> bool:
    """The card's stop: a student's English recall at 10 more than 0.05 below today's tower."""
    return today_english - student_english > STUDENT_ENGLISH_STOP


# ------------------------------------------------------------------ one system


def load_gallery(out_dir: Path, model_key: str) -> tuple[list[str], np.ndarray]:
    from scripts.research.utility_probe import fit

    have = fit.load_vectors(fit.vector_path(out_dir, model_key))
    ids = sorted(have)
    return ids, np.stack([have[i] for i in ids])


def load_reference_gallery(out_dir: Path, name: str) -> tuple[list[str], np.ndarray]:
    with np.load(out_dir / 'ref' / f'{name}_images.npz') as f:
        return f['ids'].tolist(), f['vectors']


def system_hits(
    gallery_ids: Sequence[str], gallery: np.ndarray, qpath: Path
) -> tuple[list[str], np.ndarray]:
    """Photo id per query and the rank of its photo."""
    _, image_ids, q = vectors.read_qvec(qpath)
    index = {i: n for n, i in enumerate(gallery_ids)}
    unknown = [i for i in image_ids if i not in index]
    if unknown:
        raise ValueError(
            f'{len(unknown)} queries name a photo outside the gallery, e.g. {unknown[0]}'
        )
    truth = np.array([index[i] for i in image_ids])
    return image_ids, ranks(q, gallery, truth)


def versus_english(
    image_ids: Sequence[str], r: np.ndarray, english: tuple[Sequence[str], np.ndarray]
) -> dict[str, Any]:
    """Recall at 10 against the English baseline: difference and ratio, paired over the same photos."""
    lang_hits, en_hits = paired_per_photo(
        image_ids, (r < 10).astype(float), english[0], (english[1] < 10).astype(float)
    )
    return {
        'photos': len(lang_hits),
        'difference_at_10': paired_bootstrap(lang_hits, en_hits, 'difference'),
        'ratio_at_10': paired_bootstrap(lang_hits, en_hits, 'ratio'),
    }


def score_arm(
    gallery_ids: Sequence[str],
    gallery: np.ndarray,
    out_dir: Path,
    arm: str,
    encoder_dir: str,
    languages: Sequence[str],
    english: tuple[Sequence[str], np.ndarray],
) -> dict[str, Any]:
    """Every language of one arm that has vectors; a language without a file is listed, not scored."""
    out: dict[str, Any] = {'languages': {}, 'not_run': []}
    for lang in languages:
        path = vectors.qvec_path(out_dir, arm, encoder_dir, lang)
        if not path.is_file():
            out['not_run'].append(lang)
            continue
        ids, r = system_hits(gallery_ids, gallery, path)
        block = recall_block(r)
        block.update(versus_english(ids, r, english))
        out['languages'][lang] = block
    return out


def bar_for(
    arm_scores: dict[str, Any], today_english: float, student_english: float | None
) -> dict[str, Any]:
    ratios = {
        lang: block['ratio_at_10']['point'] for lang, block in arm_scores['languages'].items()
    }
    complete = not arm_scores['not_run'] and bool(ratios)
    kept = evaluate_bar(today_english, today_english, ratios)
    out: dict[str, Any] = {
        'complete': complete,
        'english_kept': {**kept, 'passes': complete and kept['passes']},
    }
    if student_english is not None:
        via = evaluate_bar(today_english, student_english, ratios)
        out['english_via_student'] = {**via, 'passes': complete and via['passes']}
        out['stop'] = student_stop(today_english, student_english)
    return out


def timing_summary(out_dir: Path) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for path in (
        sorted((out_dir / 'translations').glob('timing_*.json'))
        if (out_dir / 'translations').is_dir()
        else []
    ):
        found[path.stem.removeprefix('timing_')] = json.loads(path.read_text())
    student = out_dir / 'students'
    for path in sorted(student.glob('*/student_info.json')) if student.is_dir() else []:
        found[f'student_{path.parent.name}'] = json.loads(path.read_text())
    return found


def run(out_dir: Path, languages: Sequence[str], references: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        'languages': list(languages),
        'seed': SEED,
        'encoders': {},
        'references': {},
    }
    for key in vectors.PRODUCT_KEYS:
        gallery_ids, gallery = load_gallery(out_dir, key)
        today_path = vectors.qvec_path(out_dir, 'today', key, vectors.ENGLISH)
        en_ids, en_r = system_hits(gallery_ids, gallery, today_path)
        today_block = recall_block(en_r)
        today_10 = today_block['recall_at_10']['rate']
        english = (en_ids, en_r)
        enc: dict[str, Any] = {
            'gallery': len(gallery_ids),
            'today_english': today_block,
            'arms': {},
        }
        for arm in (*ARMS_A, 'B'):
            scored = score_arm(gallery_ids, gallery, out_dir, arm, key, languages, english)
            student_en = None
            if arm == 'B':
                p = vectors.qvec_path(out_dir, 'B', key, vectors.ENGLISH)
                if p.is_file():
                    ids_b, r_b = system_hits(gallery_ids, gallery, p)
                    student_block = recall_block(r_b)
                    student_block.update(versus_english(ids_b, r_b, english))
                    scored['student_english'] = student_block
                    student_en = student_block['recall_at_10']['rate']
            scored['bar'] = bar_for(scored, today_10, student_en)
            enc['arms'][arm] = scored
        a_pass = any(enc['arms'][a]['bar']['english_kept']['passes'] for a in ARMS_A)
        b_bar = enc['arms']['B']['bar']
        b_pass = bool(
            b_bar['english_kept']['passes'] or b_bar.get('english_via_student', {}).get('passes')
        )
        enc['chosen_arm'] = choose_arm({'A': a_pass, 'B': b_pass})
        result['encoders'][key] = enc
    for name in references:
        ids, gallery = load_reference_gallery(out_dir, name)
        ref_languages = sorted(
            p.stem for p in (out_dir / 'qvec' / f'C_{name}' / name).glob('*.npz')
        )
        en_path = vectors.qvec_path(out_dir, f'C_{name}', name, vectors.ENGLISH)
        en_ids, en_r = system_hits(ids, gallery, en_path)
        scored = score_arm(
            ids,
            gallery,
            out_dir,
            f'C_{name}',
            name,
            [x for x in ref_languages if x != vectors.ENGLISH],
            (en_ids, en_r),
        )
        scored['english'] = recall_block(en_r)
        scored['numbers_only'] = vectors.REFERENCES[name].numbers_only
        result['references'][name] = scored
    result['timing'] = timing_summary(out_dir)
    return result


# ------------------------------------------------------------------ the note's tables


def _cell(block: Mapping[str, Any], k: int) -> str:
    c = block[f'recall_at_{k}']
    return f'{c["rate"]:.3f} ({c["wilson95"][0]:.3f}-{c["wilson95"][1]:.3f})'


def _ratio(block: Mapping[str, Any]) -> str:
    r = block['ratio_at_10']
    return f'{r["point"]:.3f} ({r["low95"]:.3f}-{r["high95"]:.3f})'


def render_tables(result: Mapping[str, Any]) -> str:
    lines: list[str] = []
    header = '| arm | language | queries | R@1 | R@5 | R@10 | R@10 / English (95% bootstrap) |\n|---|---|---:|---|---|---|---|'
    for key, enc in result['encoders'].items():
        lines += [
            f'### {key}',
            '',
            f"Gallery {enc['gallery']} photos. Today's English: R@10 {_cell(enc['today_english'], 10)}.",
            '',
            header,
        ]
        for arm, scored in enc['arms'].items():
            for lang, block in scored['languages'].items():
                lines.append(
                    f'| {arm} | {lang} | {block["n"]} | {_cell(block, 1)} | {_cell(block, 5)} | {_cell(block, 10)} | {_ratio(block)} |'
                )
            if 'student_english' in scored:
                b = scored['student_english']
                lines.append(
                    f'| {arm} | en (student) | {b["n"]} | {_cell(b, 1)} | {_cell(b, 5)} | {_cell(b, 10)} | {_ratio(b)} |'
                )
            if scored['not_run']:
                lines.append(f'| {arm} | not run: {", ".join(scored["not_run"])} | | | | | |')
        lines += ['', f'Chosen arm: {enc["chosen_arm"]}.', '']
    for name, scored in result['references'].items():
        note = ' (numbers only)' if scored['numbers_only'] else ''
        lines += [f'### Arm C, {name}{note}', '', header]
        for lang, block in scored['languages'].items():
            lines.append(
                f'| C_{name} | {lang} | {block["n"]} | {_cell(block, 1)} | {_cell(block, 5)} | {_cell(block, 10)} | {_ratio(block)} |'
            )
        lines.append('')
    return '\n'.join(lines) + '\n'


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run', help='score everything under --out-dir')
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--languages', default=','.join(vectors.DEFAULT_LANGUAGES))
    p.add_argument(
        '--references', default='', help='comma list of reference names with vectors, e.g. siglip2'
    )
    args = ap.parse_args(argv)
    out_dir = args.out_dir or vectors.env_path('MULTILINGUAL_OUT')
    languages = [c for c in args.languages.split(',') if c]
    refs = [c for c in args.references.split(',') if c]
    result = run(out_dir, languages, refs)
    (out_dir / 'scores.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (out_dir / 'tables.md').write_text(render_tables(result))
    sys.stdout.write(f'wrote {out_dir / "scores.json"} and tables.md\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
