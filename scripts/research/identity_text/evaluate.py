"""Score the predictions of ``read_plates.py`` into one aggregate file (numbers and identifiers only).

    python -I evaluate.py openalpr <run_dir>                    # reads truth_openalpr.jsonl, preds_openalpr_*.jsonl
    python -I evaluate.py setp <run_dir> --reference <run_dir>/reference.jsonl \\
        --public-check <run_dir>/public_check.jsonl --cuts <openalpr_run_dir>/aggregates_openalpr.json

``openalpr`` writes ``aggregates_openalpr.json``: per reader the accuracy (overall, by region, by half), the
confident tier on the test half with the cut fitted on the dev half, and each dedicated reader against
today's reader (paired). ``setp`` writes ``aggregates_setp.json`` from the detector's boxes, the readers'
predictions and the two-model reference: detector counts, the truth-free block, the reference check
(rule 1 of the set P amendment) and, when the reference is used, the paired readers, the tier (part reader
only, the cut carried over from the public dev half) and the vote (part vote only; "not measured" below 30
groups); then the same for boxes at confidence 0.5 or more.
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

from scripts.research.identity_text import score, setp_inputs
from src.domain.region_text import VoteReading, best_single_frame, confidence_weighted_vote


TARGET_PRECISION = 0.99
COVERAGE_BAR = 0.30
READER_BAR_POINTS = 0.02
TODAYS = 'todays'
CURVE_POINTS = 25


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _count_rate(k: int, n: int) -> dict[str, float | int]:
    lo, hi = score.wilson(k, n) if n else (float('nan'), float('nan'))
    return {'n': n, 'k': k, 'rate': k / n if n else float('nan'), 'lo': lo, 'hi': hi}


def _rate(flags: list[bool]) -> dict[str, float | int]:
    return _count_rate(sum(flags), len(flags))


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


def _dev_cut(dev: list[dict[str, Any]], truth: dict[str, str]) -> float | None:
    """The tier cut fitted on the dev half; none for a reader whose confidence is a VLM token probability
    (``token_min``): it is not comparable with the others and no tier is fitted on it."""
    if dev[0]['conf_kind'] == 'token_min':
        return None
    return score.fit_cut(
        [
            (r['conf_min'], score.exact(r['text'], truth[r['id']]))
            for r in dev
            if r['text'] and r['conf_min'] is not None
        ],
        TARGET_PRECISION,
    )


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
        cut = _dev_cut(dev, truth)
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


def _readings(rows: list[dict[str, Any]]) -> list[VoteReading]:
    return [
        VoteReading(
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
        vote_ok.append(float(confidence_weighted_vote(rd).text == text))
        best_ok.append(float(best_single_frame(rd).text == text))
        mean_ok.append(sum(r.text == text for r in rd) / len(rd))
    if not names:
        return {'groups': 0, 'k': k, 'bar_met': False}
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


# ---- set P ------------------------------------------------------------------------------------------

PARTS = ('reader', 'vote')
SENSITIVITY_CONF = 0.5
OPERATING_CONF = 0.25
CONF_BANDS = (('under_0_5', 0.0, 0.5), ('0_5_to_0_9', 0.5, 0.9), ('0_9_to_0_99', 0.9, 0.99))
HEIGHT_BANDS = (('under_16', 0, 16), ('16_to_31', 16, 32), ('32_up', 32, 10**9))
BOX_CONF_BANDS = (('0_25_to_0_5', 0.0, 0.5), ('0_5_to_0_75', 0.5, 0.75), ('0_75_up', 0.75, 2.0))
DEDICATED = ('cct-s-v2-global-model', 'cct-xs-v2-global-model')


def _band_counts(
    values: list[float], bands: tuple[tuple[str, float, float], ...]
) -> dict[str, int]:
    return {name: sum(1 for v in values if lo <= v < hi) for name, lo, hi in bands}


def _detector_block(
    inputs: list[dict[str, Any]], boxes: list[dict[str, Any]], min_conf: float
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part in PARTS:
        photos = [i['photo'] for i in inputs if i['part'] == part]
        kept = [b for b in boxes if b['part'] == part and b['conf'] >= min_conf]
        per_photo = [sum(1 for b in kept if b['photo'] == p) for p in photos]
        out[part] = {
            'photos': len(photos),
            'photos_with_boxes': sum(1 for n in per_photo if n),
            'boxes': len(kept),
            'boxes_per_photo_mean': len(kept) / len(photos) if photos else float('nan'),
            'boxes_per_photo': {
                'zero': per_photo.count(0),
                'one': per_photo.count(1),
                'two': per_photo.count(2),
                'three_up': sum(1 for n in per_photo if n >= 3),
            },
            'conf_bands': _band_counts([b['conf'] for b in kept], BOX_CONF_BANDS),
            'height_bands': _band_counts([float(b['crop_h']) for b in kept], HEIGHT_BANDS),
        }
    return out


def _truth_free(
    refs: list[str],
    by_reader: dict[str, dict[str, dict[str, Any]]],
    cuts: dict[str, Any],
    part: str,
    boxes_by_ref: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    texts = {n: [rows[r]['text'] for r in refs] for n, rows in by_reader.items()}
    block: dict[str, Any] = {'n_boxes': len(refs), 'readers': {}, 'pairwise_agreement': {}}
    for name, rows in by_reader.items():
        confs = [
            rows[r]['conf_min'] for r in refs if rows[r]['text'] and rows[r]['conf_min'] is not None
        ]
        read = {
            'reading_rate': _rate([bool(t) for t in texts[name]]),
            'conf_bands': {
                **_band_counts(confs, CONF_BANDS),
                '0_99_up': sum(1 for c in confs if c >= 0.99),
                'no_reading': sum(1 for t in texts[name] if not t),
            },
        }
        cut = cuts.get(name, {}).get('tier_test', {}).get('cut')
        if part == 'reader' and cut is not None and rows[refs[0]]['conf_kind'] != 'token_min':
            tiers = [score.assign_tier(rows[r]['text'], rows[r]['conf_min'], cut) for r in refs]
            read['tier_coverage_at_dev_cut'] = tiers.count(score.TIER_CONFIDENT) / len(refs)
        if part == 'vote':
            read['burst_consistency'] = score.burst_consistency(
                _burst_frames(refs, rows, boxes_by_ref)
            )
        block['readers'][name] = read
    names = sorted(by_reader)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            block['pairwise_agreement'][f'{a}__{b}'] = _count_rate(
                score.agreement_count(texts[a], texts[b]), len(refs)
            )
    trio = [n for n in (TODAYS, *DEDICATED) if n in by_reader]
    if len(trio) == 3:
        block['all_three_agree'] = _count_rate(
            score.all_agree_count([texts[n] for n in trio]), len(refs)
        )
    return block


def _burst_frames(
    refs: list[str], rows: dict[str, dict[str, Any]], boxes_by_ref: dict[str, dict[str, Any]]
) -> list[list[str]]:
    """Per burst, the readings of the photos that hold exactly one box (the frames of one vehicle)."""
    per_photo: dict[tuple[str, str], list[str]] = {}
    for r in refs:
        b = boxes_by_ref[r]
        per_photo.setdefault((b['burst'], b['photo']), []).append(r)
    windows: dict[str, list[str]] = {}
    for (burst, _), members in sorted(per_photo.items()):
        if len(members) == 1:
            windows.setdefault(burst, []).append(rows[members[0]]['text'])
    return list(windows.values())


def _part_block(
    part: str,
    refs: list[str],
    by_reader: dict[str, dict[str, dict[str, Any]]],
    boxes_by_ref: dict[str, dict[str, Any]],
    reference: dict[str, str],
    use_reference: bool,
    cuts: dict[str, Any],
) -> dict[str, Any]:
    block: dict[str, Any] = {
        'truth_free': _truth_free(refs, by_reader, cuts, part, boxes_by_ref)
        if refs and by_reader
        else {}
    }
    if not use_reference:
        block['truth'] = 'not_shown_on_set_p'
        return block
    agreed = [r for r in refs if r in reference]
    block['truth'] = 'two_model_reference'
    block['n_agreed'] = len(agreed)
    if not agreed:
        return block
    block['readers'] = {
        n: {
            'all': _accuracy([rows[r] for r in agreed], reference),
            'evidence_only': n not in DEDICATED and n != TODAYS,
        }
        for n, rows in by_reader.items()
    }
    if TODAYS in by_reader:
        base = [by_reader[TODAYS][r] for r in agreed]
        block['vs_todays'] = {
            n: _compare([rows[r] for r in agreed], base, reference)
            for n, rows in by_reader.items()
            if n != TODAYS
        }
    if part == 'reader':
        block['tier'] = {}
        for n, rows in by_reader.items():
            cut = cuts.get(n, {}).get('tier_test', {}).get('cut')
            if cut is None or rows[agreed[0]]['conf_kind'] == 'token_min':
                continue
            tier = _tier_block([rows[r] | {'id': r} for r in agreed], reference, cut)
            tier['status'] = score.tier_status(len(agreed), tier['bar_met'])
            block['tier'][n] = tier
    else:
        groups = score.same_plate_groups({r: reference[r] for r in agreed})
        by_text: dict[str, list[str]] = {}
        for r in agreed:
            by_text.setdefault(reference[r], []).append(r)
        groups = {t: rs for t, rs in by_text.items() if t in groups}
        measured = score.vote_measurable(len(groups))
        block['groups_of_3_or_more'] = len(groups)
        block['vote_measured'] = measured
        if measured:
            block['vote'] = {
                n: [_vote_block(groups, rows, k) for k in (None, 5, 3)]
                for n, rows in by_reader.items()
            }
    return block


def _setp_view(
    inputs: list[dict[str, Any]],
    boxes: list[dict[str, Any]],
    preds: dict[str, list[dict[str, Any]]],
    reference: dict[str, str],
    use_reference: bool,
    cuts: dict[str, Any],
    min_conf: float,
) -> dict[str, Any]:
    kept = [b for b in boxes if b['conf'] >= min_conf]
    boxes_by_ref = {b['ref']: b for b in kept}
    by_reader = {n: {r['id']: r for r in rows} for n, rows in sorted(preds.items())}
    parts = {}
    for part in PARTS:
        refs = sorted(b['ref'] for b in kept if b['part'] == part)
        parts[part] = _part_block(
            part, refs, by_reader, boxes_by_ref, reference, use_reference, cuts
        )
    return {'detector': _detector_block(inputs, boxes, min_conf), 'parts': parts}


def setp_aggregates(
    inputs: list[dict[str, Any]],
    boxes: list[dict[str, Any]],
    preds: dict[str, list[dict[str, Any]]],
    reference: dict[str, str],
    public: dict[str, int],
    cuts: dict[str, Any],
) -> dict[str, Any]:
    """The set P aggregate: detector counts, the truth-free block, the reference check (rule 1) and, only
    when the reference is used, the paired readers, the tier (part reader only) and the vote (part vote
    only); the same again for boxes at confidence 0.5 or more (a sensitivity row, never a decision)."""
    check = score.reference_check(public['n_public'], public['n_kept'], public['n_exact'])
    use = bool(check['used'])
    agg = _setp_view(inputs, boxes, preds, reference, use, cuts, OPERATING_CONF)
    agg['reference_check'] = check
    agg['sensitivity_conf_0_5'] = _setp_view(
        inputs, boxes, preds, reference, use, cuts, SENSITIVITY_CONF
    )
    return agg


def run_setp(
    run_dir: Path, reference_file: Path, public_file: Path, truth_file: Path, cuts_file: Path | None
) -> None:
    reference = {r['ref']: r['text'] for r in _load(reference_file)}
    human = {r['id']: r['truth'] for r in _load(truth_file)}
    public = setp_inputs.public_check_counts(
        {('pub', r['id']): r for r in _load(public_file)}, human
    )
    cuts = json.loads(cuts_file.read_text())['readers'] if cuts_file else {}
    agg = setp_aggregates(
        _load(run_dir / 'inputs.private.jsonl'),
        _load(run_dir / 'boxes.jsonl'),
        _preds(run_dir, 'setp'),
        reference,
        public,
        cuts,
    )
    score.write_aggregates(run_dir / 'aggregates_setp.json', agg)
    print(json.dumps({'reference_check': agg['reference_check']}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('mode', choices=['openalpr', 'setp'])
    ap.add_argument('run_dir')
    ap.add_argument(
        '--cuts',
        default=None,
        help='setp: aggregates_openalpr.json holding the cuts fitted on the dev half '
        '(its folder also holds truth_openalpr.jsonl, the human texts of the public check)',
    )
    ap.add_argument('--reference', default=None, help='setp: reference.jsonl (agreed boxes)')
    ap.add_argument('--public-check', default=None, help='setp: public_check.jsonl')
    args = ap.parse_args(argv)
    if args.mode == 'openalpr':
        run_openalpr(Path(args.run_dir))
    else:
        if not (args.cuts and args.reference and args.public_check):
            ap.error('setp needs --cuts, --reference and --public-check')
        cuts = Path(args.cuts)
        run_setp(
            Path(args.run_dir),
            Path(args.reference),
            Path(args.public_check),
            cuts.parent / 'truth_openalpr.jsonl',
            cuts,
        )


if __name__ == '__main__':
    main()
