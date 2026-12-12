"""Tracker comparison scorer (plan docs/design/v080_rust/14_tracker_reid_plan.md, sections 7.2 to 7.5).

Research script, ships no product code. It reads the registration (``tracker_arms.json``), the converted truth sets of
``mot_sets.py`` and one directory of MOTChallenge hypothesis files per arm (the replay binary's, a device dump's, or
an external tracker's), and prints per-sequence scores, paired bootstrap differences against the baseline arm, the
adoption verdict of section 7.5 and the cost table.

Methods and tools (versions pinned in ``requirements-test.txt``):

* HOTA (DetA, AssA, LocA; Luiten et al., IJCV 2021, https://arxiv.org/abs/2009.07736), CLEAR MOT (Bernardin and
  Stiefelhagen 2008) and the identity measures (Ristani et al. 2016, https://arxiv.org/abs/1609.01775) come from
  TrackEval 1.3.0 (https://github.com/JonathonLuiten/TrackEval, MIT; the PyPI release is the maintained fork
  https://github.com/kovalp/TrackEval), ``MotChallenge2DBox`` with ``SEQ_INFO``, one run per arm and class group.
* Ignore regions: a hypothesis box with at least half its area inside an ignore region of its frame is dropped
  before scoring (neither a false positive nor a hit), as UA-DETRAC's protocol treats them.
* Paired bootstrap over sequences: 10,000 resamples, seed 14, 95 percent interval of (arm minus baseline), as RV6.

An arm marked ``external`` is another tracker's dump; its figures are private. Output for a registration that holds
an external arm may only go to a path git ignores or that lies outside the repository.
"""

from __future__ import annotations

import argparse
import json
import subprocess  # nosec B404  runs git check-ignore with a fixed argv
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from scripts.research.video import mot_sets as ms


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BOOTSTRAP_RESAMPLES: Final = 10_000
BOOTSTRAP_SEED: Final = 14
CONFIDENCE: Final = 0.95
IGNORE_OVERLAP: Final = 0.5
WHERES: Final = frozenset({'device', 'host', 'external'})
# measure -> (TrackEval metric family, key, higher is better)
MEASURES: Final[dict[str, tuple[str, str, bool]]] = {
    'HOTA': ('HOTA', 'HOTA', True),
    'DetA': ('HOTA', 'DetA', True),
    'AssA': ('HOTA', 'AssA', True),
    'LocA': ('HOTA', 'LocA', True),
    'MOTA': ('CLEAR', 'MOTA', True),
    'IDSW': ('CLEAR', 'IDSW', False),
    'Frag': ('CLEAR', 'Frag', False),
    'IDF1': ('Identity', 'IDF1', True),
    'IDP': ('Identity', 'IDP', True),
    'IDR': ('Identity', 'IDR', True),
}
# a twin chosen at scoring time from the arm's own run (the arm with E1, with the box rule, or the best search encoder)
TWIN_RULES: Final = frozenset({'same_mode_with_E1', 'same_mode_box_rule', 'best_search_encoder'})
_IDENTITY: Final = frozenset({'IDF1', 'AssA', 'IDP', 'IDR', 'IDSW'})


@dataclass(frozen=True, slots=True)
class Arm:
    id: str
    where: str
    profile: str
    reid: dict[str, str]
    twin: str = ''
    twin_exempt: str = ''
    private: bool = False


@dataclass(frozen=True, slots=True)
class Registration:
    baseline: str
    arms: tuple[Arm, ...]
    groups: dict[str, frozenset[str]]
    sets: dict[str, dict[str, Any]]
    resamples: int
    seed: int


def load_registration(path: Path) -> Registration:
    """Read and validate the committed registration; any inconsistency is refused."""
    doc = json.loads(path.read_text())
    arms: list[Arm] = []
    for a in doc['arms']:
        where = a['where']
        if where not in WHERES:
            raise ValueError(f'arm {a["id"]}: where must be one of {sorted(WHERES)}, got {where!r}')
        arms.append(
            Arm(
                a['id'],
                where,
                a.get('profile', ''),
                dict(a.get('reid', {})),
                a.get('twin', ''),
                a.get('twin_exempt', ''),
                bool(a.get('private', False)),
            ),
        )
    ids = [a.id for a in arms]
    if len(set(ids)) != len(ids):
        raise ValueError('arm ids repeat')
    for arm in arms:
        if arm.reid and not (arm.twin or arm.twin_exempt):
            raise ValueError(
                f'arm {arm.id} uses ReID and registers no twin (or a twin_exempt reason)'
            )
        if arm.twin and arm.twin not in ids and arm.twin not in TWIN_RULES:
            raise ValueError(
                f'arm {arm.id}: twin {arm.twin!r} is neither a registered arm nor one of {sorted(TWIN_RULES)}'
            )
    baseline = doc['baseline']
    if baseline not in ids:
        raise ValueError(f'baseline {baseline!r} is not a registered arm')
    groups = {
        g: frozenset(c.lower() for c in classes) for g, classes in doc['class_groups'].items()
    }
    boot = doc['bootstrap']
    return Registration(
        baseline, tuple(arms), groups, dict(doc['sets']), boot['resamples'], boot['seed']
    )


def _overlap_fraction(row: ms.Row, region: ms.Region) -> float:
    w = min(row.left + row.width, region.left + region.width) - max(row.left, region.left)
    h = min(row.top + row.height, region.top + region.height) - max(row.top, region.top)
    area = row.width * row.height
    return 0.0 if w <= 0 or h <= 0 or area <= 0 else w * h / area


def drop_ignored(rows: Sequence[ms.Row], regions: Sequence[ms.Region]) -> list[ms.Row]:
    """Hypothesis rows minus those mostly inside an ignore region of their frame."""
    return [
        r
        for r in rows
        if not any(
            g.frame in {ms.ALL_FRAMES, r.frame} and _overlap_fraction(r, g) >= IGNORE_OVERLAP
            for g in regions
        )
    ]


def _in_group(row: ms.Row, classes: frozenset[str] | None) -> bool:
    if classes is None:
        return True
    if not row.cls:
        raise ValueError('a row without a class name cannot be assigned to a class group')
    return row.cls.lower() in classes


def _mot_text(rows: Sequence[ms.Row], *, truth: bool) -> str:
    tail = '1,1,1' if truth else '1,-1,-1,-1'
    return ''.join(
        f'{r.frame},{r.track},{r.left},{r.top},{r.width},{r.height},{tail}\n'
        for r in sorted(rows, key=lambda r: (r.frame, r.track))
    )


def score_group(
    sequences: Sequence[ms.Sequence],
    hypotheses: Mapping[str, Sequence[ms.Row]],
    classes: frozenset[str] | None,
) -> dict[str, dict[str, float]]:
    """TrackEval scores per sequence name for the rows of one class group (all rows when ``classes`` is None).

    A sequence without truth in the group is left out; a hypothesis frame beyond the sequence is refused.
    """
    import trackeval

    live = [s for s in sequences if any(_in_group(r, classes) for r in s.truth)]
    if not live:
        raise ValueError('no sequence holds truth for the class group')
    with tempfile.TemporaryDirectory(prefix='tracker_compare_') as tmp:
        root = Path(tmp)
        info: dict[str, int] = {}
        (root / 'trk' / 'arm' / 'data').mkdir(parents=True)
        for s in live:
            hyp = [r for r in hypotheses.get(s.name, ()) if _in_group(r, classes)]
            if hyp and max(r.frame for r in hyp) > s.frames:
                raise ValueError(
                    f'{s.name}: a hypothesis frame lies beyond the sequence length {s.frames}'
                )
            (root / 'gt' / s.name / 'gt').mkdir(parents=True)
            truth = [r for r in s.truth if _in_group(r, classes)]
            (root / 'gt' / s.name / 'gt' / 'gt.txt').write_text(_mot_text(truth, truth=True))
            (root / 'trk' / 'arm' / 'data' / f'{s.name}.txt').write_text(
                _mot_text(drop_ignored(hyp, s.ignore), truth=False),
            )
            info[s.name] = s.frames
        dataset = trackeval.datasets.MotChallenge2DBox(
            {
                'GT_FOLDER': str(root / 'gt'),
                'TRACKERS_FOLDER': str(root / 'trk'),
                'TRACKERS_TO_EVAL': ['arm'],
                'CLASSES_TO_EVAL': ['pedestrian'],
                'SKIP_SPLIT_FOL': True,
                'SEQ_INFO': info,
                'PRINT_CONFIG': False,
                'OUTPUT_FOLDER': None,
            },
        )
        evaluator = trackeval.Evaluator(
            {
                'USE_PARALLEL': False,
                'PRINT_RESULTS': False,
                'PRINT_ONLY_COMBINED': False,
                'PRINT_CONFIG': False,
                'TIME_PROGRESS': False,
                'OUTPUT_SUMMARY': False,
                'OUTPUT_DETAILED': False,
                'PLOT_CURVES': False,
                'OUTPUT_EMPTY_CLASSES': False,
            },
        )
        metrics = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR(),
            trackeval.metrics.Identity(),
        ]
        raw, _ = evaluator.evaluate([dataset], metrics)
    per_seq = raw['MotChallenge2DBox']['arm']
    out: dict[str, dict[str, float]] = {}
    for s in live:
        res = per_seq[s.name]['pedestrian']
        out[s.name] = {
            m: float(np.mean(res[family][key])) for m, (family, key, _) in MEASURES.items()
        }
    return out


def paired_bootstrap(
    arm: Sequence[float],
    base: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> tuple[float, float, float]:
    """Mean of (arm minus base) over sequences and its percentile interval, resampling sequences together."""
    if len(arm) != len(base) or not arm:
        raise ValueError('the arms need the same, non-empty list of sequences')
    diff = np.asarray(arm, dtype=float) - np.asarray(base, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    means = np.sort(diff[picks].mean(axis=1))
    tail = (1.0 - confidence) / 2.0
    lo = float(means[int(tail * resamples)])
    hi = float(means[int((1.0 - tail) * resamples) - 1])
    return float(diff.mean()), lo, hi


def side(measure: str, lo: float, hi: float) -> str:
    """'better', 'worse' or 'tie': the interval lies wholly on that side of zero (after flipping lower-is-better)."""
    if not MEASURES[measure][2]:
        lo, hi = -hi, -lo
    if lo > 0:
        return 'better'
    if hi < 0:
        return 'worse'
    return 'tie'


def compare(
    scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    baseline: str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per arm and measure: the difference to the baseline, its interval and the side (``scores[arm][seq][measure]``)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for arm, per_seq in scores.items():
        if arm == baseline:
            continue
        names = sorted(set(per_seq) & set(scores[baseline]))
        out[arm] = {}
        for m in MEASURES:
            mean, lo, hi = paired_bootstrap(
                [per_seq[n][m] for n in names],
                [scores[baseline][n][m] for n in names],
                resamples=resamples,
                seed=seed,
            )
            out[arm][m] = {
                'diff': mean,
                'ci95': [lo, hi],
                'side': side(m, lo, hi),
                'sequences': len(names),
            }
    return out


def adoption(rows: Mapping[str, Mapping[str, Any]], registered: Sequence[str]) -> bool:
    """Section 7.5: not worse on any registered row and better on at least one identity row."""
    if not registered:
        raise ValueError('no registered row')
    if any(rows[m]['side'] == 'worse' for m in registered):
        return False
    return any(rows[m]['side'] == 'better' for m in registered if m in _IDENTITY)


def cost_table(cost_json: Path) -> str:
    """Markdown table of host tracker microseconds per detector frame (rows: arm; columns: live targets).

    Input is a list of ``{"arm", "live_targets", "host_us_per_frame"}``.
    """
    rows = json.loads(cost_json.read_text())
    targets = sorted({int(r['live_targets']) for r in rows})
    arms = sorted({r['arm'] for r in rows})
    cell = {(r['arm'], int(r['live_targets'])): float(r['host_us_per_frame']) for r in rows}
    lines = ['| arm | ' + ' | '.join(f'{t} targets (us)' for t in targets) + ' |']
    lines.append('|---|' + '---|' * len(targets))
    lines.extend(
        f'| {a} | '
        + ' | '.join(f'{cell[a, t]:.1f}' if (a, t) in cell else '-' for t in targets)
        + ' |'
        for a in arms
    )
    return '\n'.join(lines) + '\n'


def speed_accuracy_table(
    identity: Mapping[str, Mapping[str, float]],
    encoder_ms_json: Path,
    *,
    batch: int,
) -> str:
    """Markdown table: per encoder its IDF1 and AssA against its encoder time per call at one batch size.

    ``identity`` maps an encoder name to its identity rows; the timings are a list of
    ``{"encoder", "batch", "ms"}`` from the booked hold.
    """
    ms_of = {
        r['encoder']: float(r['ms'])
        for r in json.loads(encoder_ms_json.read_text())
        if int(r['batch']) == batch
    }
    lines = [f'| encoder | IDF1 | AssA | ms per call at batch {batch} |', '|---|---|---|---|']
    for encoder in sorted(identity):
        if encoder not in ms_of:
            raise ValueError(f'no encoder time for {encoder} at batch {batch}')
        row = identity[encoder]
        lines.append(
            f'| {encoder} | {row["IDF1"]:.3f} | {row["AssA"]:.3f} | {ms_of[encoder]:.1f} |'
        )
    return '\n'.join(lines) + '\n'


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def refuse_tracked_output(out: Path) -> None:
    """Private figures never land in the tracked tree: refuse a path inside the repository that git does not ignore."""
    out = out.resolve()
    root = _repo_root()
    if root not in (out, *out.parents):
        return
    ignored = subprocess.run(  # nosec B603 B607  fixed argv, no shell
        ['git', '-C', str(root), 'check-ignore', '-q', str(out)],
        check=False,
    ).returncode
    if ignored != 0:
        raise ValueError(
            f'{out} is inside the repository and not git-ignored; private figures go to a private path'
        )


def run(
    registration: Registration,
    set_name: str,
    set_dir: Path,
    hyp_dirs: Mapping[str, Path],
) -> dict[str, Any]:
    """Score the arms that have a directory, per class group of the set, and compare each with the baseline."""
    sequences = ms.read_set(set_dir)
    groups = registration.sets[set_name]['groups']
    result: dict[str, Any] = {'set': set_name, 'groups': {}}
    for group in groups:
        scores: dict[str, dict[str, dict[str, float]]] = {}
        for arm_id, directory in hyp_dirs.items():
            hyp = {s.name: ms.read_hypothesis(directory / f'{s.name}.txt') for s in sequences}
            scores[arm_id] = score_group(sequences, hyp, registration.groups[group])
        if registration.baseline not in scores:
            raise ValueError(
                f'the baseline arm {registration.baseline} needs a hypothesis directory'
            )
        result['groups'][group] = {
            'scores': scores,
            'against_baseline': compare(
                scores,
                registration.baseline,
                resamples=registration.resamples,
                seed=registration.seed,
            ),
        }
    return result


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score', help='score arms on one converted set')
    s.add_argument(
        '--registration', type=Path, default=Path(__file__).with_name('tracker_arms.json')
    )
    s.add_argument('--set', required=True, dest='set_name')
    s.add_argument(
        '--truth', type=Path, required=True, help='converted set directory (mot_sets.py output)'
    )
    s.add_argument(
        '--arm',
        action='append',
        default=[],
        metavar='ID=DIR',
        help='arm id and its hypothesis directory',
    )
    s.add_argument('--out', type=Path, required=True, help='result JSON path')
    t = sub.add_parser('speed', help='markdown table of encoder identity rows against encoder time')
    t.add_argument('identity_json', type=Path, help='{"E1": {"IDF1": 0.8, "AssA": 0.7}, ...}')
    t.add_argument('encoder_ms_json', type=Path)
    t.add_argument('--batch', type=int, default=32)
    c = sub.add_parser('cost', help='markdown cost table from the replay binary timings')
    c.add_argument('cost_json', type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.cmd == 'speed':
        sys.stdout.write(
            speed_accuracy_table(
                json.loads(a.identity_json.read_text()), a.encoder_ms_json, batch=a.batch
            )
        )
        return 0
    if a.cmd == 'cost':
        sys.stdout.write(cost_table(a.cost_json))
        return 0
    reg = load_registration(a.registration)
    known = {x.id: x for x in reg.arms}
    dirs: dict[str, Path] = {}
    for spec in a.arm:
        arm_id, _, directory = spec.partition('=')
        if arm_id not in known or not directory:
            raise SystemExit(f'--arm {spec!r}: need ID=DIR with a registered id')
        dirs[arm_id] = Path(directory)
    if any(known[i].where == 'external' or known[i].private for i in dirs):
        refuse_tracked_output(a.out)
    result = run(reg, a.set_name, a.truth, dirs)
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
