"""Run RQ1: score arm A (rules) on a sentence set, and compare two readers' expected parses.

    python -m scripts.research.sentence_parser.score parse --set heldout [--dateparser] [--order kind|photos]
    python -m scripts.research.sentence_parser.score agree R1.jsonl R2.jsonl
    python -m scripts.research.sentence_parser.score probe [--set questions_tune]

Sets live in ``sets/``; the expected parse of a sentence is stored in its line (``chips``, ``words``).
Needs only the standard library (and ``dateparser==1.5.1`` for ``--dateparser``).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.research.sentence_parser import parse as sp


HERE = Path(__file__).parent
SETS = HERE / 'sets'
ARM_B_NOTE = 'arm B (model) pending: scored when the RQ2 model server is up'


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def chip_key(chip: dict[str, Any]) -> str:
    """A chip as one comparable string; list values (person_any) and rule parts are order-free."""
    v = chip['value']
    if chip['kind'] == 'person_any':
        v = sorted(v)
    elif chip['kind'] == 'rule':
        v = {'match': v['match'], 'parts': sorted(v['parts'], key=json.dumps)}
    return json.dumps([chip['kind'], v], sort_keys=True, ensure_ascii=False)


def class_of(chip: dict[str, Any]) -> str:
    """The scoring class of a chip: rules are counted apart by their reading."""
    if chip['kind'] == 'rule':
        return f'rule_{chip["value"]["match"]}'
    return str(chip['kind'])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval of k successes in n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def judge(exp: dict[str, Any], got: dict[str, Any]) -> dict[str, Any]:
    """One sentence: right or not, the chips missed and invented, the words lost or invented."""
    ec = Counter(chip_key(c) for c in exp['chips'])
    gc = Counter(chip_key(c) for c in got['chips'])
    ew, gw = Counter(exp['words']), Counter(got['words'])
    return {
        'right': ec == gc and ew == gw,
        'missed': list((ec - gc).elements()),
        'invented': list((gc - ec).elements()),
        'words_lost': list(
            (ew - gw).elements()
        ),  # expected as words, taken or dropped by the parser
        'words_extra': list((gw - ew).elements()),
    }


def per_kind(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    tp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    for r in rows:
        for key in r['judge']['missed']:
            fn[class_of_key(key)] += 1
        for key in r['judge']['invented']:
            fp[class_of_key(key)] += 1
        exp = Counter(chip_key(c) for c in r['expected']['chips'])
        for key, n in (exp - Counter(r['judge']['missed'])).items():
            tp[class_of_key(key)] += n
    out = {}
    for k in sorted(set(tp) | set(fn) | set(fp)):
        t, f_n, f_p = tp[k], fn[k], fp[k]
        out[k] = {
            'expected': t + f_n,
            'found': t + f_p,
            'tp': t,
            'precision': t / (t + f_p) if t + f_p else None,
            'recall': t / (t + f_n) if t + f_n else None,
        }
    return out


def class_of_key(key: str) -> str:
    kind, value = json.loads(key)
    return class_of({'kind': kind, 'value': value})


def silent_drops(text: str, got: dict[str, Any], ix: sp.Index) -> list[str]:
    """Non-little words of the sentence that are in neither a chip's words nor the words."""
    rest = Counter(w for w in sp.tokens(text) if w not in ix.little)
    rest -= Counter(got['words'])
    rest -= Counter(got['taken'])
    return list(rest.elements())


def run(args: argparse.Namespace) -> int:
    vocab = json.loads((SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    ix = sp.build_index(vocab)
    items = load(SETS / f'{args.set}.jsonl')
    rows: list[dict[str, Any]] = []
    for it in items:
        got = sp.parse(it['text'], ix, use_dateparser=args.dateparser, order=args.order)
        exp = {'chips': it['chips'], 'words': it['words']}
        rows.append(
            {
                'id': it['id'],
                'text': it['text'],
                'expected': exp,
                'got': {'chips': got['chips'], 'words': got['words']},
                'judge': judge(exp, got),
                'silent_drop': silent_drops(it['text'], got, ix),
            }
        )
    n = len(rows)
    right = sum(r['judge']['right'] for r in rows)
    lo, hi = wilson(right, n)
    summary = {
        'set': args.set,
        'arm': 'A',
        'dateparser': args.dateparser,
        'order': args.order,
        'n': n,
        'fully_right': right,
        'fully_right_rate': right / n,
        'wilson95': [round(lo, 4), round(hi, 4)],
        'sentences_with_silent_drop': sum(bool(r['silent_drop']) for r in rows),
        'sentences_with_lost_word': sum(bool(r['judge']['words_lost']) for r in rows),
        'per_kind': per_kind(rows),
        'arm_b': ARM_B_NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{args.set}_{"dp" if args.dateparser else "own"}_{args.order}'
    (out / f'parses_{tag}.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8'
    )
    (out / f'summary_{tag}.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_kind'}, indent=1))
    for k, v in summary['per_kind'].items():
        print(k, v)
    if args.failures:
        for r in rows:
            if not r['judge']['right']:
                print(
                    r['id'],
                    r['text'],
                    '|',
                    r['judge']['missed'],
                    r['judge']['invented'],
                    r['judge']['words_lost'],
                    r['judge']['words_extra'],
                )
    return 0


def agree(args: argparse.Namespace) -> int:
    """Disagreements between two readers' expected parses (ids, then both readings)."""
    a = {r['id']: r for r in load(Path(args.first))}
    b = {r['id']: r for r in load(Path(args.second))}
    bad = [i for i in a if i not in b or not judge(a[i], b[i])['right']]
    for i in bad:
        print(
            i, json.dumps(a[i], ensure_ascii=False), '||', json.dumps(b.get(i), ensure_ascii=False)
        )
    print(f'{len(bad)} of {len(a)} disagree')
    return 0


PROBES = [
    'next tuesday',
    'last friday',
    'two weeks ago',
    'a month ago',
    'today',
    'tomorrow',
    'now',
    'may',
    'sat',
    'sun',
    'second',
    'march 3rd',
    '03/04/2018',
    '2018-03-04',
    'noon',
    'the other day',
    'a while ago',
    'christmas',
    'new year 2020',
    'easter',
    'in 2 weeks',
    'last night',
    'this morning',
    'on monday',
    'summer',
    'mar',
    'dec 25',
    'at 5pm',
    'last weekend',
    'three days ago',
]


def probe(args: argparse.Namespace) -> int:
    """What ``search_dates`` returns on probe phrases and on a set's texts, beside the confidence filter."""
    vocab = json.loads((SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    ix = sp.build_index(vocab)
    texts = PROBES if args.set is None else [r['text'] for r in load(SETS / f'{args.set}.jsonl')]
    rows = []
    for t in texts:
        own = sp.dates_in(sp.tokens(t), ix)
        hits = [
            (ph, a.isoformat(), sp.accept_dateparser(ph))
            for ph, a, _ in sp.dateparser_dates(sp.fold(t), ix)
        ]
        rows.append(
            {
                'text': t,
                'own': [(s, e, a.isoformat(), b.isoformat()) for s, e, a, b in own],
                'dateparser': hits,
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('parse', help='score arm A on a set')
    r.add_argument('--set', required=True, choices=['sentences_tune', 'sentences_heldout'])
    r.add_argument('--dateparser', action='store_true')
    r.add_argument('--order', choices=['kind', 'photos'], default='kind')
    r.add_argument('--out', required=True, help='folder for the raw parses and the summary')
    r.add_argument(
        '--failures', action='store_true', help='print every sentence that is not fully right'
    )
    r.set_defaults(fn=run)
    q = sub.add_parser('probe', help='show dateparser results beside our own date rules')
    q.add_argument('--set', default=None)
    q.set_defaults(fn=probe)
    g = sub.add_parser('agree', help='compare two readers')
    g.add_argument('first')
    g.add_argument('second')
    g.set_defaults(fn=agree)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == '__main__':
    raise SystemExit(main())
