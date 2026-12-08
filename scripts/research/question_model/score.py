"""Run RQ2: score the replies of a model (and arm 0, the parser alone) against the expected chips.

    python -m scripts.research.question_model.score arm0 --set heldout
    python -m scripts.research.question_model.score model --set heldout --requests R.jsonl --replies P.jsonl --out S.json

A reply is read as the product reads it (INTERFACE section 4): one JSON object, ``rule`` checked by
``validate_rule`` and grounded (``ground.py``), then turned into chips: a flat ``match: all`` reply into typed
chips condition by condition, any other reply into one ``rule`` chip that is right only when the whole rule
equals the expected one. The final chips are the parser's chips merged with the model's. Needs the repository
(``validate_rule``) and numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.research.photo_quality.score import paired_bootstrap
from scripts.research.question_model import ask, ground
from scripts.research.sentence_parser.parse import fold
from scripts.research.sentence_parser.score import chip_key, per_kind, wilson


SEED = 10
VALUE_KIND = {'class_name': 'class'}


@dataclass(frozen=True)
class Verdict:
    """What the product does with one reply: ``ok`` (a grounded rule), ``empty`` (no rule: the parser's
    chips alone) or ``refused`` (``reason``: ``no_reply``, ``not_json_object``, ``invalid`` or ``ungrounded``)."""

    kind: str
    reason: str | None = None
    path: str | None = None
    rule: dict[str, Any] | None = None


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def keys(chips: list[dict[str, Any]]) -> Counter[str]:
    return Counter(chip_key(c) for c in chips)


# ---------------------------------------------------------------- reading a reply


def check_reply(
    content: str | None, ctx: ground.Context, fields: dict[str, Any], *, grounded: bool = True
) -> Verdict:
    """The product's reading of a reply text: object, rule, ``validate_rule``, grounding (arm B of RQ1
    is today's path, which does not ground: ``grounded=False``)."""
    from src.domain.library_rules import RuleError, validate_rule
    from src.services.labeling.vlm_reply_parse import _strip_markdown_fences

    if not content:
        return Verdict('refused', 'no_reply')
    try:
        parsed = json.loads(_strip_markdown_fences(content))
    except ValueError:
        return Verdict('refused', 'not_json_object')
    if not isinstance(parsed, dict):
        return Verdict('refused', 'not_json_object')
    rule = parsed.get('rule')
    if rule is None:
        return Verdict('empty')
    try:
        validate_rule(rule, fields, kind=ask._repository().RULE_KIND)
    except RuleError as exc:
        return Verdict('refused', 'invalid', path=exc.path)
    bad = ground.ground(rule, ctx) if grounded else None
    if bad is not None:
        return Verdict('refused', 'ungrounded', path=bad.path)
    return Verdict('ok', rule=rule)


# ---------------------------------------------------------------- reply to chips


def _atoms(item: dict[str, Any], placeholders: dict[str, tuple[str, str]]) -> tuple[str, list[Any]]:
    """(mode, atoms) of one condition: its (kind, value) atoms and how they combine
    (``all``, ``any`` of several, ``none``)."""
    field, op, value = item['field'], item['op'], item['value']
    if field == 'taken_at':
        return 'all', [('date', '..'.join(value))]
    if field == 'year':
        atoms = [('date', f'{y}-01-01..{y}-12-31') for y in value]
        return ('any' if len(atoms) > 1 else 'all'), atoms
    if field == 'favourite':
        return 'all', [('favourite', value)]
    if field == 'text':
        return 'all', [('text', fold(str(value)).strip())]
    kind = VALUE_KIND.get(field, field)
    atoms = [(kind, placeholders[v][1] if v in placeholders else v) for v in value]
    if op == 'contains_none':
        return 'none', atoms
    return ('any' if op == 'contains_any' and len(atoms) > 1 else 'all'), atoms


def _chip(kind: str, value: Any) -> dict[str, Any]:
    return {'kind': kind, 'value': value}


def _rule_chip(match: str, parts: list[Any]) -> dict[str, Any]:
    return _chip('rule', {'match': match, 'parts': [list(p) for p in parts]})


def _any_of(atoms: list[Any]) -> list[dict[str, Any]] | None:
    """The flat chips of values joined by ``any`` when the kind has them: people are one ``person_any``
    chip, places (any-of by their own meaning) are one chip each; ``None`` for every other kind."""
    kinds = {k for k, _ in atoms}
    if kinds == {'person'}:
        return [_chip('person_any', [v for _, v in atoms])]
    if kinds == {'place'}:
        return [_chip(k, v) for k, v in atoms]
    return None


def _alternatives(parsed: list[tuple[str, list[Any]]]) -> bool:
    """Whether every condition is one value or an ``any`` of values (so its atoms are alternatives)."""
    return all(mode == 'any' or (mode == 'all' and len(group) == 1) for mode, group in parsed)


def reply_chips(
    rule: dict[str, Any], placeholders: dict[str, tuple[str, str]]
) -> list[dict[str, Any]]:
    """The chips the product shows for a grounded rule: typed chips of a flat ``all`` reply, else one
    ``rule`` chip. A rule with no flat or ``any``/``none`` reading (a group, a negated condition among
    others, several values joined inside an ``any``) is a ``rule`` chip with a ``nested`` part, never equal
    to an expected chip."""
    match = rule['match']
    if any('group' in item for item in rule['rules']):
        return [_rule_chip(match, [('nested', 'group')])]
    parsed = [_atoms(item, placeholders) for item in rule['rules']]
    atoms = [a for _, group in parsed for a in group]
    if match == 'all':
        if all(mode == 'all' for mode, _ in parsed):
            return [_chip(k, v) for k, v in atoms]
        if len(parsed) == 1:
            flat = _any_of(atoms) if parsed[0][0] == 'any' else None
            return flat or [_rule_chip(parsed[0][0], atoms)]
    elif _alternatives(parsed):
        flat = _any_of(atoms) if match == 'any' else None
        return flat or [_rule_chip(match, atoms)]
    return [_rule_chip(match, [*atoms, ('nested', 'conditions')])]


def _parts_of(chip: dict[str, Any]) -> set[str]:
    kind, value = chip['kind'], chip['value']
    if kind == 'rule':
        return {json.dumps(p) for p in value['parts']}
    if kind == 'person_any':
        return {json.dumps(['person', v]) for v in value}
    return {json.dumps([kind, value])}


def final_chips(
    parser: list[dict[str, Any]], rule: dict[str, Any], placeholders: dict[str, tuple[str, str]]
) -> list[dict[str, Any]]:
    """The parser's chips merged with the model's: a repeated chip is one chip; a ``rule`` chip takes the
    place of the parser's chips whose parts it holds."""
    model = reply_chips(rule, placeholders)
    held: set[str] = set()
    for chip in model:
        if chip['kind'] == 'rule':
            held |= _parts_of(chip)
    kept = [c for c in parser if not (held and _parts_of(c) <= held)]
    seen = set(keys(kept))
    out = list(kept)
    for chip in model:
        if chip_key(chip) not in seen:
            seen.add(chip_key(chip))
            out.append(chip)
    return out


# ---------------------------------------------------------------- judging


def judge(
    expected: dict[str, Any], got: list[dict[str, Any]], *, verdict_kind: str
) -> dict[str, Any]:
    want, have = keys(expected['chips']), keys(got)
    return {
        'id': expected['id'],
        'verdict': verdict_kind,
        'right': want == have,
        'missed': list((want - have).elements()),
        'invented': list((have - want).elements()),
    }


def judge_reply(
    expected: dict[str, Any],
    parser: list[dict[str, Any]],
    verdict: Verdict,
    placeholders: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    """One question under one model reply: ``right_strict`` counts a refused reply as not right (the bar),
    ``right_shown`` as the parser's chips alone (what the product shows with its note)."""
    shown = parser if verdict.rule is None else final_chips(parser, verdict.rule, placeholders)
    row = judge(expected, shown, verdict_kind=verdict.kind)
    return {
        **row,
        'reason': verdict.reason,
        'path': verdict.path,
        'right_shown': row['right'],
        'right_strict': row['right'] and verdict.kind != 'refused',
    }


def summarise(model: list[bool], arm0: list[bool]) -> dict[str, Any]:
    """Right rate with its Wilson 95 percent interval and the paired difference to arm 0
    (bootstrap, 10,000 resamples, seed 10)."""
    k, n = sum(model), len(model)
    delta, lo, hi = paired_bootstrap([float(x) for x in arm0], [float(x) for x in model], seed=SEED)
    return {
        'n': n,
        'right': k,
        'rate': k / n if n else None,
        'wilson': list(wilson(k, n)),
        'paired': {'delta': delta, 'lo': lo, 'hi': hi},
    }


# ---------------------------------------------------------------- the commands


def _expected(name: str) -> list[dict[str, Any]]:
    return load(ask.SETS / f'questions_expected_{name}.jsonl')


def _context(rec: dict[str, Any], vocab: dict[str, Any]) -> ground.Context:
    return ground.Context(
        question=rec['masked'],
        placeholders={t: (p['field'], p['value']) for t, p in rec['placeholders'].items()},
        classes=frozenset(fold(c) for c in vocab['classes']),
        keywords=frozenset(fold(k['name']) for k in vocab['keywords']),
        date_ranges=tuple((a, b) for a, b in rec['date_ranges']),
    )


def arm0(args: argparse.Namespace) -> int:
    """The parser alone on a question set: the baseline every model must beat."""
    vocab = json.loads((ask.SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    ix = ask.sp.build_index(vocab)
    questions = load(ask.SETS / f'questions_{args.set}.jsonl')
    rows = []
    for q, exp in zip(questions, _expected(args.set), strict=True):
        parsed = ask.sp.parse(q['text'], ix, use_dateparser=args.dateparser)
        rows.append(judge(exp, parsed['chips'], verdict_kind='arm0') | {'words': parsed['words']})
    flags = [r['right'] for r in rows]
    summary = {'set': args.set, **summarise(flags, flags)}
    sys.stdout.write(json.dumps({**summary, 'paired': None}) + '\n')
    if args.out:
        Path(args.out).write_text(
            json.dumps({'summary': summary, 'rows': rows}, indent=1), encoding='utf-8'
        )
    return 0


def model(args: argparse.Namespace) -> int:
    """One model and form on a question set, from the requests ``ask build`` wrote and the replies ``ask send`` got."""
    vocab = json.loads((ask.SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    fields = ask.usable_fields()
    expected = {e['id']: e for e in _expected(args.set)}
    replies = ask.last_replies(Path(args.replies))
    records = ask.load_requests(Path(args.requests))
    rows = []
    for rec in records:
        exp = expected[rec['id']]
        got = replies.get((rec['id'], rec['form']))
        verdict = check_reply(got['content'] if got else None, _context(rec, vocab), fields)
        placeholders = {t: (p['field'], p['value']) for t, p in rec['placeholders'].items()}
        row = judge_reply(exp, rec['parser']['chips'], verdict, placeholders)
        row['arm0_right'] = judge(exp, rec['parser']['chips'], verdict_kind='arm0')['right']
        row['error'] = got['error'] if got else 'no_reply_row'
        row['seconds'] = got.get('seconds') if got else None
        rows.append(row)
    reasons = Counter(r['reason'] for r in rows if r['verdict'] == 'refused')
    valid = sum(1 for r in rows if r['verdict'] == 'ok') + reasons['ungrounded']
    arm0_flags = [r['arm0_right'] for r in rows]
    summary = {
        'set': args.set,
        'form': records[0]['form'],
        'strict': summarise([r['right_strict'] for r in rows], arm0_flags),
        'as_shown': summarise([r['right_shown'] for r in rows], arm0_flags),
        'arm0': summarise(arm0_flags, arm0_flags) | {'paired': None},
        'refused_by_reason': dict(reasons),
        'ungrounded_rate_of_valid_rules': reasons['ungrounded'] / valid if valid else None,
        'empty': sum(1 for r in rows if r['verdict'] == 'empty'),
        'request_errors': sum(1 for r in rows if r['error']),
    }
    sys.stdout.write(json.dumps(summary) + '\n')
    if args.out:
        Path(args.out).write_text(
            json.dumps({'summary': summary, 'rows': rows}, indent=1), encoding='utf-8'
        )
    return 0


def sentences(args: argparse.Namespace) -> int:
    """Arm B of RQ1: the model's chips alone on a sentence set, in RQ1's terms (fully-right rate with its Wilson
    interval and per-kind precision and recall). The reply is read as ``from_prompt._checked`` reads it
    (``validate_rule``, no grounding); a refused or empty reply shows no chip. The model returns no leftover
    words, so ``fully right`` compares the chips only; ``would_be_refused_by_grounding`` counts the accepted
    replies that ``ground.py`` would refuse."""
    vocab = json.loads((ask.SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    fields = ask.usable_fields(arm_b=True)
    expected = {e['id']: e for e in load(ask.SETS / f'sentences_{args.set}.jsonl')}
    replies = ask.last_replies(Path(args.replies))
    rows = []
    for rec in ask.load_requests(Path(args.requests)):
        got = replies.get((rec['id'], rec['form']))
        content = got['content'] if got else None
        ctx = _context(rec, vocab)
        verdict = check_reply(content, ctx, fields, grounded=False)
        chips = reply_chips(verdict.rule, {}) if verdict.rule is not None else []
        exp = expected[rec['id']]
        row = judge(exp, chips, verdict_kind=verdict.kind)
        row.update(
            {
                'text': rec['question'],
                'expected': {'chips': exp['chips']},
                'judge': {'missed': row['missed'], 'invented': row['invented']},
                'reason': verdict.reason,
                'path': verdict.path,
                'error': got['error'] if got else 'no_reply_row',
                'would_be_refused': verdict.rule is not None
                and ground.ground(verdict.rule, ctx) is not None,
            }
        )
        rows.append(row)
    n, right = len(rows), sum(r['right'] for r in rows)
    reasons = Counter(r['reason'] for r in rows if r['verdict'] == 'refused')
    summary = {
        'set': args.set,
        'arm': 'B',
        'n': n,
        'fully_right': right,
        'fully_right_rate': right / n if n else None,
        'wilson95': [round(x, 4) for x in wilson(right, n)],
        'per_kind': per_kind(rows),
        'refused_by_reason': dict(reasons),
        'empty': sum(1 for r in rows if r['verdict'] == 'empty'),
        'would_be_refused_by_grounding': sum(r['would_be_refused'] for r in rows),
        'silent_drops': 'not defined: a model reply has no leftover words',
        'request_errors': sum(1 for r in rows if r['error']),
    }
    sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != 'per_kind'}) + '\n')
    if args.out:
        Path(args.out).write_text(
            json.dumps({'summary': summary, 'rows': rows}, indent=1), encoding='utf-8'
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('arm0', help='the parser alone')
    a.add_argument('--set', required=True, choices=['tune', 'heldout'])
    a.add_argument('--dateparser', action=argparse.BooleanOptionalAction, default=True)
    a.add_argument('--out')
    m = sub.add_parser('model', help='one model and form')
    m.add_argument('--set', required=True, choices=['tune', 'heldout'])
    m.add_argument('--requests', required=True)
    m.add_argument('--replies', required=True)
    m.add_argument('--out')
    t = sub.add_parser('sentences', help='arm B of RQ1: the model alone on a sentence set')
    t.add_argument('--set', required=True, choices=['tune', 'heldout'])
    t.add_argument('--requests', required=True)
    t.add_argument('--replies', required=True)
    t.add_argument('--out')
    args = p.parse_args(argv)
    return {'arm0': arm0, 'model': model, 'sentences': sentences}[args.cmd](args)


if __name__ == '__main__':
    raise SystemExit(main())
