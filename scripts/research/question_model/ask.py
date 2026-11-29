"""Run RQ2: build the question requests, send them to a vLLM server, and take the quiet-hold readings.

    python -m scripts.research.question_model.ask build --set heldout --form json_schema --out R.jsonl
    python -m scripts.research.question_model.ask send --requests R.jsonl --base-url http://127.0.0.1:4612/v1 \
        --model <served name> [--no-thinking] --out replies.jsonl
    python -m scripts.research.question_model.ask send --requests R.jsonl --model m --dry-run --out bodies.jsonl
    python -m scripts.research.question_model.ask hold --requests R.jsonl --base-url ... --model ... --gpu 0 --out hold.jsonl

``build`` needs the repository (``src/``: the grammar of ``from_prompt.rule_system`` and the schema of
``LibraryRule``) and runs the RQ1 parser on every question; it sends nothing. ``send`` and ``hold`` need only
the ``openai`` package. Every request goes through the ``openai`` client's own ``timeout`` and ``max_retries``
options (https://github.com/openai/openai-python#retries). The server takes ``response_format`` as the
OpenAI-compatible field, and ``chat_template_kwargs`` through ``extra_body``
(https://docs.vllm.ai/en/v0.19.1/serving/openai_compatible_server.html,
https://docs.vllm.ai/en/v0.19.1/features/structured_outputs.html). ``hold`` reads the processes of a GPU with
``nvidia-smi --query-compute-apps`` (``nvidia-smi --help-query-compute-apps`` lists the fields).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from typing import Any

from scripts.research.sentence_parser import parse as sp


HERE = Path(__file__).parent
SETS = HERE.parent / 'sentence_parser' / 'sets'
FORMS = ('json_object', 'json_schema')
PLACEHOLDER_KINDS = ('person', 'place', 'album', 'keyword')
EXTRA_FIELDS = ('person', 'place')
"""Fields the model may use for a placeholder, beside ``from_prompt.RULE_FIELDS``."""
MAX_TOKENS = 1024
"""The reply bound of ``ask_json`` (``vlm_labeler_text.TEXT_REPLY_MAX_TOKENS``)."""
CLIENT_TIMEOUT_S = 60.0
CLIENT_RETRIES = 2
HOLD_QUESTIONS = 40
HOLD_REPEATS = 3
SMI_TIMEOUT_S = 20
_FIELD_OF_LINE = {
    'person': 'a person of this library: use it as a value of the field person',
    'place': 'a place of this library: use it as a value of the field place',
    'keyword': 'a keyword of this library: use it as a value of the field keyword',
    'album': 'an album of this library: no field tests an album, so leave it out of the rule',
}


# ---------------------------------------------------------------- the placeholders


def _names(vocab: dict[str, Any]) -> dict[tuple[str, str], str]:
    """(field, value) of a parser chip to the name the library holds for it."""
    out: dict[tuple[str, str], str] = {}
    out.update({('person', p['id']): p['name'] for p in vocab['people']})
    out.update({('place', p['key']): p['name'] for p in vocab['places']})
    out.update({('album', a['id']): a['title'] for a in vocab['albums']})
    out.update({('keyword', k['name']): k['name'] for k in vocab['keywords']})
    return out


def _resolved(chips: Iterable[dict[str, Any]]) -> list[tuple[str, str]]:
    """The (field, value) of every person, place, album and keyword the parser took, parts of a rule too."""
    found: list[tuple[str, str]] = []

    def add(kind: str, value: Any) -> None:
        if kind in PLACEHOLDER_KINDS and (kind, value) not in found:
            found.append((kind, value))

    for chip in chips:
        kind, value = chip['kind'], chip['value']
        if kind == 'person_any':
            for v in value:
                add('person', v)
        elif kind == 'rule':
            for part_kind, part_value in value['parts']:
                add(part_kind, part_value)
        else:
            add(kind, value)
    return found


def _runs(words: list[str], target: list[str]) -> list[int]:
    """Where the run ``target`` stands in ``words``."""
    n = len(target)
    return [i for i in range(len(words) - n + 1) if words[i : i + n] == target]


def _span_table(
    words: list[str], resolved: list[tuple[str, str]], names: dict[tuple[str, str], str]
) -> list[tuple[int, int, tuple[str, str]]]:
    """(start, end, (field, value)) of each run of the question that a resolved name stands for,
    longest name first, a taken word never taken again."""
    variants: list[tuple[list[str], tuple[str, str]]] = []
    for key in resolved:
        base = sp.tokens(names[key])
        variants.append((base, key))
        if key[0] == 'keyword':
            variants += [([*base[:-1], base[-1] + s], key) for s in ('s', 'es')]
    taken = [False] * len(words)
    spans: list[tuple[int, int, tuple[str, str]]] = []
    for run, key in sorted(variants, key=lambda v: -len(v[0])):
        for i in _runs(words, run):
            if not any(taken[i : i + len(run)]):
                taken[i : i + len(run)] = [True] * len(run)
                spans.append((i, i + len(run), key))
    return sorted(spans)


def mask_question(
    text: str, resolved: list[tuple[str, str]], names: dict[tuple[str, str], str]
) -> tuple[str, dict[str, dict[str, str]]]:
    """The question with every resolved name replaced by ``[field n]``, and the placeholders' table.

    Words are the whitespace-separated pieces of the question; a piece that holds a word of a name is
    replaced up to its leading and trailing punctuation, and one name over several pieces is one placeholder.
    """
    chunks = [(m.start(), m.end(), len(sp.tokens(m.group()))) for m in _chunks(text)]
    words = sp.tokens(text)
    spans = _span_table(words, resolved, names)
    number: dict[tuple[str, str], int] = {}
    counters: dict[str, int] = {}
    table: dict[str, dict[str, str]] = {}
    for _, _, key in spans:
        if key not in number:
            counters[key[0]] = counters.get(key[0], 0) + 1
            number[key] = counters[key[0]]
            table[f'[{key[0]} {number[key]}]'] = {'field': key[0], 'value': key[1]}
    span_at = {i: s for s in spans for i in range(s[0], s[1])}
    out: list[str] = []
    cursor, token = 0, 0
    last_span: tuple[int, int, tuple[str, str]] | None = None
    for start, end, count in chunks:
        span = next((span_at[i] for i in range(token, token + count) if i in span_at), None)
        token += count
        piece = text[start:end]
        if span is None:
            out.append(text[cursor:end])
            last_span = None
        else:
            lead = len(piece) - len(piece.lstrip(_PUNCT))
            trail = len(piece) - len(piece.rstrip(_PUNCT))
            tag = f'[{span[2][0]} {number[span[2]]}]'
            if span is last_span:
                out.append(piece[len(piece) - trail :] if trail else '')
            else:
                out.append(text[cursor:start] + piece[:lead] + tag + piece[len(piece) - trail :])
            last_span = span
        cursor = end
    out.append(text[cursor:])
    return ''.join(out), table


_PUNCT = (
    ''.join(chr(c) for c in range(33, 127) if not chr(c).isalnum()) + '\u201c\u201d\u2018\u2019'
)


def _chunks(text: str) -> Iterable[re.Match[str]]:
    return re.finditer(r'\S+', text)


# ---------------------------------------------------------------- the request


@cache
def _repository() -> Any:
    from src.services.library.memories import from_prompt

    return from_prompt


def rule_schema() -> dict[str, Any]:
    """The JSON schema of the reply ``{"rule": R}``, generated from ``LibraryRule`` (``library_rule/1``)."""
    from pydantic import create_model

    from src.schemas.curation.library_rules import LibraryRule

    return create_model('Reply', rule=(LibraryRule | None, ...)).model_json_schema()


def usable_fields(*, arm_b: bool = False) -> dict[str, Any]:
    """The served rule fields a reply may use, by name: the product's ``RULE_FIELDS``, and for a question
    the person and place fields beside them (arm B of RQ1 is the product's path as it is)."""
    fp = _repository()
    served = fp.rule_fields()
    names = fp.RULE_FIELDS if arm_b else (*fp.RULE_FIELDS, *EXTRA_FIELDS)
    return {name: served[name] for name in names if name in served}


def system_prompt(today: dt.date, placeholders: dict[str, dict[str, str]]) -> str:
    """``rule_system`` of the product, the person and place field lines, one line per placeholder."""
    fp = _repository()
    served = fp.rule_fields()
    lines = [fp.rule_system(today), *(fp._describe(served[f]) for f in EXTRA_FIELDS)]
    if placeholders:
        lines.append(
            'Some words are placeholders for names of this library; never write a name or an id, '
            'use the placeholder itself as the value:'
        )
        lines += [f'- {tag} is {_FIELD_OF_LINE[p["field"]]}' for tag, p in placeholders.items()]
    return '\n'.join(lines)


def response_format(form: str) -> dict[str, Any]:
    if form == 'json_object':
        return {'type': 'json_object'}
    if form == 'json_schema':
        return {
            'type': 'json_schema',
            'json_schema': {'name': 'library_rule', 'schema': rule_schema()},
        }
    msg = f'form must be one of {FORMS}, not {form!r}'
    raise ValueError(msg)


def build_record(
    item: dict[str, Any],
    vocab: dict[str, Any],
    ix: sp.Index,
    *,
    form: str,
    use_dateparser: bool,
) -> dict[str, Any]:
    """One question: the parser's reading (arm 0), the masked question and the request without a model name."""
    parsed = sp.parse(item['text'], ix, use_dateparser=use_dateparser)
    masked, table = mask_question(item['text'], _resolved(parsed['chips']), _names(vocab))
    today = dt.date.fromisoformat(vocab['library_day'])
    ranges = [c['value'].split('..') for c in parsed['chips'] if c['kind'] == 'date']
    return {
        'id': item['id'],
        'form': form,
        'question': item['text'],
        'masked': masked,
        'placeholders': table,
        'parser': {'chips': parsed['chips'], 'words': parsed['words']},
        'date_ranges': ranges,
        'messages': [
            {'role': 'system', 'content': system_prompt(today, table)},
            {'role': 'user', 'content': masked},
        ],
        'response_format': response_format(form),
    }


def build_arm_b_record(
    item: dict[str, Any], vocab: dict[str, Any], ix: sp.Index, *, use_dateparser: bool
) -> dict[str, Any]:
    """One sentence as the product's rule path sends it today: ``rule_system`` and the words as typed,
    ``response_format: json_object``, no placeholder and no extra field. The parser's date ranges ride along
    only so the scorer can count what grounding would refuse."""
    parsed = sp.parse(item['text'], ix, use_dateparser=use_dateparser)
    today = dt.date.fromisoformat(vocab['library_day'])
    return {
        'id': item['id'],
        'form': 'json_object',
        'arm': 'B',
        'question': item['text'],
        'masked': item['text'],
        'placeholders': {},
        'parser': {'chips': parsed['chips'], 'words': parsed['words']},
        'date_ranges': [c['value'].split('..') for c in parsed['chips'] if c['kind'] == 'date'],
        'messages': [
            {'role': 'system', 'content': _repository().rule_system(today)},
            {'role': 'user', 'content': item['text']},
        ],
        'response_format': response_format('json_object'),
    }


def request_kwargs(rec: dict[str, Any], model: str, *, thinking_off: bool) -> dict[str, Any]:
    """The arguments of ``client.chat.completions.create``: greedy, bounded, thinking off when asked."""
    kwargs: dict[str, Any] = {
        'model': model,
        'messages': rec['messages'],
        'temperature': 0,
        'max_tokens': MAX_TOKENS,
        'response_format': rec['response_format'],
    }
    if thinking_off:
        kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
    return kwargs


# ---------------------------------------------------------------- sending


def make_client(base_url: str, *, timeout: float, max_retries: int) -> Any:
    import openai

    return openai.OpenAI(
        base_url=base_url, api_key='EMPTY', timeout=timeout, max_retries=max_retries
    )


def api_errors() -> tuple[type[Exception], ...]:
    import openai

    return (openai.APIError,)


def complete(
    client: Any,
    model: str,
    rec: dict[str, Any],
    *,
    thinking_off: bool,
    errors: tuple[type[Exception], ...],
) -> dict[str, Any]:
    """One request: the reply text, the seconds it took, and the error type when the client gave up."""
    row: dict[str, Any] = {'id': rec['id'], 'form': rec['form'], 'model': model}
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            **request_kwargs(rec, model, thinking_off=thinking_off)
        )
    except errors as exc:
        return {**row, 'content': None, 'error': type(exc).__name__, 'seconds': _since(start)}
    choice = resp.choices[0]
    usage = getattr(resp, 'usage', None)
    return {
        **row,
        'content': choice.message.content,
        'finish_reason': choice.finish_reason,
        'completion_tokens': getattr(usage, 'completion_tokens', None),
        'error': None,
        'seconds': _since(start),
    }


def _since(start: float) -> float:
    return round(time.perf_counter() - start, 4)


def last_replies(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """The last row per (question id, form) of a replies file; none when the file does not exist."""
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line)
    return {(r['id'], r['form']): r for r in rows}


def send_all(
    records: Sequence[dict[str, Any]],
    out: Path,
    one: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    workers: int,
) -> int:
    """Ask every request that has no answered row in ``out`` yet, appending each reply as it arrives.

    A row with an error is asked again on the next run; the file keeps every attempt, the last one counts.
    Returns the number of requests sent.
    """
    answered = {k for k, r in last_replies(out).items() if r['error'] is None}
    todo = [r for r in records if (r['id'], r['form']) not in answered]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('a', encoding='utf-8') as sink, ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(one, r) for r in todo]):
            sink.write(json.dumps(fut.result(), ensure_ascii=False) + '\n')
            sink.flush()
    return len(todo)


# ---------------------------------------------------------------- the quiet hold


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile ``q`` (0 to 100) of ``values``."""
    ranked = sorted(values)
    rank = max(1, -(-len(ranked) * q // 100))
    return ranked[int(rank) - 1]


def compute_apps_command(gpu: int) -> list[str]:
    return [
        'nvidia-smi',
        '--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid',
        '--format=csv,noheader,nounits',
        '-i',
        str(gpu),
    ]


def parse_compute_apps(text: str) -> list[dict[str, Any]]:
    """The rows of ``--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid`` (csv, no units)."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        pid, name, used, uuid = (cell.strip() for cell in line.split(','))
        rows.append({'pid': int(pid), 'name': name, 'used_mib': int(used), 'gpu_uuid': uuid})
    return rows


def gpu_processes(gpu: int) -> list[dict[str, Any]]:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell, nvidia-smi from PATH
        compute_apps_command(gpu), capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=True
    )
    return parse_compute_apps(done.stdout)


def hold(args: argparse.Namespace) -> int:
    """Per client count, 3 repetitions: p50 and p95 seconds per question, the load average and the
    resident memory of every process on the GPU after the requests (the engine stays loaded)."""
    records = load_requests(Path(args.requests))[: args.questions]
    client = make_client(args.base_url, timeout=args.timeout, max_retries=args.max_retries)
    errors = api_errors()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('a', encoding='utf-8') as sink:
        for workers in args.workers:
            for repeat in range(1, HOLD_REPEATS + 1):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    rows = list(
                        pool.map(
                            lambda r: complete(
                                client, args.model, r, thinking_off=args.no_thinking, errors=errors
                            ),
                            records,
                        )
                    )
                seconds = [r['seconds'] for r in rows if r['error'] is None]
                row = {
                    'workers': workers,
                    'repeat': repeat,
                    'questions': len(rows),
                    'errors': sum(1 for r in rows if r['error'] is not None),
                    'p50_s': percentile(seconds, 50) if seconds else None,
                    'p95_s': percentile(seconds, 95) if seconds else None,
                    'load_average_1m': os.getloadavg()[0],
                    'gpu_processes': gpu_processes(args.gpu),
                }
                sink.write(json.dumps(row) + '\n')
                sink.flush()
    return 0


# ---------------------------------------------------------------- the commands


def load_requests(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def build(args: argparse.Namespace) -> int:
    vocab = json.loads((SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    ix = sp.build_index(vocab)
    source = 'sentences' if args.sentences else 'questions'
    items = [
        json.loads(line)
        for line in (SETS / f'{source}_{args.set}.jsonl').read_text(encoding='utf-8').splitlines()
        if line
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as sink:
        for item in items[: args.limit]:
            if args.sentences:
                rec = build_arm_b_record(item, vocab, ix, use_dateparser=args.dateparser)
            else:
                rec = build_record(item, vocab, ix, form=args.form, use_dateparser=args.dateparser)
            sink.write(json.dumps({**rec, 'set': args.set}, ensure_ascii=False) + '\n')
    return 0


def send(args: argparse.Namespace) -> int:
    records = load_requests(Path(args.requests))
    out = Path(args.out)
    if args.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('w', encoding='utf-8') as sink:
            for rec in records:
                kwargs = request_kwargs(rec, args.model, thinking_off=args.no_thinking)
                sink.write(json.dumps(kwargs, ensure_ascii=False) + '\n')
        return 0
    client = make_client(args.base_url, timeout=args.timeout, max_retries=args.max_retries)
    errors = api_errors()

    def one(rec: dict[str, Any]) -> dict[str, Any]:
        return complete(client, args.model, rec, thinking_off=args.no_thinking, errors=errors)

    sent = send_all(records, out, one, workers=args.workers)
    sys.stdout.write(f'sent {sent} of {len(records)} requests to {out}\n')
    return 0


def _add_client_options(p: argparse.ArgumentParser) -> None:
    p.add_argument('--requests', required=True, help='the JSONL that build wrote')
    p.add_argument('--model', required=True, help='the served model name')
    p.add_argument(
        '--no-thinking', action='store_true', help='send enable_thinking false (Qwen models)'
    )
    p.add_argument('--base-url', default='http://127.0.0.1:4612/v1')
    p.add_argument('--timeout', type=float, default=CLIENT_TIMEOUT_S, help='seconds, per request')
    p.add_argument('--max-retries', type=int, default=CLIENT_RETRIES)
    p.add_argument('--out', required=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write the requests of a question set (no model needed)')
    b.add_argument('--set', required=True, choices=['tune', 'heldout'])
    b.add_argument('--form', default='json_object', choices=FORMS)
    b.add_argument(
        '--sentences',
        action='store_true',
        help="arm B of RQ1: the sentence set as the product's rule path sends it (json_object, no placeholders)",
    )
    b.add_argument('--limit', type=int, default=100)
    b.add_argument('--dateparser', action=argparse.BooleanOptionalAction, default=True)
    b.add_argument('--out', required=True)
    s = sub.add_parser(
        'send', help='send the requests; resumable; or write the bodies with --dry-run'
    )
    _add_client_options(s)
    s.add_argument('--workers', type=int, default=1)
    s.add_argument('--dry-run', action='store_true')
    h = sub.add_parser('hold', help='latency at 1 and 4 clients and GPU memory per process')
    _add_client_options(h)
    h.add_argument('--gpu', type=int, required=True, help='the GPU index nvidia-smi lists')
    h.add_argument('--workers', type=int, nargs='+', default=[1, 4])
    h.add_argument('--questions', type=int, default=HOLD_QUESTIONS)
    args = p.parse_args(argv)
    return {'build': build, 'send': send, 'hold': hold}[args.cmd](args)


if __name__ == '__main__':
    raise SystemExit(main())
