"""Run RQ4, arm A and the training text of arm B: machine translation with two published translators.

* ``madlad``: MADLAD-400 3B MT (https://arxiv.org/abs/2309.04662, card https://huggingface.co/google/madlad400-3b-mt):
  the target language is a ``<2xx>`` token in front of the source text, generation is ``T5ForConditionalGeneration.generate``.
* ``vlm``: the catalogue vision model used text only through the vLLM OpenAI-compatible server the coordinator starts
  under the compose project ``op-ch10-vlm`` (https://docs.vllm.ai/en/v0.19.1/serving/openai_compatible_server.html), called
  with the ``openai`` client's own ``timeout`` and ``max_retries`` (https://github.com/openai/openai-python#retries).
  The model's id is read from ``examples/vlm/catalog.tsv`` at run time (``--vlm-id``); nothing here names it.

    translate.py queries --translator madlad --captions-zip Z --out-dir O --device cuda:0
    translate.py queries --translator vlm --vlm-id ID --base-url http://HOST:PORT/v1 --captions-zip Z --out-dir O
    translate.py train --train-captions C.jsonl --languages es,fr,de,pt,zh --out-dir O --device cuda:0

``queries`` writes ``texts/A_<translator>.jsonl`` (the English text of every non-English query, for ``vectors.py embed``)
and ``translations/timing_<translator>.json`` (seconds per query: p50 and p95 of 3 repetitions at batch 1 or 1 client, the
load average beside each). ``train`` writes ``translations/train_<lang>.jsonl`` per language (a finished language is skipped).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.multilingual import vectors


if TYPE_CHECKING:
    from collections.abc import Sequence

MADLAD_ID = 'google/madlad400-3b-mt'
MADLAD_REVISION = 'fa184c675da0b5c9e1c8694fccd4e12e2d422094'
CATALOGUE = _REPO_ROOT / 'examples' / 'vlm' / 'catalog.tsv'
MAX_NEW_TOKENS = 96
QUERY_BEAMS = 4
TRAIN_BEAMS = 1
TIMING_SAMPLE = 200
TIMING_REPEATS = 3
CLIENT_TIMEOUT_S = 60.0
CLIENT_RETRIES = 2
REPLY_TOKENS = 128
VLM_CONCURRENCY = 32  # vLLM batches continuously; KV cache use was 1% at 8 clients
JSON_SUFFIX = ' Reply with a JSON object {"english": "..."}.'

LANGUAGE_NAMES = {
    'ar': 'Arabic', 'bn': 'Bengali', 'cs': 'Czech', 'da': 'Danish', 'de': 'German', 'el': 'Greek',
    'en': 'English', 'es': 'Spanish', 'fa': 'Persian', 'fi': 'Finnish', 'fil': 'Filipino',
    'fr': 'French', 'he': 'Hebrew', 'hi': 'Hindi', 'hr': 'Croatian', 'hu': 'Hungarian',
    'id': 'Indonesian', 'it': 'Italian', 'ja': 'Japanese', 'ko': 'Korean', 'mi': 'Maori',
    'nl': 'Dutch', 'no': 'Norwegian', 'pl': 'Polish', 'pt': 'Portuguese', 'quz': 'Cusco Quechua',
    'ro': 'Romanian', 'ru': 'Russian', 'sv': 'Swedish', 'sw': 'Swahili', 'te': 'Telugu',
    'th': 'Thai', 'tr': 'Turkish', 'uk': 'Ukrainian', 'vi': 'Vietnamese', 'zh': 'Chinese',
}  # fmt: skip


# ------------------------------------------------------------------ pure parts


def madlad_prompt(target: str, text: str) -> str:
    """The model card's input: ``<2xx>`` (target language) in front of the source sentence."""
    return f'<2{target}> {text}'


def require_target_token(tokenizer: Any, codes: Sequence[str]) -> None:
    """Refuse a language MADLAD has no ``<2xx>`` token for, before any batch is run."""
    bad = [c for c in codes if tokenizer.convert_tokens_to_ids(f'<2{c}>') == tokenizer.unk_token_id]
    if bad:
        raise ValueError(f'MADLAD has no <2xx> token for: {", ".join(bad)}')


def length_batches(texts: Sequence[str], size: int) -> list[list[int]]:
    """Indexes in batches of similar length (less padding), every index once."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    return [order[i : i + size] for i in range(0, len(order), size)]


def vlm_request(model: str, lang: str, text: str) -> dict[str, Any]:
    """Arguments of ``client.chat.completions.create``: text only, greedy, thinking off, bounded, JSON object reply.

    In free text the served model plans out loud and never reaches the translation (30 Nov, RQ4 note, Deviation);
    ``json_object`` (https://docs.vllm.ai/en/latest/features/structured_outputs.html) is the form RQ12 measured.
    """
    name = LANGUAGE_NAMES[lang]
    return {
        'model': model,
        'messages': [
            {
                'role': 'system',
                'content': f"Translate the user's {name} text to English. Reply with the English translation only."
                + JSON_SUFFIX,
            },
            {'role': 'user', 'content': text},
        ],
        'temperature': 0,
        'max_tokens': REPLY_TOKENS,
        'response_format': {'type': 'json_object'},
        'extra_body': {'chat_template_kwargs': {'enable_thinking': False}},
    }


def parse_reply(text: str | None) -> str:
    """The ``english`` of a reply that is one JSON object with a non-empty string ``english``, else empty."""
    try:
        obj = json.loads(text or '')
    except ValueError:
        return ''
    value = obj.get('english') if isinstance(obj, dict) else None
    return ' '.join(value.split()) if isinstance(value, str) else ''


def catalogue_row(path: Path, row_id: str) -> dict[str, str]:
    """One row of the VLM catalogue by id (the first non-comment line names the columns)."""
    with path.open(encoding='utf-8', newline='') as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith('#')]
    for row in csv.DictReader(lines, delimiter='\t'):
        if row['id'] == row_id:
            return row
    raise KeyError(f'no catalogue row {row_id!r} in {path}')


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def timing_row(latencies: Sequence[float]) -> dict[str, float]:
    return {
        'n': len(latencies),
        'p50_s': statistics.median(latencies),
        'p95_s': percentile(latencies, 0.95),
        'load_average_1m': os.getloadavg()[0],
    }


# ------------------------------------------------------------------ MADLAD (research venv, GPU)


class Madlad:
    """The model and tokenizer, loaded once at the pinned revision in bfloat16."""

    def __init__(self, device: str) -> None:
        import torch
        import transformers

        self.device = device
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            MADLAD_ID, revision=MADLAD_REVISION
        )
        self.model = transformers.T5ForConditionalGeneration.from_pretrained(
            MADLAD_ID, revision=MADLAD_REVISION, dtype=torch.bfloat16, device_map=device
        )

    def translate(self, texts: Sequence[str], target: str, batch: int, beams: int) -> list[str]:
        import torch

        out = [''] * len(texts)
        for idx in length_batches(texts, batch):
            enc = self.tokenizer(
                [madlad_prompt(target, texts[i]) for i in idx],
                return_tensors='pt', padding=True, truncation=True, max_length=128,
            ).to(self.device)  # fmt: skip
            with torch.inference_mode():
                gen = self.model.generate(**enc, num_beams=beams, max_new_tokens=MAX_NEW_TOKENS)
            for i, text in zip(
                idx, self.tokenizer.batch_decode(gen, skip_special_tokens=True), strict=True
            ):
                out[i] = text.strip()
        return out

    def time_single(self, texts: Sequence[str], target: str) -> list[float]:
        """Seconds per query at batch 1, as a search job in the product would run it."""
        import torch

        latencies = []
        for text in texts:
            start = time.perf_counter()
            self.translate([text], target, 1, QUERY_BEAMS)
            if str(self.device).startswith('cuda'):
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)
        return latencies


# ------------------------------------------------------------------ the catalogue model (text only)


def make_client(base_url: str) -> Any:
    import openai

    return openai.OpenAI(
        base_url=base_url, api_key='EMPTY', timeout=CLIENT_TIMEOUT_S, max_retries=CLIENT_RETRIES
    )


def vlm_translate(
    client: Any, model: str, rows: Sequence[dict[str, Any]], concurrency: int
) -> tuple[list[str], list[float]]:
    """Reply text and seconds per request, in the order of ``rows``."""

    def one(row: dict[str, Any]) -> tuple[str, float]:
        start = time.perf_counter()
        resp = client.chat.completions.create(**vlm_request(model, row['lang'], row['text']))
        return parse_reply(resp.choices[0].message.content), time.perf_counter() - start

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, rows))
    return [r[0] for r in results], [r[1] for r in results]


def vlm_translate_resumable(
    client: Any, model: str, rows: list[dict[str, Any]], concurrency: int, partial: Path
) -> None:
    """Set ``row['text']`` on every row; a row already in ``partial`` is not sent again.

    One JSON line (key, text, raw reply) is appended per finished row, so a timeout loses nothing.
    """
    done = {r['key']: r['text'] for r in vectors.read_jsonl(partial)} if partial.is_file() else {}
    todo = [r for r in rows if r['key'] not in done]
    for r in rows:
        if r['key'] in done:
            r['text'] = done[r['key']]
    partial.parent.mkdir(parents=True, exist_ok=True)

    def one(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
        resp = client.chat.completions.create(**vlm_request(model, row['lang'], row['source']))
        return row, resp.choices[0].message.content or ''

    with (
        ThreadPoolExecutor(max_workers=concurrency) as pool,
        partial.open('a', encoding='utf-8') as f,
    ):
        for fut in as_completed([pool.submit(one, r) for r in todo]):
            row, raw = fut.result()
            row['text'] = parse_reply(raw)
            f.write(
                json.dumps({'key': row['key'], 'text': row['text'], 'raw': raw}, ensure_ascii=False)
                + '\n'
            )
            f.flush()


# ------------------------------------------------------------------ commands


def _cmd_queries(args: argparse.Namespace) -> int:
    status, queries, report = vectors.load_data(args)
    del status
    sys.stdout.write(json.dumps(report) + '\n')
    rows = [
        {'key': q.key, 'image_id': q.image_id, 'lang': q.lang, 'source': q.text}
        for lang, qs in queries.items()
        if lang != vectors.ENGLISH
        for q in qs
    ]
    if args.limit:
        rows = rows[: args.limit]
    out_dir = args.out_dir or vectors.env_path('MULTILINGUAL_OUT')
    sample = rows[:: max(1, len(rows) // TIMING_SAMPLE)][:TIMING_SAMPLE]
    timing: dict[str, Any] = {'sample': len(sample), 'repetitions': []}
    if args.translator == 'madlad':
        engine = Madlad(args.device)
        langs = sorted({r['lang'] for r in rows})
        require_target_token(engine.tokenizer, ['en'])
        for lang in langs:
            idx = [i for i, r in enumerate(rows) if r['lang'] == lang]
            done = engine.translate([rows[i]['source'] for i in idx], 'en', args.batch, QUERY_BEAMS)
            for i, text in zip(idx, done, strict=True):
                rows[i]['text'] = text
            sys.stdout.write(f'madlad {lang}: {len(idx)} translated\n')
        for _ in range(TIMING_REPEATS):
            lat = [
                x
                for lang in sorted({r['lang'] for r in sample})
                for x in engine.time_single(
                    [r['source'] for r in sample if r['lang'] == lang], 'en'
                )
            ]
            timing['repetitions'].append(timing_row(lat))
    else:
        row = catalogue_row(CATALOGUE, args.vlm_id)
        timing['model'] = {
            'id': row['id'],
            'hf_repo': row['hf_repo'],
            'revision': row['revision'],
            'licence': row['licence'],
        }
        client = make_client(args.base_url)
        tdir = out_dir / 'translations'
        timing_path = tdir / f'timing_{args.translator}.json'
        earlier = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
        if len(earlier.get('repetitions', [])) >= TIMING_REPEATS:
            timing['repetitions'] = earlier['repetitions']
        else:
            for _ in range(TIMING_REPEATS):
                _, lat = vlm_translate(
                    client,
                    args.vlm_id,
                    [{'lang': r['lang'], 'text': r['source']} for r in sample],
                    1,
                )
                timing['repetitions'].append(timing_row(lat))
        partial = out_dir / 'texts' / f'A_{args.translator}.partial.jsonl'
        vlm_translate_resumable(client, args.vlm_id, rows, args.concurrency, partial)
        timing['empty_replies'] = sum(1 for r in rows if not r['text'])
    name = f'A_{args.translator}'
    vectors.write_jsonl(out_dir / 'texts' / f'{name}.jsonl', rows)
    tdir = out_dir / 'translations'
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f'timing_{args.translator}.json').write_text(json.dumps(timing, indent=1))
    sys.stdout.write(f'{len(rows)} translated queries -> {out_dir / "texts" / (name + ".jsonl")}\n')
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or vectors.env_path('MULTILINGUAL_OUT')
    rows = vectors.read_jsonl(args.train_captions)
    texts = [r['caption'] for r in rows]
    langs = [c for c in args.languages.split(',') if c]
    engine = Madlad(args.device)
    require_target_token(engine.tokenizer, langs)
    tdir = out_dir / 'translations'
    for lang in langs:
        target = tdir / f'train_{lang}.jsonl'
        if target.is_file():
            sys.stdout.write(f'{lang}: already translated, skipped\n')
            continue
        start = time.perf_counter()
        done = engine.translate(texts, lang, args.batch, TRAIN_BEAMS)
        vectors.write_jsonl(
            target,
            (
                {
                    'image_id': r['image_id'],
                    'flickr_id': r['flickr_id'],
                    'split': r['split'],
                    'lang': lang,
                    'english': r['caption'],
                    'text': t,
                }
                for r, t in zip(rows, done, strict=True)
            ),
        )
        sys.stdout.write(f'{lang}: {len(done)} captions in {time.perf_counter() - start:.0f}s\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('queries', help='arm A: translate the XM3600 queries to English')
    vectors.add_data_args(p)
    p.add_argument('--translator', choices=['madlad', 'vlm'], required=True)
    p.add_argument(
        '--vlm-id', help='catalogue row id of the text-only translator (read from the catalogue)'
    )
    p.add_argument('--base-url', help='OpenAI-compatible endpoint of the served catalogue model')
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--concurrency', type=int, default=VLM_CONCURRENCY)
    p.add_argument('--limit', type=int, default=0, help='only the first N queries (a dry run)')
    p.set_defaults(fn=_cmd_queries)
    p = sub.add_parser(
        'train', help='arm B: translate the English training captions into the languages'
    )
    p.add_argument(
        '--train-captions', type=Path, required=True, help='jsonl from distil.py prepare'
    )
    p.add_argument('--languages', default=','.join(vectors.DEFAULT_LANGUAGES))
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=128)
    p.set_defaults(fn=_cmd_train)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == 'queries' and args.translator == 'vlm' and not (args.vlm_id and args.base_url):
        raise SystemExit('--translator vlm needs --vlm-id and --base-url')
    return int(args.fn(args))


if __name__ == '__main__':
    raise SystemExit(main())
