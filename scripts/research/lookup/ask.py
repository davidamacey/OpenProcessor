"""Run RQ12: send each look-up photo and the fixed question to an OpenAI-compatible vLLM endpoint.

One request per photo, both request forms (``json_object``, ``json_schema``) on the 100 tune photos, the chosen form
on the 300 held-out. Raw replies go to one JSONL per (model, form, phase) and the run is resumable: a key that has a
reply is skipped, a key whose last record is an error is asked again. ``--dry-run`` builds the split and the request
bodies and sends nothing (no ``openai`` import, no network).

Docs read: vLLM OpenAI-compatible server and structured outputs
(https://docs.vllm.ai/en/v0.19.1/features/structured_outputs.html: ``response_format`` ``json_schema`` with
``name`` and ``schema``; ``json_object`` is the plain OpenAI form ``ask_json`` already sends) and the openai-python
README (client ``timeout`` and ``max_retries``, retried on connection errors, 408, 409, 429 and 5xx). The message
shape (system line, user text part, ``image_url`` data URL) follows ``VlmLabeler.prompt_visible``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.lookup import score


QUESTION = (
    'What is the main plant, animal or landmark in this photo? Answer with its common name, then its scientific '
    "name if it is a plant or animal, in at most 30 words; say 'not sure' if you cannot tell."
)
SYSTEM = 'You answer a question about an image with JSON only: {"name": str, "scientific_name": str, "sure": bool}.'
REPLY_SCHEMA = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'scientific_name': {'type': 'string'},
        'sure': {'type': 'boolean'},
    },
    'required': ['name', 'scientific_name', 'sure'],
    'additionalProperties': False,
}
FORMS = ('json_object', 'json_schema')
PREVIEW_LONG_SIDE = 1024
MAX_TOKENS = 256
REQUEST_TIMEOUT_S = 90.0
MAX_RETRIES = 2
DEFAULT_OUT = _REPO_ROOT / 'artifacts_local/research/ch10_RQ12'


def response_format(form: str) -> dict[str, Any]:
    if form == 'json_object':
        return {'type': 'json_object'}
    if form == 'json_schema':
        return {
            'type': 'json_schema',
            'json_schema': {'name': 'lookup_reply', 'schema': REPLY_SCHEMA},
        }
    raise ValueError(f'unknown form {form!r}')


def preview_jpeg(path: Path) -> bytes:
    from PIL import Image, ImageOps  # dry-run of the split needs no pillow

    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
    im.thumbnail((PREVIEW_LONG_SIDE, PREVIEW_LONG_SIDE))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=85)
    return buf.getvalue()


def build_body(
    jpeg: bytes, model: str, form: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    url = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
    body: dict[str, Any] = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': SYSTEM},
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': QUESTION},
                    {'type': 'image_url', 'image_url': {'url': url}},
                ],
            },
        ],
        'temperature': 0,
        'max_tokens': MAX_TOKENS,
        'response_format': response_format(form),
    }
    if extra:
        body['extra_body'] = {'chat_template_kwargs': extra}
    return body


def done_keys(path: Path) -> set[str]:
    """Keys whose last record has a reply (an error record is asked again)."""
    last: dict[str, bool] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                last[r['key']] = not r.get('error')
    return {k for k, ok in last.items() if ok}


def _record(item: score.Item, a: argparse.Namespace, form: str, phase: str) -> dict[str, Any]:
    return {
        'key': item.key,
        'set': item.set,
        'label': item.label,
        'model': a.tag,
        'form': form,
        'phase': phase,
    }


def run(a: argparse.Namespace) -> int:
    items = score.load_items(
        a.plantnet_manifest, a.plantnet_root, a.gldv2_manifest, a.gldv2_root, a.cub_root
    )
    tune, held = score.stratified_split(items)
    if a.phase == 'tune':
        todo, forms = tune, list(FORMS) if a.form == 'both' else [a.form]
    else:
        if a.form == 'both':
            raise SystemExit(
                'held-out phase needs one --form (the better one from the tune photos)'
            )
        todo, forms = held, [a.form]
    todo = todo[: a.limit] if a.limit else todo
    extra = json.loads(a.chat_template_kwargs) if a.chat_template_kwargs else None
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        path = a.out_dir / f'dry_run_{a.tag}_{a.phase}.jsonl'
        with path.open('w') as f:
            for form in forms:
                for it in todo:
                    body = build_body(preview_jpeg(it.path), a.model, form, extra)
                    f.write(json.dumps({**_record(it, a, form, a.phase), 'body': body}) + '\n')
        print(
            f'dry run: {len(todo) * len(forms)} bodies in {path} (split {len(tune)} tune / {len(held)} held-out)'
        )
        return 0
    from openai import OpenAI, OpenAIError

    client = OpenAI(
        base_url=a.base_url, api_key='EMPTY', timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES
    )
    failures = 0
    for form in forms:
        path = a.out_dir / f'raw_{a.tag}_{form}_{a.phase}.jsonl'
        skip = done_keys(path)
        with path.open('a') as f:
            for it in todo:
                if it.key in skip:
                    continue
                rec = _record(it, a, form, a.phase)
                t0 = time.monotonic()
                try:
                    r = client.chat.completions.create(
                        **build_body(preview_jpeg(it.path), a.model, form, extra)
                    )
                    rec |= {
                        'content': r.choices[0].message.content,
                        'finish_reason': r.choices[0].finish_reason,
                        'completion_tokens': r.usage.completion_tokens if r.usage else None,
                    }
                except (OpenAIError, IndexError) as exc:  # recorded, asked again on resume
                    rec['error'] = f'{type(exc).__name__}: {exc}'[:300]
                    failures += 1
                rec['seconds'] = round(time.monotonic() - t0, 3)
                f.write(json.dumps(rec) + '\n')
                f.flush()
    print(f'done; {failures} failed requests (rerun the same command to retry them)')
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    ap.add_argument('--base-url', default='http://127.0.0.1:4612/v1')
    ap.add_argument('--model', required=True, help='the served model name')
    ap.add_argument(
        '--tag', required=True, help='catalogue id, e.g. qwen3-vl-4b (names the output files)'
    )
    ap.add_argument('--phase', choices=('tune', 'heldout'), required=True)
    ap.add_argument('--form', choices=(*FORMS, 'both'), default='both')
    ap.add_argument('--chat-template-kwargs', help='JSON, e.g. {"enable_thinking": false} for Qwen')
    ap.add_argument('--limit', type=int, default=0, help='first N photos only (0 = all)')
    ap.add_argument('--dry-run', action='store_true', help='write the request bodies, send nothing')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        '--plantnet-manifest',
        type=Path,
        default=_REPO_ROOT / 'scripts/datasets/manifests/plantnet_subset.json',
    )
    ap.add_argument(
        '--gldv2-manifest',
        type=Path,
        default=_REPO_ROOT / 'scripts/datasets/manifests/gldv2_subset.json',
    )
    for k in score.DATA_ROOT_ARGS:
        ap.add_argument(f'--{k.replace("_", "-")}', type=Path, required=True)
    return run(ap.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
