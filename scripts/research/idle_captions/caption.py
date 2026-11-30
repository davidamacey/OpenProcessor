"""Run RQ6: write one short caption per photo (resumable, bounded) and measure what a caption costs.

Two backends, one output format (one JSONL per caption source, one record per photo):

* ``openai``: a vision model behind an OpenAI-compatible endpoint (the vLLM container ``op-ch10-vlm``), one chat
  request per photo with the fixed prompt. The catalogue id is given with ``--tag``; the served name with ``--model``.
* ``florence``: Florence-2-base in process, tasks ``<CAPTION>`` and ``<DETAILED_CAPTION>`` (it is a task-prompted
  encoder-decoder, not a chat model, so it has no chat endpoint).

``write`` captions the photos the pin lists as present (a photo the pin records as missing is never given a
caption); a key with a caption is skipped on a rerun, a key whose last record is an error is asked again, and
``--max-seconds`` stops the run cleanly. ``hold`` is the quiet-card measurement: photos per second per source,
three repetitions, the load average and the card memory beside each; it runs under ``oplock.sh exclusive``.
``--dry-run`` builds the photo list and the request bodies and calls no model (no ``openai`` import).

The openai backend asks for a JSON object (``response_format`` ``json_object``, the prompt plus ``JSON_SUFFIX``): in
free text the served model plans out loud in the reply and never reaches the caption (30 Nov, RQ6 note, Deviation).

Docs read: vLLM structured outputs (https://docs.vllm.ai/en/latest/features/structured_outputs.html); vLLM OpenAI-compatible server (https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html,
chat completions with ``image_url`` parts, ``chat_template_kwargs`` through ``extra_body``); openai-python README
(client ``timeout``, ``max_retries``); Florence-2 model card https://huggingface.co/microsoft/Florence-2-base and the
transformers page https://huggingface.co/docs/transformers/model_doc/florence2 (``Florence2ForConditionalGeneration``,
``processor(text=<task>, images=...)``, ``generate(num_beams=3)``, ``post_process_generation(task=..., image_size=...)``).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import resource
import statistics
import subprocess  # nosec B404  fixed argv for nvidia-smi
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.lookup.ask import PREVIEW_LONG_SIDE, done_keys, preview_jpeg


PROMPT = (
    'Describe this photo in one short sentence of at most 20 words. '
    'Name the main objects, the setting and what is happening.'
)
JSON_SUFFIX = ' Reply with a JSON object {"caption": "..."}.'
MAX_TOKENS = 64
REQUEST_TIMEOUT_S = 90.0
MAX_RETRIES = 2
DEFAULT_MAX_SECONDS = 4800  # the card stops a run that passes 80 GPU minutes
FLORENCE_TASKS = {'caption': '<CAPTION>', 'detailed': '<DETAILED_CAPTION>'}
FLORENCE_ID = 'florence-community/Florence-2-base'
FLORENCE_SOURCE = 'florence2-base'
HOLD_PHOTOS = 60
HOLD_WARMUP = 5
HOLD_REPETITIONS = 3
HOLD_MAX_SECONDS = (
    150.0  # per repetition: warm-up + 3 x 150 s stays inside the 10-minute exclusive window
)


class CaptionError(Exception):
    """One photo could not be captioned (recorded, asked again on the next run)."""


@dataclass(frozen=True)
class Photo:
    image_id: str
    path: Path


Captioner = Callable[[Photo], str]


@dataclass
class WriteResult:
    written: int = 0
    failed: int = 0
    skipped: int = 0
    stopped_on_time: bool = False


def present_photos(
    manifest: dict[str, Any], images_dir: Path
) -> tuple[list[Photo], list[str], list[str]]:
    """The photos to caption, the ids the pin records as missing and the ids pinned present but not on disk.

    A missing photo is never captioned or invented; a pinned file that is not on disk is reported too.
    """
    present: list[Photo] = []
    missing: list[str] = []
    unreadable: list[str] = []
    for p in sorted(manifest['photos'], key=lambda r: r['image_id']):
        if p['source'] == 'missing':
            missing.append(p['image_id'])
            continue
        path = images_dir / f'{p["image_id"]}.jpg'
        if path.is_file():
            present.append(Photo(p['image_id'], path))
        else:
            unreadable.append(p['image_id'])
    return present, missing, unreadable


def clean_caption(text: str) -> str:
    """The first non-empty line, whitespace collapsed, wrapping quotes removed."""
    for raw in text.splitlines():
        line = ' '.join(raw.split()).strip('"\'` ')
        if line:
            return line
    return ''


def parse_json_caption(text: str) -> str:
    """The ``caption`` of a reply that is one JSON object with a non-empty string ``caption``."""
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    value = obj.get('caption') if isinstance(obj, dict) else None
    caption = ' '.join(value.split()) if isinstance(value, str) else ''
    if not caption:
        raise CaptionError('unusable reply')
    return caption


def build_body(
    jpeg: bytes, model: str, prompt: str, max_tokens: int, extra: dict[str, Any] | None
) -> dict[str, Any]:
    url = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
    body: dict[str, Any] = {
        'model': model,
        'messages': [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': prompt + JSON_SUFFIX},
                    {'type': 'image_url', 'image_url': {'url': url}},
                ],
            }
        ],
        'temperature': 0,
        'max_tokens': max_tokens,
        'response_format': {'type': 'json_object'},
    }
    if extra:
        body['extra_body'] = {'chat_template_kwargs': extra}
    return body


def dry_run_bodies(
    photos: list[Photo],
    model: str,
    source: str,
    prompt: str,
    max_tokens: int,
    extra: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    return [
        {
            'key': p.image_id,
            'source': source,
            'body': build_body(preview_jpeg(p.path), model, prompt, max_tokens, extra),
        }
        for p in photos
    ]


def load_captions(path: Path) -> dict[str, str]:
    """image id -> caption; the last record of a key decides (an error record removes an earlier caption)."""
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get('error') or not r.get('caption'):
                    out.pop(r['key'], None)
                else:
                    out[r['key']] = r['caption']
    return out


def write_captions(
    photos: list[Photo],
    captioner: Captioner,
    out: Path,
    *,
    source: str,
    max_seconds: float,
    parse: Callable[[str], str] = clean_caption,
    keep_raw: bool = False,
) -> WriteResult:
    """Caption every photo with no caption yet; append one record each; stop at ``max_seconds``.

    ``parse`` turns the reply into the caption (empty or a ``CaptionError`` makes an error row); ``keep_raw``
    stores the reply text in the row so an unusable reply can be seen later.
    """
    res = WriteResult()
    skip = done_keys(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    with out.open('a') as f:
        for p in photos:
            if p.image_id in skip:
                res.skipped += 1
                continue
            if time.monotonic() - t_start >= max_seconds:
                res.stopped_on_time = True
                break
            rec: dict[str, Any] = {'key': p.image_id, 'source': source}
            t0 = time.monotonic()
            try:
                reply = captioner(p)
                if keep_raw:
                    rec['raw'] = reply
                text = parse(reply)
                if not text:
                    raise CaptionError('empty reply')
                rec['caption'] = text
                res.written += 1
            except CaptionError as exc:
                rec['error'] = str(exc)[:300]
                res.failed += 1
            rec['seconds'] = round(time.monotonic() - t0, 3)
            f.write(json.dumps(rec) + '\n')
            f.flush()
    return res


class EndpointCaptioner:
    """One chat request per photo against an OpenAI-compatible vLLM endpoint."""

    def __init__(
        self, base_url: str, model: str, extra: dict[str, Any] | None, prompt: str = PROMPT
    ) -> None:
        from openai import OpenAI, OpenAIError

        self._error = OpenAIError
        self._client = OpenAI(
            base_url=base_url, api_key='EMPTY', timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES
        )
        self._model, self._extra, self._prompt = model, extra, prompt

    def __call__(self, photo: Photo) -> str:
        body = build_body(
            preview_jpeg(photo.path), self._model, self._prompt, MAX_TOKENS, self._extra
        )
        try:
            r = self._client.chat.completions.create(**body)
            return r.choices[0].message.content or ''
        except (self._error, IndexError) as exc:
            raise CaptionError(f'{type(exc).__name__}: {exc}') from exc


class FlorenceModel:
    """Florence-2-base loaded once; ``captioner(task)`` is the callable of one task."""

    def __init__(self, hf_id: str, revision: str, device: str) -> None:
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self._dtype = torch.float16 if device.startswith('cuda') else torch.float32
        self._device = device
        self._model = Florence2ForConditionalGeneration.from_pretrained(
            hf_id, revision=revision, dtype=self._dtype, device_map=device
        )
        self._processor = AutoProcessor.from_pretrained(hf_id, revision=revision)

    def captioner(self, task: str) -> Captioner:
        import torch
        from PIL import Image

        def run(photo: Photo) -> str:
            image = Image.open(io.BytesIO(preview_jpeg(photo.path))).convert('RGB')
            inputs = self._processor(text=task, images=image, return_tensors='pt').to(
                self._device, self._dtype
            )
            with torch.inference_mode():
                ids = self._model.generate(**inputs, max_new_tokens=1024, num_beams=3)
            text = self._processor.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = self._processor.post_process_generation(text, task=task, image_size=image.size)
            return str(parsed[task])

        return run


def gpu_hours_per_100k(photos_per_s: float) -> float:
    if photos_per_s <= 0:
        raise ValueError('the rate must be positive')
    return 100_000 / photos_per_s / 3600


def hold_repetition(
    photos: list[Photo], captioner: Captioner, *, photos_n: int, max_seconds: float, workers: int
) -> dict[str, Any]:
    """One timed repetition: ``photos_n`` requests over the photo list (cycled), at most ``max_seconds``."""
    batch = list(islice(cycle(photos), photos_n))
    load_before = os.getloadavg()[0]
    t0 = time.monotonic()

    def one(p: Photo) -> bool:
        if time.monotonic() - t0 > max_seconds:
            return False
        try:
            return bool(captioner(p))
        except CaptionError:
            return False

    with ThreadPoolExecutor(max(1, workers)) as pool:
        ok = list(pool.map(one, batch))
    elapsed = time.monotonic() - t0
    done = sum(ok)
    return {
        'n': done,
        'errors': len(batch) - done,
        'seconds': round(elapsed, 3),
        'photos_per_s': done / elapsed if elapsed > 0 else 0.0,
        'load1_before': load_before,
        'load1_after': os.getloadavg()[0],
    }


def gpu_memory_mib(index: int) -> int | None:
    """Memory in use on one card, from ``nvidia-smi`` (None when it cannot be read)."""
    try:
        done = subprocess.run(  # nosec B603 B607  fixed argv, no shell
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', str(index)],
            capture_output=True, text=True, timeout=20, check=False,
        )  # fmt: skip
        return int(done.stdout.strip()) if done.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def hold_source(
    source: str, photos: list[Photo], captioner: Captioner, a: argparse.Namespace
) -> dict[str, Any]:
    for p in photos[:HOLD_WARMUP]:  # warm-up, not timed
        try:
            captioner(p)
        except CaptionError:
            break
    mem_before = gpu_memory_mib(a.gpu_index)
    reps = [
        hold_repetition(
            photos, captioner, photos_n=a.photos, max_seconds=a.rep_seconds, workers=a.workers
        )
        for _ in range(a.repetitions)
    ]
    rates = [r['photos_per_s'] for r in reps]
    median = statistics.median(rates)
    return {
        'source': source,
        'workers': a.workers,
        'preview_long_side': PREVIEW_LONG_SIDE,
        'repetitions': reps,
        'median_photos_per_s': median,
        'gpu_hours_per_100k': gpu_hours_per_100k(median) if median > 0 else None,
        'gpu_memory_mib_before': mem_before,
        'gpu_memory_mib_after': gpu_memory_mib(a.gpu_index),
        'process_max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }


def _slug(source: str) -> str:
    return source.replace(':', '_').replace('/', '_')


def _sources(a: argparse.Namespace) -> list[tuple[str, Captioner]]:
    if a.backend == 'florence':
        model = FlorenceModel(a.hf_id, a.revision, a.device)
        return [
            (f'{FLORENCE_SOURCE}:{t}', model.captioner(FLORENCE_TASKS[t]))
            for t in a.tasks.split(',')
        ]
    extra = json.loads(a.chat_template_kwargs) if a.chat_template_kwargs else None
    return [(a.tag, EndpointCaptioner(a.base_url, a.model, extra))]


def _photos(a: argparse.Namespace) -> list[Photo]:
    manifest = json.loads(a.manifest.read_text())
    present, missing, unreadable = present_photos(manifest, a.images_dir)
    print(
        f'{len(present)} photos to caption; {len(missing)} recorded missing in the pin (skipped); '
        f'{len(unreadable)} pinned present but not on disk (skipped)'
    )
    return present[: a.limit] if a.limit else present


def cmd_write(a: argparse.Namespace) -> int:
    photos = _photos(a)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        if a.backend == 'florence':
            print(f'dry run: florence tasks {a.tasks} over {len(photos)} photos (no model loaded)')
            return 0
        extra = json.loads(a.chat_template_kwargs) if a.chat_template_kwargs else None
        path = a.out_dir / f'dry_run_{_slug(a.tag)}.jsonl'
        recs = dry_run_bodies(photos, a.model, a.tag, PROMPT, MAX_TOKENS, extra)
        path.write_text(''.join(json.dumps(r) + '\n' for r in recs))
        print(f'dry run: {len(recs)} request bodies in {path}')
        return 0
    failed = 0
    for source, captioner in _sources(a):
        out = a.out_dir / f'captions_{_slug(source)}.jsonl'
        json_reply = a.backend == 'openai'
        r = write_captions(
            photos,
            captioner,
            out,
            source=source,
            max_seconds=a.max_seconds,
            parse=parse_json_caption if json_reply else clean_caption,
            keep_raw=json_reply,
        )
        print(
            f'{source}: wrote {r.written}, failed {r.failed}, already done {r.skipped}'
            f'{", stopped on the time bound" if r.stopped_on_time else ""}'
        )
        failed += r.failed + int(r.stopped_on_time)
    return 1 if failed else 0


def cmd_hold(a: argparse.Namespace) -> int:
    photos = _photos(a)
    if not photos:
        raise SystemExit('no photos to time')
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [hold_source(s, photos[: a.photos], c, a) for s, c in _sources(a)]
    path = a.out_dir / f'hold_{_slug(rows[0]["source"].split(":")[0])}.json'
    path.write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    return 0


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument('--backend', choices=('openai', 'florence'), required=True)
    p.add_argument(
        '--manifest', type=Path, default=_REPO_ROOT / 'scripts/datasets/manifests/xm3600.json'
    )
    p.add_argument('--images-dir', type=Path, required=True, help='the XM3600 images folder')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0, help='first N photos only (0 = all)')
    p.add_argument('--base-url', default='http://127.0.0.1:4612/v1')
    p.add_argument('--model', default='', help='served model name (openai backend)')
    p.add_argument('--tag', default='', help='catalogue id of the served model (openai backend)')
    p.add_argument('--chat-template-kwargs', help='JSON for the chat template (openai backend)')
    p.add_argument('--hf-id', default=FLORENCE_ID)
    p.add_argument('--revision', default='main', help='Hub revision to pin (florence backend)')
    p.add_argument('--tasks', default='caption,detailed', help='florence tasks: caption, detailed')
    p.add_argument(
        '--device', default='cuda:0', help='florence device; set CUDA_VISIBLE_DEVICES first'
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('write', help='caption the present photos (resumable)')
    _common(w)
    w.add_argument('--max-seconds', type=float, default=DEFAULT_MAX_SECONDS)
    w.add_argument('--dry-run', action='store_true', help='photo list and request bodies, no model')
    w.set_defaults(func=cmd_write)
    h = sub.add_parser('hold', help='quiet-card timing: run under oplock.sh exclusive')
    _common(h)
    h.add_argument('--photos', type=int, default=HOLD_PHOTOS, help='requests per repetition')
    h.add_argument('--repetitions', type=int, default=HOLD_REPETITIONS)
    h.add_argument('--rep-seconds', type=float, default=HOLD_MAX_SECONDS)
    h.add_argument('--workers', type=int, default=8, help='concurrent requests (1 for florence)')
    h.add_argument('--gpu-index', type=int, required=True, help='card index for the memory reading')
    h.set_defaults(func=cmd_hold)
    a = ap.parse_args(argv)
    if a.backend == 'openai' and not (a.model and a.tag):
        ap.error('the openai backend needs --model and --tag')
    return int(a.func(a))


if __name__ == '__main__':
    raise SystemExit(main())
