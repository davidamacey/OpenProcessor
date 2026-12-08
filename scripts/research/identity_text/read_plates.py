"""Run a reader on the plate boxes of a set and write predictions (run R7, steps P1 and P5).

    python -I read_plates.py openalpr <dataset_root> <out_dir> --readers todays,cct-s-v2-global-model \\
        --stack http://localhost:4603 [--limit N] [--device cpu|cuda]
    python -I read_plates.py setp <crops_dir> <out_dir> --readers ... [--vlm-url http://localhost:4622]
    python -I read_plates.py bench <dataset_root> <out_dir> --readers cct-s-v2-global-model --device cuda

``openalpr``: ``<dataset_root>/endtoend/{us,eu,br}/<photo>.txt`` holds one tab-separated row
``<photo>  x  y  w  h  text`` (pixels); the plate box is cut from the photo. ``setp``: ``<crops_dir>`` holds
``manifest.jsonl`` (rows ``{"ref", "file", "taken_utc"}``) written by ``detect_setp_plates.py`` and the crops;
the set P readings carry no truth (the reference is applied by ``evaluate.py``). A VLM reader needs ``--vlm-url``.
Predictions and truths (they hold plate strings) go only under ``artifacts_local/research/R7/``; nothing
here prints a plate string.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from scripts.research.identity_text import product, readers, score


if TYPE_CHECKING:
    from collections.abc import Sequence

REGIONS = ('us', 'eu', 'br')
TODAYS = 'todays'
BENCH_BATCHES = (1, 32)
BENCH_SECONDS = 30.0
BENCH_REPS = 3


@dataclass(frozen=True)
class Item:
    id: str
    region: str | None
    crop: np.ndarray
    truth: str | None


def _evenly(items: list[Any], limit: int | None) -> list[Any]:
    if limit is None or limit >= len(items):
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


_PHOTO_SUFFIXES = ('.jpg', '.jpeg', '.png')


def photo_path(folder: Path, name: str) -> Path:
    """The photo an annotation names. Some OpenALPR annotations name a ``.png`` that the set
    ships as ``.jpg``: fall back to the one file with the same stem and an image suffix."""
    named = folder / name
    if named.exists():
        return named
    stem = Path(name).stem
    found = [folder / f'{stem}{s}' for s in _PHOTO_SUFFIXES if (folder / f'{stem}{s}').exists()]
    if len(found) != 1:
        raise ValueError(f'no single photo for annotation stem in {folder.name}')
    return found[0]


def load_openalpr(root: Path, limit: int | None = None) -> list[Item]:
    rows: list[tuple[str, str, Path, tuple[int, int, int, int], str]] = []
    for region in REGIONS:
        for txt in sorted((root / 'endtoend' / region).glob('*.txt')):
            name, x, y, w, h, text = txt.read_text().strip().split('\t')
            rows.append(
                (
                    region,
                    txt.stem,
                    photo_path(root / 'endtoend' / region, name),
                    (int(x), int(y), int(w), int(h)),
                    text,
                )
            )
    items: list[Item] = []
    for region, stem, path, (x, y, w, h), text in _evenly(rows, limit):
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f'unreadable photo in {region}')
        x0, y0 = max(x, 0), max(y, 0)
        crop = img[y0 : y + h, x0 : x + w]
        if crop.size == 0:
            raise ValueError(f'empty plate box in {region}')
        items.append(Item(f'{region}/{stem}', region, crop, product.normalize(text)))
    return items


def load_setp(crops_dir: Path) -> list[Item]:
    """Every crop of the manifest, without truth (the two-model reference is applied by ``evaluate.py``)."""
    items = []
    for line in (crops_dir / 'manifest.jsonl').read_text().splitlines():
        row = json.loads(line)
        crop = cv2.imread(str(crops_dir / row['file']))
        if crop is None:
            raise ValueError('unreadable crop')
        items.append(Item(row['ref'], None, crop, None))
    return items


def make_reader(
    name: str,
    stack: str | None,
    device: str,
    vlm_url: str | None = None,
    args: argparse.Namespace | None = None,
) -> Any:
    if name == TODAYS:
        if not stack:
            raise ValueError("today's reader needs --stack (the running API's base URL)")
        return readers.StackReader(stack, headers=api_auth.headers_for(stack, args))
    if name in readers.VLM_STYLES:
        if not vlm_url:
            raise ValueError(f'{name} needs --vlm-url (the running vLLM server)')
        return readers.VlmReader(vlm_url, name)
    return readers.DedicatedReader(name, device)


def read_all(reader: Any, items: Sequence[Item]) -> list[readers.ReaderOutput]:
    if hasattr(reader, 'read_batch'):
        out: list[readers.ReaderOutput] = []
        for i in range(0, len(items), 32):
            out.extend(reader.read_batch([it.crop for it in items[i : i + 32]]))
        return out
    return [reader.read(it.crop) for it in items]


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    target = score.ensure_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    target.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()


def bench(reader: Any, items: Sequence[Item], batch: int) -> dict[str, float | int]:
    """Plates per second and per-call latency at one batch size: warm-up, then ``BENCH_SECONDS`` steady state."""
    crops = [it.crop for it in items]
    batch_crops = [crops[i % len(crops)] for i in range(batch)]
    for _ in range(5):
        reader.read_batch(batch_crops)
    times: list[float] = []
    start = time.perf_counter()
    while time.perf_counter() - start < BENCH_SECONDS:
        t0 = time.perf_counter()
        reader.read_batch(batch_crops)
        times.append(time.perf_counter() - t0)
    ms = np.array(times) * 1000.0
    return {
        'batch': batch,
        'calls': len(times),
        'rate_per_s': batch * len(times) / sum(times),
        'p50_ms': float(np.percentile(ms, 50)),
        'p95_ms': float(np.percentile(ms, 95)),
        'load_avg_1m': os.getloadavg()[0],
    }


def run_predictions(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if args.mode == 'openalpr':
        items = load_openalpr(Path(args.root), args.limit)
        truths = [{'id': it.id, 'region': it.region, 'truth': it.truth} for it in items]
        digest = write_jsonl(out / 'truth_openalpr.jsonl', truths)
        print(f'items {len(items)} truth sha256 {digest[:16]}')
    else:
        items = _evenly(load_setp(Path(args.root)), args.limit)
        print(f'items {len(items)}')
    for name in args.readers.split(','):
        reader = make_reader(name, args.stack, args.device, args.vlm_url, args)
        rows = [
            {
                'id': it.id,
                'reader': name,
                'text': o.text,
                'conf_min': o.conf_min,
                'conf_mean': o.conf_mean,
                'char_probs': list(o.char_probs) if o.char_probs else None,
                'conf_kind': o.conf_kind,
            }
            for it, o in zip(items, read_all(reader, items), strict=True)
        ]
        digest = write_jsonl(out / f'preds_{args.mode}_{name}.jsonl', rows)
        print(
            f'{name}: {len(rows)} readings, empty {sum(1 for r in rows if not r["text"])}, sha256 {digest[:16]}'
        )


def run_bench(args: argparse.Namespace) -> None:
    items = load_openalpr(Path(args.root), 200)
    rows: list[dict[str, Any]] = []
    for name in args.readers.split(','):
        reader = make_reader(name, args.stack, args.device, args=args)
        rows.extend(
            {'reader': name, 'device': args.device, 'rep': rep, **bench(reader, items, batch)}
            for batch in BENCH_BATCHES
            for rep in range(BENCH_REPS)
        )
    score.write_aggregates(Path(args.out) / f'bench_{args.device}.json', {'rows': rows})


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('mode', choices=['openalpr', 'setp', 'bench'])
    ap.add_argument('root', help='dataset root (openalpr, bench) or the crops folder (setp)')
    ap.add_argument('out', help='output folder under artifacts_local/research/R7')
    ap.add_argument('--readers', default=f'{TODAYS},{",".join(readers.DEDICATED_MODELS)}')
    ap.add_argument(
        '--stack', default=None, help="API base URL for today's reader, e.g. http://localhost:4603"
    )
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument(
        '--vlm-url',
        default=None,
        help='vLLM base URL for the VLM readers, e.g. http://localhost:4622',
    )
    ap.add_argument(
        '--limit', type=int, default=None, help='evenly spaced subset (dry run: at most 50)'
    )
    args = ap.parse_args(argv)
    (run_bench if args.mode == 'bench' else run_predictions)(args)


if __name__ == '__main__':
    main()
