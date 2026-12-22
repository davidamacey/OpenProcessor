#!/usr/bin/env python3
"""Draw the README hero from real ``POST /detect`` answers, and check the drawing.

For six public COCO val2017 pictures of ``scripts/datasets/manifests/coco_va_200.json``
(Attribution License) the script asks a running API for detections and draws each box with Pillow at
``round(x * W), round(y * H)`` of the original file. It writes into ``--out``:

* one PNG frame per picture, ``hero.gif`` and ``hero.webm`` (VP9, needs ``ffmpeg``) of the
  frames for the docs landing page (``docs-site/static/img/hero``), and
* ``hero_boxes.json``: every API answer verbatim, the rectangles drawn from it, and each picture's
  licence and source page for the credit line.

``--check DIR`` reads such a folder back and exits 1, naming the picture and box, unless every drawn
rectangle equals the one recomputed from the stored answer and at least 90 % of each picture's boxes
match a COCO ground-truth box of the same class name at IoU 0.5 or more. The annotations are
``--annotations``, else the pinned COCO archive (about 250 MB) downloaded into ``--cache``.

Render::

    .venv/bin/python scripts/docs/render_detect_hero.py --api http://localhost:4603 --out DIR

The API key is ``--api-key`` or ``$OP_API_KEY``.
"""

from __future__ import annotations

import argparse
import json
import subprocess  # nosec B404  only the TimeoutExpired of run_tool is named here
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from PIL import Image, ImageDraw, ImageFont


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.datasets import coco_fetch
from scripts.datasets._common import download, require_basename, write_json
from scripts.lib import api_auth, api_auth_httpx
from scripts.lib.ffmpeg_run import run_tool


if TYPE_CHECKING:
    from collections.abc import Sequence


MANIFEST = Path(__file__).resolve().parents[1] / 'datasets/manifests/coco_va_200.json'
# Large, unambiguous objects, all under the Attribution License.
IMAGE_IDS = (571264, 389933, 51309, 45070, 253386, 212226)
MIN_SCORE = 0.5
MIN_IOU = 0.5
MIN_PRECISION = 0.9
BOX_COLOR = (250, 204, 21)
BOX_WIDTH = 3
FRAME_MS = 2500
FFMPEG_TIMEOUT_S = 300
_EXIF_ORIENTATION = 0x0112


class RenderError(RuntimeError):
    """A picture or an answer the hero cannot be drawn from."""


def manifest_rows() -> list[dict[str, Any]]:
    """The manifest rows of :data:`IMAGE_IDS`, in that order."""
    by_id = {r['image_id']: r for r in json.loads(MANIFEST.read_text(encoding='utf-8'))}
    return [by_id[i] for i in IMAGE_IDS]


def pixel_rect(detection: dict[str, Any], width: int, height: int) -> list[int]:
    """A normalised ``/detect`` box in the pixels of the original ``width x height`` file."""
    return [
        round(detection['x1'] * width),
        round(detection['y1'] * height),
        round(detection['x2'] * width),
        round(detection['y2'] * height),
    ]


def _open_original(path: Path) -> Image.Image:
    with Image.open(path) as image:
        orientation = image.getexif().get(_EXIF_ORIENTATION, 1)
        if orientation != 1:
            # The answer is in the upright frame and this file's pixels are not.
            msg = f'{path.name}: EXIF orientation {orientation}; only upright files are drawn'
            raise RenderError(msg)
        return image.convert('RGB')


def _draw(image: Image.Image, drawn: list[dict[str, Any]]) -> Image.Image:
    frame = image.copy()
    pen = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=max(12, min(frame.size) // 32))
    for box in drawn:
        x1, y1, x2, y2 = box['rect']
        pen.rectangle((x1, y1, x2, y2), outline=BOX_COLOR, width=BOX_WIDTH)
        label = f'{box["class_name"]} {box["confidence"]:.2f}'
        left, top, right, bottom = pen.textbbox((0, 0), label, font=font)
        width, height = right - left + 6, bottom - top + 6
        # Above the box, or inside it at the top edge of the picture.
        y = y1 - height if y1 >= height else y1
        pen.rectangle((x1, y, x1 + width, y + height), fill=BOX_COLOR)
        pen.text((x1 + 3 - left, y + 3 - top), label, fill=(0, 0, 0), font=font)
    return frame


def _on_one_canvas(frames: list[Image.Image]) -> list[Image.Image]:
    """The frames centred on canvases of one size, as an animation needs them."""
    size = (max(f.width for f in frames), max(f.height for f in frames))
    canvases = []
    for frame in frames:
        canvas = Image.new('RGB', size, (9, 9, 11))
        canvas.paste(frame, ((size[0] - frame.width) // 2, (size[1] - frame.height) // 2))
        canvases.append(canvas)
    return canvases


def _write_gif(canvases: list[Image.Image], path: Path) -> None:
    """https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif"""
    canvases[0].save(
        path, save_all=True, append_images=canvases[1:], duration=FRAME_MS, loop=0, optimize=True
    )


def _write_webm(canvases: list[Image.Image], path: Path) -> None:
    """The same canvases as a VP9 video, ``FRAME_MS`` each, at constant quality
    (https://developers.google.com/media/vp9/bitrate-modes). 4:2:0 needs even sides."""
    with tempfile.TemporaryDirectory() as work:
        for i, canvas in enumerate(canvases):
            canvas.save(Path(work) / f'{i:02d}.png')
        argv = [
            'ffmpeg', '-nostdin', '-loglevel', 'error', '-y',
            '-framerate', f'1000/{FRAME_MS}', '-i', str(Path(work) / '%02d.png'),
            '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=10,format=yuv420p',
            '-t', f'{FRAME_MS * len(canvases) / 1000:.2f}',
            '-c:v', 'libvpx-vp9', '-b:v', '0', '-crf', '32', '-an', str(path),
        ]  # fmt: skip
        try:
            done = run_tool(argv, FFMPEG_TIMEOUT_S, stdin_devnull=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            msg = f'{path.name}: ffmpeg did not run: {exc}'
            raise RenderError(msg) from exc
    if done.returncode != 0:
        msg = f'{path.name}: ffmpeg failed: {done.stderr.strip()}'
        raise RenderError(msg)


def render(
    client: httpx.Client, api: str, rows: list[dict[str, Any]], originals: Path, out: Path
) -> None:
    """Ask ``api`` about every row's file in ``originals`` and write the hero into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    frames: list[Image.Image] = []
    for row in rows:
        name = require_basename(row['file_name'])
        image = _open_original(originals / name)
        response = client.post(
            f'{api}/detect',
            params={'confidence': MIN_SCORE},
            files={'image': (name, (originals / name).read_bytes(), 'image/jpeg')},
        )
        response.raise_for_status()
        answer = response.json()
        drawn = [
            {
                'class_name': d['class_name'],
                'confidence': d['confidence'],
                'rect': pixel_rect(d, *image.size),
            }
            for d in answer['detections']
        ]
        frames.append(_draw(image, drawn))
        frames[-1].save(out / f'{Path(name).stem}.png')
        records.append(
            {
                'file_name': name,
                'license_name': row['license_name'],
                'flickr_url': row['flickr_url'],
                'width': image.width,
                'height': image.height,
                'answer': answer,
                'drawn': drawn,
            }
        )
    canvases = _on_one_canvas(frames)
    _write_gif(canvases, out / 'hero.gif')
    _write_webm(canvases, out / 'hero.webm')
    write_json(out / 'hero_boxes.json', {'images': records})


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _truth_by_file(annotations: dict[str, Any]) -> dict[str, list[tuple[str, list[float]]]]:
    names = {c['id']: c['name'] for c in annotations['categories']}
    files = {i['id']: i['file_name'] for i in annotations['images']}
    truth: dict[str, list[tuple[str, list[float]]]] = {name: [] for name in files.values()}
    for ann in annotations['annotations']:
        x, y, w, h = ann['bbox']
        truth[files[ann['image_id']]].append((names[ann['category_id']], [x, y, x + w, y + h]))
    return truth


def _drawing_problems(record: dict[str, Any]) -> list[str]:
    name, size = record['file_name'], (record['width'], record['height'])
    answered = record['answer']['image']
    if (answered['width'], answered['height']) != size:
        return [f'{name}: the answer is in a {answered} frame, the file is {size[0]}x{size[1]}']
    expected = [(d['class_name'], pixel_rect(d, *size)) for d in record['answer']['detections']]
    drawn = [(b['class_name'], b['rect']) for b in record['drawn']]
    if len(expected) != len(drawn):
        return [f'{name}: {len(drawn)} boxes drawn for {len(expected)} answered']
    return [
        f'{name}: {want[0]} drawn at {got[1]}, the answer says {want[1]}'
        for want, got in zip(expected, drawn, strict=True)
        if want != got
    ]


def _truth_problems(record: dict[str, Any], truth: list[tuple[str, list[float]]]) -> list[str]:
    name, size = record['file_name'], (record['width'], record['height'])
    scored = sorted(
        (d for d in record['answer']['detections'] if d['confidence'] >= MIN_SCORE),
        key=lambda d: -d['confidence'],
    )
    if not scored:
        return [f'{name}: no box to show']
    free = list(truth)
    misses = []
    for detection in scored:
        rect = pixel_rect(detection, *size)
        overlaps = [
            (_iou(rect, box), i)
            for i, (class_name, box) in enumerate(free)
            if class_name == detection['class_name']
        ]
        best = max(overlaps, default=(0.0, -1))
        if best[0] >= MIN_IOU:
            del free[best[1]]
        else:
            misses.append(f'{name}: {detection["class_name"]} at {rect} (best IoU {best[0]:.2f})')
    precision = 1 - len(misses) / len(scored)
    return misses if precision < MIN_PRECISION else []


def check(out: Path, annotations: Path) -> list[str]:
    """Every problem of a rendered folder; an empty list when the boxes are on the objects."""
    record = json.loads((out / 'hero_boxes.json').read_text(encoding='utf-8'))
    truth = _truth_by_file(json.loads(annotations.read_text(encoding='utf-8')))
    problems: list[str] = []
    for image in record['images']:
        problems += _drawing_problems(image)
        problems += _truth_problems(image, truth[image['file_name']])
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--api', help='base URL of the API to ask; renders into --out')
    mode.add_argument('--check', type=Path, metavar='DIR', help='verify a rendered folder')
    ap.add_argument('--out', type=Path, help='folder for the frames, hero.gif and hero_boxes.json')
    ap.add_argument(
        '--cache', type=Path, default=Path('cache/docs-hero'), help='where the COCO files are kept'
    )
    ap.add_argument('--annotations', type=Path, help='instances_val2017.json (for --check)')
    api_auth.add_api_key_argument(ap)
    args = ap.parse_args(argv)

    if args.check:
        annotations = args.annotations
        if annotations is None:
            coco_fetch.ensure_annotations(args.cache)
            annotations = args.cache / 'annotations_trainval2017/annotations/instances_val2017.json'
        problems = check(args.check, annotations)
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1 if problems else 0

    if args.out is None:
        ap.error('--out is required with --api')
    api = args.api.rstrip('/')
    rows = manifest_rows()
    for row in rows:
        name = require_basename(row['file_name'])
        download(coco_fetch.IMAGE_URL_TMPL[row['split']].format(file_name=name), args.cache / name)
    with httpx.Client(auth=api_auth_httpx.api_only(api, args), timeout=180) as client:
        render(client, api, rows, args.cache, args.out)
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
