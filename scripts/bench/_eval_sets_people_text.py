"""The face and text sets of chapter 9 (lane EK9): the missed-faces selector, named faces with regions, TextOCR photos.

Documentation read: ExifTool MWG regions (https://exiftool.org/TagNames/MWG.html: ``Area`` is the region's centre
and size, ``AppliedToDimensions`` the size it is relative to); TextOCR (https://textvqa.org/textocr/: annotations
CC BY 4.0, photos are Open Images photos with their own Flickr licences); Open Images face boxes (class
``/m/0dzct`` "Human face", https://storage.googleapis.com/openimages/web/download_v7.html: ``XMin`` ``XMax`` ``YMin``
``YMax`` are fractions of the image, annotations CC BY 4.0, images CC BY 2.0).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_sets_ch9 import DEFAULT_SEED, Source, finish


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from scripts.bench._eval_sets_ch9 import Exif, WorkTree

MISSED_FACES = 50
MISSED_IOU = 0.3  # a detection overlapping the true box at least this much is a hit
TEXT_PHOTOS = 100
MIN_WORDS = 3
MIN_WORD_CHARS = 3
ILLEGIBLE = '.'


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    iy = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def select_missed_faces(
    candidates: Sequence[Mapping[str, Any]],
    detections: Mapping[str, Sequence[Sequence[float]]],
    want: int = MISSED_FACES,
) -> list[dict[str, Any]]:
    """The candidate faces no detection overlaps at ``MISSED_IOU``, in candidate order, at most ``want``.

    ``candidates`` hold a ``file`` and a true ``box`` (x1, y1, x2, y2 as fractions); ``detections`` maps a file to
    the boxes the product's face route answered (recorded, or live at the test wave). A candidate with no entry
    in ``detections`` was never run and stops the selection: nothing is assumed missed.
    """
    out: list[dict[str, Any]] = []
    for c in candidates:
        if c['file'] not in detections:
            raise SystemExit(f'no detector answer for {c["file"]}: run every candidate first')
        if all(iou(c['box'], d) < MISSED_IOU for d in detections[c['file']]):
            out.append(dict(c))
        if len(out) == want:
            break
    return out


def make_faces(
    tree: WorkTree,
    pool: Mapping[str, Path],
    missed: Sequence[Mapping[str, Any]],
    sources: Mapping[str, Source],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """The photos of the selector's misses and their true boxes. ``pool`` maps a candidate file to its path;
    ``sources`` maps a candidate file to the source (licence) of that photo."""
    truth = []
    for n, item in enumerate(missed):
        tree.copy(pool[item['file']], 'faces', 'missed', item['file'])
        truth.append(
            {'file': f'missed/{item["file"]}', 'box': list(item['box']), 'name': f'drawn-{n:02d}'}
        )
    used = {sources[m['file']].name: sources[m['file']] for m in missed}
    return finish(
        tree,
        'faces',
        seed=seed,
        sources=list(used.values()),
        origin={f'missed/{m["file"]}': sources[m['file']].name for m in missed},
        truth={'missed': truth, 'iou_hit': MISSED_IOU},
    )


def region_value(width: int, height: int, box: Sequence[float], name: str) -> str:
    """The ExifTool value of an MWG ``RegionInfo`` holding one face region (``box`` is x1, y1, x2, y2 as fractions)."""
    w, h = box[2] - box[0], box[3] - box[1]
    return (
        f'{{AppliedToDimensions={{W={width},H={height},Unit=pixel}},RegionList=[{{Area={{'
        f'X={box[0] + w / 2:.5f},Y={box[1] + h / 2:.5f},W={w:.5f},H={h:.5f},Unit=normalized}},'
        f'Name={name},Type=Face}}]}}'
    )


def make_regions(
    tree: WorkTree,
    rows: Sequence[Mapping[str, Any]],
    sources: Mapping[str, Source],
    exif: Exif,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Photos of named people with their face written as an MWG region (``rows``: path, name, box, width, height)."""
    names: dict[str, str] = {}
    for row in rows:
        path = row['path']
        dest = tree.copy(path, 'regions', 'photos', path.name)
        exif.set_tags(
            dest,
            {
                'XMP-mwg-rs:RegionInfo': region_value(
                    row['width'], row['height'], row['box'], row['name']
                )
            },
        )
        names[path.name] = row['name']
    used = {sources[p.name].name: sources[p.name] for p in (r['path'] for r in rows)}
    return finish(
        tree,
        'regions',
        seed=seed,
        sources=list(used.values()),
        origin={f'photos/{n}': sources[n].name for n in names},
        truth={'names': names},
    )


# ------------------------------------------------------------------ TextOCR


def pick_text_photos(
    annotations: Mapping[str, Any],
    count: int = TEXT_PHOTOS,
    seed: int = DEFAULT_SEED,
    available: Collection[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """``count`` seeded photos with at least ``MIN_WORDS`` legible words; each word's text and box as fractions.

    A word is legible when its string is not ``.`` and has ``MIN_WORD_CHARS`` characters or more (TextOCR marks an
    illegible word with a dot). The photo key is its Open Images id.
    """
    words: dict[str, list[dict[str, Any]]] = {}
    for ann in annotations['anns'].values():
        text = ann['utf8_string']
        if text == ILLEGIBLE or len(text) < MIN_WORD_CHARS:
            continue
        img = annotations['imgs'][ann['image_id']]
        x, y, w, h = ann['bbox']
        box = [x / img['width'], y / img['height'], (x + w) / img['width'], (y + h) / img['height']]
        words.setdefault(ann['image_id'], []).append(
            {'text': text, 'box': [round(v, 5) for v in box]}
        )
    eligible = sorted(
        i for i, w in words.items() if len(w) >= MIN_WORDS and (available is None or i in available)
    )
    random.Random(seed).shuffle(eligible)
    return {i: words[i] for i in sorted(eligible[:count])}


def make_text(
    tree: WorkTree,
    photos: Mapping[str, list[dict[str, Any]]],
    images: Mapping[str, Path],
    sources: Mapping[str, Source],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """The picked photos (``images``: id to a downloaded file) and their labelled words as the truth."""
    truth: dict[str, list[dict[str, Any]]] = {}
    for image_id, words in photos.items():
        tree.copy(images[image_id], 'text', 'photos', f'{image_id}.jpg')
        truth[f'{image_id}.jpg'] = words
    tree.write(json.dumps(sorted(truth)).encode(), 'text', 'order.json')
    used = {sources[i].name: sources[i] for i in photos}
    kit = Source('kit-generated', '', 'CC0-1.0', 'the order of the photos')
    return finish(
        tree,
        'text',
        seed=seed,
        sources=[*used.values(), kit],
        origin={'order.json': kit.name, **{f'photos/{i}.jpg': sources[i].name for i in photos}},
        truth={'photos': truth},
    )


def live_detections(
    base_url: str,
    candidates: Sequence[Mapping[str, Any]],
    headers: Mapping[str, str],
    timeout: float = 60.0,
    transport: Any = None,
) -> dict[str, list[list[float]]]:
    """The boxes the product's face route (``POST /faces/detect``, form field ``image``, API key header)
    answers for each candidate photo."""
    import httpx

    out: dict[str, list[list[float]]] = {}
    with httpx.Client(
        base_url=base_url, timeout=timeout, headers=dict(headers), transport=transport
    ) as client:
        for c in candidates:
            with Path(c['path']).open('rb') as handle:
                reply = client.post(
                    '/faces/detect', files={'image': (c['file'], handle, 'image/jpeg')}
                )
            reply.raise_for_status()
            out[c['file']] = [f['box'] for f in reply.json()['faces']]
    return out
