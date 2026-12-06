#!/usr/bin/env python3
"""Fetch and count the plate-detector training set from Open Images V7 (L18-D0).

A sibling of ``fetch_openimages_plates.py``, which draws a small seeded
benchmark sample from the validation and test files. This script keeps every
eligible image of all three splits (no sampling), needs the train files and
also builds vehicle cuts, so the two do not share a pipeline; they share the
download helpers, the plate class name, the licence URL and the MID lookup.

Eligibility (plan ``docs/design/plate_reading_plan.md`` section 4.2):

* the image-level human label CSV says the plate class is present
  (``Confidence`` 1), so a missing box means "no plate there"; an image
  without that verification is left out, never used as background;
* the image's own ``License`` column is exactly CC BY 2.0;
* at least one plate box that is not ``IsGroupOf``. Group boxes are dropped;
  the images that carried one are counted in the summary.

Each kept image yields the whole frame and one cut per ``Car``, ``Truck``,
``Bus`` or ``Motorcycle`` box that contains a plate box, grown by 10% on each
side. A cut whose edge slices a plate is dropped (a half plate labelled as
background would teach the wrong thing). A cut and its frame share the split
of the Open Images file the frame came from.

Source files are the ones the official download page lists
(https://storage.googleapis.com/openimages/web/download_v7.html): the boxes
CSVs, the human image-level label CSVs, the image-ID CSVs (columns include
``License``, ``Author``, ``OriginalURL``) and ``oidv7-class-descriptions-boxable.csv``.
The page lists the train boxes and train image-ID files under ``v6`` paths and
the validation/test ones under ``v5``/``2018_04``; those are the V7 files.

Usage::

    python scripts/datasets/fetch_openimages_plate_detector.py \\
        --cache-dir artifacts_local/datasets/oi_plate_detector \\
        --splits validation test --manifest scripts/datasets/manifests/oi_plates_detector.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, download, sha256_file, write_csv, write_json
from scripts.datasets.fetch_openimages_plates import (
    ALLOWED_LICENSE_URL,
    CLASS_DESC_URL,
    IMAGE_DOWNLOAD_TMPL,
    REGION_CLASS_NAME,
    resolve_plate_mid,
    yolo_label_lines,
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_openimages_plate_detector')

_OI = 'https://storage.googleapis.com/openimages'
SPLITS = ('train', 'validation', 'test')
BBOX_URL = {
    'train': f'{_OI}/v6/oidv6-train-annotations-bbox.csv',
    'validation': f'{_OI}/v5/validation-annotations-bbox.csv',
    'test': f'{_OI}/v5/test-annotations-bbox.csv',
}
LABELS_URL = {
    'train': f'{_OI}/v7/oidv7-train-annotations-human-imagelabels.csv',
    'validation': f'{_OI}/v7/oidv7-val-annotations-human-imagelabels.csv',
    'test': f'{_OI}/v7/oidv7-test-annotations-human-imagelabels.csv',
}
IMAGES_URL = {
    'train': f'{_OI}/v6/oidv6-train-images-with-labels-with-rotation.csv',
    'validation': f'{_OI}/2018_04/validation/validation-images-with-rotation.csv',
    'test': f'{_OI}/2018_04/test/test-images-with-rotation.csv',
}
VEHICLE_NAMES = ('Car', 'Truck', 'Bus', 'Motorcycle')
CUT_GROW = 0.10
INSIDE_TOLERANCE = 0.005  # annotation jitter when testing "plate box inside vehicle box"
MANIFEST_SCHEMA = 'oi-plates-detector/1'

Box = dict[str, float]


class Boxes:
    """Plate and vehicle boxes per image, and the images that carried a group plate box."""

    def __init__(self) -> None:
        self.plates: dict[str, list[Box]] = {}
        self.vehicles: dict[str, list[Box]] = {}
        self.group_plate_images: set[str] = set()


# =============================================================================
# Pure selection logic (unit-testable without network)
# =============================================================================


def resolve_vehicle_mids(class_desc_csv_text: str) -> dict[str, str]:
    """``{'Car': mid, ...}`` resolved by display name, like the plate class."""
    by_name = {
        row['DisplayName']: row['LabelName']
        for row in csv.DictReader(class_desc_csv_text.splitlines())
    }
    missing = [n for n in VEHICLE_NAMES if n not in by_name]
    if missing:
        raise FetchError(f'vehicle classes {missing} not found in class-descriptions CSV')
    return {n: by_name[n] for n in VEHICLE_NAMES}


def verified_image_ids(label_rows: Iterable[Mapping[str, str]], plate_mid: str) -> set[str]:
    """Images where a human verified the plate class present (``Confidence`` 1)."""
    return {
        r['ImageID']
        for r in label_rows
        if r['LabelName'] == plate_mid and float(r['Confidence']) == 1.0
    }


def licensed_images(
    image_rows: Iterable[Mapping[str, str]], candidates: set[str]
) -> dict[str, dict[str, str]]:
    """Attribution fields for each candidate whose own ``License`` is exactly CC BY 2.0."""
    return {
        r['ImageID']: {
            'author': r.get('Author', ''),
            'original_url': r.get('OriginalURL', ''),
            'license': r['License'],
        }
        for r in image_rows
        if r['ImageID'] in candidates and r['License'] == ALLOWED_LICENSE_URL
    }


def collect_boxes(
    bbox_rows: Iterable[Mapping[str, str]], keep: set[str], plate_mid: str, vehicle_mids: set[str]
) -> Boxes:
    out = Boxes()
    for r in bbox_rows:
        image_id = r['ImageID']
        if image_id not in keep:
            continue
        label = r['LabelName']
        if label != plate_mid and label not in vehicle_mids:
            continue
        if label == plate_mid and r['IsGroupOf'] == '1':
            out.group_plate_images.add(image_id)
            continue
        box = {
            'x_min': float(r['XMin']),
            'x_max': float(r['XMax']),
            'y_min': float(r['YMin']),
            'y_max': float(r['YMax']),
        }
        target = out.plates if label == plate_mid else out.vehicles
        target.setdefault(image_id, []).append(box)
    return out


def grow_box(box: Box, fraction: float = CUT_GROW) -> Box:
    dx = (box['x_max'] - box['x_min']) * fraction
    dy = (box['y_max'] - box['y_min']) * fraction
    return {
        'x_min': max(0.0, box['x_min'] - dx),
        'x_max': min(1.0, box['x_max'] + dx),
        'y_min': max(0.0, box['y_min'] - dy),
        'y_max': min(1.0, box['y_max'] + dy),
    }


def _inside(inner: Box, outer: Box, tol: float = 0.0) -> bool:
    return (
        inner['x_min'] >= outer['x_min'] - tol
        and inner['x_max'] <= outer['x_max'] + tol
        and inner['y_min'] >= outer['y_min'] - tol
        and inner['y_max'] <= outer['y_max'] + tol
    )


def _overlaps(a: Box, b: Box) -> bool:
    return (
        a['x_min'] < b['x_max']
        and b['x_min'] < a['x_max']
        and a['y_min'] < b['y_max']
        and b['y_min'] < a['y_max']
    )


def _to_cut_frame(box: Box, crop: Box) -> Box:
    w = crop['x_max'] - crop['x_min']
    h = crop['y_max'] - crop['y_min']
    return {
        'x_min': (box['x_min'] - crop['x_min']) / w,
        'x_max': (box['x_max'] - crop['x_min']) / w,
        'y_min': (box['y_min'] - crop['y_min']) / h,
        'y_max': (box['y_max'] - crop['y_min']) / h,
    }


def build_cuts(plates: list[Box], vehicles: list[Box]) -> list[dict[str, Any]]:
    cuts = []
    for vehicle in vehicles:
        if not any(_inside(p, vehicle, INSIDE_TOLERANCE) for p in plates):
            continue
        crop = grow_box(vehicle)
        straddles = any(_overlaps(p, crop) and not _inside(p, crop) for p in plates)
        if straddles:
            continue
        inside = [_to_cut_frame(p, crop) for p in plates if _inside(p, crop)]
        cuts.append({'crop': crop, 'boxes': inside})
    return cuts


def merge_split_of(ids_by_split: Mapping[str, set[str]]) -> dict[str, str]:
    """``ImageID -> split``; one image in two split files would leak, so it is refused."""
    out: dict[str, str] = {}
    for split, ids in ids_by_split.items():
        for image_id in ids:
            if out.setdefault(image_id, split) != split:
                raise FetchError(f'image {image_id} appears in both {out[image_id]} and {split}')
    return out


def build_records(
    plates: Mapping[str, list[Box]],
    vehicles: Mapping[str, list[Box]],
    meta: Mapping[str, Mapping[str, str]],
    split_of: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Frame and cut records in id order; a cut takes its frame's split by construction."""
    records: list[dict[str, Any]] = []
    for image_id in sorted(plates):
        split = split_of[image_id]
        records.append(
            {
                'id': image_id, 'kind': 'frame', 'parent': image_id, 'split': split,
                'crop': None, 'boxes': plates[image_id], **meta[image_id],
            }
        )  # fmt: skip
        for k, cut in enumerate(build_cuts(plates[image_id], vehicles.get(image_id, []))):
            records.append(
                {
                    'id': f'{image_id}_c{k}', 'kind': 'cut', 'parent': image_id, 'split': split,
                    'crop': cut['crop'], 'boxes': cut['boxes'], **meta[image_id],
                }
            )  # fmt: skip
    return records


def count_records(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for r in records:
        c = counts.setdefault(r['split'], Counter())
        key = 'frame' if r['kind'] == 'frame' else 'cut'
        c[f'{key}s'] += 1
        c[f'{key}_boxes'] += len(r['boxes'])
    return {
        s: {k: c[k] for k in ('frames', 'frame_boxes', 'cuts', 'cut_boxes')}
        for s, c in sorted(counts.items())
    }


def ids_digest(records: Iterable[Mapping[str, Any]]) -> str:
    return sha256(
        '\n'.join(sorted(f'{r["split"]}/{r["id"]}' for r in records)).encode()
    ).hexdigest()


# =============================================================================
# Orchestration, with network and disk access
# =============================================================================


def _stream(path: Path) -> Iterator[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as f:
        yield from csv.DictReader(f)


def fetch_sources(splits: tuple[str, ...], cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Download every source CSV; returns ``name -> {url, sha256, bytes}`` for the manifest."""
    urls = {'class_descriptions': CLASS_DESC_URL}
    for s in splits:
        urls[f'{s}_bbox'] = BBOX_URL[s]
        urls[f'{s}_imagelabels'] = LABELS_URL[s]
        urls[f'{s}_images'] = IMAGES_URL[s]
    out = {}
    for name, url in urls.items():
        dest = cache_dir / url.rsplit('/', 1)[1]
        download(url, dest)
        out[name] = {'url': url, 'sha256': sha256_file(dest), 'bytes': dest.stat().st_size}
    return out


def select(splits: tuple[str, ...], cache_dir: Path) -> tuple[list[dict[str, Any]], int]:
    class_text = (cache_dir / CLASS_DESC_URL.rsplit('/', 1)[1]).read_text(encoding='utf-8')
    plate_mid = resolve_plate_mid(class_text)
    vehicle_mids = set(resolve_vehicle_mids(class_text).values())
    plates: dict[str, list[Box]] = {}
    vehicles: dict[str, list[Box]] = {}
    meta: dict[str, dict[str, str]] = {}
    ids_by_split: dict[str, set[str]] = {}
    group_images = 0
    for s in splits:
        verified = verified_image_ids(
            _stream(cache_dir / LABELS_URL[s].rsplit('/', 1)[1]), plate_mid
        )
        licensed = licensed_images(_stream(cache_dir / IMAGES_URL[s].rsplit('/', 1)[1]), verified)
        boxes = collect_boxes(
            _stream(cache_dir / BBOX_URL[s].rsplit('/', 1)[1]),
            set(licensed),
            plate_mid,
            vehicle_mids,
        )
        kept = set(boxes.plates)  # needs >= 1 non-group plate box
        group_images += len(boxes.group_plate_images & kept)
        ids_by_split[s] = kept
        plates.update({i: boxes.plates[i] for i in kept})
        vehicles.update({i: boxes.vehicles[i] for i in kept if i in boxes.vehicles})
        meta.update({i: licensed[i] for i in kept})
    return build_records(plates, vehicles, meta, merge_split_of(ids_by_split)), group_images


def build_manifest(
    splits: tuple[str, ...],
    sources: dict[str, Any],
    records: list[dict[str, Any]],
    group_images: int,
) -> dict[str, Any]:
    return {
        'schema': MANIFEST_SCHEMA,
        'splits': list(splits),
        'complete': set(splits) == set(SPLITS),
        'pending_splits': [s for s in SPLITS if s not in splits],
        'licence': {'images': 'CC BY 2.0 (per-image License column)', 'annotations': 'CC BY 4.0'},
        'rules': {
            'verified': 'image-level human label, Confidence 1',
            'group_of_plate_boxes': 'dropped; kept images that had one are counted',
            'cut_grow': CUT_GROW,
            'cut_vehicles': list(VEHICLE_NAMES),
        },
        'sources': sources,
        'counts': count_records(records),
        'images_with_dropped_group_boxes': group_images,
        'ids_sha256': ids_digest(records),
    }


def verify_or_write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    if not path.is_file():
        write_json(path, manifest)
        logger.info('wrote new pinned manifest %s', path)
        return
    pinned = json.loads(path.read_text(encoding='utf-8'))
    if pinned != manifest:
        raise FetchError(f'{path}: drift -- recomputed manifest differs from the pin')


def crop_image(src: Path, crop: Box, dest: Path) -> None:
    from PIL import Image

    with Image.open(src) as im:
        w, h = im.size
        box = (
            round(crop['x_min'] * w),
            round(crop['y_min'] * h),
            round(crop['x_max'] * w),
            round(crop['y_max'] * h),
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.crop(box).convert('RGB').save(dest, 'JPEG', quality=95)


def materialise(records: list[dict[str, Any]], out: Path) -> None:
    """Download frames, crop cuts, write YOLO labels and ``ATTRIBUTION.csv``."""
    for r in (r for r in records if r['kind'] == 'frame'):
        frame = out / 'images' / r['split'] / f'{r["id"]}.jpg'
        download(IMAGE_DOWNLOAD_TMPL.format(split=r['split'], image_id=r['id']), frame)
    for r in records:
        src = out / 'images' / r['split'] / f'{r["parent"]}.jpg'
        if r['kind'] == 'cut':
            crop_image(src, r['crop'], out / 'images' / r['split'] / f'{r["id"]}.jpg')
        label = out / 'labels' / r['split'] / f'{r["id"]}.txt'
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text('\n'.join(yolo_label_lines(r['boxes'])) + '\n', encoding='utf-8')
    (out / 'data.yaml').write_text(
        f'path: {out}\ntrain: images/train\nval: images/validation\ntest: images/test\n'
        f'names:\n  0: {REGION_CLASS_NAME}\n',
        encoding='utf-8',
    )
    fields = ('image_id', 'original_url', 'author', 'license')
    frames = {r['id']: r for r in records if r['kind'] == 'frame'}
    write_csv(
        out / 'ATTRIBUTION.csv',
        ({'image_id': i, **{k: r[k] for k in fields[1:]}} for i, r in sorted(frames.items())),
        fields,
    )


# =============================================================================
# CLI
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--cache-dir', required=True, type=Path, help='Where the source CSVs are kept')
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument(
        '--manifest', type=Path, default=None, help='Write the pin, or verify against it'
    )
    p.add_argument(
        '--images-out', type=Path, default=None, help='Also download frames and write cuts here'
    )
    return p


def run(args: argparse.Namespace) -> dict[str, Any]:
    splits = tuple(args.splits)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    sources = fetch_sources(splits, args.cache_dir)
    records, group_images = select(splits, args.cache_dir)
    manifest = build_manifest(splits, sources, records, group_images)
    if args.manifest is not None:
        verify_or_write_manifest(args.manifest, manifest)
    if args.images_out is not None:
        materialise(records, args.images_out)
    logger.info('counts: %s', manifest['counts'])
    return manifest


def main(argv: list[str] | None = None) -> int:
    try:
        run(build_parser().parse_args(argv))
    except FetchError as exc:
        logger.error('%s', exc)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
