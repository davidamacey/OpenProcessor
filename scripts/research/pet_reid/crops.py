"""Pet sets, detector boxes and crops for the pet re-identification run (RQ3 of chapter 10).

    python -I scripts/research/pet_reid/crops.py plan   --set dogfacenet=<dir> [--set cats=<dir>] [--out items.jsonl]
    python -I scripts/research/pet_reid/crops.py detect --items items.jsonl --out crops.jsonl [--device 0] [--limit N]

``plan`` reads the sets that are on disk, prints photos, animals, queries and the tune and held-out identity counts per
seed, and writes ``items.jsonl``. A set that is not on disk is reported with its reason, never replaced. It needs no GPU
and no weights. ``detect`` runs the research detector (ultralytics YOLO11s, weights path in ``PET_DETECTOR``; the product's
detector family, COCO classes cat 15 and dog 16, confidence 0.25) and writes ``crops.jsonl``: the photos that kept a box,
plus ``dropped.json`` with the count of photos that did not. A face set (aligned faces) is embedded whole and has no box.

A crop is cut at the integer pixel rectangle of its box (``src/domain/image_geometry.crop_rect``) and letterboxed to the
model's square with pad 128 (``scripts/research/fine_grained/preprocess.letterbox``, the rule of the product's crop encoder).
Documentation: ultralytics ``YOLO.predict(classes=, conf=)``; Pillow ``ImageOps.exif_transpose``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image, ImageOps


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.fine_grained.preprocess import letterbox
from scripts.research.pet_reid import score
from src.domain.image_geometry import crop_rect


if TYPE_CHECKING:
    from collections.abc import Sequence

COCO_CLASS = {'cat': 15, 'dog': 16}
CONF_FLOOR = 0.25
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp'}
ARM_C = 'C_pet_recognition_large'


@dataclass(frozen=True)
class SetSpec:
    species: str
    kind: str  # 'whole_animal' (the bar) or 'face' (a secondary number)
    use: str  # 'fit' or 'numbers_only'
    reader: str  # 'dogfacenet', 'directories' or 'labels'
    trained_by: tuple[str, ...]
    missing: str


SETS = {
    'dogfacenet': SetSpec(
        'dog',
        'face',
        'numbers_only',
        'dogfacenet',
        (),
        'Zenodo 12578449: run scripts/datasets/fetch_pet_reid.py (picture terms unclear, numbers only)',
    ),
    'dogs_world': SetSpec(
        'dog',
        'whole_animal',
        'fit',
        'labels',
        (ARM_C,),
        'Kaggle lextoumbourou/dogs-world, 73.8 GB (CC0): needs the owner Kaggle login',
    ),
    'cats': SetSpec(
        'cat',
        'whole_animal',
        'fit',
        'directories',
        (ARM_C,),
        'Kaggle timost1234/cat-individuals, 11.2 GB (CC BY 4.0): needs the owner Kaggle login',
    ),
}


@dataclass
class SetStatus:
    name: str
    state: str  # present, missing, needs_labels, empty
    reason: str
    items: list[dict[str, Any]] = field(default_factory=list)


def _images(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob('*')
        if p.suffix.lower() in IMAGE_SUFFIXES
        and p.is_file()
        and not any(part.startswith(('_', '.')) for part in p.relative_to(root).parts)
    )


def _item(name: str, spec: SetSpec, identity: str, path: Path, root: Path) -> dict[str, Any]:
    return {
        'id': f'{name}/{path.relative_to(root).as_posix()}',
        'set': name,
        'species': spec.species,
        'kind': spec.kind,
        'identity': f'{name}:{identity}',
        'path': str(path),
    }


def load_set(name: str, root: Path) -> SetStatus:
    """The items of one set read from its folder; a set that is not there is reported, not faked."""
    spec = SETS[name]
    if not root.is_dir():
        return SetStatus(name, 'missing', spec.missing)
    if spec.reader == 'labels':
        labels = root / 'labels.jsonl'
        if not labels.is_file():
            return SetStatus(
                name,
                'needs_labels',
                'the identity comes from per-image sidecars: write labels.jsonl ({"identity","path"} per line) '
                'once the files are on disk',
            )
        rows = [
            json.loads(line) for line in labels.read_text(encoding='utf-8').splitlines() if line
        ]
        items = [_item(name, spec, r['identity'], root / r['path'], root) for r in rows]
    else:
        base = (
            root / 'images' if spec.reader == 'dogfacenet' and (root / 'images').is_dir() else root
        )
        items = [_item(name, spec, p.parent.name, p, root) for p in _images(base)]
    return SetStatus(name, 'present' if items else 'empty', '', items)


def plan(roots: dict[str, Path], seeds: Sequence[int] = score.SEEDS) -> dict[str, Any]:
    """Counts per set read from the manifests and folders: no model, no GPU."""
    report: dict[str, Any] = {'sets': {}, 'items': []}
    for name, spec in SETS.items():
        if name not in roots:
            report['sets'][name] = {'state': 'missing', 'reason': spec.missing}
            continue
        status = load_set(name, roots[name])
        entry: dict[str, Any] = {'state': status.state, 'reason': status.reason}
        if status.items:
            idents = [i['identity'] for i in status.items]
            per = Counter(idents)
            entry.update(
                species=spec.species,
                kind=spec.kind,
                use=spec.use,
                photos=len(idents),
                identities=len(per),
                queries=sum(n for n in per.values() if n > 1),
                photos_per_identity={
                    'min': min(per.values()),
                    'median': statistics.median(per.values()),
                    'max': max(per.values()),
                },
                split={
                    str(s): dict(
                        zip(
                            ('tune', 'held_out'),
                            map(len, score.split_identities(list(per), s)),
                            strict=True,
                        )
                    )
                    for s in seeds
                },
            )
            report['items'].extend(status.items)
        report['sets'][name] = entry
    return report


# ------------------------------------------------------------------ boxes and crops


def pick_box(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[float],
    confs: Sequence[float],
    species: str,
    conf_floor: float = CONF_FLOOR,
) -> list[float] | None:
    """The largest pixel box of the species' COCO class at the confidence floor: ``[x1, y1, x2, y2, class, conf]``."""
    best: tuple[float, list[float]] | None = None
    for box, cls, conf in zip(boxes, classes, confs, strict=True):
        if int(cls) != COCO_CLASS[species] or conf < conf_floor:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        if best is None or area > best[0]:
            best = (area, [*map(float, box), float(cls), float(conf)])
    return best[1] if best else None


def cut_crop(img: Image.Image, box: Sequence[float]) -> Image.Image:
    return img.crop(crop_rect((box[0], box[1], box[2], box[3]), img.width, img.height))


def letterbox_square(img: Image.Image, size: int) -> np.ndarray:
    """HWC uint8 square: longer edge to ``size``, pad 128 (the product's crop-encoder rule)."""
    return letterbox(img, size)


def open_crop(row: dict[str, Any]) -> Image.Image:
    """The photo of a ``crops.jsonl`` row, upright, cut to its box when it has one."""
    with Image.open(row['path']) as raw:
        img = ImageOps.exif_transpose(raw).convert('RGB')
    return cut_crop(img, row['box']) if row.get('box') else img


def apply_boxes(
    items: Sequence[dict[str, Any]], boxes: dict[str, list[float] | None]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep the photos that have a box (a face photo needs none) and count the whole-animal photos that had none."""
    kept: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for item in items:
        if item['kind'] == 'face':
            kept.append({**item, 'box': None})
            continue
        found = boxes.get(item['id'])
        if found is None:
            dropped[f'{item["species"]}:{item["kind"]}'] += 1
            continue
        kept.append(
            {**item, 'box': found[:4], 'detector_class': int(found[4]), 'detector_conf': found[5]}
        )
    return kept, dict(dropped)


def detect(
    items: list[dict[str, Any]], device: str, batch: int = 16
) -> dict[str, list[float] | None]:
    """Detector boxes for the whole-animal items (ultralytics YOLO11s; weights from ``PET_DETECTOR``)."""
    from ultralytics import YOLO

    weights = os.environ.get('PET_DETECTOR')
    if not weights:
        raise SystemExit('set PET_DETECTOR to the YOLO11s weights file')
    model = YOLO(weights)
    todo = [i for i in items if i['kind'] == 'whole_animal']
    found: dict[str, list[float] | None] = {}
    for lo in range(0, len(todo), batch):
        chunk = todo[lo : lo + batch]
        frames = []
        for item in chunk:
            with Image.open(item['path']) as raw:
                frames.append(np.asarray(ImageOps.exif_transpose(raw).convert('RGB')))
        results = model.predict(
            frames, classes=list(COCO_CLASS.values()), conf=CONF_FLOOR, device=device, verbose=False
        )
        for item, res in zip(chunk, cast('list[Any]', results), strict=True):
            seen = res.boxes
            found[item['id']] = pick_box(
                seen.xyxy.tolist(), seen.cls.tolist(), seen.conf.tolist(), item['species']
            )
    return found


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows), encoding='utf-8')


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan', help='read the sets on disk and print the counts (no GPU)')
    p.add_argument('--set', action='append', default=[], metavar='NAME=DIR')
    p.add_argument('--seeds', type=int, nargs='+', default=list(score.SEEDS))
    p.add_argument('--out', type=Path, help='write items.jsonl here')
    d = sub.add_parser('detect', help='detector boxes for the whole-animal photos')
    d.add_argument('--items', type=Path, required=True)
    d.add_argument('--out', type=Path, required=True)
    d.add_argument('--device', default='0', help='CUDA device index or "cpu"')
    d.add_argument('--limit', type=int, default=0, help='first N items only (a CPU smoke test)')
    a = ap.parse_args()
    if a.cmd == 'plan':
        roots = {s.split('=', 1)[0]: Path(s.split('=', 1)[1]) for s in a.set}
        report = plan(roots, a.seeds)
        if a.out:
            write_jsonl(a.out, report['items'])
        print(json.dumps(report['sets'], indent=1))
        return 0
    items = [json.loads(line) for line in a.items.read_text(encoding='utf-8').splitlines() if line]
    if a.limit:
        items = items[: a.limit]
    kept, dropped = apply_boxes(items, detect(items, a.device))
    write_jsonl(a.out, kept)
    (a.out.parent / 'dropped.json').write_text(json.dumps(dropped, indent=1), encoding='utf-8')
    print(json.dumps({'items': len(items), 'kept': len(kept), 'dropped': dropped}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
