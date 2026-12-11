"""COCO val2017 through the video prep path: the object detector's average precision when each image takes the
video's way in (NV12 on the card, the video convert, the video letterbox) instead of the photo path's.

Two steps. ``list`` writes the image list the device leg reads (the first ``--count`` images of ``--images`` in name
order, so every arm sees the same images). The device leg is the ignored test ``coco_through_the_video_prep`` of
``engine/crates/frame_engine/tests/video_gate_device.rs``: it writes one JSON line per image (``image``, the file
name; ``boxes``, ``[x1, y1, x2, y2]`` in image pixels; ``scores``; ``labels``, the detector's class names). ``score``
reads those lines against ``instances_val2017.json`` with pycocotools' ``COCOeval`` (bbox), on the listed images
only, and writes AP (IoU 0.50:0.95), AP50 and the counts as JSON.

    python -I video_prep_coco.py list --images val2017/ --count 500 --out coco_list.txt
    python -I video_prep_coco.py score --rows coco_rows.jsonl --annotations instances_val2017.json --out ap.json

Class names map to COCO categories by name; a label COCO lacks (the face class) is dropped and counted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple


if TYPE_CHECKING:
    from collections.abc import Sequence

IMAGE_SUFFIXES: Final = ('.jpg', '.jpeg')


class Scored(NamedTuple):
    ap: float
    ap50: float
    images: int
    detections: int
    dropped: int


def image_list(images: Path, count: int) -> list[Path]:
    """The first ``count`` images of ``images`` in name order."""
    if count < 1:
        raise ValueError('count must be at least 1')
    found = sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise ValueError(f'no JPEG images in {images}')
    return found[:count]


def read_rows(text: str) -> list[dict[str, Any]]:
    """The device leg's lines; a malformed line is an error that names it."""
    rows = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        lengths = {len(row.get(k, ())) for k in ('boxes', 'scores', 'labels')}
        if not isinstance(row.get('image'), str) or len(lengths) != 1:
            raise ValueError(
                f'line {n}: an image name and boxes, scores and labels of one length are needed'
            )
        rows.append(row)
    return rows


def coco_detections(
    rows: Sequence[dict[str, Any]], annotations: dict[str, Any]
) -> tuple[list[dict[str, Any]], set[int], int]:
    """COCO result entries (``[x, y, w, h]``), the image ids they cover, and the boxes whose label COCO lacks."""
    ids = {img['file_name']: img['id'] for img in annotations['images']}
    categories = {c['name']: c['id'] for c in annotations['categories']}
    out: list[dict[str, Any]] = []
    covered: set[int] = set()
    dropped = 0
    for row in rows:
        image_id = ids.get(row['image'])
        if image_id is None:
            raise ValueError(f'{row["image"]} is not in the annotations')
        covered.add(image_id)
        for (x1, y1, x2, y2), score, label in zip(
            row['boxes'], row['scores'], row['labels'], strict=True
        ):
            category = categories.get(label)
            if category is None:
                dropped += 1
                continue
            out.append(
                {
                    'image_id': image_id,
                    'category_id': category,
                    'bbox': [x1, y1, x2 - x1, y2 - y1],
                    'score': float(score),
                }
            )
    return out, covered, dropped


def score(rows: Sequence[dict[str, Any]], annotations: dict[str, Any]) -> Scored:
    """AP and AP50 of ``rows`` on the images they cover."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    dets, covered, dropped = coco_detections(rows, annotations)
    if not covered:
        raise ValueError('no rows to score')
    gt = COCO()
    gt.dataset = annotations
    gt.createIndex()
    if not dets:
        return Scored(0.0, 0.0, len(covered), 0, dropped)
    ev = COCOeval(gt, gt.loadRes(dets), iouType='bbox')
    ev.params.imgIds = sorted(covered)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return Scored(float(ev.stats[0]), float(ev.stats[1]), len(covered), len(dets), dropped)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='step', required=True)
    listing = sub.add_parser('list', help='write the image list of the device leg')
    listing.add_argument('--images', type=Path, required=True)
    listing.add_argument('--count', type=int, default=500)
    listing.add_argument('--out', type=Path, required=True)
    scoring = sub.add_parser('score', help="score the device leg's rows")
    scoring.add_argument('--rows', type=Path, required=True)
    scoring.add_argument('--annotations', type=Path, required=True)
    scoring.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.step == 'list':
            paths = image_list(args.images, args.count)
            args.out.write_text(''.join(f'{p}\n' for p in paths))
            print(f'{len(paths)} images listed')
            return 0
        result = score(read_rows(args.rows.read_text()), json.loads(args.annotations.read_text()))
    except (OSError, ValueError) as e:
        print(f'video_prep_coco: {e}', file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(result._asdict(), indent=2) + '\n')
    print(json.dumps(result._asdict()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
