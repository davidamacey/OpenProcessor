"""Detect and cut the plate boxes of the set P inputs (run R7). Runs inside the trainer image.

    python -I detect_setp_plates.py /out/inputs.private.jsonl /out --weights /model/best.pt \\
        --weights-sha256 <hex> --conf 0.25 --imgsz 640 --batch 16

Imports only the standard library, numpy, cv2 and ultralytics: the repository is not mounted. Reads the rows
written by ``setp_inputs.py select`` (``photo``, ``part``, ``burst``, ``container_path``), runs the plate
detector on each photo and writes into ``/out``: ``boxes.jsonl`` (``ref``, ``photo``, ``part``, ``burst``,
``conf``, ``x1..y2`` in pixels, ``crop_h``, ``crop_w``), ``crops/<ref>.jpg`` (the box as detected, no padding,
cut from the array the detector saw) and ``manifest.jsonl`` (``ref``, ``file``, ``taken_utc``). Prints counts
only. Refuses an output folder other than ``/out`` and a weights file whose sha256 differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


OUT_MOUNT = Path('/out')
CROP_QUALITY = 95


def clamp_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """The box rounded outward to whole pixels and clamped to the image; ``None`` for a zero-area box."""
    a, b = max(0, math.floor(x1)), max(0, math.floor(y1))
    c, d = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    if c <= a or d <= b:
        return None
    return a, b, c, d


def box_ref(index: int) -> str:
    return f'b{index:06d}'


def check_out_dir(out: Path, allowed: Path = OUT_MOUNT) -> Path:
    if out.resolve() != allowed.resolve():
        raise ValueError(f'output folder {out} is not the mounted {allowed}: refused')
    return out


def check_weights(path: Path, expected_sha256: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError('the weights file has another sha256 than registered: refused')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('inputs')
    ap.add_argument('out')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--weights-sha256', required=True)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None, help='dry run: first N rows only')
    ap.add_argument('--allowed-out', default=str(OUT_MOUNT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    import cv2
    from ultralytics import YOLO

    out = check_out_dir(Path(args.out), Path(args.allowed_out))
    check_weights(Path(args.weights), args.weights_sha256)
    rows = [json.loads(line) for line in Path(args.inputs).read_text().splitlines()]
    if args.limit:
        rows = rows[: args.limit]
    (out / 'crops').mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    boxes: list[dict[str, object]] = []
    unreadable = 0
    for start in range(0, len(rows), args.batch):
        chunk = rows[start : start + args.batch]
        results: Any = model.predict(
            [r['container_path'] for r in chunk],
            imgsz=args.imgsz,
            conf=args.conf,
            verbose=False,
            stream=True,
        )
        for row, result in zip(chunk, results, strict=True):
            image = result.orig_img
            if image is None:
                unreadable += 1
                continue
            height, width = image.shape[:2]
            found = sorted(
                (
                    (float(c), tuple(float(v) for v in xyxy))
                    for c, xyxy in zip(
                        result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), strict=True
                    )
                ),
                key=lambda cb: (cb[1][0], cb[1][1]),
            )
            for conf, (x1, y1, x2, y2) in found:
                clamped = clamp_box(x1, y1, x2, y2, width, height)
                if clamped is None:
                    continue
                a, b, c, d = clamped
                ref = box_ref(len(boxes))
                cv2.imwrite(
                    str(out / 'crops' / f'{ref}.jpg'),
                    image[b:d, a:c],
                    [cv2.IMWRITE_JPEG_QUALITY, CROP_QUALITY],
                )
                boxes.append(
                    {
                        'ref': ref,
                        'photo': row['photo'],
                        'part': row['part'],
                        'burst': row['burst'],
                        'conf': conf,
                        'x1': a,
                        'y1': b,
                        'x2': c,
                        'y2': d,
                        'crop_h': d - b,
                        'crop_w': c - a,
                    }
                )
    (out / 'boxes.jsonl').write_text(''.join(json.dumps(b) + '\n' for b in boxes))
    (out / 'manifest.jsonl').write_text(
        ''.join(
            json.dumps({'ref': b['ref'], 'file': f'crops/{b["ref"]}.jpg', 'taken_utc': None}) + '\n'
            for b in boxes
        )
    )
    per_part = {p: sum(1 for b in boxes if b['part'] == p) for p in ('reader', 'vote')}
    print(
        f'photos {len(rows) - unreadable}, unreadable {unreadable}, boxes {len(boxes)}, '
        f'boxes per part {per_part}'
    )


if __name__ == '__main__':
    main()
