"""Write the detection and face files ``accuracy_equal`` reads, from one stack's own API.

The same route and the same query go to every stack (``POST /detect`` and ``POST /faces/recognize`` on the stack's API
port; the response schema is the same at the baseline tag, v0.7.0 and v0.8). Boxes are scaled by the image size the
response reports, so they are in pixels like the ground truth. Class identity is the NAME: the COCO class id of a
response is looked up in the names list, never carried on.

    python -m scripts.research.bench3.dump detections --api-url http://127.0.0.1:4903 --stack C \\
        --pin pin.json --images-dir imgs --instances instances_val2017.json --set-name coco_val2017_2000 \\
        --out dets_C.json [--api-key-file KEY]

The engine's own score threshold still applies (embedded-NMS YOLO11 engines bake 0.25, ``src/routers/detect.py``); the
query asks for confidence 0.0, so the file holds whatever each stack's engine returns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

from scripts.research.bench3 import gt, paths


class DumpError(RuntimeError):
    """A response that is not usable: the file is not written, nothing is guessed."""


def _post(client: httpx.Client, route: str, params: dict[str, Any], image: Path) -> dict[str, Any]:
    done = client.post(route, params=params, files={'image': (image.name, image.read_bytes())})
    if done.status_code != 200:
        raise DumpError(f'{route} answered {done.status_code} for {image.name}')
    body: dict[str, Any] = done.json()
    return body


def detections(
    client: httpx.Client, rows: list[dict[str, Any]], images_dir: Path, names: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """``{image id: [{class, box (pixels), score}]}`` for every pin row, in pin order."""
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        body = _post(client, '/detect', {'confidence': 0.0}, images_dir / row['file_name'])
        size = body.get('image')
        if body.get('status') != 'success' or not size:
            raise DumpError(
                f'photo {row["file_name"]}: status {body.get("status")!r}, image {size!r}'
            )
        w, h = size['width'], size['height']
        found = []
        for d in body.get('detections', []):
            cid = d['class']
            if not 0 <= cid < len(names):
                raise DumpError(f'class id {cid} is outside the {len(names)} names')
            found.append(
                {
                    'class': names[cid],
                    'box': [d['x1'] * w, d['y1'] * h, d['x2'] * w, d['y2'] * h],
                    'score': d['confidence'],
                }
            )
        out[str(row['image_id'])] = found
    return out


def faces(
    client: httpx.Client, rows: list[dict[str, Any]], images_dir: Path
) -> dict[str, list[dict[str, Any]]]:
    """``{image id: [{box (normalised), score, embedding}]}`` from ``/faces/recognize``."""
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        body = _post(client, '/faces/recognize', {'confidence': 0.5}, images_dir / row['file_name'])
        boxes, embeddings = body.get('faces', []), body.get('embeddings', [])
        if body.get('status') != 'success' or len(boxes) != len(embeddings):
            raise DumpError(
                f'photo {row["file_name"]}: {len(boxes)} faces but {len(embeddings)} embeddings'
            )
        out[str(row['image_id'])] = [
            {'box': f['box'], 'score': f['score'], 'embedding': e}
            for f, e in zip(boxes, embeddings, strict=True)
        ]
    return out


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('what', choices=['detections', 'faces', 'ground-truth'])
    ap.add_argument('--api-url')
    ap.add_argument('--stack', choices=['A', 'B', 'C'])
    ap.add_argument('--pin', type=Path, required=True)
    ap.add_argument('--images-dir', type=Path)
    ap.add_argument('--instances', type=Path)
    ap.add_argument('--set-name', required=True)
    ap.add_argument('--api-key-file', type=Path, default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    paths.require_private_dir(args.out)
    rows = json.loads(args.pin.read_text())['images']
    ids = {int(r['image_id']) for r in rows}
    if args.what == 'ground-truth':
        doc, names = gt.load(args.instances, ids)
        args.out.write_text(json.dumps(doc))
        args.out.with_name(args.out.stem + '.names.json').write_text(json.dumps(names))
        return 0
    headers = (
        {'Authorization': f'Bearer {args.api_key_file.read_text().strip()}'}
        if args.api_key_file
        else {}
    )
    with httpx.Client(
        base_url=args.api_url, headers=headers, timeout=120.0, transport=transport
    ) as client:
        if args.what == 'detections':
            names = gt.names_from_instances(json.loads(args.instances.read_text()))
            body: dict[str, Any] = {'detections': detections(client, rows, args.images_dir, names)}
        else:
            body = {'faces': faces(client, rows, args.images_dir)}
    body.update({'stack': args.stack, 'set_name': args.set_name})
    args.out.write_text(json.dumps(body))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
