"""Dump what an ingest stored for a project and compare two dumps per detector.

    box_compare.py dump --api-url URL --project SLUG --out run1.json
    box_compare.py compare run1.json run2.json --detector NAME --tolerance 0.002
    box_compare.py compare run1.json run2.json --kind region --tolerance 0.002

``dump`` pages ``GET /images`` and reads ``GET /images/{image_id}`` of each image. Each served box is
written with the served ``detector`` and ``detector_version`` of the box (INTERFACE.md section 8), its
class, ``class_source``, ``class_detector`` and score; a region box also names its parent object. The
image id is content-derived, so two runs of one photo set line up.

``compare`` takes the boxes of one ``--kind`` (``item`` by default). With ``--detector`` (a name, or the
id ``name@version``) only the boxes that detector gave are compared; a box with no detector is in no
detector's set. It prints the images whose boxes or classes differ by more than ``--tolerance`` (the
largest coordinate difference) and exits 1 when there are any.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from scripts.lib import api_auth
from src.config.curation import CURATION_PREFIX
from src.domain.detector_ids import detector_id, parse_detector_id


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

PREFIX = CURATION_PREFIX
PAGE_LIMIT = 100
TIMEOUT_S = 120.0


def _pages(client: httpx.Client, base: str) -> Iterator[dict[str, Any]]:
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {'limit': PAGE_LIMIT}
        if cursor:
            params['cursor'] = cursor
        resp = client.get(f'{base}/images', params=params)
        resp.raise_for_status()
        page = resp.json()
        yield from page['items']
        cursor = page.get('next_cursor')
        if not cursor:
            return


def boxes_of_detail(image_id: str, detail: dict[str, Any]) -> list[dict[str, Any]]:
    """The dump rows of one ``GET /images/{id}`` answer."""
    items = {i['crop_id']: i for i in detail['items']}
    rows = []
    for box in detail['boxes']:
        item = items.get(box['crop_id'], {})
        is_region = box['kind'] == 'region'
        score = item.get('confidence')
        if is_region:
            for rb in item.get('region_boxes') or []:
                if rb.get('box_id') == box.get('box_id'):
                    score = rb.get('score')
        rows.append(
            {
                'image_id': image_id,
                'kind': box['kind'],
                'crop_id': box['crop_id'],
                'box_id': box.get('box_id'),
                'parent': box['crop_id'] if is_region else None,
                'bbox_norm': box['bbox_norm'],
                'detector': box.get('detector'),
                'detector_version': box.get('detector_version'),
                'class_name': box.get('class_name'),
                'class_source': item.get('class_source'),
                'class_detector': item.get('class_detector'),
                'score': score,
            }
        )
    return rows


def dump(client: httpx.Client, api_url: str, project: str) -> list[dict[str, Any]]:
    """Every stored box of the project, one row each, ordered by image id then box."""
    base = f'{api_url}{PREFIX}/projects/{project}'
    out: list[dict[str, Any]] = []
    for card in _pages(client, base):
        resp = client.get(f'{base}/images/{card["image_id"]}')
        resp.raise_for_status()
        out.extend(boxes_of_detail(card['image_id'], resp.json()))
    out.sort(key=lambda r: (r['image_id'], r['kind'], r['crop_id'], r['box_id'] or ''))
    return out


def _selected(
    rows: list[dict[str, Any]], kind: str, detector: str | None
) -> dict[str, list[dict[str, Any]]]:
    name, version = parse_detector_id(detector) if detector else (None, None)
    by_image: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row['kind'] != kind:
            continue
        if name is not None:
            if row.get('detector') is None:
                continue
            if version is None:
                if row['detector'] != name:
                    continue
            elif detector_id(row['detector'], row.get('detector_version')) != detector:
                continue
        by_image.setdefault(row['image_id'], []).append(row)
    return by_image


def _gap(a: dict[str, Any], b: dict[str, Any]) -> float:
    return float(max(abs(x - y) for x, y in zip(a['bbox_norm'], b['bbox_norm'], strict=True)))


def _image_differs(
    a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], tolerance: float
) -> bool:
    if len(a_rows) != len(b_rows):
        return True
    free = list(b_rows)
    for a in a_rows:
        best = min(free, key=lambda b: _gap(a, b))
        free.remove(best)
        if _gap(a, best) > tolerance or a['class_name'] != best['class_name']:
            return True
    return False


def differing_images(
    a: list[dict[str, Any]],
    b: list[dict[str, Any]],
    *,
    kind: str = 'item',
    detector: str | None = None,
    tolerance: float = 0.0,
) -> list[str]:
    """Image ids whose selected boxes or classes differ by more than ``tolerance``."""
    left, right = _selected(a, kind, detector), _selected(b, kind, detector)
    return sorted(
        image
        for image in left.keys() | right.keys()
        if _image_differs(left.get(image, []), right.get(image, []), tolerance)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump')
    d.add_argument('--api-url', required=True)
    api_auth.add_api_key_argument(d)
    d.add_argument('--project', required=True)
    d.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('a', type=Path)
    c.add_argument('b', type=Path)
    c.add_argument('--detector', help='a detector name or the id name@version')
    c.add_argument('--kind', choices=['item', 'region'], default='item')
    c.add_argument('--tolerance', type=float, default=0.0)
    ns = parser.parse_args(argv)
    if ns.cmd == 'dump':
        with httpx.Client(
            headers=api_auth.headers_for(ns.api_url, ns), timeout=TIMEOUT_S
        ) as client:
            rows = dump(client, ns.api_url, ns.project)
        ns.out.write_text(json.dumps({'project': ns.project, 'boxes': rows}))
        print(f'{len(rows)} boxes written to {ns.out}')
        return 0
    boxes = [json.loads(p.read_text())['boxes'] for p in (ns.a, ns.b)]
    bad = differing_images(*boxes, kind=ns.kind, detector=ns.detector, tolerance=ns.tolerance)
    for image in bad:
        print(f'differs: {image}')
    print(f'{len(bad)} differing image(s)')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
