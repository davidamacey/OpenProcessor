"""Record the core routes' answers, then check a later build against them.

    engine_route_compare.py record  --api http://127.0.0.1:4603 --photos DIR --out DIR [--count 200]
    engine_route_compare.py compare --api http://127.0.0.1:4603 --photos DIR --recorded DIR [--count 200]

``record`` sends the first ``--count`` photos of ``--photos`` (public photos only, sorted by name)
to every route the Python picture paths serve today and writes one ``<route>.json`` per route under
``--out``: the request label, the status, the answer (vectors included) and the latency. Run it
against the stack that still decodes in Python: that is the baseline. ``compare`` sends the same
requests to the running stack and fails (exit 1) when, for any route:

* a status or a field of an answer differs (timing fields and the per-call ``request_id`` are skipped; lists of boxes are matched by overlap, not by position; ``--float-tol`` loosens
  plain numbers only and is 0 by default);
* a vector (a list of at least 32 numbers) has a cosine to the recorded one below 0.995, or the
  median cosine over the route is below 0.999;
* the median latency is above the recorded median (times ``--latency-slack``, 1.0 by default).

The script talks HTTP only and imports one pure module of ``src/`` (``domain.box_overlap``), so it
runs as ``python -m scripts.bench.engine_route_compare`` from a checkout against any stack.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
import numpy as np

from scripts.bench.api_shape import (
    API_VERSIONS,
    Work,
    analyze_form,
    analyze_params,
    near_duplicates_field,
)
from scripts.lib import api_auth
from src.domain.box_overlap import iou


if TYPE_CHECKING:
    from collections.abc import Sequence

PHOTO_SUFFIXES = frozenset({'.jpg', '.jpeg', '.png', '.webp'})
DEFAULT_COUNT = 200
CHUNK = 8
TIMEOUT_S = 300.0
VECTOR_MIN_LEN = 32
MIN_COSINE = 0.995
MIN_MEDIAN_COSINE = 0.999
#: Fields that hold a duration or a clock reading; they differ on every call.
TIMING = re.compile(r'(^|_)(ms|time|timestamp|elapsed|latency|duration)(_|$)')
#: Fields that are new on every call without being a clock reading.
PER_CALL = frozenset({'request_id'})
BOX_EDGES = ('x1', 'y1', 'x2', 'y2')
TEXTS = (
    'a photo of a dog',
    'a photo of a cat',
    'a red car on a street',
    'a person riding a bicycle',
    'a plate of food on a table',
    'a bus in the city',
    'a bird on a branch',
    'a boat on the water',
    'a train at a station',
    'a living room with a sofa',
    'a kitchen with a stove',
    'a child playing with a ball',
    'a horse in a field',
    'a street sign at night',
    'a laptop on a desk',
    'a group of people at a table',
    'a bowl of fruit',
    'a skateboarder in the air',
    'a tall building',
    'a close up of a face',
)
BOXES = '[[0.1, 0.1, 0.6, 0.6], [0.4, 0.3, 0.95, 0.9]]'

Shape = Literal['one', 'pair', 'chunk', 'text', 'boxes']
TextAs = Literal['json', 'param']


@dataclass(frozen=True)
class Route:
    """One route and how a request to it is built from the photo set."""

    name: str
    path: str
    shape: Shape
    file_field: str = 'image'
    params: dict[str, str] = field(default_factory=dict)
    data: dict[str, str] = field(default_factory=dict)
    text_as: TextAs = 'json'


@dataclass(frozen=True)
class Req:
    """One request: its label (stable across runs) and what goes on the wire."""

    label: str
    path: str
    files: tuple[tuple[str, Path], ...] = ()
    data: dict[str, str] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    body: dict[str, str] | None = None


def routes(detector_model: str, api_version: str = '0.8') -> tuple[Route, ...]:
    """Every route lane D3 moves onto the engine."""
    return (
        Route('detect', '/detect', 'one'),
        Route('detect_batch', '/detect/batch', 'chunk', file_field='images'),
        Route('faces_detect', '/faces/detect', 'one'),
        Route('faces_recognize', '/faces/recognize', 'one'),
        Route('faces_verify', '/faces/verify', 'pair'),
        Route('faces_identify', '/faces/identify', 'one'),
        Route('faces_search', '/faces/search', 'one'),
        Route('embed_image', '/embed/image', 'one'),
        Route('embed_batch', '/embed/batch', 'chunk', file_field='images'),
        Route('embed_boxes', '/embed/boxes', 'boxes', data={'boxes': BOXES}),
        Route('embed_text', '/embed/text', 'text'),
        Route('ocr_predict', '/ocr/predict', 'one'),
        Route('ocr_batch', '/ocr/batch', 'chunk', file_field='images'),
        Route(
            'analyze',
            '/analyze',
            'one',
            params=analyze_params(api_version, Work(crop_vectors=True)),
            data=analyze_form(api_version, Work(crop_vectors=True)),
        ),
        Route('analyze_batch', '/analyze/batch', 'chunk', file_field='images'),
        Route('models_test', f'/models/{detector_model}/test', 'one', file_field='file'),
        Route('search_face', '/search/face', 'one'),
        Route('search_image', '/search/image', 'one'),
        Route('search_object', '/search/object', 'one'),
        Route('search_ocr', '/search/ocr', 'text', text_as='param'),
        Route('search_text', '/search/text', 'text', text_as='param'),
        Route(
            'ingest_batch',
            '/ingest/batch',
            'chunk',
            file_field='images',
            data={'skip_duplicates': 'false', **near_duplicates_field(api_version, False)},
        ),
    )


def select_photos(folder: Path, count: int) -> list[Path]:
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    if len(photos) < count:
        msg = f'{folder} holds {len(photos)} photos, {count} wanted'
        raise SystemExit(msg)
    return photos[:count]


def requests_for(route: Route, photos: Sequence[Path]) -> list[Req]:
    """The requests of a route over a photo set; the labels are what ``compare`` matches on."""
    if route.shape == 'text':
        key = 'text'
        return [
            Req(
                t,
                route.path,
                params={'text': t} if route.text_as == 'param' else {},
                body={key: t} if route.text_as == 'json' else None,
            )
            for t in TEXTS
        ]
    if route.shape == 'chunk':
        return [
            Req(
                '|'.join(p.name for p in group),
                route.path,
                files=tuple((route.file_field, p) for p in group),
                data=dict(route.data),
                params=dict(route.params),
            )
            for group in (photos[i : i + CHUNK] for i in range(0, len(photos), CHUNK))
        ]
    if route.shape == 'pair':
        return [
            Req(
                f'{a.name}|{b.name}',
                route.path,
                files=(('image1', a), ('image2', b)),
                params=dict(route.params),
            )
            for a, b in zip(photos, [*photos[1:], photos[0]], strict=True)
        ]
    return [
        Req(
            p.name,
            route.path,
            files=((route.file_field, p),),
            data=dict(route.data),
            params=dict(route.params),
        )
        for p in photos
    ]


def send(client: httpx.Client, req: Req) -> dict[str, Any]:
    """One request; the status, the answer (JSON, else its text) and the wall time."""
    files = [
        (name, (path.name, path.read_bytes(), mimetypes.guess_type(path.name)[0] or 'image/jpeg'))
        for name, path in req.files
    ]
    started = time.perf_counter()
    if req.body is not None:
        resp = client.post(req.path, json=req.body, params=req.params)
    else:
        resp = client.post(req.path, files=files or None, data=req.data, params=req.params)
    ms = (time.perf_counter() - started) * 1000.0
    try:
        answer: Any = resp.json()
    except ValueError:
        answer = {'_text': resp.text}
    return {'label': req.label, 'status': resp.status_code, 'answer': answer, 'ms': ms}


def record(
    client: httpx.Client,
    photos: Sequence[Path],
    out: Path,
    detector_model: str,
    api_version: str = '0.8',
) -> dict[str, int]:
    """Write ``<route>.json`` for every route; return the request count per route."""
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for route in routes(detector_model, api_version):
        sent = [send(client, req) for req in requests_for(route, photos)]
        doc = {
            'route': route.name,
            'path': route.path,
            'median_ms': statistics.median(r['ms'] for r in sent),
            'requests': sent,
        }
        (out / f'{route.name}.json').write_text(json.dumps(doc))
        counts[route.name] = len(sent)
    return counts


@dataclass
class Diffs:
    """What differs between two answers: field differences and the cosine of each vector."""

    fields: list[str] = field(default_factory=list)
    cosines: list[float] = field(default_factory=list)


def _is_number(x: object) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _is_vector(x: object) -> bool:
    return isinstance(x, list) and len(x) >= VECTOR_MIN_LEN and all(_is_number(v) for v in x)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 1.0 if not va.any() and not vb.any() else 0.0
    return float(va @ vb / denom)


def _box_of(item: object) -> list[float] | None:
    """The ``(x1, y1, x2, y2)`` of a served box: four edge fields or a ``box`` list; else None."""
    if not isinstance(item, dict):
        return None
    if all(_is_number(item.get(k)) for k in BOX_EDGES):
        return [float(item[k]) for k in BOX_EDGES]
    box = item.get('box')
    if isinstance(box, list) and len(box) == len(BOX_EDGES) and all(_is_number(v) for v in box):
        return [float(v) for v in box]
    return None


def _match_by_overlap(old: list[Any], new: list[Any]) -> list[Any]:
    """``new`` reordered so each item sits against the recorded box it overlaps most.

    Lists that are not all boxes, or differ in length, come back unchanged.
    """
    old_boxes = [_box_of(x) for x in old]
    new_boxes = [_box_of(x) for x in new]
    if len(old) != len(new) or None in old_boxes or None in new_boxes:
        return new
    free = list(range(len(new)))
    ordered = []
    for ob in old_boxes:
        best = max(free, key=lambda j: iou(ob or [], new_boxes[j] or []))
        free.remove(best)
        ordered.append(new[best])
    return ordered


def diff(
    old: Any, new: Any, path: str, out: Diffs, tol: float
) -> None:  # cohesive: one walk over any JSON shape, a branch per shape
    """Walk two answers: vectors by cosine, everything else equal, timing fields skipped."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            if TIMING.search(key) or key in PER_CALL:
                continue
            if key not in old or key not in new:
                side = 'recorded' if key in old else 'new'
                out.fields.append(f'{path}.{key}: only in the {side} answer')
            else:
                diff(old[key], new[key], f'{path}.{key}', out, tol)
    elif _is_vector(old) and _is_vector(new):
        if len(old) != len(new):
            out.fields.append(f'{path}: vector width {len(old)} became {len(new)}')
        else:
            out.cosines.append(_cosine(old, new))
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            out.fields.append(f'{path}: {len(old)} items became {len(new)}')
            return
        for i, (a, b) in enumerate(zip(old, _match_by_overlap(old, new), strict=True)):
            diff(a, b, f'{path}[{i}]', out, tol)
    elif _is_number(old) and _is_number(new):
        if abs(old - new) > tol:
            out.fields.append(f'{path}: {old} became {new}')
    elif old != new:
        out.fields.append(f'{path}: {old!r} became {new!r}')


@dataclass
class RouteResult:
    route: str
    fields: list[str]
    cosines: list[float]
    recorded_ms: float
    new_ms: float
    problems: list[str] = field(default_factory=list)


def judge(res: RouteResult, latency_slack: float) -> list[str]:
    """The reasons a route fails the bar; empty when it passes."""
    problems = list(res.problems)
    if res.fields:
        shown = '; '.join(res.fields[:3])
        problems.append(f'{len(res.fields)} field difference(s): {shown}')
    if res.cosines:
        low = min(res.cosines)
        median = statistics.median(res.cosines)
        if low < MIN_COSINE:
            problems.append(f'lowest vector cosine {low:.5f} is below {MIN_COSINE}')
        if median < MIN_MEDIAN_COSINE:
            problems.append(f'median vector cosine {median:.5f} is below {MIN_MEDIAN_COSINE}')
    if res.new_ms > res.recorded_ms * latency_slack:
        problems.append(
            f'median latency {res.new_ms:.1f} ms is above the recorded {res.recorded_ms:.1f} ms'
        )
    return problems


def compare_route(
    client: httpx.Client, route: Route, photos: Sequence[Path], recorded: Path, tol: float
) -> RouteResult:
    doc = json.loads((recorded / f'{route.name}.json').read_text())
    old_by_label = {r['label']: r for r in doc['requests']}
    sent = {req.label: send(client, req) for req in requests_for(route, photos)}
    result = RouteResult(route.name, [], [], float(doc['median_ms']), 0.0)
    if set(sent) != set(old_by_label):
        result.problems.append('the recorded requests are not these photos: record again')
        result.new_ms = statistics.median(r['ms'] for r in sent.values())
        return result
    out = Diffs()
    for label, new in sent.items():
        old = old_by_label[label]
        if old['status'] != new['status']:
            out.fields.append(f'{label}: status {old["status"]} became {new["status"]}')
        else:
            diff(old['answer'], new['answer'], label, out, tol)
    result.fields, result.cosines = out.fields, out.cosines
    result.new_ms = statistics.median(r['ms'] for r in sent.values())
    return result


def compare(
    client: httpx.Client,
    photos: Sequence[Path],
    recorded: Path,
    detector_model: str,
    *,
    tol: float = 0.0,
    latency_slack: float = 1.0,
    api_version: str = '0.8',
) -> dict[str, list[str]]:
    """Problems per route (empty list = passed)."""
    verdicts: dict[str, list[str]] = {}
    for route in routes(detector_model, api_version):
        res = compare_route(client, route, photos, recorded, tol)
        verdicts[route.name] = judge(res, latency_slack)
    return verdicts


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('record', 'compare'):
        s = sub.add_parser(name)
        s.add_argument('--api', default='http://127.0.0.1:4603')
        api_auth.add_api_key_argument(s)
        s.add_argument('--photos', type=Path, required=True)
        s.add_argument('--count', type=int, default=DEFAULT_COUNT)
        s.add_argument('--detector-model', default='yolov11_small')
        s.add_argument(
            '--api-version',
            choices=API_VERSIONS,
            default='0.8',
            help='request shape to send: 0.7 flags or 0.8 plan and stages (same intended work)',
        )
    sub.choices['record'].add_argument('--out', type=Path, required=True)
    sub.choices['compare'].add_argument('--recorded', type=Path, required=True)
    sub.choices['compare'].add_argument('--float-tol', type=float, default=0.0)
    sub.choices['compare'].add_argument('--latency-slack', type=float, default=1.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    photos = select_photos(args.photos, args.count)
    with httpx.Client(
        headers=api_auth.headers_for(args.api, args), base_url=args.api, timeout=TIMEOUT_S
    ) as client:
        if args.mode == 'record':
            counts = record(client, photos, args.out, args.detector_model, args.api_version)
            print(f'recorded {sum(counts.values())} requests over {len(counts)} routes')
            return 0
        verdicts = compare(
            client,
            photos,
            args.recorded,
            args.detector_model,
            tol=args.float_tol,
            latency_slack=args.latency_slack,
            api_version=args.api_version,
        )
    for name, problems in verdicts.items():
        print(f'{"FAIL" if problems else "ok  "} {name}')
        for problem in problems:
            print(f'     {problem}')
    return 1 if any(verdicts.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
