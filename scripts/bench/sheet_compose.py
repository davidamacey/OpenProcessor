"""Measure how long the VLM sheets take to compose, against the round trip that follows.

    .venv/bin/python -m scripts.bench.sheet_compose run --project P --count 200 --endpoint NAME

The gate row "sheet composition" of chapter 1. The crops are the derived files of a project that
was ingested from a public set (``crop_store_keys``, the engine cuts what is missing). For each
kind it builds ``--count`` sheets, times every composition with ``time.perf_counter``, sends each
sheet to the VLM endpoint NAME with ``post_chat_with_retry`` and times the round trip:

* ``cluster``: ``build_cluster_sheet`` over 24 crops;
* ``overlay``: ``draw_region_overlay`` on a crop with its stored region boxes.

It prints, per kind, the median and the 95th percentile of the composition (ms), the median round
trip (ms) and the median share ``composition / (composition + round trip)``. When the median share
is above 5% or the median composition above 50 ms, the conditional lane D10 runs for that kind.
Run it against a stack that is up, with the project's derived files readable at ``OP_STORAGE_URL``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import math
import random
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from src.services.labeling.contact_sheet import SheetMember, build_cluster_sheet
from src.services.labeling.region_overlay import draw_region_overlay
from src.services.labeling.vlm_client import (
    _TokenBucket,
    build_auth_headers,
    build_http_client,
    post_chat_with_retry,
)
from src.services.labeling.vlm_models import VlmRequestRejectedError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.labeling.region_overlay import BBoxNorm

KINDS = ('cluster', 'overlay')
CLUSTER_MEMBERS = 24
SHARE_BAR = 0.05
MS_BAR = 50.0
POOL_ITEMS = 600

Clock = Callable[[], float]
Send = Callable[[bytes, str], Awaitable[None]]


class SheetBenchError(RuntimeError):
    """A named failure of the measurement: the endpoint, the crops or a composition."""


@dataclass(frozen=True)
class Crop:
    """One stored crop: its derived file's bytes and the region boxes inside it (crop space)."""

    item_id: str
    box_id: str
    jpeg: bytes
    boxes: tuple[BBoxNorm, ...]


@dataclass(frozen=True)
class KindReport:
    kind: str
    sheets: int
    compose_median_ms: float
    compose_p95_ms: float
    trip_median_ms: float
    share_median: float

    @property
    def lane_d10_runs(self) -> bool:
        return self.share_median > SHARE_BAR or self.compose_median_ms > MS_BAR

    def line(self) -> str:
        verdict = 'lane D10 runs' if self.lane_d10_runs else 'lane D10 does not run'
        return (
            f'kind={self.kind} sheets={self.sheets} '
            f'compose_median_ms={self.compose_median_ms:.2f} '
            f'compose_p95_ms={self.compose_p95_ms:.2f} '
            f'roundtrip_median_ms={self.trip_median_ms:.2f} '
            f'share_median={self.share_median * 100:.2f}% -> {verdict}'
        )


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile ``q`` (0 to 100) of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def report(kind: str, compose_ms: Sequence[float], trip_ms: Sequence[float]) -> KindReport:
    shares = [c / (c + t) for c, t in zip(compose_ms, trip_ms, strict=True)]
    return KindReport(
        kind=kind,
        sheets=len(compose_ms),
        compose_median_ms=statistics.median(compose_ms),
        compose_p95_ms=percentile(compose_ms, 95),
        trip_median_ms=statistics.median(trip_ms),
        share_median=statistics.median(shares),
    )


def compose_cluster(crops: Sequence[Crop], i: int) -> tuple[bytes, str]:
    if len(crops) < CLUSTER_MEMBERS:
        raise SheetBenchError(
            f'a cluster sheet needs {CLUSTER_MEMBERS} crops; the project gave {len(crops)}'
        )
    picked = random.Random(i).sample(list(crops), CLUSTER_MEMBERS)
    members = [SheetMember(item_id=c.item_id, image=c.jpeg, box_id=c.box_id) for c in picked]
    sheet = build_cluster_sheet(members, sheet_id=f'bench-{i}', seed=i, kind='object')
    return sheet.png, 'image/png'


def compose_overlay(crops: Sequence[Crop], i: int) -> tuple[bytes, str]:
    boxed = [c for c in crops if c.boxes]
    if not boxed:
        raise SheetBenchError(
            'no crop of the project has stored region boxes; run the region stage'
        )
    crop = boxed[i % len(boxed)]
    drawn = draw_region_overlay(crop.jpeg, crop.boxes)
    if drawn is None:
        raise SheetBenchError(f'the overlay of crop {crop.item_id} could not be drawn')
    return drawn, 'image/jpeg'


_COMPOSERS: dict[str, Callable[[Sequence[Crop], int], tuple[bytes, str]]] = {
    'cluster': compose_cluster,
    'overlay': compose_overlay,
}


async def measure_kind(
    kind: str, count: int, crops: Sequence[Crop], send: Send, clock: Clock
) -> KindReport:
    """Build ``count`` sheets of ``kind``; time each composition and each round trip."""
    compose = _COMPOSERS[kind]
    compose_ms: list[float] = []
    trip_ms: list[float] = []
    for i in range(count):
        started = clock()
        data, mime = compose(crops, i)
        compose_ms.append((clock() - started) * 1000)
        started = clock()
        await send(data, mime)
        trip_ms.append((clock() - started) * 1000)
    return report(kind, compose_ms, trip_ms)


class EndpointSender:
    """Sends one picture with a one-word prompt to a VLM endpoint and waits for the answer."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str,
        provider: Any,
        client: httpx.AsyncClient,
        requests_per_second: float,
        attempts: int,
    ) -> None:
        self._name = name
        self._url = f'{base_url.rstrip("/")}/chat/completions'
        self._model = model
        self._headers = build_auth_headers(api_key, provider)
        self._client = client
        self._bucket = _TokenBucket(rate=requests_per_second)
        self._attempts = attempts

    async def __call__(self, data: bytes, mime: str) -> None:
        picture = base64.b64encode(data).decode('ascii')
        payload = {
            'model': self._model,
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': 'Reply with the single word OK.'},
                        {
                            'type': 'image_url',
                            'image_url': {'url': f'data:{mime};base64,{picture}'},
                        },
                    ],
                }
            ],
            'max_tokens': 4,
        }
        try:
            await post_chat_with_retry(
                self._client,
                self._url,
                self._headers,
                payload,
                self._bucket,
                attempts=self._attempts,
            )
        except (httpx.HTTPError, VlmRequestRejectedError) as exc:
            raise SheetBenchError(f'endpoint {self._name!r} failed: {exc}') from exc

    async def aclose(self) -> None:
        await self._client.aclose()


async def open_sender(name: str) -> EndpointSender:
    """The sender of the registered endpoint ``name`` (a named error when it is not registered)."""
    from src.services.labeling.vlm_endpoints import (
        get_vlm_endpoint,
        refresh_vlm_state,
        resolve_api_key,
    )

    await refresh_vlm_state()
    endpoint = get_vlm_endpoint(name)
    if endpoint is None:
        raise SheetBenchError(f'no VLM endpoint named {name!r}')
    body = endpoint.body
    return EndpointSender(
        name=name,
        base_url=body.base_url,
        model=body.model,
        api_key=resolve_api_key(body.api_key_ref, is_env_builtin=endpoint.source == 'env')
        or 'EMPTY',
        provider=body.provider,
        client=build_http_client(body.timeout_s),
        requests_per_second=body.requests_per_second,
        attempts=3,
    )


def _inside_crop(box: Sequence[float], item: Sequence[float]) -> BBoxNorm:
    """``box`` (photo space) as a fraction of the item's crop, kept inside 0 to 1."""
    width, height = item[2] - item[0], item[3] - item[1]

    def clamp(v: float) -> float:
        return min(1.0, max(0.0, v))

    return (
        clamp((box[0] - item[0]) / width),
        clamp((box[1] - item[1]) / height),
        clamp((box[2] - item[0]) / width),
        clamp((box[3] - item[1]) / height),
    )


async def load_crops(opensearch: Any, max_items: int) -> list[Crop]:
    """Up to ``max_items`` crops of the bound project: the derived files of its stored items."""
    from src.config import get_curation_config, get_region_fields
    from src.domain.region_boxes import read_boxes
    from src.services.curation.derived_files import (
        CropCut,
        DerivedPhoto,
        crop_store_keys,
        derived_bytes,
    )
    from src.services.curation.reprocess_targets import scan_items

    fields = get_region_fields()
    rows = await scan_items(
        opensearch,
        {
            'bool': {
                'filter': [{'exists': {'field': 'image_id'}}, {'exists': {'field': 'bbox_norm'}}]
            }
        },
        index=get_curation_config().items_index,
        includes=['image_id', 'image_path', 'bbox_norm', fields.boxes],
        max_docs=max_items,
    )
    by_image: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for crop_id, source in rows:
        if len(source.get('bbox_norm') or []) == 4 and source.get('image_path'):
            by_image.setdefault(str(source['image_id']), []).append((crop_id, source))
    crops: list[Crop] = []
    for image_id, group in by_image.items():
        photo = DerivedPhoto(image_id, str(group[0][1]['image_path']))
        cuts = [CropCut(tuple(source['bbox_norm'])) for _id, source in group]
        keys = await crop_store_keys(photo, cuts)
        for (crop_id, source), cut, key in zip(group, cuts, keys, strict=True):
            boxes = tuple(
                _inside_crop(b.bbox_norm, source['bbox_norm']) for b in read_boxes(source, fields)
            )
            jpeg = await asyncio.to_thread(derived_bytes, key)
            crops.append(Crop(crop_id, cut.name, jpeg, boxes))
    return crops


async def bench(
    count: int,
    crops: Sequence[Crop],
    send: Send,
    *,
    clock: Clock = time.perf_counter,
    out: Callable[[str], None] = print,
) -> list[KindReport]:
    """Measure every kind and print one line each."""
    reports = [await measure_kind(kind, count, crops, send, clock) for kind in KINDS]
    for item in reports:
        out(item.line())
    return reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='compose and send the sheets, print the table')
    run.add_argument('--project', required=True, help='project slug (ingested from a public set)')
    run.add_argument('--count', type=int, default=200, help='sheets per kind (default 200)')
    run.add_argument('--endpoint', required=True, help='name of the VLM endpoint to send to')
    run.add_argument('--opensearch-url', default='http://localhost:4607')
    return parser


async def _run(args: argparse.Namespace) -> int:
    from src.services.projects.guard import make_script_opensearch

    opensearch = make_script_opensearch([args.opensearch_url], use_ssl=False, timeout=300)
    sender: EndpointSender | None = None
    try:
        crops = await load_crops(opensearch, POOL_ITEMS)
        sender = await open_sender(args.endpoint)
        await bench(args.count, crops, sender)
    except SheetBenchError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    finally:
        await opensearch.close()
        if sender is not None:
            await sender.aclose()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.count <= 0:
        build_parser().error('--count must be positive')
    from src.db.engine import run_with_engine
    from src.services.projects.script_binding import bind_script_project

    bind_script_project(args.project)
    return asyncio.run(run_with_engine(_run(args), 'sheet_compose'))


if __name__ == '__main__':
    sys.exit(main())
