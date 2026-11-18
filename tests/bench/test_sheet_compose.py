"""sheet_compose: the table of medians, the 95th percentile and the share, with a fake clock and a
fake model client; an unreachable endpoint is a named error."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import httpx
import pytest
from PIL import Image

from scripts.bench import sheet_compose as sc


if TYPE_CHECKING:
    from collections.abc import Callable


def _jpeg(color: int) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', (64, 48), (color, 80, 120)).save(out, format='JPEG')
    return out.getvalue()


def _crops(n: int = 30, *, boxed: bool = True) -> list[sc.Crop]:
    boxes = ((0.1, 0.1, 0.6, 0.6),) if boxed else ()
    return [sc.Crop(f'c{i}', f'b{i}', _jpeg(i * 7 % 255), boxes) for i in range(n)]


class _Clock:
    """Each call moves the clock on; the steps alternate compose, trip, compose, trip."""

    def __init__(self, steps: list[float]) -> None:
        self.now = 0.0
        self._steps = iter(steps)
        self._calls = 0

    def __call__(self) -> float:
        self._calls += 1
        if self._calls % 2 == 1:  # the start of a timed span: no time passes
            return self.now
        self.now += next(self._steps)
        return self.now


async def _send_ok(_data: bytes, _mime: str) -> None:
    return None


@pytest.mark.asyncio
async def test_the_table_has_median_p95_roundtrip_and_share() -> None:
    # 20 sheets of each kind: compose 10 ms (the 20th one 30 ms), round trip 90 ms.
    pair = [0.010, 0.090] * 19 + [0.030, 0.090]
    lines: list[str] = []

    reports = await sc.bench(20, _crops(), _send_ok, clock=_Clock(pair * 2), out=lines.append)

    assert [r.kind for r in reports] == ['cluster', 'overlay']
    first = reports[0]
    assert first.compose_median_ms == pytest.approx(10.0)
    assert first.compose_p95_ms == pytest.approx(10.0)  # nearest rank 19 of 20
    assert first.trip_median_ms == pytest.approx(90.0)
    assert first.share_median == pytest.approx(0.10)
    assert first.lane_d10_runs  # 10% is above the 5% bar
    assert lines[0].startswith(
        'kind=cluster sheets=20 compose_median_ms=10.00 compose_p95_ms=10.00'
    )
    assert 'roundtrip_median_ms=90.00 share_median=10.00% -> lane D10 runs' in lines[0]


def test_the_bar_is_five_percent_or_fifty_milliseconds() -> None:
    quiet = sc.report('cluster', [1.0, 1.0], [99.0, 99.0])
    slow_but_small_share = sc.report('cluster', [60.0, 60.0], [6000.0, 6000.0])
    assert not quiet.lane_d10_runs
    assert slow_but_small_share.lane_d10_runs


def test_the_95th_percentile_is_the_nearest_rank() -> None:
    assert sc.percentile(list(map(float, range(1, 101))), 95) == 95.0
    assert sc.percentile([4.0], 95) == 4.0


@pytest.mark.asyncio
async def test_each_sheet_is_sent_once_with_its_picture_type() -> None:
    sent: list[tuple[int, str]] = []

    async def send(data: bytes, mime: str) -> None:
        sent.append((len(data), mime))

    await sc.bench(3, _crops(), send, out=lambda _l: None)

    assert [m for _n, m in sent] == ['image/png'] * 3 + ['image/jpeg'] * 3
    assert all(n > 0 for n, _m in sent)


@pytest.mark.asyncio
async def test_too_few_crops_for_a_cluster_sheet_is_a_named_error() -> None:
    with pytest.raises(sc.SheetBenchError, match='needs 24 crops; the project gave 5'):
        await sc.bench(1, _crops(5), _send_ok, out=lambda _l: None)


@pytest.mark.asyncio
async def test_no_region_boxes_is_a_named_error_for_the_overlay() -> None:
    with pytest.raises(sc.SheetBenchError, match='no crop of the project has stored region boxes'):
        await sc.measure_kind('overlay', 1, _crops(boxed=False), _send_ok, lambda: 0.0)


def _sender(handler: Callable[[httpx.Request], httpx.Response]) -> sc.EndpointSender:
    return sc.EndpointSender(
        name='local',
        base_url='http://vlm.invalid/v1',
        model='m',
        api_key='EMPTY',
        provider='vllm',
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        requests_per_second=1000.0,
        attempts=1,
    )


@pytest.mark.asyncio
async def test_the_sender_posts_the_picture_to_the_chat_route() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={'choices': [{'message': {'content': 'OK'}}]})

    sender = _sender(handler)
    await sender(b'png-bytes', 'image/png')
    await sender.aclose()

    assert str(seen[0].url) == 'http://vlm.invalid/v1/chat/completions'
    assert b'data:image/png;base64,' in seen[0].content


@pytest.mark.asyncio
async def test_an_unreachable_endpoint_is_a_named_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('connection refused', request=request)

    sender = _sender(refuse)
    with pytest.raises(sc.SheetBenchError, match="endpoint 'local' failed"):
        await sc.bench(1, _crops(), sender, out=lambda _l: None)
    await sender.aclose()
