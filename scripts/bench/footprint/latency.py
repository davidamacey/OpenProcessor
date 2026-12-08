"""Latency of the named library routes (plan section 11.1): N sequential GETs, p50/p95/p99.

The routes are the ones the plan's bars name. ``timeline/photos`` needs a bucket, so the probe reads
``timeline/buckets`` first and uses the busiest month. The key comes from ``scripts/lib/api_auth.py``.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Final

from scripts.bench.baseline_report import percentile


TIMEOUT_S: Final = 60.0
PHOTOS: Final = 'timeline_photos'
SEARCH: Final = 'search'
PEOPLE: Final = 'people'
LIMIT: Final = 50

Fetch = Callable[[str], tuple[int, float]]


def summarize_ms(values_ms: list[float]) -> dict[str, float]:
    """n, p50, p95, p99 and max of a list of milliseconds (zeros for an empty list)."""
    return {
        'n': float(len(values_ms)),
        'p50_ms': percentile(values_ms, 50),
        'p95_ms': percentile(values_ms, 95),
        'p99_ms': percentile(values_ms, 99),
        'max_ms': max(values_ms) if values_ms else 0.0,
    }


def busiest_bucket(buckets: Mapping[str, Any]) -> str:
    """Key of the month with the most photos in a ``timeline/buckets`` answer."""
    rows = buckets.get('buckets') or []
    if not rows:
        msg = 'the library has no dated photos: ingest first, then probe'
        raise ValueError(msg)
    return str(max(rows, key=lambda b: int(b['count']))['key'])


def route_urls(base: str, bucket: str, query: str) -> dict[str, str]:
    """The probed URLs under ``base`` (``{api}{prefix}/projects/{slug}``)."""
    q = urllib.parse.urlencode
    return {
        PHOTOS: f'{base}/library/timeline/photos?{q({"bucket": bucket, "limit": LIMIT})}',
        SEARCH: f'{base}/library/search?{q({"q": query, "limit": LIMIT})}',
        PEOPLE: f'{base}/library/people?{q({"limit": LIMIT})}',
    }


def make_fetch(headers: Mapping[str, str]) -> Fetch:
    """A GET that returns (status, seconds); a refused or failed call is status 0 or the HTTP code."""

    def fetch(url: str) -> tuple[int, float]:
        req = urllib.request.Request(url, headers=dict(headers), method='GET')
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:  # nosec B310  operator-supplied API base
                r.read()
                status = int(r.status)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
        except (urllib.error.URLError, TimeoutError, OSError):
            status = 0
        return status, time.perf_counter() - t0

    return fetch


def probe(urls: Mapping[str, str], fetch: Fetch, n: int) -> dict[str, dict[str, float]]:
    """``n`` sequential GETs per route; ``failed`` counts answers that were not 2xx (those are left
    out of the percentiles, so a refused route cannot look fast)."""
    out: dict[str, dict[str, float]] = {}
    for name, url in urls.items():
        ok_ms: list[float] = []
        failed = 0
        for _ in range(n):
            status, seconds = fetch(url)
            if 200 <= status < 300:
                ok_ms.append(seconds * 1000.0)
            else:
                failed += 1
        out[name] = {**summarize_ms(ok_ms), 'failed': float(failed)}
    return out
