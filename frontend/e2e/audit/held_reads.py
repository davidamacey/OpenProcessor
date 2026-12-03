"""Held reads for the audit's `loading` and `failed` states.

A `loading` view keeps its data requests waiting forever and a `failed` one answers them with 500,
so the screen's own skeleton or failure sentence is what the picture shows. The reads the app makes
on every route before it shows anything stay answered, so the page itself mounts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse


# Requests the app makes on every route before it shows anything; a loading or failed state keeps
# them answering so the page itself mounts.
_BOOTSTRAP = re.compile(
    r'/projects$|/health$|/map(\?|$)|(thumbnail|region_thumbnail|preview|/source)(/|$|\?)'
)

# What a failed list read says when a state names no sentence of its own: a cause and a next step,
# as the backend's served errors do.
LIST_FAILED = 'The list could not be read. Try again in a moment.'


def hold_api(
    stub: Any,
    *,
    fail: bool,
    only: str | None = None,
    own_query: bool = False,
    detail: str = LIST_FAILED,
) -> None:
    """Every data request but the bootstrap ones waits forever (`loading`) or answers 500 with
    `detail`. With `only`, just the reads whose path matches it do, the bootstrap ones too: the
    screen whose own bootstrap read is the data (the project list) is held on it. With
    `own_query`, a read with no query string still passes: the root load reads the project list
    bare and must succeed for the page to mount, the page's own read carries a filter."""
    body = json.dumps({'detail': detail})
    pattern = re.compile(only) if only else None

    def handle(route: Any) -> None:
        url = urlparse(route.request.url)
        path = url.path
        if ((pattern.search(path) is None) if pattern else _BOOTSTRAP.search(path)) or (
            own_query and not url.query
        ):
            route.fallback()
        elif fail:
            route.fulfill(status=500, content_type='application/json', body=body)

    stub.page.route(f'**{stub.api_prefix}/**', handle)


def degraded(
    serve: Callable[[Any], None],
    *,
    fail: bool,
    only: str | None = None,
    own_query: bool = False,
    detail: str = LIST_FAILED,
) -> Callable[[Any], None]:
    def run(stub: Any) -> None:
        serve(stub)
        hold_api(stub, fail=fail, only=only, own_query=own_query, detail=detail)

    return run
