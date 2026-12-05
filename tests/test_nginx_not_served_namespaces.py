"""Every core route the app origin does not proxy answers a JSON 404 there, never the app shell.

The origin (``frontend/nginx.conf``) proxies the curation prefix and the API's docs pages; every other
top-level namespace the API serves belongs to the API port. The not-served locations name those
namespaces by hand, so a router added to the API without a name there would answer the single-page
shell (GET) or 405 (writes) at the origin. This test reads the namespaces from the route table, so the
list cannot drift (``/jobs`` and ``/persons`` were missing: P13-10).
https://nginx.org/en/docs/http/ngx_http_core_module.html#location
"""

from __future__ import annotations

import re
from pathlib import Path

from src.app.factory import create_app
from tests._route_helpers import api_routes


CONF = (Path(__file__).resolve().parents[1] / 'frontend' / 'nginx.conf').read_text('utf-8')
API_PREFIX = '/curation'

PROXIED_OR_SERVED = frozenset({'', 'curation', 'docs', 'openapi.json', 'redoc'})
"""The root page and the namespaces nginx proxies to the API (the curation prefix, the docs pages)."""
PROBES = frozenset({'live', 'ready'})
"""The probes the origin shows 200 for; the evaluation kit expects exactly that."""


def _not_served_pattern() -> re.Pattern[str]:
    found = re.search(r'location ~ (\^/\([^)]*\)\(/\|\$\)\|\^__API_PREFIX__\$) \{', CONF)
    assert found, 'the not-served location of nginx.conf'
    return re.compile(found.group(1).replace('__API_PREFIX__', API_PREFIX))


def _bookmark_pattern() -> re.Pattern[str]:
    found = re.search(r'location ~ (\^/\([^)]*\)\(/\|\$\)) \{\s*if \(\$http_sec_fetch_mode', CONF)
    assert found, 'the bookmark location of nginx.conf'
    return re.compile(found.group(1))


def test_every_core_namespace_of_the_api_is_named_in_the_not_served_locations() -> None:
    served = _not_served_pattern()
    bookmarks = _bookmark_pattern()
    segments = {(ctx.path or '').lstrip('/').split('/', 1)[0] for ctx in api_routes(create_app())}
    missing = sorted(
        s
        for s in segments - PROXIED_OR_SERVED - PROBES
        if not (served.match(f'/{s}') or bookmarks.match(f'/{s}'))
    )
    assert missing == [], f'answered with the app shell at the origin: {missing}'


def test_the_route_table_walk_finds_the_core_namespaces() -> None:
    segments = {(ctx.path or '').lstrip('/').split('/', 1)[0] for ctx in api_routes(create_app())}
    assert {'jobs', 'persons', 'internal', 'detect', 'v1'} <= segments
