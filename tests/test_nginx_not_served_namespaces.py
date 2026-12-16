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

from _full_app import full_app

from src.routers.models_export import MAX_FILE_SIZE_MB
from tests._route_helpers import api_routes


CONF = (Path(__file__).resolve().parents[1] / 'frontend' / 'nginx.conf').read_text('utf-8')
API_PREFIX = '/curation'

PROXIED_OR_SERVED = frozenset({'', 'curation', 'docs', 'openapi.json', 'redoc'})
"""The root page and the namespaces nginx proxies to the API (the curation prefix, the docs pages).
``models`` is not here: only the paths of the Add a detector page are proxied, every other one stays
not served (see the last tests)."""
PROBES = frozenset({'live', 'ready'})
"""The probes the origin shows 200 for; the evaluation kit expects exactly that."""


def _not_served_pattern() -> re.Pattern[str]:
    found = re.search(r'location ~ (\^/\([^)]*\)\(/\|\$\)\|\^__API_PREFIX__\$) \{', CONF)
    assert found, 'the not-served location of nginx.conf'
    return re.compile(found.group(1).replace('__API_PREFIX__', API_PREFIX))


def test_every_core_namespace_of_the_api_is_named_in_the_not_served_locations() -> None:
    served = _not_served_pattern()
    segments = {(ctx.path or '').lstrip('/').split('/', 1)[0] for ctx in api_routes(full_app())}
    missing = sorted(s for s in segments - PROXIED_OR_SERVED - PROBES if not served.match(f'/{s}'))
    assert missing == [], f'answered with the app shell at the origin: {missing}'


def test_the_route_table_walk_finds_the_core_namespaces() -> None:
    segments = {(ctx.path or '').lstrip('/').split('/', 1)[0] for ctx in api_routes(full_app())}
    assert {'jobs', 'persons', 'internal', 'detect'} <= segments


def _regex_locations() -> list[tuple[re.Pattern[str], str]]:
    found = re.finditer(r'^\s*location ~ ([^\n{]+) \{(.*?)\n\s*\}', CONF, re.MULTILINE | re.DOTALL)
    return [
        (re.compile(m.group(1).strip().replace('__API_PREFIX__', API_PREFIX)), m.group(2))
        for m in found
    ]


def _answer(path: str) -> str:
    """What nginx does with a path: the first regex location that matches wins (declaration order)."""
    for pattern, body in _regex_locations():
        if pattern.search(path):
            return (
                'not_served'
                if 'not_served_here' in body
                else 'proxy'
                if 'proxy_pass' in body
                else 'other'
            )
    return 'none'


PAGE_MODEL_PATHS = (
    '/models/upload',
    '/models/exports',
    '/models/export/3f2a',
    '/models/',
    '/models/yolo_x/load',
    '/models/yolo_x/unload',
    '/models/yolo_x',
)
"""The core /models paths frontend/src/lib/api_models.ts calls (the Add a detector page)."""


def test_the_core_models_paths_of_the_add_a_detector_page_are_proxied() -> None:
    assert [p for p in PAGE_MODEL_PATHS if _answer(p) != 'proxy'] == []


def test_every_other_models_path_stays_not_served() -> None:
    rest = ('/models', '/models/yolo_x/status', '/models/yolo_x/test', '/models/yolo_x/export')
    assert [p for p in rest if _answer(p) != 'not_served'] == []


def test_every_core_models_route_the_page_calls_is_a_real_route() -> None:
    paths = {ctx.path for ctx in api_routes(full_app()) if (ctx.path or '').startswith('/models')}
    assert {'/models/upload', '/models/exports', '/models/export/{task_id}', '/models/'} <= paths
    assert {
        '/models/{model_name}/load',
        '/models/{model_name}/unload',
        '/models/{model_name}',
    } <= paths


def test_the_models_upload_location_allows_the_api_cap_and_names_the_same_cap_when_it_refuses() -> (
    None
):
    body = next(b for p, b in _regex_locations() if p.search('/models/upload'))
    limit = re.search(r'client_max_body_size (\d+)m;', body)
    assert limit, 'the /models location sets a body cap'
    assert int(limit.group(1)) >= MAX_FILE_SIZE_MB
    refusal = re.search(r'location @model_too_large \{.*?"max_file_size_mb":(\d+)', CONF, re.DOTALL)
    assert refusal, 'the 413 refusal location of the models upload'
    assert int(refusal.group(1)) == MAX_FILE_SIZE_MB
    assert f'Maximum: {MAX_FILE_SIZE_MB}MB' in CONF
