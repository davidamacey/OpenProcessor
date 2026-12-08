"""``contracts/json/front_routes.json`` lists the routes the Rust front serves itself.

The docs check and the frontend's endpoint catalog both read it, so a route the front gains or
loses is one generated change, not two hand-kept lists.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'codegen'))
front_routes_contract = importlib.import_module('front_routes_contract')


def _routes(text: str) -> list[tuple[str, str]]:
    return [(r['method'], r['path']) for r in json.loads(text)['routes']]


def test_the_committed_file_is_what_the_sources_render() -> None:
    committed = (ROOT / 'contracts' / 'json' / 'front_routes.json').read_text(encoding='utf-8')
    assert committed == front_routes_contract.render()


def test_the_upload_route_the_core_ingest_routes_and_probes_are_listed() -> None:
    assert _routes(front_routes_contract.render()) == [
        ('GET', '/live'),
        ('POST', '/curation/projects/{project}/ingest/upload'),
        ('POST', '/curation/s/{link_id}/upload'),
        ('POST', '/curation/shared/albums/{share_id}/upload'),
        ('POST', '/ingest'),
        ('POST', '/ingest/batch'),
        ('POST', '/v1/ingest'),
        ('POST', '/v1/ingest/batch'),
    ]


def test_a_route_with_an_unknown_method_helper_is_refused() -> None:
    source = 'pub const P: &str = "/x";\nRouter::new().route(P, trace(h))\n'
    with pytest.raises(ValueError, match='trace'):
        front_routes_contract.parse_routes(source)


def test_a_constant_path_is_resolved_in_its_own_file() -> None:
    source = (
        'pub const P: &str = "/x/{id}";\nRouter::new().route(P, post(h)).route("/y", get_only(g))\n'
    )
    assert front_routes_contract.parse_routes(source) == [('POST', '/x/{id}'), ('GET', '/y')]
