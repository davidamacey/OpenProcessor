"""The routes outside a project (a share link's page, a combine job's page) get a real address from the
API of the deployment, so the live sweep opens them instead of skipping them."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
live_routes = importlib.import_module('fixtures.live_routes')

SLUG_ROUTE = '/s/[slug]'
RESUME_ROUTE = '/s/l/[link_id]'
COMBINE_ROUTE = '/projects/combine/[job_id]'
LINKS = '/curation/projects/lib/library/shares/links'


def deployment(answers: dict[str, Any], *, combined: bool = False) -> dict[str, dict[str, Any]]:
    rows = [
        {'slug': 'lib', 'kind': 'library', 'prefix': '/curation/projects/lib'},
        {'slug': 'ws', 'kind': 'workspace', 'prefix': '/curation/projects/ws'},
    ]
    if combined:
        rows.append(
            {
                'slug': 'merged',
                'kind': 'workspace',
                'prefix': '/curation/projects/merged',
                'origin': {'kind': 'combine', 'sources': ['a', 'b']},
            }
        )
    return {'/curation/projects': {'projects': rows}, **answers}


def resolve(routes: list[str], world: dict[str, Any]) -> dict[str, Any]:
    def api(path: str) -> Any:
        key = path.split('?', 1)[0]
        if key not in world:
            raise OSError(f'404 {key}')
        return world[key]

    found = live_routes.resolve_routes(routes, api, api('/curation/projects'))
    return {r.pattern: r for r in found}


def test_a_share_link_with_a_custom_address_is_opened_at_its_slug():
    world = deployment(
        {
            LINKS: {
                'links': [
                    {'link_id': 'l-1', 'slug': 'old-share', 'state': 'revoked'},
                    {'link_id': 'l-2', 'slug': None, 'state': 'active'},
                    {'link_id': 'l-3', 'slug': 'gate-share', 'state': 'active'},
                ]
            }
        }
    )
    found = resolve([SLUG_ROUTE, RESUME_ROUTE], world)
    assert found[SLUG_ROUTE].path == '/s/gate-share'
    assert found[RESUME_ROUTE].path == '/s/l/l-2'
    assert found[SLUG_ROUTE].required and found[RESUME_ROUTE].required


def test_no_share_link_is_a_failure_that_says_so_and_never_the_unfilled_pattern():
    """A revoked or expired link counts as none: the server answers 404 or 410 for it."""
    links = [
        {'link_id': 'l-1', 'slug': 'gate-share', 'state': 'revoked'},
        {'link_id': 'l-2', 'slug': 'other-share', 'state': 'expired'},
    ]
    found = resolve([SLUG_ROUTE, RESUME_ROUTE], deployment({LINKS: {'links': links}}))
    for route in found.values():
        assert not route.resolved and route.required and 'active share link' in route.reason


def test_an_album_and_a_partner_shared_with_the_owner_are_opened_by_their_ids():
    world = deployment(
        {
            '/curation/shared': {'albums': [{'share_id': 'sh-1'}], 'sentence': ''},
            '/curation/shared/partners': {'partners': [{'partner_id': 'pt-1'}], 'sentence': ''},
        }
    )
    found = resolve(['/shared/albums/[share_id]', '/shared/partners/[partner_id]'], world)
    assert found['/shared/albums/[share_id]'].path == '/shared/albums/sh-1'
    assert found['/shared/partners/[partner_id]'].path == '/shared/partners/pt-1'


def test_a_combine_job_is_found_through_the_project_it_built():
    world = deployment(
        {'/curation/projects/merged/jobs': {'items': [{'id': 'job-7'}]}}, combined=True
    )
    found = resolve([COMBINE_ROUTE], world)[COMBINE_ROUTE]
    assert found.path == '/projects/combine/job-7'


def test_no_combine_job_is_a_failure_because_the_acceptance_run_makes_one():
    found = resolve([COMBINE_ROUTE], deployment({}))[COMBINE_ROUTE]
    assert not found.resolved and found.required and 'acceptance run makes one' in found.reason
