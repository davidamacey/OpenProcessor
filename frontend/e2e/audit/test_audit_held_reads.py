"""The held-read helpers' own test: no browser, a recorded route handler and fake routes."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
held_reads = importlib.import_module('held_reads')
states = importlib.import_module('states')


class _Route:
    def __init__(self, url):
        self.request = type('Request', (), {'url': url})()
        self.outcome = 'held'

    def fallback(self):
        self.outcome = 'passed'

    def fulfill(self, **kw):
        self.outcome = f'failed {kw["status"]}'


def _held_projects_outcomes(*, fail):
    """What a held project list does to the root load's bare read, the page's own read and any
    other read."""
    handlers = []
    stub = type(
        'Stub',
        (),
        {
            'api_prefix': '/curation',
            'page': type('Page', (), {'route': lambda _s, _p, h: handlers.append(h)})(),
        },
    )()
    held_reads.degraded(
        lambda _stub: None, fail=fail, only=states._HELD_READS['projects'], own_query=True
    )(stub)
    out = {}
    for name, url in {
        'root load': 'http://x/curation/projects',
        'page read': 'http://x/curation/projects?sort=name&limit=50',
        'other read': 'http://x/curation/health',
    }.items():
        route = _Route(url)
        handlers[-1](route)
        out[name] = route.outcome
    return out


def test_a_held_project_list_lets_the_root_load_mount_the_page_and_holds_the_pages_own_read():
    assert _held_projects_outcomes(fail=False) == {
        'root load': 'passed',
        'page read': 'held',
        'other read': 'passed',
    }
    assert _held_projects_outcomes(fail=True)['page read'] == 'failed 500'


def _held_duplicates_outcomes(state_name):
    """What the Duplicates loading or failed state does to its own read and to the page's others."""
    from unittest.mock import MagicMock

    handlers = []
    stub = MagicMock()
    stub.api_prefix = '/curation'
    stub.page.route = lambda _p, h: handlers.append(h)
    view = next(v for v in states.all_views() if v.id == 'library-duplicates')
    view.state(state_name).serve(stub)
    out = {}
    for name, url in {
        'groups read': 'http://x/curation/near_duplicates/groups?level=image&purpose=dedup',
        'status read': 'http://x/curation/projects/default/library/albums',
    }.items():
        route = _Route(url)
        handlers[-1](route)
        out[name] = route.outcome
    return out


def test_the_duplicates_loading_state_holds_only_the_groups_read_so_the_page_mounts():
    assert _held_duplicates_outcomes('loading') == {'groups read': 'held', 'status read': 'passed'}


def test_the_duplicates_failed_state_fails_only_the_groups_read():
    assert _held_duplicates_outcomes('failed') == {
        'groups read': 'failed 500',
        'status read': 'passed',
    }
