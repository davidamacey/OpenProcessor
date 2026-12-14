"""A run that dies part way keeps what it finished: the report is written after every view state.

No browser, no app: the one-state audit step is replaced, so the test covers the writing only.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')
press_controls = importlib.import_module('press_controls')
states = importlib.import_module('states')


class _TimeoutError(Exception):
    """The run is killed before it finishes."""


def _views(names: list[str]) -> list[states.View]:
    return [states.View(n, '/', (states.State('full', lambda _s: None),)) for n in names]


@contextlib.contextmanager
def _no_server(app_url):
    yield app_url or 'http://stub'


@pytest.fixture
def dies_on(monkeypatch):
    """Fake the browser: each state yields one clean record, and the named view raises `_TimeoutError`."""

    class _Playwright:
        chromium = type(
            'C', (), {'launch': lambda *_a, **_k: type('B', (), {'close': lambda s: None})()}
        )()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def install(dead: str | None) -> None:
        def fake(_browser, _url, view, state, shot, *_rest, **_kw):
            if view.id == dead:
                raise _TimeoutError
            return {'view': view.id, 'state': state.name, 'width': shot.width, 'failures': []}

        monkeypatch.setattr(collect_controls, '_audit_one', fake)
        monkeypatch.setattr(collect_controls, 'sync_playwright', _Playwright)
        monkeypatch.setattr(collect_controls, 'serve_app', _no_server)
        monkeypatch.setattr(states, 'uncovered_routes', lambda _views: [])

    return install


def test_the_press_report_keeps_every_finished_state_when_the_run_is_killed(dies_on, tmp_path):
    dies_on('c')
    with pytest.raises(_TimeoutError):
        press_controls.main([str(tmp_path), '--widths', '360,1440'], _views(['a', 'b', 'c', 'd']))
    kept = json.loads((tmp_path / 'presses.json').read_text())
    assert [(r['view'], r['width']) for r in kept['results']] == [
        ('a', 360),
        ('a', 1440),
        ('b', 360),
        ('b', 1440),
    ]
    assert kept['uncovered_routes'] == []
    assert not list(tmp_path.glob('*.tmp'))


def test_a_finished_run_writes_the_same_shape_with_every_state(dies_on, tmp_path):
    dies_on(None)
    assert press_controls.main([str(tmp_path), '--widths', '360'], _views(['a', 'b'])) == 0
    done = json.loads((tmp_path / 'presses.json').read_text())
    assert [r['view'] for r in done['results']] == ['a', 'b']
    assert set(done) == {'results', 'uncovered_routes', 'build'}
    assert done['build'] == ''  # no app answers here, so no build is named


def test_a_worker_keeps_its_finished_states_in_its_own_file(dies_on, monkeypatch, tmp_path):
    dies_on('c')
    views = _views(['a', 'b', 'c'])
    monkeypatch.setattr(states, 'all_views', lambda: views)
    plan = collect_controls.Plan(
        'http://stub', tmp_path, (360,), False, False, 'press_controls', 'analyse_presses', None,
        report='presses',
    )  # fmt: skip
    with pytest.raises(_TimeoutError):
        collect_controls._audit_share(plan, [1, 2])
    kept = json.loads((tmp_path / 'presses.share-1.json').read_text())
    assert [r['view'] for r in kept['results']] == ['b']
