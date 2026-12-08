"""Resuming a stopped audit run: only the states of the very same build are kept, and a run whose
every state is kept opens no browser. No app: the files are written here."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')


def _entry(view, state, width, *failures):
    return {'view': view, 'state': state, 'width': width, 'failures': list(failures)}


def _write(path: Path, build, *entries):
    path.write_text(json.dumps({'results': list(entries), 'uncovered_routes': [], 'build': build}))


def test_a_state_of_the_same_build_is_kept_whether_it_is_in_the_report_or_a_share(tmp_path):
    _write(tmp_path / 'presses.json', 'b1', _entry('v', 'full', 1440))
    _write(tmp_path / 'presses.share-3.json', 'b1', _entry('w', 'empty', 430))
    kept = collect_controls.finished_states(tmp_path, 'presses', 'b1')
    assert set(kept) == {('v', 'full', 1440), ('w', 'empty', 430)}


def test_a_state_of_another_build_or_one_that_would_not_open_is_not_kept(tmp_path):
    _write(
        tmp_path / 'presses.json',
        'old',
        _entry('v', 'full', 1440),
    )
    _write(
        tmp_path / 'presses.share-0.json',
        'new',
        _entry('w', 'full', 1440, 'could not open: TimeoutError: x'),
        _entry('w', 'empty', 1440, 'a control does nothing'),
    )
    kept = collect_controls.finished_states(tmp_path, 'presses', 'new')
    assert set(kept) == {('w', 'empty', 1440)}


def test_a_build_that_cannot_be_told_keeps_nothing(tmp_path):
    _write(tmp_path / 'presses.json', '', _entry('v', 'full', 1440))
    assert collect_controls.finished_states(tmp_path, 'presses', '') == {}


def test_a_run_with_every_state_finished_opens_no_browser(tmp_path, monkeypatch):
    def no_browser():
        raise AssertionError('a browser was started')

    monkeypatch.setattr(collect_controls, 'sync_playwright', no_browser)
    view = SimpleNamespace(id='v', states=[SimpleNamespace(name='full')])
    kept = {('v', 'full', 1440): _entry('v', 'full', 1440)}
    plan = collect_controls.Plan(
        'http://x', tmp_path, (1440,), False, False, 'm', 'a', None, finished=kept
    )
    assert collect_controls.audit_views([view], plan, lambda _s: {}) == [
        [kept[('v', 'full', 1440)]]
    ]
