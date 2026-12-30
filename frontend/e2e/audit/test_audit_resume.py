"""Resuming a stopped audit run: only the states of the very same build are kept, and a run whose
every state is kept opens no browser. No app: the files are written here."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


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


class _Refusing:
    """A page whose first `refusals` pictures fail with `message`."""

    def __init__(self, refusals: int, message: str) -> None:
        self.refusals, self.message = refusals, message
        self.asked: list[dict[str, object]] = []

    def screenshot(self, **options: object) -> None:
        self.asked.append(options)
        if len(self.asked) <= self.refusals:
            raise collect_controls.PlaywrightError(self.message)

    def wait_for_timeout(self, _ms: int) -> None: ...


NO_FRAME = 'Page.screenshot: Protocol error (Page.captureScreenshot): Unable to capture screenshot'


def test_a_picture_refused_for_want_of_a_frame_is_asked_for_again():
    page = _Refusing(2, NO_FRAME)
    collect_controls.take_picture(page, path='a.png', full_page=True)
    assert page.asked == [{'path': 'a.png', 'full_page': True}] * 3


def test_a_picture_always_refused_is_an_error_after_a_few_tries():
    page = _Refusing(99, NO_FRAME)
    with pytest.raises(collect_controls.PlaywrightError, match='Unable to capture'):
        collect_controls.take_picture(page, path='a.png')
    assert len(page.asked) == collect_controls.PICTURE_TRIES


def test_any_other_picture_error_is_the_callers_at_once():
    page = _Refusing(1, 'Page.screenshot: Target page, context or browser has been closed')
    with pytest.raises(collect_controls.PlaywrightError, match='has been closed'):
        collect_controls.take_picture(page, path='a.png')
    assert len(page.asked) == 1
