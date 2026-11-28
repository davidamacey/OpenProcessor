"""The audit at its screen widths: `--widths`, the touch emulation up to tablet width, and the
checks that depend on the width (a page that scrolls sideways, a finger target under 44 px)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import pytest
from audit_support import failures_of, media_matches, run_outside_the_event_loop


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')
press_controls = importlib.import_module('press_controls')
collect_words = importlib.import_module('collect_words')
states = importlib.import_module('states')


# ---- the audit at nine screen widths: phones, tablets, laptops and large screens


def test_the_default_widths_are_seven_from_phone_to_large_screen():
    assert collect_controls.WIDTHS == (360, 430, 768, 1024, 1440, 1920, 2560)
    assert collect_controls.parse_widths('360,390,1366') == (360, 390, 1366)
    assert collect_controls.parse_widths(' 430 , 430 ,1440') == (430, 1440)  # in order, once each


@pytest.mark.parametrize('bad', ['', ',', 'wide', '430,x', '0', '-5', '90', '99999'])
def test_a_width_list_that_is_not_screen_widths_is_refused(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        collect_controls.parse_widths(bad)


@pytest.mark.parametrize('script', [collect_controls, press_controls, collect_words])
def test_every_collector_takes_widths_and_defaults_to_the_seven(script, tmp_path):
    args = script_args(script, [str(tmp_path)])
    assert args.widths == collect_controls.WIDTHS
    args = script_args(script, [str(tmp_path), '--widths', '390,1366'])
    assert args.widths == (390, 1366)


def script_args(script, argv):
    return collect_controls.parse_args(script.__doc__ or 'x', argv)


def test_a_run_pictures_each_width_asked_for_and_only_those(fixture_site, tmp_path, monkeypatch):
    view = states.View('fixture', '/', (states.State('full', lambda _stub: None),))
    monkeypatch.setattr(states, 'uncovered_routes', lambda _views: [])
    out = tmp_path / 'out'
    code = run_outside_the_event_loop(
        lambda: collect_controls.main(
            [str(out), '--app-url', fixture_site, '--widths', '768,2560'], [view]
        )
    )
    report = json.loads((out / 'controls.json').read_text())
    assert [r['width'] for r in report['results']] == [768, 2560]
    assert sorted(
        p.name for p in (out / 'fixture').glob('full-*.png') if '-focus' not in p.name
    ) == [
        'full-2560.png',
        'full-768.png',
    ]
    assert code == 0


def test_the_press_and_words_runs_take_widths_too(fixture_site, tmp_path, monkeypatch):
    view = states.View('fixture', '/', (states.State('full', lambda _stub: None),))
    monkeypatch.setattr(states, 'uncovered_routes', lambda _views: [])
    for script, name in ((press_controls, 'presses'), (collect_words, 'words')):
        out = tmp_path / name
        run_outside_the_event_loop(
            lambda out=out, script=script: script.main(
                [str(out), '--app-url', fixture_site, '--widths', '1024'], [view]
            )
        )
        report = json.loads((out / f'{name}.json').read_text())
        assert [r['width'] for r in report['results']] == [1024], name


def test_the_touch_pass_covers_phones_and_tablets_and_not_laptops(page):
    for width in (360, 430, 768, 1024):
        assert media_matches(page, width, '(pointer: coarse)') is True, width
        assert media_matches(page, width, '(hover: none)') is True, width
    for width in (1366, 1440, 1920, 2560):
        assert media_matches(page, width, '(pointer: coarse)') is False, width
        assert media_matches(page, width, '(hover: hover)') is True, width


def test_a_main_act_under_44_px_is_reported_on_phones_and_tablets_only(page):
    small = '<button class="btn-primary" style="width:90px;height:32px">Save</button>'
    for width in (360, 768, 1024):
        assert any('main act' in f for f in failures_of(page, small, width)), width
    for width in (1366, 2560):
        assert not any('main act' in f for f in failures_of(page, small, width)), width


def test_a_kit_control_under_44_px_is_reported_on_phones_and_tablets_only(page):
    html = (
        '<button class="btn" style="width:90px;height:32px">Cancel</button>'
        '<select class="select" style="width:90px;height:32px" aria-label="Sort"><option>a</option></select>'
        '<input class="input" style="width:90px;height:32px" aria-label="Name">'
        '<button style="width:90px;height:32px">Plain</button>'
    )
    for width in (430, 768, 1024):
        found = [f for f in failures_of(page, html, width) if 'touch target' in f]
        assert len(found) == 3, (width, found)
    assert not any('touch target' in f for f in failures_of(page, html, 1440))
    tall = html.replace(
        'height:32px', 'height:44px'
    )  # and 90 px wide, so only the height was short
    assert not any('touch target' in f for f in failures_of(page, tall, 768))
