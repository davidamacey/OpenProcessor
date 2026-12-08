"""The native engine's lane budget (``engine/crates/frame_engine/tests/golden/lane_budget.json``) is what
``scripts/codegen/frame_engine_lane_budget.py`` answers. The Rust ``lane_budget.rs`` replays the
same cases; the installer profiles' lane counts come from the Python function too. The route of each
``jpeg_header.json`` case is what ``scripts/codegen/frame_engine_size_rule_goldens.py`` derives."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.codegen import (
    frame_engine_lane_budget as lb,
    frame_engine_size_rule_goldens as size_rule,
)


GOLDEN = (
    Path(__file__).resolve().parents[1]
    / 'engine'
    / 'crates'
    / 'frame_engine'
    / 'tests'
    / 'golden'
    / 'lane_budget.json'
)


def _recorded() -> dict:
    return json.loads(GOLDEN.read_text())


def test_the_recorded_constants_are_the_arithmetics() -> None:
    body = _recorded()
    assert body['bytes_per_megapixel'] == lb.NVJPEG_BYTES_PER_MEGAPIXEL_PER_LANE
    assert body['headroom_percent'] == lb.HEADROOM_PERCENT
    assert body['sized_for_megapixels'] == lb.SIZED_FOR_MEGAPIXELS


def test_every_recorded_case_is_what_lanes_that_fit_answers() -> None:
    cases = _recorded()['cases']
    assert cases
    for case in cases:
        fit = lb.lanes_that_fit(case['free_bytes'], case['pool_bytes'], case['megapixels'])
        assert (fit.lanes, fit.fits) == (case['lanes'], case['fits']), case


def test_the_recorded_sizes_and_the_full_profile_are_the_arithmetics() -> None:
    body = _recorded()
    for row in body['sized']:
        assert lb.sized_megapixels(row['max_megapixels']) == row['sized']
    full = body['full_profile']
    assert (
        lb.profile_lanes(
            True, full['card_free_mib'], full['models_mib'], full['region_mib'], full['pool_mib']
        )
        == full['lanes']
    )


def test_the_jpeg_header_routes_are_what_the_size_rule_oracle_derives() -> None:
    assert size_rule.main(['--check']) == 0


def test_the_size_rule_oracle_sends_an_over_cap_baseline_to_the_host_and_a_bomb_to_none() -> None:
    cases = {c['name']: c for c in json.loads(size_rule.JPEG_HEADER.read_text())['cases']}
    assert size_rule.route_of(cases['just_over_the_limit']) == ('cpu', 'over_cap')
    assert size_rule.route_of(cases['exactly_the_limit']) == ('gpu', '')
    assert size_rule.route_of(cases['frame_past_the_pixel_ceiling']) == ('refused', 'huge')
    assert size_rule.route_of(cases['frame_side_past_the_jpeg_ceiling']) == ('refused', 'huge')


def test_the_host_cases_keep_a_bomb_huge_and_a_header_only_file_under_the_ceiling_is_a_decoder_failure() -> (
    None
):
    cases = {c['name']: c for c in json.loads(size_rule.HOST_CASES.read_text())}
    assert cases['huge_png_bomb']['status'] == 'huge'
    assert cases['huge_png_header']['status'] == 'decoder'
