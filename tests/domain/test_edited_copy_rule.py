"""The edited-copy rule: who is the original, which cut an encoder has, which candidate an edit joins.

Pure: no database. The pair rule is the INTERFACE section 6 "Edited copies" row; a burst (same camera, same
software) is never a pair, and an edit of burst frame k joins frame k, never frame k + 1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest

from src.domain import edited_copies as rule
from src.services.core_encoder import CoreKey


CUTS = {'pe': 0.90, 'mobileclip': 0.88}


@pytest.mark.parametrize(
    'software',
    [None, '', '  ', '17.1.2', '1.0.3', 'Ver.1.10', 'Version 2.0', 'v1.0.3', 'G991BXXU5CVL1',
     'ILCE-7M3 v3.01', 'Firmware Version 1.0.1'],
)  # fmt: skip
def test_a_camera_own_tag_or_none_is_unedited(software: str | None) -> None:
    assert rule.is_unedited(software, 'ILCE-7M3')


@pytest.mark.parametrize(
    'software',
    ['Adobe Photoshop Lightroom Classic 12.0 (Windows)', 'Snapseed 2.0', 'GIMP 2.10.34', 'Picasa', 'Photos'],
)  # fmt: skip
def test_an_editing_program_is_edited(software: str) -> None:
    assert not rule.is_unedited(software, 'ILCE-7M3')


def test_a_pair_needs_one_edit_and_one_unedited() -> None:
    assert rule.is_edit_of('Snapseed 2.0', '17.1', 'iPhone 14')
    assert rule.is_edit_of('Snapseed 2.0', None, 'iPhone 14')
    assert not rule.is_edit_of('17.1', 'Snapseed 2.0', 'iPhone 14')
    assert not rule.is_edit_of(None, '17.1', 'iPhone 14')
    assert not rule.is_edit_of('Snapseed 2.0', 'Lightroom 12', 'iPhone 14')
    assert not rule.is_edit_of('Snapseed 2.0', 'Snapseed 2.0', 'iPhone 14')
    assert not rule.is_edit_of(None, None, 'iPhone 14')


def test_the_cut_is_per_encoder_and_a_missing_one_refuses() -> None:
    assert rule.edited_copy_cut('pe', CUTS) == 0.90
    assert rule.edited_copy_cut('mobileclip', CUTS) == 0.88
    with pytest.raises(rule.EditedCopyCutMissingError):
        rule.edited_copy_cut('some_new_encoder', CUTS)


def test_the_shipped_table_names_only_known_encoders() -> None:
    assert set(rule.EDITED_COPY_CUT_BY_ENCODER) <= set(get_args(CoreKey))


def test_the_shipped_table_has_a_cut_for_every_encoder_the_product_serves() -> None:
    assert set(rule.EDITED_COPY_CUT_BY_ENCODER) == set(get_args(CoreKey))


def test_an_edit_joins_its_best_candidate_at_or_above_the_cut() -> None:
    assert rule.best_original([(1, 0.80, 0.0), (2, 0.93, 0.0), (3, 0.91, 0.0)], 0.90) == (2, 0.93)


def test_an_edit_of_burst_frame_k_joins_frame_k_never_the_neighbour() -> None:
    frames = [(10, 0.95, 0.0), (11, 0.93, 0.4), (12, 0.91, 0.8)]
    assert rule.best_original(frames, 0.90) == (10, 0.95)


def test_the_frame_taken_at_the_edit_s_time_beats_a_neighbour_that_looks_closer() -> None:
    # measured on the kit's bursts: the whole-frame cosine prefers the neighbour for 11 of 30 edits
    # (docs/benchmarks/edited_copy_cut.json), while the edit keeps its frame's time to the subsecond
    frames = [(10, 0.959, 0.0), (11, 0.971, 0.4), (12, 0.965, 0.4)]
    assert rule.best_original(frames, 0.85) == (10, 0.959)


def test_on_equal_capture_times_the_cosine_decides() -> None:
    assert rule.best_original([(10, 0.95, 0.0), (11, 0.97, 0.0)], 0.90) == (11, 0.97)


def test_nothing_at_or_above_the_cut_is_no_original() -> None:
    assert rule.best_original([(1, 0.80, 0.0), (2, 0.8999, 0.0)], 0.90) is None
    assert rule.best_original([], 0.90) is None


def test_a_tie_goes_to_the_lowest_key() -> None:
    assert rule.best_original([(7, 0.92, 0.0), (5, 0.92, 0.0)], 0.90) == (5, 0.92)


MEASUREMENT = Path(__file__).resolve().parents[2] / 'docs' / 'benchmarks' / 'edited_copy_cut.json'


def test_every_measured_encoder_ships_its_cut_and_only_those() -> None:
    encoders = json.loads(MEASUREMENT.read_text())['encoders']
    measured = {name: rec['cut'] for name, rec in encoders.items() if rec['cut'] is not None}
    assert {'pe', 'mobileclip'} <= set(measured)
    assert dict(rule.EDITED_COPY_CUT_BY_ENCODER) == measured


@pytest.mark.parametrize('encoder', ['pe', 'mobileclip'])
def test_the_shipped_cut_keeps_the_measured_pairs_over_the_bar(encoder: str) -> None:
    record = json.loads(MEASUREMENT.read_text())
    measured = record['encoders'][encoder]
    cut = rule.edited_copy_cut(encoder)
    bar = record['bars']['pairs_stacked_at_least']
    for name in ('edit_pair', 'edit_vs_own_frame'):
        values = measured[name]
        assert sum(v >= cut for v in values) >= bar * len(values), name
