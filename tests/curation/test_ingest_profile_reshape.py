"""The pure rule of revision 0010b_ingest_profile_detectors: a stored ``{"primary", "secondary"}``
body becomes ``{"detectors": [...]}``. The revision on a database is
``tests/db/test_ingest_profile_revision.py``."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


revision = importlib.import_module('src.db.migrations.versions.0010b_ingest_profile_detectors')

MAIN = {'model': 'birds', 'version': '2', 'input_size': 320}
SECOND = {'model': 'cls', 'labels_path': ''}


def test_a_main_only_body_becomes_a_list_of_one() -> None:
    assert revision.reshape({'primary': MAIN}) == {'detectors': [MAIN]}


def test_a_main_plus_second_body_becomes_a_list_with_the_second_raw() -> None:
    new = revision.reshape({'primary': MAIN, 'secondary': SECOND})
    assert new == {'detectors': [MAIN, {**SECOND, 'output': 'raw'}]}


def test_a_null_secondary_is_dropped_and_other_keys_stay() -> None:
    assert revision.reshape({'primary': MAIN, 'secondary': None, 'note': 1}) == {
        'note': 1,
        'detectors': [MAIN],
    }


@pytest.mark.parametrize('body', [{'detectors': [MAIN]}, {}, {'x': 1}, [], None])
def test_a_body_not_in_the_old_shape_is_left_alone(body: Any) -> None:
    assert revision.reshape(body) is None
