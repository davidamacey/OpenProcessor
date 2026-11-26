"""The search floor table: both numbers per known model, nothing for an unknown one."""

from __future__ import annotations

import pytest

from src.domain.search_floor import FLOORS, floor_key, phrase_floor, search_floor


@pytest.mark.parametrize(
    ('key', 'search', 'phrase'),
    [('pe_core_l14_336@1', 0.1210, 0.1795), ('mobileclip2_s2@2', 0.1452, 0.2447)],
)
def test_known_model_has_both_floors(key: str, search: float, phrase: float) -> None:
    assert search_floor(key) == search
    assert phrase_floor(key) == phrase
    assert search < phrase


def test_the_retired_mobileclip_version_1_has_no_floor() -> None:
    assert search_floor('mobileclip2_s2@1') is None
    assert phrase_floor('mobileclip2_s2@1') is None


def test_unknown_model_has_no_floor() -> None:
    assert search_floor('other_model@1') is None
    assert phrase_floor('other_model@1') is None
    assert search_floor('pe_core_l14_336@2') is None


def test_the_table_is_exactly_the_two_measured_models() -> None:
    assert set(FLOORS) == {'pe_core_l14_336@1', 'mobileclip2_s2@2'}


def test_key_of_a_registered_version() -> None:
    assert floor_key('pe_core_l14_336', 1) == 'pe_core_l14_336@1'
