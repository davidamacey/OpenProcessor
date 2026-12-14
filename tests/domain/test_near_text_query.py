"""The two-edit form of a fuzzy box-text search (``box_text_query(..., max_edits=2)``): the query names
the folded key and the edit budget, and the deletion-key probe ``txt.near_folds`` finds the folds. The
one-edit forms are unchanged (``tests/domain/test_fuzzy_threshold.py``)."""

from __future__ import annotations

import pytest

from src.domain.region_text import (
    NEAR_MIN_KEY,
    VARIANT_MAX_KEY,
    BoxTextQuery,
    FuzzyNotSupportedError,
    box_text_query,
)


def test_two_edits_ask_for_the_deletion_key_probe_with_the_folded_key() -> None:
    q = box_text_query('ab-12 cd', 'fuzzy', {}, '[A-Z0-9]', max_edits=2)
    assert q == BoxTextQuery(near=('A812C0', 2))  # the look-alike key of AB12CD: B to 8, D to 0


def test_the_confusable_map_folds_the_key_before_the_probe() -> None:
    q = box_text_query('ABO12', 'fuzzy', {'O': '0'}, '[A-Z0-9]', max_edits=2)
    assert q.near == ('A8012', 2)  # the map folds O to 0, then the look-alike key folds B to 8


def test_one_edit_is_the_variant_list_as_before() -> None:
    q = box_text_query('AB12', 'fuzzy', {}, '[A-Z0-9]')
    assert q.near is None
    assert q.keys is not None
    assert 'A812' in q.keys  # the look-alike key of the typed text itself


@pytest.mark.parametrize('key', ['AB', 'A'])
def test_a_key_under_the_probe_minimum_is_refused(key: str) -> None:
    with pytest.raises(FuzzyNotSupportedError):
        box_text_query(key, 'fuzzy', {}, '[A-Z0-9]', max_edits=2)


def test_a_key_over_the_keyed_length_is_refused() -> None:
    with pytest.raises(FuzzyNotSupportedError):
        box_text_query('A' * (VARIANT_MAX_KEY + 1), 'fuzzy', {}, '[A-Z0-9]', max_edits=2)


def test_the_longest_and_shortest_keys_are_served() -> None:
    assert box_text_query('A' * NEAR_MIN_KEY, 'fuzzy', {}, '', max_edits=2).near is not None
    assert box_text_query('A' * VARIANT_MAX_KEY, 'fuzzy', {}, '', max_edits=2).near is not None


@pytest.mark.parametrize('match', ['exact', 'fragment'])
def test_the_edit_budget_changes_only_the_fuzzy_form(match: str) -> None:
    one = box_text_query('AB12CD', match, {}, '[A-Z0-9]')  # type: ignore[arg-type]
    two = box_text_query('AB12CD', match, {}, '[A-Z0-9]', max_edits=2)  # type: ignore[arg-type]
    assert one == two


@pytest.mark.parametrize('edits', [0, 3, -1])
def test_an_edit_budget_other_than_one_or_two_is_a_programming_error(edits: int) -> None:
    with pytest.raises(ValueError, match='max_edits'):
        box_text_query('AB12CD', 'fuzzy', {}, '', max_edits=edits)
