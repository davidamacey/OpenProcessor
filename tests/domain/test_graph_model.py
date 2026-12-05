"""The fixed vocabulary of the memories knowledge graph (``src/domain/graph_model.py``).

Every later stage of the graph build reads these names, so the tests pin them.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
from pathlib import Path

import pytest

from src.domain import graph_model as model
from src.domain.graph_model import HomeModel, Relation, Residence, StageResult


A = (38.7, -9.1)
B = (41.1, -8.6)
C = (48.8, 2.3)


def test_the_relation_vocabulary_is_the_planned_one() -> None:
    assert model.RELATIONS == (
        'present_at',
        'with',
        'at',
        'within',
        'member',
        'gathered_at',
        'celebrates',
        'birthday_of',
        'about',
    )
    assert frozenset({'with'}) == model.SYMMETRIC
    assert set(model.RELATIONS) >= model.SYMMETRIC
    assert model.BASES == ('located', 'estimated', 'timezone', 'inferred', 'setting')
    assert model.PLACE_KINDS == ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
    assert model.AWAY_EVIDENCE == ('located', 'estimated', 'timezone')


def test_a_relation_defaults_to_no_evidence() -> None:
    row = Relation(src_key=1, relation='present_at', dst_key=2, weight=0.5)
    assert (row.basis, row.n_events, row.n_days, row.n_photos) == (None, 0, 0, 0)
    assert (row.first_at, row.last_at, row.support) == (None, None, ())


def test_a_relation_is_immutable_and_hashable() -> None:
    row = Relation(src_key=1, relation='at', dst_key=2, weight=1.0, support=(3, 4))
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.weight = 2.0  # type: ignore[misc]  # the point of the test
    assert hash(row) == hash(dataclasses.replace(row))


def test_a_stage_result_counts_what_a_diff_did() -> None:
    result = StageResult(written=3, deleted=1, unchanged=7)
    assert result == StageResult(3, 1, 7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.written = 4  # type: ignore[misc]  # the point of the test


def test_one_open_ended_residence_is_home_on_every_day() -> None:
    home = HomeModel((Residence(A, None, None),), 'Europe/Lisbon', 'PT')
    assert home.at(dt.date(1999, 1, 1)) == A
    assert home.at(dt.date(2031, 12, 31)) == A


def test_no_residence_means_no_home_centre() -> None:
    assert HomeModel((), None, None).at(dt.date(2026, 1, 1)) is None


def test_a_move_of_house_gives_the_residence_valid_on_the_day() -> None:
    old = Residence(A, dt.date(2015, 1, 1), dt.date(2020, 6, 30))
    new = Residence(B, dt.date(2020, 7, 1), None)
    home = HomeModel((old, new), None, None)
    assert home.at(dt.date(2020, 6, 30)) == A
    assert home.at(dt.date(2020, 7, 1)) == B
    assert home.at(dt.date(2026, 1, 1)) == B
    assert home.at(dt.date(2014, 12, 31)) is None, 'before every range there is no home'


def test_the_range_bounds_are_inclusive_and_the_order_of_residences_does_not_matter() -> None:
    old = Residence(A, dt.date(2015, 1, 1), dt.date(2020, 6, 30))
    new = Residence(B, dt.date(2020, 7, 1), dt.date(2022, 1, 1))
    assert HomeModel((new, old), None, None).at(dt.date(2015, 1, 1)) == A
    assert HomeModel((new, old), None, None).at(dt.date(2022, 1, 1)) == B
    assert HomeModel((new, old), None, None).at(dt.date(2022, 1, 2)) is None


def test_overlapping_residences_answer_the_one_that_started_last() -> None:
    wide = Residence(A, None, None)
    narrow = Residence(C, dt.date(2024, 1, 1), dt.date(2024, 12, 31))
    home = HomeModel((narrow, wide), None, None)
    assert home.at(dt.date(2024, 6, 1)) == C
    assert home.at(dt.date(2025, 6, 1)) == A
    assert home.at(dt.date(2010, 6, 1)) == A, (
        'a residence with no start has been home from the start'
    )


def test_the_fingerprint_is_stable_and_ignores_the_order_of_residences() -> None:
    one = Residence(A, dt.date(2015, 1, 1), dt.date(2020, 6, 30))
    two = Residence(B, dt.date(2020, 7, 1), None)
    first = HomeModel((one, two), 'Europe/Lisbon', 'PT').fingerprint()
    assert first == HomeModel((two, one), 'Europe/Lisbon', 'PT').fingerprint()
    assert first == HomeModel((one, two), 'Europe/Lisbon', 'PT').fingerprint()
    assert len(first) == 64
    assert set(first) <= set('0123456789abcdef')


def test_the_fingerprint_changes_when_a_residence_does() -> None:
    base = HomeModel((Residence(A, None, None),), None, None).fingerprint()
    assert base != HomeModel((Residence(B, None, None),), None, None).fingerprint()
    assert base != HomeModel((Residence(A, dt.date(2020, 1, 1), None),), None, None).fingerprint()
    assert base != HomeModel((Residence(A, None, dt.date(2020, 1, 1)),), None, None).fingerprint()
    assert base != HomeModel((), None, None).fingerprint()


def test_a_change_below_the_stored_precision_does_not_change_the_fingerprint() -> None:
    near = Residence((A[0] + 1e-9, A[1]), None, None)
    assert (
        HomeModel((near,), None, None).fingerprint()
        == HomeModel((Residence(A, None, None),), None, None).fingerprint()
    )


def test_the_fingerprint_is_about_the_residences_not_the_zone() -> None:
    residences = (Residence(A, None, None),)
    assert (
        HomeModel(residences, 'Europe/Lisbon', 'PT').fingerprint()
        == HomeModel(residences, None, None).fingerprint()
    )


def test_the_module_imports_only_the_standard_library() -> None:
    tree = ast.parse(Path(model.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split('.')[0])
    assert imported <= {'__future__', 'dataclasses', 'datetime', 'hashlib', 'typing'}
