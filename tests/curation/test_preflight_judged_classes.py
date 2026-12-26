"""Ready to train and the training preflight judge the classes a run trains on: the ones with a
checked object (the rule Export and the trainer apply), or exactly the ones the person chose. A
seeded class nobody labeled is not a blocker, and the test-set advice says whether a set was ever
frozen."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import class_entry

from src.services.classes.registry import RegistryDoc
from src.services.curation.dataset_thresholds import (
    HARD_MIN_CROPS_PER_CLASS,
    MIN_TEST_CROPS_PER_CLASS,
    WARN_MIN_CROPS_PER_CLASS,
)
from src.services.training import preflight_checks, preflight_run
from src.services.training.preflight_checks import class_balance_check, classes_to_judge


NAMES = RegistryDoc(
    classes=[class_entry(1, 'car'), class_entry(2, 'airplane'), class_entry(3, 'apple')]
)


def test_unchosen_classes_are_judged_only_when_they_have_a_checked_object() -> None:
    counts = {1: 30, 2: 0, 3: 4}
    assert classes_to_judge([1, 2, 3], counts, chosen=False) == [1, 3]


def test_chosen_classes_are_all_judged_even_with_none_checked() -> None:
    assert classes_to_judge([1, 2], {1: 30, 2: 0}, chosen=True) == [1, 2]


def test_no_class_with_a_checked_object_blocks_with_a_plain_sentence() -> None:
    check = class_balance_check([], {}, NAMES)
    assert check.severity == 'block'
    assert 'no class has a checked object' in check.message.lower()
    assert 'All 0' not in check.message


def test_the_test_set_advice_asks_for_a_first_freeze_when_none_was_ever_frozen() -> None:
    check = preflight_checks.test_holdout_check([1], {1: 0}, NAMES, frozen=False)
    assert check.severity == 'block'
    assert check.message.endswith('Freeze a test set.')
    assert 'again' not in check.message


def test_the_test_set_advice_says_again_when_one_was_frozen() -> None:
    check = preflight_checks.test_holdout_check(
        [1], {1: MIN_TEST_CROPS_PER_CLASS - 1}, NAMES, frozen=True
    )
    assert check.message.endswith('Freeze the test set again.')


def test_no_judged_class_leaves_the_test_set_unjudged_not_passed() -> None:
    check = preflight_checks.test_holdout_check([], {}, NAMES, frozen=False)
    assert check.severity == 'unknown'


@contextlib.asynccontextmanager
async def _tx(*_a: Any, **_k: Any) -> Any:
    yield


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    target: list[int],
    counts: dict[int, int],
    tests: dict[int, int],
    *,
    chosen: bool,
    held: int,
) -> dict[str, Any]:
    monkeypatch.setattr(preflight_run, 'project_tx', _tx)
    monkeypatch.setattr(preflight_run, 'current_project_id', lambda: 'p')
    monkeypatch.setattr(
        preflight_run,
        'resolve_export_choice',
        AsyncMock(return_value=SimpleNamespace(analyser_ids=())),
    )
    monkeypatch.setattr(
        preflight_run, 'validated_counts_per_class', AsyncMock(return_value=(counts, tests))
    )
    monkeypatch.setattr(preflight_run, 'holdout_total', AsyncMock(return_value=held))
    registry = SimpleNamespace(
        snapshot=AsyncMock(return_value=NAMES),
    )
    monkeypatch.setattr(preflight_run, 'get_class_registry', lambda: registry)
    checks, judged = await preflight_run._multi_class_data_checks(
        AsyncMock(), target, chosen=chosen
    )
    return {**{c.name: c for c in checks}, 'judged': judged}


@pytest.mark.asyncio
async def test_the_preflight_leaves_out_seeded_classes_nobody_labeled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {1: WARN_MIN_CROPS_PER_CLASS, 2: 0, 3: 0}
    tests = {1: MIN_TEST_CROPS_PER_CLASS, 2: 0, 3: 0}
    rows = await _run(monkeypatch, [1, 2, 3], counts, tests, chosen=False, held=40)
    assert rows['class_balance'].severity == 'ok'
    assert rows['test_holdout'].severity == 'ok'
    assert rows['judged'] == [1]


@pytest.mark.asyncio
async def test_a_class_the_person_chose_is_judged_even_when_nothing_is_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {1: WARN_MIN_CROPS_PER_CLASS, 2: 0}
    tests = {1: MIN_TEST_CROPS_PER_CLASS, 2: 0}
    rows = await _run(monkeypatch, [1, 2], counts, tests, chosen=True, held=40)
    assert rows['class_balance'].severity == 'block'
    assert rows['class_balance'].detail is not None
    assert [r['name'] for r in rows['class_balance'].detail['classes']] == ['Airplane']
    assert HARD_MIN_CROPS_PER_CLASS > 0
    assert rows['judged'] == [1, 2]


@pytest.mark.asyncio
async def test_with_no_frozen_set_the_preflight_says_freeze_a_test_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {1: WARN_MIN_CROPS_PER_CLASS}
    rows = await _run(monkeypatch, [1], counts, {1: 0}, chosen=False, held=0)
    assert rows['test_holdout'].message.endswith('Freeze a test set.')


def test_the_split_coverage_row_judges_the_classes_with_a_checked_object_not_every_class() -> None:
    """``POST /train/preflight`` with ``{}`` must not block on seeded classes with no example: the
    export lists every class, the row judges the ones the balance row judged."""
    from src.services.curation.export_readiness import export_class_split_check

    rows = [
        {'class_id': 1, 'class_name': 'car', 'train': 9, 'val': 2, 'test': 1},
        {'class_id': 2, 'class_name': 'airplane', 'train': 0, 'val': 0, 'test': 0},
    ]
    manifest = {'class_split_counts': rows}
    assert export_class_split_check(manifest, [1])[0] == 'ok'
    severity, message, detail = export_class_split_check(manifest, [])
    assert severity == 'ok'
    assert 'nothing to split' in message
    assert detail['judged_classes'] == 0
    assert export_class_split_check(manifest, [1, 2])[0] == 'block'
