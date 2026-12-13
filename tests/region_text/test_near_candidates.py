"""``read_candidates``: the near form turns the key tokens ``txt.near_folds`` found into the stored folds that hold them
(``op_plate_folds_by_key``) and so into the equality the statement runs (the database half is
``tests/db/test_plate_text_library_search_plans.py`` and ``tests/db/test_vehicle_analyst_plans.py``)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos.text_search import FUZZY_CANDIDATES_MAX
from src.domain.region_text import BoxTextQuery
from src.services.curation import region_text_search


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def _found(monkeypatch: pytest.MonkeyPatch, folds: list[str], capped: bool) -> Any:
    seen: list[tuple[str, int]] = []

    async def near(_session: Any, key: str, edits: int) -> tuple[list[str], bool]:
        seen.append((key, edits))
        return folds, capped

    async def by_key(_session: Any, keys: Any) -> tuple[list[str], bool]:
        asked.append(tuple(keys))
        return sorted(set(folds)), capped

    asked: list[tuple[str, ...]] = []
    monkeypatch.setattr(region_text_search, 'near_folds', near)
    monkeypatch.setattr(region_text_search, 'folds_by_key', by_key)
    resolved = await region_text_search.read_candidates(
        cast('AsyncSession', None), uuid.uuid4(), BoxTextQuery(near=('AB12CD', 2))
    )
    assert seen == [('AB12CD', 2)]
    assert asked == [tuple(folds)], 'the tokens the probe found are the keys looked up'
    assert resolved.keys == tuple(folds)
    return resolved


@pytest.mark.asyncio
async def test_the_folds_found_become_a_sorted_equality(monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = await _found(monkeypatch, ['AB12CE', 'AB12CD', 'XB12CD'], False)
    assert resolved.query == BoxTextQuery(folds=('AB12CD', 'AB12CE', 'XB12CD'))
    assert not resolved.total_unknown


@pytest.mark.asyncio
async def test_the_capped_probe_marks_the_total_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    folds = [f'F{n:05d}' for n in range(FUZZY_CANDIDATES_MAX)]
    resolved = await _found(monkeypatch, folds, True)
    assert resolved.total_unknown


@pytest.mark.asyncio
async def test_no_fold_found_matches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = await _found(monkeypatch, [], False)
    assert resolved.query.folds == ()
