"""The counts of the rule routes (audit M6): each rule is counted from its own index (the photos its
kind may cover, then one primary-key probe of ``photo_state`` each), never by a pass over the
library, in one statement read inside a budget; over the budget the counts are unknown (null), and
create and PATCH count after their write has committed.

The plan case is ``tests/db/test_exclusion_plans.py`` ('rule counts of a person and a date rule').
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import rule_counts_sql
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_exclusions
from src.domain.library_visibility import ActiveRule
from src.schemas.curation.library_curate import ExclusionCoverage, ExclusionRule
from src.schemas.curation.library_organise import sample
from src.services.library import exclusions
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

SCOPE = LibraryScope(project_id=uuid.UUID(int=3), location_policy='store')
PERSON = ActiveRule(1, 'person', 'block', {'entity_key': 4}, person_key=4)
DATES = ActiveRule(2, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-01'})


def test_each_rule_is_counted_from_the_photos_its_kind_may_cover() -> None:
    sql = rule_counts_sql((DATES,), SCOPE, Binder(prefix='xr'))
    assert 'count(*) FILTER' not in sql
    assert 'CROSS JOIN LATERAL' in sql
    assert 'analysis_ledger' not in sql  # no person rule: no face work is read
    assert sql.rstrip().endswith('0 AS waiting')


def test_a_person_rule_adds_the_photos_not_yet_checked() -> None:
    sql = rule_counts_sql((PERSON, DATES), SCOPE, Binder(prefix='xr'))
    assert ' AS n0' in sql
    assert ' AS n1' in sql
    assert sql.count('analysis_ledger') >= 2
    assert ' AS waiting' in sql
    assert 's.trashed_at IS NULL' in sql


def test_over_the_budget_the_counts_are_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    async def over(_s: object, _st: object, _p: object, budget_ms: int) -> None:
        seen.append(budget_ms)

    monkeypatch.setattr(library_exclusions, 'rows_in_budget', over)
    covered, waiting = asyncio.run(exclusions._counts(fake_session(), SCOPE, [PERSON, DATES]))
    assert (covered, waiting) == ([None, None], None)
    assert seen == [exclusions.RULE_COUNT_BUDGET_MS]


def test_inside_the_budget_the_counts_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    async def inside(*_a: Any) -> list[tuple[int, ...]]:
        return [(4, 7, 2)]

    monkeypatch.setattr(library_exclusions, 'rows_in_budget', inside)
    assert asyncio.run(exclusions._counts(fake_session(), SCOPE, [PERSON, DATES])) == ([4, 7], 2)


def test_an_unknown_count_is_null_on_the_wire() -> None:
    rule = ExclusionRule.model_validate(
        {**sample(ExclusionRule), 'n_excluded': None, 'n_waiting': None}
    )
    assert (rule.n_excluded, rule.n_waiting) == (None, None)
    assert ExclusionCoverage.model_fields['n_excluded'].is_required()
    assert ExclusionCoverage.model_fields['n_excluded'].annotation == int | None
