"""The photos a view of hide rules takes out of a stored summary (audit M7, ruled): the hidden set is
a superset of what the view clauses leave out, so the summary less the hidden photos is the grouped
count. A photo with no face ledger row at all (written by a path other than the library ingest) is
not yet checked for faces, so it is in the hidden set while a person rule hides, and the undated
count never goes below zero.

The DB property case is ``test_exclusion_surfaces.py::test_the_hidden_set_holds_every_photo_the_view_leaves_out``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import hidden_keys_sql
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import UNDATED_BUCKET
from src.domain.library_visibility import ActiveRule
from src.services.library import timeline


SCOPE = LibraryScope(project_id=uuid.UUID(int=3), location_policy='store')
PERSON = ActiveRule(1, 'person', 'hide', {'entity_key': 4}, person_key=4)
DATES = ActiveRule(2, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-01'})


def _reads(*rules: ActiveRule) -> list[str]:
    return hidden_keys_sql(rules, SCOPE, Binder(prefix='hx')).split(' UNION ')


def test_a_person_rule_holds_the_photos_with_no_face_ledger_row() -> None:
    missing = [r for r in _reads(PERSON) if 'FROM photo_state s' in r]
    assert len(missing) == 1
    assert 'analysis_ledger' in missing[0]
    assert "'face_detector', 'face_grouping'" in missing[0]
    assert '< 2' in missing[0]


def test_no_other_rule_reads_the_library_for_missing_ledger_rows() -> None:
    assert not [r for r in _reads(DATES) if 'analysis_ledger' in r]


class _Found:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class _Session:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    async def execute(self, *_a: Any, **_k: Any) -> _Found:
        return _Found(self._rows)


def test_the_undated_count_never_goes_below_zero() -> None:
    session = _Session([(UNDATED_BUCKET, 1)])
    rows, undated = asyncio.run(
        timeline._summary_rows(
            session,  # type: ignore[arg-type]
            uuid.UUID(int=3),
            None,  # type: ignore[arg-type]
            [0],
            'month',
            {UNDATED_BUCKET: 3, dt.date(2019, 6, 1): 1},
        )
    )
    assert (rows, undated) == ([], 0)
