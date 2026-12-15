"""The photos a view of hide rules takes out of a stored summary (audit M7, ruled): the hidden set is
a superset of what the view clauses leave out, so the summary less the hidden photos is the grouped
count. A photo not yet checked for faces is in the hidden set while a person rule hides, read through
the open rows of the ledger (every path that adds a photo to a library writes both face rows), and
the undated count never goes below zero.

The DB property case is ``test_exclusion_surfaces.py::test_the_hidden_set_holds_every_photo_the_view_leaves_out``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, cast

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import hidden_keys_sql
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import UNDATED_BUCKET
from src.domain.library_visibility import ActiveRule
from src.services.library import timeline
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.services.library.query import BuiltList


SCOPE = LibraryScope(project_id=uuid.UUID(int=3), location_policy='store')
PERSON = ActiveRule(1, 'person', 'hide', {'entity_key': 4}, person_key=4)
DATES = ActiveRule(2, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-01'})


def _reads(*rules: ActiveRule) -> list[str]:
    return hidden_keys_sql(rules, SCOPE, Binder(prefix='hx')).split(' UNION ')


def test_a_person_rule_reads_the_open_face_work_and_never_the_whole_library() -> None:
    """Every write path gives a library photo both face ledger rows (INTERFACE section 7, pinned by
    ``test_library_photo_writers.py``), so the open rows name every photo not yet checked."""
    reads = _reads(PERSON)
    work = [r for r in reads if 'analysis_ledger' in r]
    assert len(work) == 1
    assert "xl.state <> 'done'" in work[0]
    assert not [r for r in reads if 'FROM photo_state' in r]


def test_no_other_rule_reads_the_face_work() -> None:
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
            fake_session(session),
            uuid.UUID(int=3),
            cast('BuiltList', None),
            [0],
            'month',
            {UNDATED_BUCKET: 3, dt.date(2019, 6, 1): 1},
        )
    )
    assert (rows, undated) == ([], 0)
