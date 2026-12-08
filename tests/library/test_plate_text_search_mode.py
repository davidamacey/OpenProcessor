"""The word search leaves plate text out while the library's plate reading is off (chapter 18, G-15).

Offline: the mode reaches every statement that matches or ranks over ``photo_search`` as a bound boolean, a scope
that never read the mode hides plate text, and the weight the writer stores plate text under is never one the
query side keeps. The behaviour against the database is ``tests/db/test_plate_search_mode_db.py``.
"""

from __future__ import annotations

import uuid
from typing import Any, cast

import pytest

from src.db.migrations.schema_0067 import apply as revision
from src.db.queries.item_filter.scope import Binder, FilterScope
from src.db.queries.library_filter import exclusions, text
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import core_reads, search_copy
from src.domain.library_visibility import ActiveRule
from src.services.curation import identity_text_mode as mode


PROJECT = uuid.uuid4()


def _plates_bound(b: Binder) -> list[Any]:
    return [v for v in b.params.values() if isinstance(v, bool)]


@pytest.mark.parametrize('searchable', [False, True])
def test_the_text_filter_binds_whether_plate_text_may_match(searchable: bool) -> None:
    b = Binder()
    sql = text.condition(
        'text', 'matches', 'abc', FilterScope(identity_text_searchable=searchable), b
    )
    assert 'op_photos_matching(websearch_to_tsquery' in sql
    assert _plates_bound(b) == [searchable]
    assert 'AS boolean' in sql


def test_a_scope_that_never_read_the_mode_hides_plate_text() -> None:
    b = Binder()
    text.condition('text', 'matches', 'abc', FilterScope(), b)
    assert _plates_bound(b) == [False]


@pytest.mark.parametrize('searchable', [False, True])
def test_a_text_exclusion_rule_reads_the_same_way(searchable: bool) -> None:
    rule = ActiveRule(1, 'text', 'hidden', {'text': 'abc'})
    scope = LibraryScope(project_id=PROJECT, identity_text_searchable=searchable)
    b = Binder()
    (sql,) = exclusions._rule_keys(rule, scope, ':project', b)
    assert 'op_photos_matching(' in sql
    assert _plates_bound(b) == [searchable]


@pytest.mark.parametrize('exact', [False, True])
def test_the_core_text_search_matches_and_ranks_without_hidden_plate_text(exact: bool) -> None:
    for sql in (core_reads._ocr_hits_sql(exact, []), core_reads._ocr_total_sql(exact, [])):
        assert 'op_photos_matching(q.query, CAST(:plates AS boolean))' in sql
        assert 'ts_rank(ps.doc' not in sql  # the rank reads the document the mode leaves visible
        assert 'ts_rank(public.op_search_doc(ps.doc, CAST(:plates AS boolean)), q.query, 32)' in sql


def test_the_writer_stores_plate_text_under_a_weight_the_query_side_does_not_keep() -> None:
    assert search_copy.IDENTITY_TEXT_WEIGHT not in revision.VISIBLE_WEIGHTS
    assert set(revision.VISIBLE_WEIGHTS) | {search_copy.IDENTITY_TEXT_WEIGHT} == set('ABCD')
    assert (
        f"setweight(to_tsvector('x', coalesce(bx.body, '')), '{search_copy.IDENTITY_TEXT_WEIGHT}')"
        in (search_copy.rebuild_sql('x'))
    )


def test_only_the_text_read_on_objects_carries_the_weight() -> None:
    sql = search_copy.rebuild_sql('x')
    assert sql.count('setweight(') == 1
    assert 'ps.title, ps.caption, kw.names, tx.body))' in sql


@pytest.mark.asyncio
@pytest.mark.parametrize(('effective', 'expected'), [('off', False), ('raw', True)])
async def test_plate_text_is_searchable_only_while_the_effective_mode_is_not_off(
    monkeypatch: pytest.MonkeyPatch, effective: str, expected: bool
) -> None:
    async def project_mode(_session: Any, _project: Any) -> str:
        return effective

    monkeypatch.setattr(mode, 'project_mode', project_mode)
    assert await mode.identity_text_searchable(cast('Any', None), PROJECT) is expected
