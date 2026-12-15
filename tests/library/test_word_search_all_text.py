"""The word search reads every text of a photo, whatever the plate settings (plan 15b).

Offline: the writer's statement holds one unweighted document, every statement that matches or ranks over
``photo_search`` calls the one-argument ``op_photos_matching`` and binds no plate flag, and no scope carries one.
The behaviour against the database is ``tests/db/test_word_search_all_text_db.py``.
"""

from __future__ import annotations

import dataclasses
import uuid

import pytest

from src.db.queries.item_filter.scope import Binder, FilterScope
from src.db.queries.library_filter import exclusions, text
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import core_reads, search_copy
from src.db.repos.library_search_reads import ranked_words_sql
from src.domain.library_visibility import ActiveRule
from src.services.curation import plate_text_mode


PROJECT = uuid.uuid4()


def test_the_writer_stores_one_document_with_no_weight_and_no_line_rule() -> None:
    sql = search_copy.rebuild_documents_sql('x')
    assert 'setweight(' not in sql
    assert 'box_norm[3]' not in sql  # no whole-photo line is left out for lying on a box
    assert 'ps.title, ps.caption, kw.names, tx.body, bx.body, mc.body))' in sql
    assert 'tl.item_key IS NULL' in sql


def test_the_text_filter_binds_only_the_words() -> None:
    b = Binder()
    sql = text.condition('text', 'matches', 'abc', FilterScope(), b)
    assert 'op_photos_matching(websearch_to_tsquery' in sql
    assert list(b.params.values()) == ['abc']
    assert 'boolean' not in sql


def test_a_text_exclusion_rule_binds_only_the_words() -> None:
    rule = ActiveRule(1, 'text', 'hidden', {'text': 'abc'})
    b = Binder()
    (sql,) = exclusions._rule_keys(rule, LibraryScope(project_id=PROJECT), ':project', b)
    assert 'op_photos_matching(' in sql
    assert list(b.params.values()) == ['abc']


@pytest.mark.parametrize('exact', [False, True])
def test_the_core_text_search_matches_and_ranks_over_the_whole_document(exact: bool) -> None:
    for sql in (core_reads._ocr_hits_sql(exact, []), core_reads._ocr_total_sql(exact, [])):
        assert 'op_photos_matching(q.query)' in sql
        assert 'ts_rank(ps.doc, q.query, 32)' in sql
        assert ':plates' not in sql
        assert 'op_search_doc' not in sql


def test_the_words_statement_ranks_over_the_whole_document_and_binds_no_plate_flag() -> None:
    sql = ranked_words_sql(['s.project_id = :p'])
    assert 'ts_rank_cd(ps.doc,' in sql
    assert 'search_plates' not in sql
    assert 'op_search_doc' not in sql


@pytest.mark.parametrize('scope', [FilterScope, LibraryScope])
def test_no_filter_scope_carries_a_plate_flag(scope: type) -> None:
    assert 'plate_text_searchable' not in {f.name for f in dataclasses.fields(scope)}


def test_the_plate_mode_module_keeps_no_search_gate() -> None:
    assert not hasattr(plate_text_mode, 'plate_text_searchable')
