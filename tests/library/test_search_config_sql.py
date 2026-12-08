"""Every word-search statement names the accent-blind configuration, and the revision builds it.

Offline: the text of the SQL and the statements of revision ``0022_search_unaccent``. The behaviour on a
real server (an accented word found by its plain spelling and the other way round, the rebuild) is
``tests/library/test_photo_text_db.py`` (pending the wave run).
"""

from __future__ import annotations

import importlib
from unittest import mock

from src.db.queries.library_filter import text as text_family
from src.db.repos import core_reads, library_search_reads, search_copy
from src.db.search_config import SEARCH_CONFIG


def _no_plain_simple(sql: str) -> None:
    assert "'simple'" not in sql, sql
    assert f"'{SEARCH_CONFIG}'" in sql, sql


def test_the_configuration_is_op_simple() -> None:
    assert SEARCH_CONFIG == 'op_simple'
    assert text_family.CONFIG == SEARCH_CONFIG


def test_the_library_word_search_ranks_over_the_configuration() -> None:
    _no_plain_simple(library_search_reads.ranked_words_sql(['s.project_id = :p']))


def test_the_filter_family_reads_the_copy_with_the_configuration() -> None:
    from src.db.queries.item_filter.scope import Binder, FilterScope

    sql = text_family.matches('café', FilterScope(), Binder())
    assert f"websearch_to_tsquery('{SEARCH_CONFIG}'" in sql


def test_the_core_ocr_search_reads_copy_and_lines_with_the_configuration() -> None:
    for exact in (False, True):
        _no_plain_simple(core_reads._ocr_hits_sql(exact, ()))
        _no_plain_simple(core_reads._ocr_total_sql(exact, ()))
        sql = core_reads._ocr_lines_sql(exact)
        _no_plain_simple(sql)
        assert sql.count(f"to_tsvector('{SEARCH_CONFIG}'") == 1


def test_the_writer_and_the_rebuild_are_one_statement_with_a_named_configuration() -> None:
    refresh_sql = str(search_copy._REFRESH)
    assert f"to_tsvector('{SEARCH_CONFIG}'" in refresh_sql
    assert 'ANY(CAST(:keys AS bigint[]))' in refresh_sql
    everything = search_copy.rebuild_sql('simple')
    assert "to_tsvector('simple'" in everything
    assert ':keys' not in everything
    assert 'WHERE true' in everything.split('ON CONFLICT')[0][-40:]
    assert 'IS DISTINCT FROM' in everything


def test_the_purge_count_compares_the_stored_document_with_one_made_without_the_named_boxes() -> (
    None
):
    count_sql = str(search_copy.HOLDING_OBJECT_TEXT)
    assert f"to_tsvector('{SEARCH_CONFIG}'" in count_sql
    assert 'it.item_key <> ALL(CAST(:items AS bigint[]))' in count_sql
    assert 'p.project_id = :project' in count_sql
    assert 's.doc IS DISTINCT FROM d.doc' in count_sql
    assert ':items' not in str(search_copy._REFRESH)
    assert ':items' not in search_copy.rebuild_sql('simple')


def _revision():
    return importlib.import_module('src.db.migrations.versions.0022_search_unaccent')


def test_the_revision_builds_the_configuration_over_unaccent_and_simple_and_rebuilds() -> None:
    module = _revision()
    with mock.patch.object(module, 'op') as op:
        op.get_bind.return_value.execute.return_value.scalar_one.return_value = True
        module.upgrade()
    statements = [call.args[0] for call in op.execute.call_args_list]
    assert statements[0] == (
        'CREATE TEXT SEARCH CONFIGURATION public.op_simple (COPY = pg_catalog.simple)'
    )
    assert 'WITH public.unaccent, pg_catalog.simple' in statements[1]
    for token in ('word', 'numword', 'hword', 'numhword', 'hword_part', 'hword_numpart'):
        assert token in statements[1]
    assert statements[2] == search_copy.rebuild_sql('op_simple')
    assert len(statements) == 3


def test_the_revision_skips_the_rebuild_when_no_photo_exists_and_downgrade_undoes_it() -> None:
    module = _revision()
    with mock.patch.object(module, 'op') as op:
        op.get_bind.return_value.execute.return_value.scalar_one.return_value = False
        module.upgrade()
    assert len(op.execute.call_args_list) == 2
    with mock.patch.object(module, 'op') as op:
        op.get_bind.return_value.execute.return_value.scalar_one.return_value = True
        module.downgrade()
    statements = [call.args[0] for call in op.execute.call_args_list]
    assert statements == [
        search_copy.rebuild_sql('simple'),
        'DROP TEXT SEARCH CONFIGURATION public.op_simple',
    ]
