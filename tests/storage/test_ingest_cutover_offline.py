"""Revision 0012_ingest_cutover and the repositories ingest writes through, with no database.

The kind list is held to the hand-written plan (``tests/db/_storage_plan.py``); the repositories are
read through the statements they send to a recording session. What only a server can answer (the
CHECK on a live table, a vector cast to ``halfvec``) is in ``tests/db/test_ingest_record.py``.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import uuid
from types import SimpleNamespace

import _storage_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _fakes import FakeResult, FakeSession
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.config.advisory_locks import LIBRARY_ORIGINAL_HASH
from src.db.base import Base
from src.db.migrations.schema_0010.record import ANALYSER_KINDS as KINDS_0010
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.near_dup import ImageContent
from src.db.repos import analysers, image_contents, photos, vectors
from src.db.types import in_list
from src.domain.derived_keys import RENDITIONS
from src.domain.frame_engine_wire import PROTOCOL_VERSION


REVISION = 'src.db.migrations.versions.0012_ingest_cutover'
PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000a1')


def _space(target: str, space_key: str) -> SimpleNamespace:
    return SimpleNamespace(target=target, space_key=space_key)


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(REVISION), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_storage_indexes() -> None:
    module = importlib.import_module(REVISION)
    assert module.revision == '0012_ingest_cutover'
    assert module.down_revision == '0011_storage_indexes'


def test_the_analyser_kinds_are_the_planned_set_with_renditions() -> None:
    assert plan.ANALYSER_KINDS_0012 == ANALYSER_KINDS
    upgrade = _render('upgrade')
    assert 'ALTER TABLE analysers DROP CONSTRAINT ck_analysers_kind' in upgrade
    assert (
        f'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK ({in_list("kind", ANALYSER_KINDS)})'
        in upgrade
    )


def test_image_contents_keeps_only_the_core_rows_and_the_delete_sees_every_project() -> None:
    upgrade = _render('upgrade')
    scope = upgrade.index("set_config('op.scope', 'deployment', true)")
    deleted = upgrade.index('DELETE FROM image_contents WHERE project_id IS NOT NULL')
    fenced = upgrade.index(
        'ALTER TABLE image_contents ADD CONSTRAINT ck_image_contents_core_only CHECK (project_id IS NULL)'
    )
    assert scope < deleted < fenced
    names = {c.name for c in Base.metadata.tables[ImageContent.__tablename__].constraints}
    assert 'ck_image_contents_core_only' in names
    assert 'ck_image_contents_core_only' in plan.NAMED_CHECKS_0012


def test_the_downgrade_removes_the_renditions_rows_then_restores_the_old_kinds() -> None:
    downgrade = _render('downgrade')
    assert 'DROP CONSTRAINT ck_image_contents_core_only' in downgrade
    order = [
        downgrade.index('DELETE FROM photo_derivatives'),
        downgrade.index('DISABLE TRIGGER analysers_immutable'),
        downgrade.index("DELETE FROM analysers WHERE kind = 'renditions'"),
        downgrade.index('ENABLE TRIGGER analysers_immutable'),
        downgrade.index(f'CHECK ({in_list("kind", KINDS_0010)})'),
    ]
    assert order == sorted(order)


def test_the_imohash_locks_live_in_photos_and_the_core_path_imports_the_same_functions() -> None:
    assert image_contents.lock_imohash is photos.lock_imohash
    assert image_contents.lock_imohashes is photos.lock_imohashes
    session = FakeSession()
    asyncio.run(photos.lock_imohashes(session, PROJECT, ['a' * 32, 'b' * 32]))
    assert len(session.calls) == 1
    assert 'pg_advisory_xact_lock' in session.sql()


def test_lock_original_hashes_is_one_sorted_statement_of_class_33() -> None:
    session = FakeSession()
    asyncio.run(photos.lock_original_hashes(session, 7, ['ff' * 32, 'aa' * 32, 'ff' * 32]))
    assert len(session.calls) == 1
    assert session.calls[0][1] == {'project_key': 7, 'keys': ['aa' * 32, 'ff' * 32]}
    assert (
        "SELECT pg_advisory_xact_lock(33, hashtext(CAST(:project_key AS text) || ':' || q.k)) "
        'FROM (SELECT k FROM unnest(CAST(:keys AS text[])) AS t(k) ORDER BY k OFFSET 0) AS q'
    ) in ' '.join(str(session.calls[0][0]).split())
    assert LIBRARY_ORIGINAL_HASH == 33
    asyncio.run(photos.lock_original_hashes(session, 7, []))
    assert len(session.calls) == 1  # no hash, no statement


def test_renditions_analyser_names_the_engine_table_of_renditions() -> None:
    session = FakeSession(FakeResult([7]))
    assert asyncio.run(analysers.renditions_analyser(session)) == 7
    values = session.calls[0][0].compile().params
    assert values['kind'] == 'renditions'
    assert values['name'] == 'frame_engine_renditions'
    assert values['version'] == str(PROTOCOL_VERSION)
    assert values['config_sha256'] == analysers.config_sha256(
        {'renditions': [list(r) for r in RENDITIONS]}
    )


def test_insert_vectors_is_one_statement_into_the_space_table() -> None:
    session = FakeSession(FakeResult(rowcount=2))
    rows = [vectors.VectorRow(11, [0.5, -1.0]), vectors.VectorRow(12, [0.25, 2.0], input_rev=3)]
    assert (
        asyncio.run(vectors.insert_vectors(session, PROJECT, 42, _space('item', 'item_clip'), rows))
        == 2
    )
    assert len(session.calls) == 1
    statement, params = session.calls[0]
    assert 'INSERT INTO vec.v42_i_item_clip ' in str(statement)
    assert 'CAST(t.e AS halfvec)' in str(statement)
    assert statement.get_execution_options().get('preserve_rowcount') is True
    assert params == {
        'project': PROJECT,
        'keys': [11, 12],
        'revs': [0, 3],
        'vecs': ['[0.5,-1.0]', '[0.25,2.0]'],
    }


def test_insert_vectors_sends_nothing_for_no_rows_and_refuses_a_value_that_is_not_finite() -> None:
    session = FakeSession()
    assert (
        asyncio.run(vectors.insert_vectors(session, PROJECT, 42, _space('item', 'item_clip'), []))
        == 0
    )
    assert session.calls == []
    for bad in ([], [float('nan')], [1.0, float('inf')]):
        with pytest.raises(vectors.VectorShapeError):
            vectors.vector_literal(bad)


def test_insert_vectors_refuses_a_space_key_that_is_not_a_name() -> None:
    with pytest.raises(ValueError, match='not a space'):
        asyncio.run(
            vectors.insert_vectors(
                FakeSession(),
                PROJECT,
                42,
                _space('item', 'x; DROP TABLE photos'),
                [vectors.VectorRow(1, [1.0])],
            )
        )


def test_delete_vectors_is_one_statement_per_space_table() -> None:
    session = FakeSession(FakeResult(rowcount=1), FakeResult(rowcount=2))
    deleted = asyncio.run(
        vectors.delete_vectors(
            session, 42, [_space('item', 'item_b'), _space('item', 'item_a')], [5, 3, 5]
        )
    )
    assert deleted == 3
    assert [str(s).split(' WHERE')[0] for s, _ in session.calls] == [
        'DELETE FROM vec.v42_i_item_a',
        'DELETE FROM vec.v42_i_item_b',
    ]
    assert all(p == {'keys': [3, 5]} for _, p in session.calls)
    assert (
        asyncio.run(vectors.delete_vectors(FakeSession(), 42, [_space('item', 'item_a')], [])) == 0
    )


def test_box_vectors_of_items_go_by_the_items_boxes_one_statement_per_box_space() -> None:
    session = FakeSession(FakeResult(rowcount=2), FakeResult(rowcount=0))
    deleted = asyncio.run(
        vectors.delete_box_vectors_of_items(
            session, 42, [_space('box', 'box_b'), _space('box', 'box_a')], [9, 7, 9]
        )
    )
    assert deleted == 2
    statements = [' '.join(str(s).split()) for s, _ in session.calls]
    assert [s.split(' USING')[0] for s in statements] == [
        'DELETE FROM vec.v42_b_box_a AS v',
        'DELETE FROM vec.v42_b_box_b AS v',
    ]
    assert all(
        'USING region_boxes AS b WHERE v.subject_key = b.box_key '
        'AND b.item_key = ANY(CAST(:items AS bigint[]))' in s
        for s in statements
    )
    assert all(p == {'items': [7, 9]} for _, p in session.calls)
    assert (
        asyncio.run(
            vectors.delete_box_vectors_of_items(FakeSession(), 42, [_space('box', 'box_a')], [])
        )
        == 0
    )


def test_record_gaps_upserts_one_row_per_subject() -> None:
    session = FakeSession(FakeResult(rowcount=2))
    space = uuid.UUID('00000000-0000-0000-0000-0000000000b2')
    written = asyncio.run(
        vectors.record_gaps(session, PROJECT, space, [(1, 'not_selected'), (2, 'failed')])
    )
    assert written == 2
    assert 'INSERT INTO vector_gaps' in session.sql()
    assert 'ON CONFLICT (space_id, subject_key) DO UPDATE' in session.sql()


def test_the_claims_of_photos_are_one_statement_by_the_photo_index() -> None:
    from src.db.repos import claims

    session = FakeSession()
    found = asyncio.run(claims.load_subject_claims_of_photos(session, [9, 3, 9]))
    assert found == {3: [], 9: []}
    assert len(session.calls) == 1
    statement, params = session.calls[0]
    assert params == {'photos': [3, 9]}
    assert "c.photo_key = ANY(:photos) AND c.subject_kind IN ('item', 'box')" in str(statement)
    assert 'w.withdraws_claim_id = b.claim_id' in str(statement)
    assert asyncio.run(claims.load_subject_claims_of_photos(FakeSession(), [])) == {}


def test_delete_items_is_one_statement_on_the_primary_key() -> None:
    from src.db.repos import items

    session = FakeSession(FakeResult(rowcount=2))
    assert asyncio.run(items.delete_items(session, [4, 2, 4])) == 2
    assert len(session.calls) == 1
    assert session.sql().startswith('DELETE FROM items WHERE items.item_key = ANY')
    assert asyncio.run(items.delete_items(FakeSession(), [])) == 0


def test_the_run_tag_index_is_made_and_dropped_and_the_model_has_it() -> None:
    assert (
        'CREATE INDEX ix_photos_run_tag ON photos (project_id, ingest_run_tag) WHERE ingest_run_tag IS NOT NULL'
        in _render('upgrade')
    )
    assert 'DROP INDEX ix_photos_run_tag' in _render('downgrade')
    assert {i.name for i in Base.metadata.tables['photos'].indexes} >= plan.PARTIAL_INDEXES_0012
