"""The History panel's reads: the filters of the list and the detail of one operation (no database)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from src.db.repos.library_operations import count_statement, page_statement, photo_keys_statement
from src.db.session import bind_user_actor, system_actor
from src.domain.library_operations import LISTED_OPERATION_KINDS, LOCKED_MOVE
from src.schemas.curation.library_metadata import OperationDetail, OperationsQuery
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.library import operations


def _sql(statement: Any) -> str:
    return str(
        statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )


def test_the_query_takes_every_listed_kind_and_refuses_any_other() -> None:
    assert OperationsQuery(kinds=list(LISTED_OPERATION_KINDS)).kinds == list(LISTED_OPERATION_KINDS)
    for bad in ('nonsense', LOCKED_MOVE, 'label'):
        with pytest.raises(ValidationError, match='unknown operation kind'):
            OperationsQuery(kinds=['trash', bad])
    assert OperationsQuery().kinds is None
    assert OperationsQuery().mine is False


def test_kinds_narrow_the_page_and_the_count() -> None:
    project = uuid.uuid4()
    for statement in (
        page_statement(project, None, 10, kinds=['trash']),
        count_statement(project, kinds=['trash']),
    ):
        sql = _sql(statement)
        assert "label_operations.kind IN ('trash')" in sql
        assert 'EXISTS' not in sql
    default = _sql(page_statement(project, None, 10))
    assert "'trash'" in default
    assert "'locked_move'" not in default
    assert 'OFFSET' not in default


def test_mine_keeps_the_operations_the_caller_wrote_a_claim_for() -> None:
    project = uuid.uuid4()
    for statement in (
        page_statement(project, None, 10, user_key=7),
        count_statement(project, user_key=7),
    ):
        sql = _sql(statement)
        assert 'EXISTS' in sql
        assert 'claims.actor_user_key = 7' in sql
        assert "claims.kind != 'withdraw'" in sql
        assert 'claims.op_id = label_operations.id' in sql


def test_the_photos_of_an_operation_are_the_claim_subjects_by_keyset() -> None:
    sql = _sql(photo_keys_statement(uuid.uuid4(), 40, 51))
    assert 'DISTINCT claims.photo_key' in sql
    assert "claims.kind != 'withdraw'" in sql
    assert 'claims.photo_key > 40' in sql
    assert 'ORDER BY claims.photo_key' in sql
    assert 'LIMIT 51' in sql
    assert 'OFFSET' not in sql


def test_the_detail_serves_no_face_score() -> None:
    names = set(OperationDetail.model_fields)
    assert names == {
        'op_id',
        'kind',
        'label',
        'created_at',
        'n_media',
        'undone',
        'photos',
        'next_cursor',
    }
    tile = set(OperationDetail.model_fields['photos'].annotation.__args__[0].model_fields)  # type: ignore[union-attr]
    assert not {n for n in tile if 'score' in n or 'smile' in n or 'eyes' in n or 'face' in n}


def test_an_id_that_is_no_operation_id_is_not_found_before_any_read() -> None:
    with pytest.raises(operations.OperationNotFoundError):
        asyncio.run(
            operations.operation_detail(None, uuid.uuid4(), 'not-a-uuid', cursor=None, limit=5)  # type: ignore[arg-type]
        )


def test_a_cursor_of_another_list_is_refused() -> None:
    other = encode_cursor('library_operation_photos:someone-else', [3])
    with pytest.raises(CursorError):
        operations._photos_after(other, 'library_operation_photos:mine')
    with pytest.raises(CursorError):
        operations._photos_after(encode_cursor('x', ['3']), 'x')
    assert operations._photos_after(encode_cursor('x', [3]), 'x') == 3
    assert operations._photos_after(None, 'x') == 0


def test_mine_needs_a_signed_in_person() -> None:
    with pytest.raises(operations.NotAPersonError):
        operations._caller_key()
    with bind_user_actor(5):
        assert operations._caller_key() == 5


def test_an_actor_without_a_person_is_not_mine() -> None:
    with system_actor('test'), pytest.raises(operations.NotAPersonError):
        operations._caller_key()


def test_the_list_serves_the_kind_vocabulary_the_filter_takes() -> None:
    from src.domain.library_operations import KIND_LABELS
    from src.schemas.curation.library_metadata import LibraryOperations

    assert LibraryOperations.model_fields['kind_options'].is_required()
    page = LibraryOperations(
        operations=[],
        next_cursor=None,
        total=0,
        undo_note='n',
        kind_options=[{'value': k, 'label': v} for k, v in KIND_LABELS.items()],
    )
    assert [o.value for o in page.kind_options] == list(LISTED_OPERATION_KINDS)
    assert OperationsQuery(kinds=[o.value for o in page.kind_options]).kinds
