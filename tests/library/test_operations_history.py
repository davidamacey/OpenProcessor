"""The History panel's reads: the filters of the list and the detail of one operation (no database)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast, get_args

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from src.db.repos import jobs as jobs_repo
from src.db.repos.library_operations import count_statement, page_statement, photo_keys_statement
from src.db.session import bind_user_actor, system_actor
from src.domain.library_operations import LISTED_OPERATION_KINDS, LOCKED_MOVE
from src.schemas.curation.library_metadata import OperationDetail, OperationsQuery
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.library import operations
from tests._fake_args import fake_session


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


def _view(*rules: Any) -> Any:
    """The list rules of the operation detail for a library holding ``rules`` (what the service builds)."""
    from src.db.queries.library_filter.objects import LibraryScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    scope = LibraryScope(
        project_id=uuid.UUID(int=5), location_policy='store', exclusion_rules=tuple(rules)
    )
    return query.build(scope, query.ListSpec(LibraryFilterSpec(visibility='unlocked')))


def test_the_photos_of_an_operation_are_the_claim_subjects_by_keyset() -> None:
    compiled = photo_keys_statement(uuid.uuid4(), 40, 51, _view().where).compile(
        dialect=postgresql.dialect()
    )
    sql = str(compiled)
    assert 'DISTINCT claims.photo_key' in sql
    assert 'claims.kind !=' in sql
    assert 'withdraw' in compiled.params.values()
    assert 'claims.photo_key >' in sql
    assert 40 in compiled.params.values()
    assert 'ORDER BY claims.photo_key' in sql
    assert 51 in compiled.params.values()
    assert 'OFFSET' not in sql


def test_the_photos_of_an_operation_pass_the_list_rules_of_every_photo_list() -> None:
    from src.domain.library_visibility import ActiveRule

    hide = ActiveRule(1, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-02'})
    view = _view(hide)
    sql = str(photo_keys_statement(uuid.uuid4(), 0, 51, view.where))
    assert 'JOIN photo_state AS s ON s.photo_key = claims.photo_key' in sql
    assert 's.project_id = CAST(:flt0 AS uuid)' in sql, 'the project'
    assert 'NOT s.locked' in sql, 'the locked folder is never listed here'
    assert 's.trashed_at' not in sql, (
        'a trashed photo may be listed: the operation may have trashed it'
    )
    assert len(view.where) == 3, (
        'the hide rule is one more conjunct than the project and the folder'
    )
    assert '2019-06-01' not in sql, 'the rule is a bound value'
    assert 'NOT (' in sql


def test_a_hide_rule_changes_the_conjuncts_the_photos_of_an_operation_pass() -> None:
    from src.domain.library_visibility import ActiveRule

    assert len(_view().where) == 2
    assert (
        len(
            _view(
                ActiveRule(1, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-02'})
            ).where
        )
        == 3
    )
    assert (
        len(
            _view(
                ActiveRule(1, 'date_range', 'block', {'from': '2019-06-01', 'to': '2019-06-02'})
            ).where
        )
        == 2
    ), 'a block rule leaves created outputs only, never a list'


def test_the_detail_serves_no_face_score() -> None:
    names = set(OperationDetail.model_fields)
    assert names == {
        'op_id',
        'kind',
        'label',
        'created_at',
        'n_media',
        'undone',
        'state',
        'state_label',
        'photos',
        'next_cursor',
    }
    photos = OperationDetail.model_fields['photos'].annotation
    tile = set(get_args(cast('Any', photos))[0].model_fields)
    assert not {n for n in tile if 'score' in n or 'smile' in n or 'eyes' in n or 'face' in n}


def test_an_id_that_is_no_operation_id_is_not_found_before_any_read() -> None:
    with pytest.raises(operations.OperationNotFoundError):
        asyncio.run(
            operations.operation_detail(
                fake_session(), uuid.uuid4(), 'not-a-uuid', cursor=None, limit=5
            )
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


@pytest.mark.asyncio
async def test_the_detail_reads_its_photos_through_the_list_rules_of_the_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The service builds the list rules before it reads anything and hands their conjuncts to the repository:
    the project, the locked folder and every hide rule; no photo reaches a tile that the list rules refuse."""
    import datetime as dt
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from src.db.queries.library_filter.objects import LibraryScope
    from src.domain.library_visibility import ActiveRule

    hide = ActiveRule(1, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-02'})
    project = uuid.UUID(int=5)
    scope = LibraryScope(project_id=project, location_policy='store', exclusion_rules=(hide,))
    seen: dict[str, Any] = {}

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def keys(
        _session: Any, _op: Any, *, after: int, limit: int, view: Any, view_params: Any
    ) -> Any:
        seen.update(after=after, limit=limit, view=list(view), params=dict(view_params))
        return [3, 4, 9]

    tiles = AsyncMock(return_value=[])
    row = SimpleNamespace(
        id=uuid.UUID(int=9),
        kind='trash',
        status='written',
        job_id=None,
        params={'n_photos': 3},
        created_at=dt.datetime.now(dt.UTC),
        undone_at=None,
    )
    monkeypatch.setattr(operations, 'project_tx', tx)
    monkeypatch.setattr(operations.query, 'library_scope', AsyncMock(return_value=scope))
    monkeypatch.setattr(operations, 'get_label_operation', AsyncMock(return_value=row))
    monkeypatch.setattr(operations, 'operation_photo_keys', keys)
    monkeypatch.setattr(operations, 'keyed_tiles_for', tiles)
    detail = await operations.operation_detail(
        fake_session(),
        project,
        str(uuid.uuid4()),
        cursor=None,
        limit=2,
    )
    assert seen['limit'] == 3, 'one more than the page, to know there is a next one'
    assert seen['view'][1] == 'NOT s.locked'
    assert len(seen['view']) == 3, 'the project, the locked folder and the hide rule'
    assert seen['params'], 'the values the conjuncts name travel with them'
    assert tiles.await_args is not None
    assert tiles.await_args.args[2] == [3, 4], 'only the page is made into tiles'
    assert detail.next_cursor is not None


# --- an operation whose job died -----------------------------------------------------------------

DEAD = ('failed', 'cancelled', 'completed', 'completed_with_errors')
"""A job in one of these states writes nothing more."""
ALIVE = ('queued', 'running', 'paused', 'cancelling', 'interrupted')
"""Live or resumable: the job writes on (``interrupted`` is requeued by the reaper or a person)."""


def _row(**fields: Any) -> Any:
    values: dict[str, Any] = {
        'id': uuid.uuid4(),
        'kind': 'trash',
        'status': 'writing',
        'job_id': uuid.uuid4(),
        'job_status': None,
        'params': {'n_photos': 1000, 'watermark': 9},
        'created_at': dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        'undone_at': None,
    }
    values.update(fields)
    return SimpleNamespace(**values)


class _Session:
    async def run_sync(self, work: Any) -> Any:
        return work(None)


def _fake_database(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield _Session()

    monkeypatch.setattr(operations, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(operations, 'project_tx', scope)


def _served(monkeypatch: pytest.MonkeyPatch, *rows: Any) -> Any:
    async def page(*_args: Any, **_kw: Any) -> Any:
        return list(rows)

    async def total(*_args: Any, **_kw: Any) -> int:
        return len(rows)

    _fake_database(monkeypatch)
    monkeypatch.setattr(operations, 'list_library_operations', page)
    monkeypatch.setattr(operations, 'count_library_operations', total)
    served = asyncio.run(
        operations.list_operations(fake_session(), uuid.uuid4(), cursor=None, limit=50)
    )
    return [(o.state, o.state_label) for o in served.operations]


def test_an_operation_left_writing_by_a_dead_job_is_listed_as_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(job_status=status) for status in DEAD]
    assert _served(monkeypatch, *rows) == [('interrupted', 'Interrupted')] * len(DEAD)


def test_an_operation_a_job_still_owns_is_listed_as_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(job_status=status) for status in ALIVE]
    assert _served(monkeypatch, *rows) == [('writing', 'In progress')] * len(ALIVE)


def test_a_finished_operation_has_no_state_and_a_request_still_writing_is_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done = _row(status='written', job_status='completed')
    request = _row(
        kind='keyword_tag', job_id=None, params={'add': ['a']}, created_at=dt.datetime.now(dt.UTC)
    )
    pruned = _row(job_id=None)
    assert _served(monkeypatch, done, request, pruned) == [
        (None, None),
        ('writing', 'In progress'),
        ('interrupted', 'Interrupted'),
    ]


def _undo(monkeypatch: pytest.MonkeyPatch, row: Any, job_status: str) -> tuple[Any, list[Any]]:
    started: list[Any] = []

    async def operation(*_args: Any) -> Any:
        return row

    async def start(_session: Any, kind: str, _project: Any, **kw: Any) -> Any:
        started.append((kind, kw['params']))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4()))

    _fake_database(monkeypatch)
    monkeypatch.setattr(operations, '_operation', operation)
    monkeypatch.setattr(operations, 'start_job', start)
    monkeypatch.setattr(jobs_repo, 'get', lambda *_args: SimpleNamespace(status=job_status))
    answer = asyncio.run(operations.undo_operation(uuid.uuid4(), str(row.id)))
    return answer, started


@pytest.mark.parametrize('job_status', DEAD)
def test_undo_of_an_interrupted_operation_runs_as_the_job(
    monkeypatch: pytest.MonkeyPatch, job_status: str
) -> None:
    row = _row()
    answer, started = _undo(monkeypatch, row, job_status)
    assert started == [('library_bulk_op', {'op_id': str(row.id), 'action': 'undo'})]
    assert answer.job_id is not None


@pytest.mark.parametrize('job_status', ALIVE)
def test_undo_while_a_job_still_owns_the_operation_is_refused(
    monkeypatch: pytest.MonkeyPatch, job_status: str
) -> None:
    with pytest.raises(operations.OperationBusyError):
        _undo(monkeypatch, _row(), job_status)


REQUEST_WRITTEN = (
    ('keyword_tag', {'add': ['a']}),
    ('album_add', {'album': 'x'}),
    ('cleanup_merge', {'all': True}),
)
"""Kinds a request writes itself, with no job: the row first, then the claims a chunk at a time."""


@pytest.mark.parametrize(('kind', 'params'), REQUEST_WRITTEN)
def test_an_act_whose_request_died_is_interrupted_once_no_request_can_still_be_writing(
    monkeypatch: pytest.MonkeyPatch, kind: str, params: dict[str, Any]
) -> None:
    old = _row(kind=kind, job_id=None, params=params)
    new = _row(kind=kind, job_id=None, params=params, created_at=dt.datetime.now(dt.UTC))
    assert _served(monkeypatch, old, new) == [
        ('interrupted', 'Interrupted'),
        ('writing', 'In progress'),
    ]


@pytest.mark.parametrize(('kind', 'params'), REQUEST_WRITTEN)
def test_undo_of_an_act_whose_request_died_closes_it_and_runs_as_the_job(
    monkeypatch: pytest.MonkeyPatch, kind: str, params: dict[str, Any]
) -> None:
    saved: list[str] = []

    async def save(*_args: Any, **kw: Any) -> None:
        saved.append(kw['status'])

    monkeypatch.setattr(operations, 'save_label_operation', save, raising=False)
    row = _row(kind=kind, job_id=None, params=params)
    answer, started = _undo(monkeypatch, row, 'completed')
    assert saved == ['written']
    assert started == [('library_bulk_op', {'op_id': str(row.id), 'action': 'undo'})]
    assert answer.job_id is not None
