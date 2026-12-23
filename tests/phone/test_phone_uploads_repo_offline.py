"""The repository of the uploads a phone handed over, with no database: what each statement says (set reads, fenced
writes, the claim that skips locked rows, no ``OFFSET``) and what each function does with a fake session. The plans as
the application role are ``tests/db/test_phone_uploads_plans.py`` and the races ``tests/phone/test_upload_process_db.py``
(pending the wave run)."""

from __future__ import annotations

import datetime as dt
import re
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError

from src.db.repos import phone_uploads as repo
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')
JOB = uuid.UUID('00000000-0000-0000-0000-0000000000bb')
NOW = dt.datetime(2026, 12, 12, tzinfo=dt.UTC)
SHA = bytes(32)


def _sql(statement: Any) -> str:
    return ' '.join(str(getattr(statement, 'text', statement)).split())


STATEMENTS = {
    name: value
    for name, value in vars(repo).items()
    if name.endswith('_SQL') and not name.startswith('_')
}


def _record(**changed: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        'upload_key': 1,
        'device_key': 5,
        'role': 'original',
        'content_sha256': SHA,
        'imohash': 'a' * 32,
        'size_bytes': 10,
        'kept_key': 'k',
        'extension': '',
        'image_id': uuid.uuid4(),
        'of_image_id': None,
        'local_ref': 'ref',
        'client_name': None,
        'state': 'queued',
        'due_at': NOW,
        'job_id': None,
        'crashes': 0,
        'last_error_code': None,
        'last_error_message': None,
        'created_at': NOW,
        'updated_at': NOW,
    }
    values.update(changed)
    return SimpleNamespace(**values)


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows
        self.rowcount = len(rows)

    def first(self) -> Any:
        return self._rows[0] if self._rows else None

    def all(self) -> list[Any]:
        return list(self._rows)

    def scalar_one(self) -> Any:
        return self._rows[0]

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Nested:
    def __init__(self, session: _Session) -> None:
        self.session = session

    async def __aenter__(self) -> None:
        self.session.savepoints += 1

    async def __aexit__(self, *exc: object) -> bool:
        return False


class _Session:
    """Answers each ``execute`` with the next queued result; records the statements and their parameters."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.savepoints = 0

    def begin_nested(self) -> _Nested:
        return _Nested(self)

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((_sql(statement), dict(params or {})))
        answer = self.answers.pop(0) if self.answers else _Rows([])
        if isinstance(answer, Exception):
            raise answer
        return answer


def _new(**changed: Any) -> repo.NewUpload:
    values: dict[str, Any] = {
        'device_key': 5,
        'role': 'original',
        'content_sha256': SHA,
        'imohash': 'a' * 32,
        'size_bytes': 10,
        'kept_key': 'k',
        'extension': '',
        'image_id': uuid.uuid4(),
        'of_image_id': None,
        'local_ref': 'ref',
        'client_name': None,
    }
    values.update(changed)
    return repo.NewUpload(**values)


# --- the statements --------------------------------------------------------------------------------------------


@pytest.mark.parametrize('name', sorted(STATEMENTS))
def test_every_statement_is_scoped_to_the_project_and_binds_every_value(name: str) -> None:
    sql = _sql(STATEMENTS[name])
    assert ':project' in sql or ':p ' in sql, name
    assert 'OFFSET' not in sql.upper(), name
    assert not re.search(r"=\s*'[0-9a-f-]{16,}'", sql), f'{name} holds a value that is not bound'


def test_the_insert_names_the_content_key_as_the_conflict_arbiter_and_does_nothing_on_it() -> None:
    sql = _sql(repo.INSERT_SQL)
    assert 'ON CONFLICT (project_id, content_sha256, role) DO NOTHING' in sql
    assert 'RETURNING' in sql


def test_the_claim_takes_due_queued_rows_oldest_first_skipping_locked_ones_and_stamps_the_job() -> (
    None
):
    sql = _sql(repo.CLAIM_SQL)
    assert "state = 'queued' AND due_at <= now()" in sql
    assert 'ORDER BY due_at, upload_key' in sql
    assert 'FOR UPDATE SKIP LOCKED' in sql
    assert "SET state = 'processing', job_id = :job" in sql
    assert 'LIMIT :n' in sql


@pytest.mark.parametrize(
    'statement', [repo.FINISH_STORED_SQL, repo.DEFER_SQL, repo.FAIL_SQL], ids=lambda s: _sql(s)[:30]
)
def test_the_writes_of_a_drain_are_fenced_by_its_job_and_the_processing_state(
    statement: Any,
) -> None:
    sql = _sql(statement)
    assert re.search(r'job_id = :job', sql)
    assert "state = 'processing'" in sql


def test_the_members_of_an_original_are_found_by_the_waiting_index_predicate() -> None:
    for statement in (repo.RELEASE_MEMBERS_SQL, repo.FAIL_MEMBERS_SQL):
        sql = _sql(statement)
        assert "state = 'waiting' AND of_image_id = ANY(" in sql


def test_the_original_by_its_id_is_share_locked_and_the_partial_unique_index_predicate_is_in_the_text() -> (
    None
):
    sql = _sql(repo.LOCK_ORIGINAL_SQL)
    assert "role = 'original' AND image_id = :image" in sql
    assert sql.endswith('FOR SHARE')
    assert "role = 'original'" in _sql(repo.LIVE_ORIGIN_IDS_SQL)


def test_a_dead_drains_rows_count_a_crash_and_fail_at_the_limit_with_the_served_sentence() -> None:
    sql = _sql(repo.RESET_DEAD_SQL)
    assert 'crashes = crashes + 1' in sql
    assert 'crashes + 1 >= :max_crashes' in sql
    assert "project_id = :project AND state = 'processing'" in sql


# --- the functions ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_content_is_inserted_in_a_savepoint_and_reported_created() -> None:
    session = _Session(_Rows([_record()]))
    accepted = await repo.accept(fake_session(session), PROJECT, _new())
    assert accepted.created
    assert session.savepoints == 1
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_content_already_held_reads_the_first_row_and_reports_it_not_created() -> None:
    first = _record(upload_key=9, state='processing')
    session = _Session(_Rows([]), _Rows([first]))
    accepted = await repo.accept(fake_session(session), PROJECT, _new())
    assert not accepted.created
    assert accepted.row.upload_key == 9
    assert 'content_sha256 = ANY(CAST(:shas AS bytea[]))' in session.calls[1][0]


@pytest.mark.asyncio
async def test_a_taken_image_id_is_a_typed_error_and_any_other_violation_passes_through() -> None:
    def violation(name: str) -> IntegrityError:
        orig = SimpleNamespace(diag=SimpleNamespace(constraint_name=name))
        return IntegrityError('insert', {}, fake_as(BaseException, orig))

    with pytest.raises(repo.ImageIdTakenError):
        await repo.accept(fake_session(_Session(violation(repo.UQ_ORIGINAL_ID))), PROJECT, _new())
    with pytest.raises(IntegrityError):
        await repo.accept(
            fake_session(_Session(violation('ck_phone_uploads_role'))), PROJECT, _new()
        )


@pytest.mark.asyncio
async def test_content_that_vanished_between_the_conflict_and_the_read_is_refused_not_guessed() -> (
    None
):
    with pytest.raises(LookupError):
        await repo.accept(fake_session(_Session(_Rows([]), _Rows([]))), PROJECT, _new())


@pytest.mark.asyncio
async def test_by_content_is_one_read_for_any_number_of_hashes_and_groups_roles_by_hash() -> None:
    other = bytes([1]) * 32
    session = _Session(
        _Rows(
            [
                _record(),
                _record(role='motion', image_id=None, of_image_id=uuid.uuid4()),
                _record(content_sha256=other),
            ]
        )
    )
    held = await repo.by_content(fake_session(session), PROJECT, [SHA, other])
    assert len(session.calls) == 1
    assert {r.role for r in held[SHA]} == {'original', 'motion'}
    assert len(held[other]) == 1
    assert await repo.by_content(fake_session(session), PROJECT, []) == {}
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_reset_dead_claims_returns_the_originals_that_ran_out_of_claims() -> None:
    gone = uuid.uuid4()
    session = _Session(
        _Rows(
            [
                SimpleNamespace(state='queued', role='original', image_id=uuid.uuid4()),
                SimpleNamespace(state='failed', role='original', image_id=gone),
                SimpleNamespace(state='failed', role='motion', image_id=None),
            ]
        )
    )
    reset = await repo.reset_dead_claims(fake_session(session), PROJECT)
    assert reset == repo.Reset(requeued=1, failed_originals=(gone,))
    params = session.calls[0][1]
    assert params['max_crashes'] == 3
    assert params['code'] == repo.PROCESSING_FAILED


@pytest.mark.asyncio
async def test_the_claim_returns_rows_oldest_first_whatever_order_the_database_gave() -> None:
    late, early = (
        _record(upload_key=2, due_at=NOW),
        _record(upload_key=1, due_at=NOW - dt.timedelta(hours=1)),
    )
    session = _Session(_Rows([late, early]))
    claimed = await repo.claim_due(fake_session(session), PROJECT, JOB, 4)
    assert [r.upload_key for r in claimed] == [1, 2]
    assert session.calls[0][1] == {'project': PROJECT, 'job': JOB, 'n': 4}


@pytest.mark.asyncio
async def test_finish_stored_returns_only_the_image_ids_of_originals() -> None:
    original = uuid.uuid4()
    session = _Session(
        _Rows(
            [
                SimpleNamespace(role='original', image_id=original),
                SimpleNamespace(role='motion', image_id=None),
            ]
        )
    )
    assert await repo.finish_stored(fake_session(session), PROJECT, JOB, [3, 3, 4]) == [original]
    assert session.calls[0][1]['keys'] == [3, 4]


@pytest.mark.asyncio
async def test_an_empty_set_sends_no_statement() -> None:
    session = _Session()
    s: Any = session
    assert await repo.finish_stored(s, PROJECT, JOB, []) == []
    assert await repo.release_members(s, PROJECT, []) == 0
    assert await repo.fail_members_of(s, PROJECT, [], 'c', 'm') == 0
    assert await repo.defer(s, PROJECT, JOB, [], 0.0, 'c', 'm') == 0
    assert await repo.fail(s, PROJECT, JOB, []) == []
    assert await repo.live_original_ids(s, PROJECT, []) == set()
    assert await repo.device_summaries(s, PROJECT, []) == {}
    assert session.calls == []


def test_the_uploads_of_a_device_are_counted_by_photo_not_by_file() -> None:
    sql = str(repo.DEVICE_COUNTS_SQL)
    assert 'count(DISTINCT COALESCE(of_image_id, image_id))' in sql
    assert "GROUP BY device_key, (state = 'failed')" in sql, 'one photo in two live states is one'


@pytest.mark.asyncio
async def test_a_page_of_devices_is_two_reads_whatever_its_size() -> None:
    session = _Session(
        _Rows(
            [
                SimpleNamespace(device_key=1, failed=False, n=3),
                SimpleNamespace(device_key=2, failed=True, n=4),
            ]
        ),
        _Rows(
            [
                SimpleNamespace(device_key=1, failed=False, last_error_message='engine down'),
                SimpleNamespace(device_key=2, failed=True, last_error_message='unreadable'),
            ]
        ),
    )
    found = await repo.device_summaries(fake_session(session), PROJECT, [2, 1, 2])
    assert len(session.calls) == 2
    assert found[1] == repo.DeviceUploads(processing=3, processing_note='engine down')
    assert found[2] == repo.DeviceUploads(not_stored=4, not_stored_note='unreadable')


@pytest.mark.asyncio
async def test_a_failed_row_requeued_that_is_not_failed_is_refused() -> None:
    with pytest.raises(LookupError):
        await repo.requeue_failed(fake_session(_Session(_Rows([]))), PROJECT, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['queued', 'waiting'])
async def test_a_failed_row_is_requeued_into_the_state_the_caller_names(state: str) -> None:
    session = _Session(_Rows([_record(state=state)]))
    row = await repo.requeue_failed(fake_session(session), PROJECT, 7, state)
    assert row.state == state
    ((statement, params),) = session.calls
    assert 'SET state = :state' in statement
    assert params == {'project': PROJECT, 'key': 7, 'state': state}


@pytest.mark.asyncio
async def test_a_row_is_requeued_queued_unless_told_otherwise() -> None:
    session = _Session(_Rows([_record()]))
    await repo.requeue_failed(fake_session(session), PROJECT, 7)
    assert session.calls[0][1]['state'] == 'queued'


def test_a_claim_clears_the_note_of_the_hold_up_it_ends() -> None:
    """A row being processed is moving: a sentence that says it is held up must not outlive the hold."""
    claim = _sql(repo.CLAIM_SQL)
    assert "state = 'processing'" in claim
    assert 'last_error_code = NULL' in claim
    assert 'last_error_message = NULL' in claim
