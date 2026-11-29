"""Rules with a closed list of actions: the windows and the routes (offline), then the rules acting through the
gallery's writers (database tier, pending the wave run)."""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import automation_runs as repo
from src.domain.automations import WINDOW_KEYS
from src.routers.curation import router as curation_router
from src.schemas.curation.library_tidy import Automation
from src.services.library import automation_run


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

PROJECT = uuid.UUID('3b1f0c52-7a4e-4f3b-9d0a-2c6e8a1b5d44')


class _Library:
    """The reads a window makes, over an in-memory library; ``rows_read`` is what a statement served.

    Each photo and claim carries the id of the transaction that wrote it (``xids``, by default its key) and
    ``running`` holds the transactions still open. A read sees what the database lets it: the rows in
    ``(xid, key)`` order below the horizon (the oldest running transaction), as
    ``pg_snapshot_xmin(pg_current_snapshot())`` gives it. A photo's ledger row of the trigger's kind is ``done``
    unless it is in ``open_keys`` (``pending``), ``failed_keys`` (``failed``) or ``no_row`` (none yet)."""

    def __init__(
        self,
        keys: list[int],
        open_keys: frozenset[int] = frozenset(),
        claims: Sequence[tuple[int, int]] = (),
        *,
        no_row: frozenset[int] = frozenset(),
        failed_keys: frozenset[int] = frozenset(),
        xids: dict[int, int] | None = None,
        running: frozenset[int] = frozenset(),
    ) -> None:
        self.keys = keys
        self.xids = xids or {}
        self.running = set(running)
        self.ledger: dict[int, str] = {k: 'done' for k in keys if k not in no_row}
        self.ledger.update(dict.fromkeys(open_keys, 'pending'))
        self.ledger.update(dict.fromkeys(failed_keys, 'failed'))
        self.claims = list(claims)
        self.rows_read = 0

    def _below_horizon(
        self, keys: Sequence[int], after: tuple[int, int], n: int
    ) -> list[tuple[int, int]]:
        horizon = min(self.running, default=sys.maxsize)
        rows = sorted((self.xids.get(k, k), k) for k in keys)
        found = [r for r in rows if r > after and r[0] < horizon][:n]
        self.rows_read += len(found)
        return found

    async def keys_after(
        self, _s: Any, _p: Any, after: tuple[int, int], n: int
    ) -> list[tuple[int, int]]:
        return self._below_horizon(self.keys, after, n)

    async def ledger_after(
        self, _s: Any, _p: Any, _kind: str, after: tuple[int, int], n: int
    ) -> list[tuple[int, int, str | None]]:
        return [(x, k, self.ledger.get(k)) for x, k in self._below_horizon(self.keys, after, n)]

    async def confirmed_after(
        self, _s: Any, _p: Any, after: tuple[int, int], n: int
    ) -> list[tuple[int, int, int]]:
        photo_of = dict(self.claims)
        return [(x, c, photo_of[c]) for x, c in self._below_horizon(list(photo_of), after, n)]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ('keys_after', 'ledger_after', 'confirmed_after'):
            monkeypatch.setattr(repo, name, getattr(self, name))


def _walk(trigger: str, after: int = 0) -> Callable[[], Any]:
    async def step() -> automation_run.Window:
        return await automation_run.window_of(None, PROJECT, trigger, after)  # type: ignore[arg-type]

    return step


@pytest.mark.asyncio
async def test_a_settled_prefix_is_never_read_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """25,000 photos in three runs: each key is read once. A walk that ignores the cursor (and keeps only the
    "not acted on" anti-join) would read 10,000 + 10,000 + 10,000 keys again each run."""
    library = _Library(list(range(1, 25_001)))
    library.install(monkeypatch)
    after, served = repo.START, []
    for _ in range(4):
        window = await automation_run.window_of(None, PROJECT, 'ingested', after)  # type: ignore[arg-type]
        served.append(len(window.keys))
        after = window.next_after
    assert served == [WINDOW_KEYS, WINDOW_KEYS, 5_000, 0]
    assert library.rows_read == 25_000
    assert after == (25_000, 25_000)


@pytest.mark.asyncio
async def test_a_window_stops_before_the_first_photo_whose_text_is_not_read_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Library(list(range(1, 101)), open_keys=frozenset({41, 90})).install(monkeypatch)
    window = await automation_run.window_of(None, PROJECT, 'text_read', repo.START)  # type: ignore[arg-type]
    assert window.keys == list(range(1, 41))
    assert window.next_after == (40, 40)
    assert window.read == 100


@pytest.mark.asyncio
async def test_photos_added_after_the_last_meanings_build_hold_the_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit B1: photos 41 to 100 came in after the last meanings build, so they have no ``meanings`` row yet.
    The window stops before 41; the old walk (cut only at an existing row that is not done) passed them all
    and the rule never came back to them."""
    _Library(list(range(1, 101)), no_row=frozenset(range(41, 101))).install(monkeypatch)
    window = await automation_run.window_of(None, PROJECT, 'meanings_done', repo.START)  # type: ignore[arg-type]
    assert (window.keys, window.next_after) == (list(range(1, 41)), (40, 40))


@pytest.mark.asyncio
async def test_a_failed_or_skipped_stage_is_passed_and_does_not_stall_the_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit B1: a ``failed`` row is settled; the old walk stopped at it for ever."""
    _Library(list(range(1, 21)), failed_keys=frozenset({5})).install(monkeypatch)
    window = await automation_run.window_of(None, PROJECT, 'text_read', repo.START)  # type: ignore[arg-type]
    assert (window.keys, window.next_after) == (list(range(1, 21)), (20, 20))


@pytest.mark.asyncio
async def test_the_first_photo_still_open_holds_the_cursor_where_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Library(list(range(1, 11)), open_keys=frozenset({1})).install(monkeypatch)
    window = await automation_run.window_of(None, PROJECT, 'meanings_done', repo.START)  # type: ignore[arg-type]
    assert (window.keys, window.next_after) == ([], repo.START)


@pytest.mark.asyncio
async def test_a_pipeline_trigger_with_no_open_photo_reads_every_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Library(list(range(1, 51))).install(monkeypatch)
    window = await automation_run.window_of(None, PROJECT, 'text_read', (10, 10))  # type: ignore[arg-type]
    assert window.keys == list(range(11, 51))


@pytest.mark.asyncio
async def test_a_confirmed_person_is_read_by_claim_and_the_cursor_is_the_last_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = _Library([], claims=[(5, 100), (6, 100), (9, 40), (12, 7)])
    library.install(monkeypatch)
    first = await automation_run.window_of(None, PROJECT, 'person_confirmed', repo.START)  # type: ignore[arg-type]
    assert first.keys == [7, 40, 100]  # one photo once, in key order
    assert first.next_after == (12, 12)
    again = await automation_run.window_of(None, PROJECT, 'person_confirmed', (12, 12))  # type: ignore[arg-type]
    assert (again.keys, again.next_after, library.rows_read) == ([], (12, 12), 4)


@pytest.mark.asyncio
async def test_a_photo_whose_ingest_commits_late_is_read_when_it_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit B2: ingest groups run in parallel and take their keys before they commit. Group A (xid 101) holds
    keys 3 and 4 and is still writing when group B (xid 102, key 5) has committed. The window stops below the
    oldest running transaction, so the cursor waits at the last photo of xid 100; when A commits the next run
    reads 3, 4 and 5. A walk by key alone moved its cursor to 5 and passed 3 and 4 for ever."""
    library = _Library(
        [1, 2, 3, 4, 5], xids={1: 100, 2: 100, 3: 101, 4: 101, 5: 102}, running=frozenset({101})
    )
    library.install(monkeypatch)
    first = await automation_run.window_of(None, PROJECT, 'ingested', repo.START)  # type: ignore[arg-type]
    assert (first.keys, first.next_after) == ([1, 2], (100, 2))
    library.running.clear()
    then = await automation_run.window_of(None, PROJECT, 'ingested', first.next_after)  # type: ignore[arg-type]
    assert (then.keys, then.next_after) == ([3, 4, 5], (102, 5))


@pytest.mark.asyncio
async def test_a_confirm_chunk_that_commits_after_a_later_confirm_is_still_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit B2: a person's confirm chunk (claims 10 and 11, xid 300) commits after a single confirm with a
    higher claim id (claim 12, xid 301). The window walks the claims by ``(xid, claim id)`` and the late chunk's
    photos come in on the run after it commits, in key order."""
    library = _Library(
        [],
        claims=[(10, 70), (11, 60), (12, 50)],
        xids={10: 300, 11: 300, 12: 301},
        running=frozenset({300}),
    )
    library.install(monkeypatch)
    first = await automation_run.window_of(None, PROJECT, 'person_confirmed', repo.START)  # type: ignore[arg-type]
    assert (first.keys, first.next_after) == ([], repo.START)
    library.running.clear()
    then = await automation_run.window_of(None, PROJECT, 'person_confirmed', first.next_after)  # type: ignore[arg-type]
    assert (then.keys, then.next_after) == ([50, 60, 70], (301, 12))


class _CursorRead:
    """The answer of ``READ_CURSOR_SQL``: one stored cursor."""

    def __init__(self, revision: int, xid: str, key: int, *, ahead: bool) -> None:
        self.row = type(
            'Row',
            (),
            {'rule_revision': revision, 'after_xid': xid, 'after_key': key, 'ahead': ahead},
        )()

    async def execute(self, *_a: Any) -> Any:
        return self

    def one_or_none(self) -> Any:
        return self.row


@pytest.mark.asyncio
async def test_a_cursor_ahead_of_this_clusters_transactions_restarts_the_window() -> None:
    """A logical restore (pg_dump, pg_restore) into a new cluster keeps the stored xids while the new counter
    starts lower: a saved cursor is then ahead of every transaction this cluster has assigned, and every new photo
    would sort below it for ever. Such a cursor restarts the rule's window; "not acted on yet" keeps a photo from
    being acted on twice."""
    ahead = _CursorRead(1, '9000000', 500, ahead=True)
    assert await repo.read_cursor(ahead, uuid.uuid4(), 1) == repo.START  # type: ignore[arg-type]
    behind = _CursorRead(1, '900', 500, ahead=False)
    assert await repo.read_cursor(behind, uuid.uuid4(), 1) == (900, 500)  # type: ignore[arg-type]


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.mark.asyncio
async def test_an_undo_between_two_chunks_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit F1: once the undo has marked the run's operation ``undoing``, the next chunk writes nothing (the old
    run wrote chunk 2 under the undone operation and set it ``written`` again)."""
    from contextlib import asynccontextmanager

    from src.domain.automations import Action

    written: list[list[int]] = []
    status = iter(['undoing'])

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield None

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def candidates(_s: Any, _sql: str, params: dict[str, Any]) -> list[int]:
        return list(params['keys'])

    async def record(_s: Any, _p: Any, **kw: Any) -> list[int]:
        return list(kw['keys'])

    async def claims(_s: Any, _p: Any, _a: Any, _e: Any, keys: list[int], _op: Any) -> None:
        written.append(keys)

    async def op_id(_s: Any) -> uuid.UUID:
        return uuid.uuid4()

    async def locked(*_a: Any) -> str:
        return next(status)

    monkeypatch.setattr(automation_run, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(automation_run, 'project_tx', tx)
    monkeypatch.setattr(automation_run, 'lock_photos', nothing)
    monkeypatch.setattr(automation_run, 'new_label_operation_id', op_id)
    monkeypatch.setattr(automation_run, 'save_label_operation', nothing)
    monkeypatch.setattr(automation_run, 'lock_label_operation_status', locked, raising=False)
    monkeypatch.setattr(automation_run.human, 'open_operation', nothing)
    monkeypatch.setattr(automation_run, '_claims', claims)
    monkeypatch.setattr(repo, 'candidates', candidates)
    monkeypatch.setattr(repo, 'record_runs', record)
    doc = type('Doc', (), {'id': uuid.uuid4(), 'body': {'title': 'Receipts'}, 'revision': 1})()
    n = await automation_run._run_action(
        PROJECT,
        doc,
        'ingested',
        Action('a1', 'set_favourite', None, None),
        automation_run.Eligibility((), {}),
        list(range(1, 2 * automation_run.CHUNK + 1)),
        lambda: False,
    )
    assert [len(k) for k in written] == [automation_run.CHUNK]
    assert n == automation_run.CHUNK


def _automation_routes() -> list[Any]:
    return [r for r in curation_router.routes if '/library/automations' in getattr(r, 'path', '')]


def test_the_six_routes_exist_and_the_preview_writes_nothing() -> None:
    routes = _automation_routes()
    found = {
        (method, route.path.removeprefix('/projects/{project}'))
        for route in routes
        for method in route.methods
    }
    assert found == {
        ('GET', '/library/automations'),
        ('PUT', '/library/automations/{rule_id}'),
        ('DELETE', '/library/automations/{rule_id}'),
        ('POST', '/library/automations/{rule_id}/preview'),
        ('GET', '/library/automations/{rule_id}/runs'),
        ('POST', '/library/automations/{rule_id}/run'),
    }
    run = next(r for r in routes if r.path.endswith('/run'))
    assert run.status_code == 202
    preview = next(r for r in routes if r.path.endswith('/preview'))
    assert preview.openapi_extra == {'x-op-read-only': True}


def test_a_request_with_an_unknown_action_or_trigger_is_refused_by_the_wire() -> None:
    from pydantic import ValidationError

    body = {
        'title': 'x',
        'enabled': True,
        'trigger': {'kind': 'ingested'},
        'filter': {'match': 'all', 'rules': [{'field': 'archived', 'op': 'is', 'value': False}]},
        'actions': [{'kind': 'archive'}],
    }
    assert Automation.model_validate(body).actions[0].kind == 'archive'
    with pytest.raises(ValidationError):
        Automation.model_validate({**body, 'actions': [{'kind': 'webhook'}]})
    with pytest.raises(ValidationError):
        Automation.model_validate({**body, 'trigger': {'kind': 'on_a_whim'}})
    with pytest.raises(ValidationError):
        Automation.model_validate({**body, 'actions': []})


# --- run now (audit F7) --------------------------------------------------------------------------


class _Started:
    def __init__(self) -> None:
        self.job = type('Job', (), {'id': uuid.UUID(int=42)})()


def _run_now(
    monkeypatch: pytest.MonkeyPatch, doc: Any, start: Callable[..., Any]
) -> list[dict[str, Any]]:
    """Wire ``automations.start_run`` to a stored rule ``doc`` (``None``: none) and a job start ``start``;
    the starts it asked for."""
    from contextlib import asynccontextmanager

    from src.services.library import automations

    asked: list[dict[str, Any]] = []

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield None

    async def previous(*_a: Any) -> tuple[Any, dict[str, Any]]:
        return doc, {}

    async def started(_s: Any, kind: str, project: uuid.UUID, **kw: Any) -> Any:
        asked.append({'kind': kind, 'project': project, **kw})
        return await start()

    monkeypatch.setattr(automations, 'project_tx', tx)
    monkeypatch.setattr(automations, '_previous', previous)
    monkeypatch.setattr(automations, 'start_job', started, raising=False)
    return asked


def _doc(enabled: bool = True) -> Any:
    return type(
        'Doc', (), {'id': uuid.UUID(int=7), 'body': {'title': 'Receipts', 'enabled': enabled}}
    )()


@pytest.mark.asyncio
async def test_run_now_starts_the_rule_through_the_one_run_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library import automations

    async def ok() -> _Started:
        return _Started()

    asked = _run_now(monkeypatch, _doc(), ok)
    ref = await automations.start_run(None, PROJECT, str(uuid.UUID(int=7)))  # type: ignore[arg-type]
    assert asked == [
        {
            'kind': 'library_automation',
            'project': PROJECT,
            'params': {'rule_id': str(uuid.UUID(int=7))},
            'requested_by': 'api',
        }
    ]
    assert (ref.kind, ref.id) == ('library_automation', str(uuid.UUID(int=42)))
    assert ref.kind_label
    assert ref.label


@pytest.mark.asyncio
async def test_run_now_answers_a_run_in_flight_with_the_served_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.domain import automation_words as words
    from src.services.jobs.service import rejection
    from src.services.library import automations

    async def busy() -> Any:
        raise rejection(
            409, 'job_busy', 'another library_automation job is already active', active_job_id='j1'
        )

    _run_now(monkeypatch, _doc(), busy)
    with pytest.raises(RequestRejectedError) as refused:
        await automations.start_run(None, PROJECT, str(uuid.UUID(int=7)))  # type: ignore[arg-type]
    assert refused.value.status_code == 409
    assert refused.value.detail == {
        'error': 'job_busy', 'message': words.RUN_BUSY, 'active_job_id': 'j1'
    }  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize(('doc', 'status'), [(None, 404), (_doc(enabled=False), 422)])
async def test_run_now_refuses_an_unknown_rule_and_a_rule_that_is_off(
    monkeypatch: pytest.MonkeyPatch, doc: Any, status: int
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.library import automations

    async def never() -> Any:
        raise AssertionError('no job is started')

    _run_now(monkeypatch, doc, never)
    with pytest.raises(RequestRejectedError) as refused:
        await automations.start_run(None, PROJECT, str(uuid.UUID(int=7)))  # type: ignore[arg-type]
    assert refused.value.status_code == status
    with pytest.raises(RequestRejectedError) as garbage:
        await automations.start_run(None, PROJECT, 'not-a-rule')  # type: ignore[arg-type]
    assert garbage.value.status_code == 404


@pytest.mark.asyncio
async def test_a_run_started_for_one_rule_runs_that_rule_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield None

    docs = [
        type('Doc', (), {'id': uuid.UUID(int=i), 'body': {'enabled': True}})() for i in (1, 2, 3)
    ]

    async def listed(*_a: Any, **_k: Any) -> list[Any]:
        return docs

    ran: list[uuid.UUID] = []

    async def run_rule(_p: Any, doc: Any, _c: Any) -> automation_run.RuleSummary:
        ran.append(doc.id)
        return automation_run.RuleSummary(str(doc.id))

    monkeypatch.setattr(automation_run, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(automation_run, 'project_tx', tx)
    monkeypatch.setattr(automation_run.config_repo, 'list_configs', listed)
    monkeypatch.setattr(automation_run, '_run_rule', run_rule)
    await automation_run.run_project(PROJECT, lambda: False, only=uuid.UUID(int=2))
    assert ran == [uuid.UUID(int=2)]
    await automation_run.run_project(PROJECT, lambda: False)
    assert ran == [uuid.UUID(int=i) for i in (2, 1, 2, 3)]


# --- the rules acting (database tier) ------------------------------------------------------------

db = pytest.mark.db


@pytest.fixture(scope='module')
def pg(pg_events: Any) -> Any:
    """A run walks photos and claims only below the oldest transaction running in the CLUSTER
    (``pg_snapshot_xmin``), so on the shared server another xdist worker's open transaction would hold the
    rules back: these tests get a server of their own (``-m events_server -p no:xdist``,
    ``tests/fixtures/postgres_events.py``)."""
    return pg_events


FILTER = {'match': 'all', 'rules': [{'field': 'archived', 'op': 'is', 'value': False}]}


def _rule(trigger: str, *actions: dict[str, Any], enabled: bool = True) -> Automation:
    return Automation.model_validate(
        {
            'title': 'Receipts',
            'enabled': enabled,
            'trigger': {'kind': trigger},
            'filter': FILTER,
            'actions': list(actions),
        }
    )


async def _save(project: uuid.UUID, body: Automation, rule_id: str | None = None) -> Automation:
    from src.db.session import async_session_factory
    from src.services.library import automations

    async with async_session_factory()() as session:
        return await automations.put_automation(
            session, project, rule_id or str(uuid.uuid4()), body
        )


async def _run(project: uuid.UUID) -> list[automation_run.RuleSummary]:
    return await automation_run.run_project(project, lambda: False)


def _count(world: Any, sql: str, *args: Any) -> int:
    import psycopg

    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        row = conn.execute(sql, args).fetchone()
    assert row is not None
    return int(row[0])


@pytest.fixture
def lib(pg: Any, bound_async_engine: Any) -> Any:
    from _library_organise_seed import organise_world

    return organise_world(pg, 'rules', 1_050)


@db
@pytest.mark.parametrize(
    ('action', 'sql'),
    [
        (
            {'kind': 'set_favourite'},
            'SELECT count(*) FROM photo_state WHERE favourite AND project_id = %s',
        ),
        (
            {'kind': 'archive'},
            'SELECT count(*) FROM photo_state WHERE archived AND project_id = %s',
        ),
    ],
)
def test_a_mark_acts_once_on_a_thousand_photos_and_a_second_run_reads_none(
    lib: Any, action: dict[str, Any], sql: str
) -> None:
    saved = asyncio.run(_save(lib.project, _rule('ingested', action)))
    first = asyncio.run(_run(lib.project))
    assert [r.acted for r in first] == [1_050]
    assert _count(lib, sql, lib.project) == 1_050
    assert (
        _count(
            lib,
            'SELECT count(*) FROM automation_runs WHERE rule_id = %s',
            uuid.UUID(saved.rule_id or ''),
        )
        == 1_050
    )
    ops = _count(
        lib,
        "SELECT count(*) FROM label_operations WHERE kind = 'automation_run' AND project_id = %s",
        lib.project,
    )
    assert ops == 1  # one operation for the action, two chunks of it
    again = asyncio.run(_run(lib.project))
    assert [(r.acted, r.read) for r in again] == [(0, 0)]
    assert (
        _count(
            lib,
            "SELECT count(*) FROM label_operations WHERE kind = 'automation_run' AND project_id = %s",
            lib.project,
        )
        == 1
    )


def _album(project: uuid.UUID, title: str) -> str:
    from src.schemas.curation.library_organise import AlbumCreate
    from src.services.library import albums

    return asyncio.run(
        albums.create_album(project, AlbumCreate(title=title, sort='position'))
    ).album_id


def _in_album(lib: Any, album_id: str, key: int) -> bool:
    return (
        _count(
            lib,
            'SELECT count(*) FROM membership_state m JOIN entities e ON e.entity_key = m.entity_key '
            "WHERE m.subject_key = %s AND m.subject_kind = 'photo' AND e.entity_id = %s",
            key,
            uuid.UUID(album_id),
        )
        == 1
    )


def _selection(lib: Any, *indexes: int) -> Any:
    from src.schemas.curation.library_organise import LibrarySelection, TrashRequest

    return TrashRequest(selection=LibrarySelection(image_ids=lib.image_ids(*indexes)))


def _small(pg: Any, slug: str, n: int = 12) -> Any:
    from _library_organise_seed import organise_world

    return organise_world(pg, slug, n)


@pytest.fixture
def small(pg: Any, bound_async_engine: Any) -> Any:
    return _small(pg, 'rules-small')


def _add(album: str, **extra: Any) -> dict[str, Any]:
    return {'kind': 'add_to_album', 'album_id': album, **extra}


@db
def test_two_album_actions_of_one_rule_each_act_once(small: Any) -> None:
    one, two = _album(small.project, 'One'), _album(small.project, 'Two')
    saved = asyncio.run(_save(small.project, _rule('ingested', _add(one), _add(two))))
    assert len({a.action_id for a in saved.actions}) == 2
    assert [r.acted for r in asyncio.run(_run(small.project))] == [2 * len(small.keys)]
    assert all(_in_album(small, one, k) and _in_album(small, two, k) for k in small.keys)
    assert [r.acted for r in asyncio.run(_run(small.project))] == [0]


@db
def test_a_keyword_action_tags_each_photo_once(small: Any) -> None:
    saved = asyncio.run(
        _save(small.project, _rule('ingested', {'kind': 'add_keyword', 'keyword': 'Paperwork'}))
    )
    assert [r.acted for r in asyncio.run(_run(small.project))] == [len(small.keys)]
    assert _count(
        small,
        'SELECT count(*) FROM membership_state m JOIN entity_state s ON s.entity_key = m.entity_key '
        "WHERE s.name = 'Paperwork' AND m.project_id = %s",
        small.project,
    ) == len(small.keys)
    assert [r.acted for r in asyncio.run(_run(small.project))] == [0]
    assert saved.actions[0].action_id


@db
def test_a_photo_a_person_took_out_of_the_album_is_not_put_back(small: Any) -> None:
    from src.services.library import album_members

    album = _album(small.project, 'Trip')
    asyncio.run(_save(small.project, _rule('ingested', _add(album))))
    asyncio.run(_run(small.project))
    asyncio.run(album_members.change_members(small.project, album, 'remove', _selection(small, 3)))
    asyncio.run(_run(small.project))
    assert not _in_album(small, album, small.keys[3])
    assert _in_album(small, album, small.keys[4])


@db
def test_a_photo_taken_out_before_the_rule_existed_is_left_out(small: Any) -> None:
    from src.services.library import album_members

    album = _album(small.project, 'Trip')
    for mode in ('add', 'remove'):
        asyncio.run(album_members.change_members(small.project, album, mode, _selection(small, 2)))
    asyncio.run(_save(small.project, _rule('ingested', _add(album))))
    asyncio.run(_run(small.project))
    assert not _in_album(small, album, small.keys[2])
    assert _in_album(small, album, small.keys[0])


@db
def test_a_photo_a_person_decided_the_mark_of_is_left_alone(small: Any) -> None:
    from src.schemas.curation.library_organise import AnnotationSet
    from src.services.library.annotations import annotate_act, run_photo_act

    for value in (True, False):  # hearted, then un-hearted: the person's last word is no
        asyncio.run(
            run_photo_act(
                small.project,
                annotate_act(AnnotationSet(favourite=value)),
                _selection(small, 0).selection,
                dry=False,
            )
        )
    asyncio.run(_save(small.project, _rule('ingested', {'kind': 'set_favourite'})))
    asyncio.run(_run(small.project))
    assert small.state(small.keys[0])[0] is False
    assert small.state(small.keys[1])[0] is True


@db
def test_a_trashed_photo_is_never_acted_on(small: Any) -> None:
    from src.services.library.annotations import run_photo_act, trash_act

    asyncio.run(
        run_photo_act(small.project, trash_act(), _selection(small, 5).selection, dry=False)
    )
    asyncio.run(_save(small.project, _rule('ingested', {'kind': 'set_favourite'})))
    asyncio.run(_run(small.project))
    assert small.state(small.keys[5])[0] is False
    assert small.state(small.keys[5])[4] is True
    assert small.state(small.keys[6])[0] is True


@db
def test_a_photo_of_the_frozen_holdout_is_never_acted_on(small: Any) -> None:
    import psycopg

    with psycopg.connect(small.conninfo, autocommit=True) as conn:
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, gen_random_uuid())',
            (small.project, small.keys[7]),
        )
        conn.execute(
            'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
            'geometry_source, geometry_revision, region_revision, holdout, created_at, updated_at) '
            "SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, '{0,0,1,1}', 1, 1, 'detector', "
            '0, 0, true, now(), now() FROM items i WHERE i.photo_key = %s',
            (small.keys[7],),
        )
    asyncio.run(_save(small.project, _rule('ingested', {'kind': 'archive'})))
    asyncio.run(_run(small.project))
    assert small.state(small.keys[7])[3] is False
    assert small.state(small.keys[8])[3] is True


@db
def test_a_photo_of_another_library_is_never_acted_on(pg: Any, small: Any) -> None:
    other = _small(pg, 'rules-other')
    asyncio.run(_save(small.project, _rule('ingested', {'kind': 'set_favourite'})))
    asyncio.run(_run(small.project))
    assert small.state(small.keys[0])[0] is True
    assert all(other.state(k)[0] is False for k in other.keys)
    assert (
        _count(other, 'SELECT count(*) FROM automation_runs WHERE project_id = %s', other.project)
        == 0
    )


@db
def test_a_photo_a_rule_that_excludes_it_from_created_outputs_is_never_acted_on(world: Any) -> None:
    """The exclusion world: Ana's rule at the ``block`` level keeps her photos out of anything the library makes."""
    import psycopg
    from _exclusion_worlds import create_person_rule

    asyncio.run(create_person_rule(world, 'block'))
    project = world['project']
    asyncio.run(_save(project, _rule('ingested', {'kind': 'set_favourite'})))
    asyncio.run(_run(project))
    with psycopg.connect(world['pg'].conninfo('super'), autocommit=True) as conn:
        favourite: dict[int, bool] = dict(
            conn.execute(
                'SELECT photo_key, favourite FROM photo_state WHERE project_id = %s', (project,)
            ).fetchall()
        )
    assert favourite[world['keys'][0]] is False  # Ana's assigned face
    assert any(favourite.values())  # the rule did act on photos the rules leave in


@db
def test_the_undo_of_a_run_withdraws_its_claims_and_the_rule_does_not_act_again(small: Any) -> None:
    from src.services.library import operations

    album = _album(small.project, 'Trip')
    asyncio.run(_save(small.project, _rule('ingested', _add(album))))
    asyncio.run(_run(small.project))
    op = _count_text(
        small,
        "SELECT id::text FROM label_operations WHERE kind = 'automation_run' AND project_id = %s",
        small.project,
    )
    undone = asyncio.run(operations.undo_operation(small.project, op))
    assert undone.n_media == len(small.keys)
    assert not any(_in_album(small, album, k) for k in small.keys)
    assert _count(
        small, 'SELECT count(*) FROM automation_runs WHERE project_id = %s', small.project
    ) == len(small.keys)
    assert [r.acted for r in asyncio.run(_run(small.project))] == [0]
    assert not any(_in_album(small, album, k) for k in small.keys)


def _count_text(world: Any, sql: str, *args: Any) -> str:
    import psycopg

    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        row = conn.execute(sql, args).fetchone()
    assert row is not None
    return str(row[0])


async def _ingest_text(
    project: uuid.UUID, keys: Sequence[int], *, failed: Sequence[int] = ()
) -> None:
    """The ``text_reader`` rows the library ingest writes for ``keys`` (``library_rows`` and ``record_ledger``,
    the producer's own path): text read, or the ``ocr`` branch failed for the keys in ``failed``."""
    from src.db.repos.analysers import record_ledger
    from src.db.session import async_session_factory, project_tx
    from src.services.curation import ingest_library as il

    names = ('texts', 'boxes_normalized', 'boxes', 'det_scores', 'rec_scores')
    empty: dict[str, Any] = {name: [] for name in names}

    def answer(key: int) -> Any:
        if key in failed:
            return il.LibraryAnswer(None, None, 'skipped', None, None, 'model_error')
        return il.LibraryAnswer(None, empty, 'skipped', None)

    async with async_session_factory()() as session, project_tx(session, project):
        reader = await il.photo_text_analyser(session, il.ocr_spec())
        photos = [il.LibraryPhoto(k, uuid.uuid4().hex, 64, 48, answer(k)) for k in keys]
        rows = il.library_rows(photos, il.LibraryAnalysers(reader, reader, reader, None))
        await record_ledger(session, project, [e for e in rows.ledger if e.kind == 'text_reader'])


@db
def test_the_text_trigger_fires_only_after_the_text_is_read(small: Any) -> None:
    """Audit B1: the photos whose text the ingest has not read yet (no ``text_reader`` row) hold the window; a
    photo whose reading failed is passed and never acted on."""
    asyncio.run(_ingest_text(small.project, small.keys[:6], failed=[small.keys[3]]))
    asyncio.run(_save(small.project, _rule('text_read', {'kind': 'set_favourite'})))
    first = asyncio.run(_run(small.project))
    assert [r.acted for r in first] == [5]  # the photos read before the first one still unread
    assert small.state(small.keys[3])[0] is False
    assert small.state(small.keys[6])[0] is False
    asyncio.run(_ingest_text(small.project, small.keys[6:]))
    assert [r.acted for r in asyncio.run(_run(small.project))] == [len(small.keys) - 6]
    assert small.state(small.keys[3])[0] is False


@db
def test_photos_stored_after_a_transaction_still_running_wait_until_it_ends(small: Any) -> None:
    """Audit B2: a transaction that began before three photos were stored is still open (an ingest group that
    took its keys earlier and is still writing). The run acts on the photos stored before it and leaves the three
    for later; when it ends, the next run acts on them. The walk by key acted on all and moved past whatever the
    open transaction would commit."""
    import psycopg
    from _library_gf_seed import library_photos

    asyncio.run(_save(small.project, _rule('ingested', {'kind': 'set_favourite'})))
    with psycopg.connect(small.conninfo) as early:
        early.execute('SELECT pg_current_xact_id()')  # takes a transaction id and keeps it open
        late = asyncio.run(library_photos(small.project, 3))
        assert [r.acted for r in asyncio.run(_run(small.project))] == [len(small.keys)]
        assert not any(small.state(k)[0] for k in late)
        early.rollback()
    assert [r.acted for r in asyncio.run(_run(small.project))] == [3]
    assert all(small.state(k)[0] for k in late)


@db
def test_a_cursor_restored_ahead_of_the_clusters_counter_restarts_and_acts_once(small: Any) -> None:
    """A restore into a new cluster: the saved cursor is ahead of the counter, so the photos stored after it get
    lower xids. The rule restarts its window, acts on the new photos and acts on none of the old ones again."""
    from _library_gf_seed import library_photos

    asyncio.run(_save(small.project, _rule('ingested', {'kind': 'set_favourite'})))
    assert [r.acted for r in asyncio.run(_run(small.project))] == [len(small.keys)]
    import psycopg

    with psycopg.connect(small.conninfo, autocommit=True) as conn:
        conn.execute(
            'UPDATE automation_cursors SET after_xid = '
            '((pg_snapshot_xmax(pg_current_snapshot())::text::bigint + 1000000)::text)::xid8 '
            'WHERE project_id = %s',
            (small.project,),
        )
    late = asyncio.run(library_photos(small.project, 3))
    assert [r.acted for r in asyncio.run(_run(small.project))] == [3]
    assert all(small.state(k)[0] for k in late)


@db
def test_a_rule_saved_again_acts_only_on_what_it_has_not_acted_on(small: Any) -> None:
    album = _album(small.project, 'Trip')
    other = _album(small.project, 'Other')
    saved = asyncio.run(_save(small.project, _rule('ingested', _add(album))))
    asyncio.run(_run(small.project))
    again = _rule('ingested', _add(album, action_id=saved.actions[0].action_id), _add(other))
    renewed = asyncio.run(_save(small.project, again, saved.rule_id))
    assert renewed.revision == 2
    assert renewed.actions[0].action_id == saved.actions[0].action_id
    done = asyncio.run(_run(small.project))
    assert [r.acted for r in done] == [len(small.keys)]  # the new album only
    assert all(_in_album(small, other, k) for k in small.keys)


@db
def test_the_preview_counts_what_the_run_then_does(small: Any) -> None:
    from src.db.session import async_session_factory
    from src.services.library import automations

    body = _rule('ingested', {'kind': 'archive'})

    async def preview() -> Any:
        async with async_session_factory()() as session:
            return await automations.preview(session, small.project, str(uuid.uuid4()), body)

    before = asyncio.run(preview())
    assert (before.n_photos, before.n_photos_capped, before.n_photos_unknown) == (
        len(small.keys),
        False,
        False,
    )
    asyncio.run(_save(small.project, body))
    assert [r.acted for r in asyncio.run(_run(small.project))] == [before.n_photos]


@db
def test_the_documents_list_save_delete_and_the_runs_of_a_rule(small: Any) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.db.session import async_session_factory
    from src.services.library import automations

    album = _album(small.project, 'Trip')
    saved = asyncio.run(_save(small.project, _rule('ingested', _add(album))))

    async def go() -> Any:
        async with async_session_factory()() as session:
            listed = await automations.list_automations(
                session, small.project, cursor=None, limit=50
            )
            runs = await automations.list_runs(
                session, small.project, saved.rule_id or '', cursor=None, limit=50
            )
            await automations.delete_automation(session, small.project, saved.rule_id or '')
            gone = await automations.list_automations(session, small.project, cursor=None, limit=50)
        return listed, runs, gone

    asyncio.run(_run(small.project))
    listed, runs, gone = asyncio.run(go())
    assert [a.rule_id for a in listed.automations] == [saved.rule_id]
    assert next(t.kind for t in listed.triggers) == 'ingested'
    assert listed.max_actions == 10
    assert runs.total == 1
    assert runs.runs[0].n_photos == len(small.keys)
    assert runs.runs[0].undone is False
    assert gone.automations == []
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(_save(small.project, _rule('ingested', _add(uuid.uuid4().hex))))
    assert refused.value.status_code == 422  # an album the library does not hold


@db
def test_an_undo_between_chunks_stops_the_run_and_undoes_every_chunk_it_wrote(
    small: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit F1: the person undoes the run after its first chunk (4 photos here, so the undo runs inline); the second chunk is never written,
    the first is withdrawn, the run is served as undone, and a second undo changes nothing."""
    from src.services.library import operations

    monkeypatch.setattr(automation_run, 'CHUNK', 4)
    original = automation_run._act_on_slice
    undone: list[Any] = []

    async def then_undo(*args: Any) -> Any:
        target = await original(*args)
        run = args[-1]
        if run.op_id is not None and not undone:
            undone.append(await operations.undo_operation(small.project, str(run.op_id)))
        return target

    monkeypatch.setattr(automation_run, '_act_on_slice', then_undo)
    saved = asyncio.run(_save(small.project, _rule('ingested', {'kind': 'set_favourite'})))
    [summary] = asyncio.run(_run(small.project))
    assert summary.acted == 4
    assert undone[0].n_media == 4
    assert 'writes nothing more' in (undone[0].sentence or '')
    sql = 'SELECT count(*) FROM photo_state WHERE favourite AND project_id = %s'
    assert _count(small, sql, small.project) == 0
    op = _count_text(
        small,
        "SELECT id::text FROM label_operations WHERE kind = 'automation_run' AND project_id = %s "
        "AND status = 'undone' AND created_by = %s",
        small.project,
        f'rule:{saved.rule_id}',
    )
    again = asyncio.run(operations.undo_operation(small.project, op))
    assert again.n_media == 0
    monkeypatch.setattr(automation_run, '_act_on_slice', original)
    assert [r.acted for r in asyncio.run(_run(small.project))] == [0]
    assert _count(small, sql, small.project) == 0
