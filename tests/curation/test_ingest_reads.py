"""The ingest read queries on the record: the services pass the project's key to one repository
query each; the statements are checked offline (their plans are tests/db/test_ingest_reads_plans.py)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.db.repos import items as items_repo, photos as photos_repo
from src.services.curation import ingest_reads, region_drain
from src.services.curation.ingest_reads import ingest_summary, known_image_paths
from src.services.curation.region_drain import pending_region_counts


PROJECT = uuid.UUID('01a1f653-62b8-76b4-966a-c935b412020a')


@pytest.fixture(autouse=True)
def _bound_project(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def project_tx(_session: Any, project: Any) -> Any:
        assert project == PROJECT
        yield

    for module in (ingest_reads, region_drain):
        monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)
        monkeypatch.setattr(module, 'project_tx', project_tx)


def _sql(statement: Any) -> str:
    return str(statement.compile(dialect=postgresql.psycopg.dialect()))


@pytest.mark.asyncio
async def test_known_paths_ask_the_repository_for_the_project_and_return_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def known(_session: Any, project: Any, identifiers: Any) -> dict[str, str]:
        asked.append((project, list(identifiers)))
        return {'client-b.jpg': 'i2'}

    async def workspace(_session: Any, _project: Any) -> bool:
        return False

    monkeypatch.setattr(photos_repo, 'known_source_identifiers', known)
    monkeypatch.setattr(ingest_reads.photo_state, 'is_library', workspace)
    assert await known_image_paths(object(), ['client-b.jpg', 'x']) == {'client-b.jpg': 'i2'}  # type: ignore[arg-type]
    assert asked == [(PROJECT, ['client-b.jpg', 'x'])]


@pytest.mark.asyncio
async def test_a_library_does_not_answer_the_id_of_a_trashed_or_hidden_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def known(_session: Any, _project: Any, _identifiers: Any) -> dict[str, str]:
        return {'a.jpg': 'i1', 'b.jpg': 'i2', 'c.jpg': 'i3'}

    async def library(_session: Any, _project: Any) -> bool:
        return True

    async def hidden(_session: Any, project: Any, level: Any, ids: Any) -> set[str]:
        assert (project, level, sorted(ids)) == (PROJECT, 'image', ['i1', 'i2', 'i3'])
        return {'i2', 'i3'}

    monkeypatch.setattr(photos_repo, 'known_source_identifiers', known)
    monkeypatch.setattr(ingest_reads.photo_state, 'is_library', library)
    monkeypatch.setattr(ingest_reads.library_hidden, 'hidden_wire_ids', hidden)
    assert await known_image_paths(object(), ['a.jpg', 'b.jpg', 'c.jpg']) == {'a.jpg': 'i1'}  # type: ignore[arg-type]


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)

    def all(self) -> list[Any]:
        return self._rows


class _Session:
    """Answers each statement with the next prepared rows and keeps the statements."""

    def __init__(self, *answers: list[Any]) -> None:
        self.answers = list(answers)
        self.statements: list[Any] = []

    async def execute(self, statement: Any) -> _Rows:
        self.statements.append(statement)
        return _Rows(self.answers.pop(0))


@pytest.mark.asyncio
async def test_known_identifiers_are_read_a_chunk_at_a_time_by_one_query_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(photos_repo, 'IDENTIFIER_CHUNK', 2)
    first, second = uuid.uuid4(), uuid.uuid4()
    session = _Session(
        [SimpleNamespace(source_identifier='a', image_id=first)],
        [SimpleNamespace(source_identifier='c', image_id=second)],
    )
    found = await photos_repo.known_source_identifiers(session, PROJECT, ['c', 'a', 'b', 'a'])  # type: ignore[arg-type]
    assert found == {'a': first.hex, 'c': second.hex}
    assert len(session.statements) == 2


def test_the_identifier_statement_is_project_scoped_and_bound() -> None:
    sql = _sql(photos_repo.known_source_identifiers_statement(PROJECT, ['a']))
    assert 'photos.project_id =' in sql
    assert 'photos.source_identifier = ANY' in sql
    assert 'OFFSET' not in sql


@pytest.mark.asyncio
async def test_summary_has_the_wire_shape_and_an_empty_one_is_zero() -> None:
    day = SimpleNamespace(day=dt.datetime(2026, 11, 18, tzinfo=dt.UTC), n=3)
    session = _Session(
        [SimpleNamespace(source='upload', n=5), SimpleNamespace(source='path', n=2)], [day]
    )
    out = await photos_repo.ingest_summary(session, PROJECT, None)  # type: ignore[arg-type]
    assert out['total'] == 7
    assert out['by_source'] == [
        {'key': 'upload', 'doc_count': 5},
        {'key': 'path', 'doc_count': 2},
    ]
    assert out['by_day'] == [
        {'key_as_string': '2026-11-18T00:00:00+00:00', 'key': 1_794_960_000_000, 'doc_count': 3}
    ]
    empty = await photos_repo.ingest_summary(_Session([], []), PROJECT, 'run-1')  # type: ignore[arg-type]
    assert empty == {'total': 0, 'by_source': [], 'by_day': []}


@pytest.mark.asyncio
async def test_summary_service_reads_the_run_tag_through_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def summary(_session: Any, project: Any, run_tag: Any) -> dict[str, Any]:
        asked.append((project, run_tag))
        return {'total': 0, 'by_source': [], 'by_day': []}

    monkeypatch.setattr(photos_repo, 'ingest_summary', summary)
    await ingest_summary(object(), 'run-1')  # type: ignore[arg-type]
    await ingest_summary(object(), None)  # type: ignore[arg-type]
    assert asked == [(PROJECT, 'run-1'), (PROJECT, None)]


def test_the_summary_statements_use_the_summary_view_or_the_run_tag_and_the_last_14_days() -> None:
    whole = _sql(photos_repo.ingest_summary_sources_statement(PROJECT, None))
    run = _sql(photos_repo.ingest_summary_sources_statement(PROJECT, 'r'))
    days = _sql(photos_repo.ingest_summary_days_statement(PROJECT, 'r'))
    assert 'FROM sum_photos_now' in whole
    assert 'FROM photos' in run
    assert 'photos.ingest_run_tag =' in run
    assert 'photos.ingest_run_tag =' in days
    assert "interval '14 days'" in days
    assert 'photos.project_id =' in days


@pytest.mark.asyncio
async def test_pending_counts_answer_the_two_statuses_and_a_failure_is_never_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def counts(_session: Any, project: Any, pending: Any, parents: Any) -> dict[str, int]:
        assert project == PROJECT
        assert list(pending) == [
            'pending_detection',
            'pending_verification',
        ]
        return {'pending_detection': 4, 'pending_verification': 2}

    monkeypatch.setattr(region_drain, 'pending_counts', counts)
    assert await pending_region_counts(object()) == (4, 2)  # type: ignore[arg-type]

    async def down(*_a: Any) -> dict[str, int]:
        raise RuntimeError('connection refused')

    monkeypatch.setattr(region_drain, 'pending_counts', down)
    with pytest.raises(RuntimeError):
        await pending_region_counts(object())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_pending_counts_pass_the_profile_scope_lowercased_and_sorted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    async def counts(_session: Any, _project: Any, _pending: Any, parents: Any) -> dict[str, int]:
        seen.append(list(parents))
        return {'pending_detection': 0, 'pending_verification': 0}

    monkeypatch.setattr(region_drain, 'pending_counts', counts)
    monkeypatch.setattr(region_drain, 'active_parent_classes', lambda: ['Truck', ' car ', ''])
    await pending_region_counts(object())  # type: ignore[arg-type]
    monkeypatch.setattr(region_drain, 'active_parent_classes', list)
    await pending_region_counts(object())  # type: ignore[arg-type]
    assert seen == [['car', 'truck'], []]


def test_the_pending_statement_is_project_scoped_and_scoped_by_class_or_proposal() -> None:
    plain = _sql(items_repo.pending_region_counts_statement(PROJECT, ['pending_detection'], []))
    scoped = _sql(
        items_repo.pending_region_counts_statement(PROJECT, ['pending_detection'], ['car'])
    )
    assert 'item_region_results.project_id =' in plain
    assert 'EXISTS' not in plain
    assert 'lower(project_classes_1.name)' in scoped
    assert 'lower(detections_1.proposal_name)' in scoped


@pytest.mark.asyncio
async def test_a_status_with_no_item_counts_zero() -> None:
    session = _Session([SimpleNamespace(status='pending_detection', n=3)])
    got = await items_repo.pending_region_counts(
        session,  # type: ignore[arg-type]
        PROJECT,
        ['pending_detection', 'pending_verification'],
        [],
    )
    assert got == {'pending_detection': 3, 'pending_verification': 0}
