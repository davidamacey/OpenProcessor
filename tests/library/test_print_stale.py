"""When a print output is stale or superseded, and the sweep that deletes its file.

The rule (``prints/stale.py``) is the one the output file route answers ``410 print_output_stale`` by: a
photo the person chose is held to ``Eligibility.where_added`` (never the machine rule), and an erased photo's
cascaded member row leaves the document with fewer members than it was made of. The database calls are faked
here (``tests/db/test_prints_plans.py`` reads their plans).
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.project_context import current_project
from src.db.repos import library_memory_reads, print_documents, print_outputs
from src.services.library.memories.eligibility import Eligibility
from src.services.library.prints import stale, sweep


if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = (
    pytest.mark.unbound
)  # a worker has no request: the handler must bind the project itself

PROJECT = uuid.uuid4()
ELIGIBILITY = Eligibility(('s.the_machine_rule',), {'p': 1}, where_added=('s.the_shorter_rule',))
"""The memories engine's eligibility; the shorter ``where_added`` is the rule of a photo a person chose."""


def _output(key: int, print_key: int) -> print_documents.OutputFile:
    return print_documents.OutputFile(
        key, print_key, 1, f'store/projects/1/derived/exports/prints/{key}.pdf'
    )


class World:
    """Stands for the database: documents with their members and outputs, and the photos the rules allow."""

    def __init__(self) -> None:
        self.outputs: list[print_documents.OutputFile] = []
        self.n_photos: dict[int, int] = {}
        self.newest_done: dict[int, int | None] = {}
        self.members: dict[int, list[int]] = {}
        self.eligible: set[int] = set()
        self.member_reads: list[list[int]] = []
        self.eligible_reads: list[list[int]] = []
        self.rules_read: list[tuple[Sequence[str], Any]] = []
        self.swept: list[list[int]] = []
        self.deleted: list[str] = []
        self.checkpoints: list[dict[str, Any]] = []
        self.cancel_after_pages: int | None = None
        self.pages = 0

    async def output_files_page(
        self, _session: Any, _project: uuid.UUID, after: int, limit: int
    ) -> list[print_documents.OutputFile]:
        self.pages += 1
        return [o for o in self.outputs if o.output_key > after][:limit]

    async def sweep_facts(
        self, _session: Any, _project: uuid.UUID, keys: Sequence[int]
    ) -> dict[int, print_outputs.SweepFacts]:
        return {
            k: print_outputs.SweepFacts(self.n_photos[k], self.newest_done.get(k))
            for k in keys
            if k in self.n_photos
        }

    async def members_of(
        self, _session: Any, _project: uuid.UUID, keys: Sequence[int]
    ) -> dict[int, set[int]]:
        self.member_reads.append(list(keys))
        return {k: set(self.members[k]) for k in keys if k in self.members}

    async def eligible_among(
        self,
        _session: Any,
        _project: uuid.UUID,
        keys: Sequence[int],
        where: Sequence[str],
        params: Any,
    ) -> set[int]:
        self.rules_read.append((where, params))
        self.eligible_reads.append(list(keys))
        return set(keys) & self.eligible

    async def mark_outputs_swept(self, _session: Any, keys: Sequence[int]) -> list[int]:
        self.swept.append(list(keys))
        return list(keys)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    state = World()
    monkeypatch.setattr(print_documents, 'output_files_page', state.output_files_page)
    monkeypatch.setattr(print_documents, 'members_of', state.members_of)
    monkeypatch.setattr(print_documents, 'mark_outputs_swept', state.mark_outputs_swept)
    monkeypatch.setattr(print_outputs, 'sweep_facts', state.sweep_facts)
    monkeypatch.setattr(library_memory_reads, 'eligible_among', state.eligible_among)
    return state


def _held(world: World) -> list[stale.Held]:
    return [stale.Held(k, n) for k, n in world.n_photos.items()]


async def _stale(world: World) -> set[int]:
    return await stale.stale_print_keys(None, PROJECT, ELIGIBILITY, _held(world))  # type: ignore[arg-type]


# --- the rule ----------------------------------------------------------------------------------


def test_a_document_whose_photos_are_all_still_allowed_is_not_stale(world: World) -> None:
    world.n_photos = {1: 3}
    world.members = {1: [10, 11, 12]}
    world.eligible = {10, 11, 12, 13}
    assert asyncio.run(_stale(world)) == set()


def test_an_erased_photos_cascaded_row_makes_the_document_stale(world: World) -> None:
    world.n_photos = {1: 3}
    world.members = {1: [10, 12]}
    world.eligible = {10, 11, 12}
    assert asyncio.run(_stale(world)) == {1}


def test_a_person_no_longer_shown_makes_the_document_stale(world: World) -> None:
    world.n_photos = {1: 3, 2: 2}
    world.members = {1: [10, 11, 12], 2: [20, 21]}
    world.eligible = {10, 11, 12, 20}  # photo 21 now shows an excluded person
    assert asyncio.run(_stale(world)) == {2}


def test_the_rule_is_the_one_for_photos_a_person_chose_not_the_machine_rule(world: World) -> None:
    world.n_photos = {1: 1}
    world.members = {1: [10]}
    world.eligible = {10}
    asyncio.run(_stale(world))
    [(where, params)] = world.rules_read
    assert tuple(where) == ELIGIBILITY.where_added
    assert tuple(where) != ELIGIBILITY.where
    assert params == ELIGIBILITY.params


def test_a_page_is_judged_with_two_reads_not_one_per_document(world: World) -> None:
    world.n_photos = {1: 3, 2: 3, 3: 3}
    world.members = {1: [10, 11, 12], 2: [20, 21, 22], 3: [30, 31, 32]}
    world.eligible = {10, 11, 12, 20, 21, 22, 30, 31, 32}
    asyncio.run(_stale(world))
    assert world.member_reads == [[1, 2, 3]]
    assert world.eligible_reads == [[10, 11, 12, 20, 21, 22, 30, 31, 32]]


# --- the sweep ---------------------------------------------------------------------------------


class FakeStore:
    def __init__(self, state: World) -> None:
        self._state = state

    def delete_prefix(self, key: str) -> int:
        self._state.deleted.append(key)
        return 1


def _ctx(state: World, resume_from: dict[str, Any] | None = None) -> SimpleNamespace:
    @asynccontextmanager
    async def session() -> Any:
        yield None

    async def checkpoint(cursor: dict[str, Any]) -> None:
        state.checkpoints.append(cursor)

    return SimpleNamespace(
        project_id=PROJECT,
        project_slug='home',
        job_id=uuid.uuid4(),
        resume_from=resume_from,
        session=session,
        checkpoint=checkpoint,
        cancelled=lambda: (
            state.cancel_after_pages is not None and state.pages >= state.cancel_after_pages
        ),
    )


@pytest.fixture
def swept(world: World, monkeypatch: pytest.MonkeyPatch, job_registry: Any) -> World:
    @asynccontextmanager
    async def plain_session() -> Any:
        yield None

    async def eligibility(_session: Any, project: uuid.UUID) -> Eligibility:
        assert project == PROJECT
        current_project()  # the real one reads the bound project's config: ProjectNotBound if unbound
        return ELIGIBILITY

    monkeypatch.setattr(sweep, 'build_rooted_store', lambda _paths: FakeStore(world))
    monkeypatch.setattr(sweep, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(sweep, 'async_session_factory', lambda: plain_session)
    monkeypatch.setattr(sweep, 'eligibility', eligibility)
    return world


def test_the_sweep_removes_a_superseded_file_and_leaves_the_newest(swept: World) -> None:
    swept.outputs = [_output(1, 7), _output(2, 7), _output(3, 7)]
    swept.n_photos = {7: 2}
    swept.newest_done = {7: 3}
    swept.members = {7: [10, 11]}
    swept.eligible = {10, 11}
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result == {'scanned': 3, 'swept': 2}
    assert swept.deleted == [_output(1, 7).output_key_store, _output(2, 7).output_key_store]
    assert swept.swept == [[1, 2]]


def test_an_erased_photo_makes_the_sweep_remove_the_documents_newest_file_too(swept: World) -> None:
    swept.outputs = [_output(5, 8), _output(6, 9)]
    swept.n_photos = {8: 3, 9: 2}
    swept.newest_done = {8: 5, 9: 6}
    swept.members = {8: [10, 11], 9: [20, 21]}  # a photo of document 8 was erased
    swept.eligible = {10, 11, 20, 21}
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result == {'scanned': 2, 'swept': 1}
    assert swept.deleted == [_output(5, 8).output_key_store]


def test_a_person_excluded_after_the_export_makes_the_sweep_remove_the_file(swept: World) -> None:
    swept.outputs = [_output(5, 8)]
    swept.n_photos = {8: 2}
    swept.newest_done = {8: 5}
    swept.members = {8: [10, 11]}
    swept.eligible = {10}
    assert asyncio.run(sweep.run(_ctx(swept)))['swept'] == 1  # type: ignore[arg-type]


def test_a_sweep_with_nothing_stale_deletes_and_records_nothing(swept: World) -> None:
    swept.outputs = [_output(1, 7)]
    swept.n_photos = {7: 2}
    swept.newest_done = {7: 1}
    swept.members = {7: [10, 11]}
    swept.eligible = {10, 11}
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result == {'scanned': 1, 'swept': 0}
    assert swept.deleted == []
    assert swept.swept == []


def test_a_resumed_sweep_continues_after_its_checkpoint(swept: World) -> None:
    swept.outputs = [_output(1, 7), _output(2, 7), _output(3, 7)]
    swept.n_photos = {7: 1}
    swept.newest_done = {7: 3}
    swept.members = {7: [10]}
    swept.eligible = {10}
    result = asyncio.run(sweep.run(_ctx(swept, {'after': 1})))  # type: ignore[arg-type]
    assert result == {'scanned': 2, 'swept': 1}
    assert swept.deleted == [_output(2, 7).output_key_store]
    assert swept.checkpoints == [{'after': 3}]


def test_a_cancelled_sweep_stops_between_pages(swept: World) -> None:
    swept.outputs = [_output(k, 7) for k in range(1, 250)]
    swept.n_photos = {7: 1}
    swept.newest_done = {7: 249}
    swept.members = {7: [10]}
    swept.eligible = {10}
    swept.cancel_after_pages = 1
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result['scanned'] == sweep.PAGE


# --- the tick ----------------------------------------------------------------------------------


def test_the_tick_starts_the_sweep_only_where_an_output_still_has_a_file(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.periodic import library_print

    started: list[tuple[uuid.UUID | None, str, str]] = []
    with_files = uuid.uuid4()

    async def output_files_page(
        _s: Any, project: uuid.UUID, after: int, limit: int
    ) -> list[print_documents.OutputFile]:
        assert (after, limit) == (0, 1)
        return [_output(1, 1)] if project == with_files else []

    async def start(project: uuid.UUID | None, kind: str, key: str, **_: Any) -> bool:
        started.append((project, kind, key))
        return True

    @asynccontextmanager
    async def plain_session() -> Any:
        yield None

    @asynccontextmanager
    async def project_tx(_session: Any, _project: uuid.UUID) -> Any:
        yield None

    async def for_each_project(lock: int, one: Any, *, task: str) -> str:
        assert (lock, task) == (library_print.LIBRARY_PRINT_SWEEP, library_print.TASK)
        for project, kind in (
            (with_files, 'library'),
            (uuid.uuid4(), 'library'),
            (uuid.uuid4(), 'curation'),
        ):
            await one(SimpleNamespace(id=project, slug='home', record=SimpleNamespace(kind=kind)))
        return 'report'

    monkeypatch.setattr(print_documents, 'output_files_page', output_files_page)
    monkeypatch.setattr(library_print, 'async_session_factory', lambda: plain_session)
    monkeypatch.setattr(library_print, 'project_tx', project_tx)
    monkeypatch.setattr(library_print, 'start_job_or_busy', start)
    monkeypatch.setattr(library_print, 'for_each_project', for_each_project)
    assert asyncio.run(library_print.tick(now=1_200.0)) == 'report'  # type: ignore[comparison-overlap]
    assert started == [(with_files, 'library_print_sweep', 'library_print_sweep:home:2')]
