"""When a render is stale, and the sweep that records it and deletes its file.

The rule (``render/stale.py``) is the one the render file route answers ``410 render_stale`` by: a rule
added after the render, a trashed or hidden photo, or an erased photo whose member row cascaded away.
The database calls are faked here (``tests/db/test_library_advanced_plans.py`` reads their plans).
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.project_context import current_project
from src.db.repos import renders
from src.services.library.memories.eligibility import Eligibility
from src.services.library.render import stale, sweep


if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = (
    pytest.mark.unbound
)  # a worker has no request: the handler must bind the project itself

PROJECT = uuid.uuid4()
ELIGIBILITY = Eligibility(('s.stands_for_the_rules',))
"""The memories engine's eligibility as the callers read it; the world's fake judges the keys."""


def _file(key: int, n_photos: int = 3) -> renders.RenderFile:
    return renders.RenderFile(key, n_photos, f'projects/home/library/renders/{key}.mp4')


class World:
    """Stands for the database: the renders with a file, their members, the photos the rules allow."""

    def __init__(self) -> None:
        self.files: list[renders.RenderFile] = []
        self.members: dict[int, list[int]] = {}
        self.eligible: set[int] = set()
        self.member_reads: list[list[int]] = []
        self.eligible_reads: list[list[int]] = []
        self.swept: list[list[int]] = []
        self.deleted: list[str] = []
        self.checkpoints: list[dict[str, Any]] = []
        self.cancel_after_pages: int | None = None
        self.pages = 0

    async def files_page(
        self, _session: Any, _project: uuid.UUID, after: int, limit: int
    ) -> list[renders.RenderFile]:
        self.pages += 1
        return [f for f in self.files if f.render_key > after][:limit]

    async def member_keys(self, _session: Any, keys: Sequence[int]) -> dict[int, list[int]]:
        self.member_reads.append(list(keys))
        return {k: self.members[k] for k in keys if k in self.members}

    async def eligible_render_members(
        self,
        _session: Any,
        _project: uuid.UUID,
        render_keys: Sequence[int],
        where: Sequence[str],
        _params: Any,
    ) -> dict[int, set[int]]:
        assert where == ELIGIBILITY.member_where  # read as the memory's members, not as bare photos
        self.eligible_reads.append(list(render_keys))
        return {k: set(self.members[k]) & self.eligible for k in render_keys if k in self.members}

    async def mark_swept(self, _session: Any, keys: Sequence[int]) -> list[int]:
        self.swept.append(list(keys))
        return list(keys)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    state = World()
    monkeypatch.setattr(renders, 'files_page', state.files_page)
    monkeypatch.setattr(renders, 'member_keys', state.member_keys)
    monkeypatch.setattr(renders, 'mark_swept', state.mark_swept)
    monkeypatch.setattr(
        stale.library_memory_reads, 'eligible_render_members', state.eligible_render_members
    )
    return state


# --- the rule ----------------------------------------------------------------------------------


def test_a_render_whose_photos_are_all_still_allowed_is_not_stale() -> None:
    assert stale.is_stale(3, [1, 2, 3], {1, 2, 3, 4}) is False


def test_a_rule_added_after_the_render_makes_it_stale() -> None:
    assert stale.is_stale(3, [1, 2, 3], {1, 3}) is True


def test_an_erased_photos_cascaded_row_makes_it_stale() -> None:
    assert stale.is_stale(3, [1, 3], {1, 2, 3}) is True


def test_a_render_with_no_member_left_is_stale() -> None:
    assert stale.is_stale(2, [], set()) is True


def test_a_page_is_judged_with_two_reads_not_one_per_render(world: World) -> None:
    world.files = [_file(1), _file(2), _file(3)]
    world.members = {1: [10, 11, 12], 2: [10, 11, 12], 3: [10, 11]}
    world.eligible = {10, 11, 12}
    found = asyncio.run(stale.stale_render_keys(None, PROJECT, ELIGIBILITY, world.files))  # type: ignore[arg-type]
    assert found == {3}
    assert world.member_reads == [[1, 2, 3]]
    assert world.eligible_reads == [[1, 2, 3]]


def test_a_rule_added_after_a_render_is_found_through_the_members(world: World) -> None:
    world.files = [_file(1), _file(2)]
    world.members = {1: [10, 11, 12], 2: [20, 21, 22]}
    world.eligible = {10, 11, 12, 20, 22}  # the new rule keeps photo 21 out
    found = asyncio.run(stale.stale_render_keys(None, PROJECT, ELIGIBILITY, world.files))  # type: ignore[arg-type]
    assert found == {2}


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
        current_project()  # the real one reads the bound project's config: ProjectNotBoundError if unbound
        return ELIGIBILITY

    monkeypatch.setattr(sweep, 'build_rooted_store', lambda _paths: FakeStore(world))
    monkeypatch.setattr(sweep, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(sweep, 'async_session_factory', lambda: plain_session)
    monkeypatch.setattr(sweep, 'eligibility', eligibility)
    return world


def test_the_sweep_deletes_the_file_of_a_stale_render_and_records_it(swept: World) -> None:
    swept.files = [_file(1), _file(2), _file(3)]
    swept.members = {1: [10, 11, 12], 2: [10, 11], 3: [10, 11, 12]}
    swept.eligible = {10, 11, 12}
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result == {'scanned': 3, 'swept': 1}
    assert swept.deleted == ['projects/home/library/renders/2.mp4']
    assert swept.swept == [[2]]


def test_a_sweep_with_nothing_stale_deletes_and_records_nothing(swept: World) -> None:
    swept.files = [_file(1)]
    swept.members = {1: [10, 11, 12]}
    swept.eligible = {10, 11, 12}
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result == {'scanned': 1, 'swept': 0}
    assert swept.deleted == []
    assert swept.swept == []


def test_the_sweep_walks_pages_by_key_and_keeps_its_cursor(
    swept: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep, 'PAGE', 2)
    swept.files = [_file(k) for k in (1, 2, 3, 4, 5)]
    swept.members = {k: [10, 11, 12] for k in (1, 2, 3, 4, 5)}
    swept.eligible = {10, 11, 12}
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result['scanned'] == 5
    assert swept.checkpoints == [{'after': 2}, {'after': 4}, {'after': 5}]


def test_a_resumed_sweep_starts_after_its_checkpoint(swept: World) -> None:
    swept.files = [_file(1), _file(2), _file(3)]
    swept.members = {}
    swept.eligible = set()
    result = asyncio.run(sweep.run(_ctx(swept, {'after': 2})))  # type: ignore[arg-type]
    assert result == {'scanned': 1, 'swept': 1}
    assert swept.deleted == ['projects/home/library/renders/3.mp4']


def test_a_cancelled_sweep_stops_between_pages(
    swept: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep, 'PAGE', 1)
    swept.files = [_file(1), _file(2), _file(3)]
    swept.members = {}
    swept.cancel_after_pages = 1
    result = asyncio.run(sweep.run(_ctx(swept)))  # type: ignore[arg-type]
    assert result['scanned'] == 1
