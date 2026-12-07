"""Fixtures shared by tests/projects/*.

Tests here that exercise binding itself opt out of tests/conftest.py's
autouse default-project bind with ``@pytest.mark.unbound``.
"""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _clone_target_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clone check counts the target's items from its summary in the database, which the
    offline tests have none of: the target is empty unless a test says otherwise."""

    async def empty(_record: Any) -> int:
        return 0

    monkeypatch.setattr('src.services.projects.clone_validate._target_item_count', empty)


@pytest.fixture
def projects_state_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A private state dir and projects data root, with the config and registry caches reset."""
    import src.config.curation_accessors as curation_mod
    from src.services.projects.registry import set_project_registry

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path / 'projects_data'))
    curation_mod.base_curation_config.cache_clear()
    set_project_registry(None)
    yield
    curation_mod.base_curation_config.cache_clear()
    set_project_registry(None)


async def seed_default_project() -> Any:
    """``default`` is now an ordinary project record (no env-synthesis
    fallback in ``lifecycle._get_mutable_record``); tests that need to
    archive/delete/protect it must first bootstrap it exactly like
    ``src.main``'s startup lifespan does."""
    from src.services.projects.bootstrap import bootstrap_default_project

    return await bootstrap_default_project()


@pytest.fixture
def not_stale_registry(monkeypatch: pytest.MonkeyPatch) -> Any:
    """M2 made a stale registry refuse every non-GET route at bind time
    (``project_read_only``, defence for file-backed writes the guard
    never saw). The process-wide default test registry
    (``tests/conftest.py::_requests_start_unbound``) never successfully
    refreshes on purpose, so it is always ``stale`` -- fine for tests
    that only read, but any write-route test now needs one that
    actually succeeds. Opt in with this fixture."""
    from src.services.projects import registry as registry_mod
    from src.services.projects.registry import ProjectRegistry

    registry = ProjectRegistry()
    registry._by_slug = dict(registry_mod.get_project_registry().snapshot())

    async def _fresh(self: ProjectRegistry) -> None:
        return None

    monkeypatch.setattr(ProjectRegistry, 'ensure_fresh', _fresh)
    registry_mod.set_project_registry(registry)
    return registry


async def aseed_project(
    slug: str, *, status: str = 'active', vector_tables: bool = False, **columns: Any
) -> Any:
    """A project row in the test database (not its indexes), optionally with columns set raw.

    ``vector_tables``: the project is made as a real one is (its three default spaces in the create
    transaction, then their vector tables), so ingest and vector writes into it do not refuse as
    ``project_predates_record``. A ``kind`` column is the project's kind at the create too, so a
    library gets its face space."""
    from sqlalchemy import update

    from src.db.models.projects import Project
    from src.db.repos import projects as repo
    from src.services.projects.lifecycle import create_vector_tables
    from src.services.projects.records import new_project_for, record_from_row
    from src.services.projects.store import create_with_default_spaces, run_repo

    row = await run_repo(
        'seed a test project',
        create_with_default_spaces if vector_tables else repo.create_project,
        new_project_for(
            slug,
            display_name=slug.title(),
            status='active',
            kind=columns.get('kind', 'workspace'),
        ),
    )
    if vector_tables:
        await create_vector_tables(record_from_row(row))

    async def _set(session: Any) -> Any:
        values = {'status': status, **columns}
        if values['status'] == 'deleting':
            values.setdefault('pre_delete_status', 'active')
        await session.execute(update(Project).where(Project.slug == slug).values(**values))
        await repo.bump_projects_revision(session)
        return await repo.get_by_slug(session, slug)

    return (
        record_from_row(await run_repo('seed a test project', _set))
        if (status != 'active' or columns)
        else record_from_row(row)
    )


async def amutate_project(slug: str, **columns: Any) -> None:
    """Change columns of a stored project behind the repository's back, and bump the counter."""
    from sqlalchemy import update

    from src.db.models.projects import Project
    from src.db.repos import projects as repo
    from src.services.projects.store import run_repo

    values = dict(columns)
    if 'status' in values:  # the table ties a prior status to 'deleting'
        values.setdefault('pre_delete_status', 'active' if values['status'] == 'deleting' else None)

    async def _set(session: Any) -> None:
        await session.execute(update(Project).where(Project.slug == slug).values(**values))
        await repo.bump_projects_revision(session)

    await run_repo('mutate a test project', _set)


def stored_status(slug: str) -> str | None:
    """The status stored for ``slug`` in the test database, or None when there is no such row."""
    import asyncio

    from src.db.repos import projects as repo
    from src.services.projects.store import run_repo

    async def _read(session: Any) -> str | None:
        row = await repo.get_by_slug(session, slug)
        return row.status if row is not None else None

    return asyncio.run(run_repo('read a stored status', _read))


@pytest.fixture(autouse=True)
def _no_job_inventory_database(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jobs side of the busy check is a database query: tests with no database see no jobs.

    A test that marks itself ``db`` (``test_busy_from_jobs.py``) gets the real query.
    """
    if request.node.get_closest_marker('db') is not None:
        return
    from src.services.projects import busy

    monkeypatch.setattr(busy, '_active_job_rows', lambda _record: [])
