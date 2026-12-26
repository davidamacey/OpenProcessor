"""The class merge job over a real record (pending the wave run: needs PostgreSQL 18).

After a merge every ``_now`` view equals the ``GROUP BY`` of ``item_state``; a merge killed after a
chunk resumes with the items still on the source; and the statements of the merge name the indexes of
15a section 2.6 (rule 9): the chunk read
uses X2 and the counts read ``sum_items`` and ``sum_deltas`` by their primary keys, with no sequential
scan of ``item_state``. The merge appends no claim, so no claim index is read.
"""

from __future__ import annotations

import secrets
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _item_read_support import fill_item_summary
from _research_seed import make_project
from _site_plan import assert_plan, plan_of
from _storage_seed import analyser, detection, item, photo, wire
from sqlalchemy import text

from src.db.repos import classes as class_repo
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.services.classes import merge_job, registry as registry_module
from src.services.classes.registry import ClassRegistry
from src.services.record.apply import FoldContext, apply


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

BOX = (0.1, 0.1, 0.5, 0.5)
ITEMS = 5


class Merging:
    def __init__(self, project: uuid.UUID, slug: str, items: list[int], crops: list[str]) -> None:
        self.project, self.slug, self.items, self.crops = project, slug, items, crops
        self.chunks = 0
        self.stop_after: int | None = None
        self.params = {'source_id': 0, 'target_id': 1}
        self.project_id = project

    @asynccontextmanager
    async def session(self):
        async with async_session_factory()() as session, project_tx(session, self.project):
            yield session

    def cancelled(self) -> bool:
        return self.stop_after is not None and self.chunks >= self.stop_after

    async def progress(self, *_args: Any, **_kw: Any) -> None:
        return None


@pytest.fixture
def merging(pg, monkeypatch) -> Merging:
    """A project whose registry holds car (0) and truck (1) and whose five items are labelled car."""
    slug = f'merge-{uuid.uuid4().hex[:8]}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, slug)
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)', (project,)
        )
        for class_id, name in ((0, 'car'), (1, 'truck')):
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                'VALUES (%s, %s, %s, %s)',
                (project, class_id, name, name),
            )
        det = analyser(conn, name='primary')
        items, crops = [], []
        for n in range(ITEMS):
            ph = photo(conn, project, f'p{n}')
            it = item(conn, project, ph, f'i{n}')
            detection(conn, project, ph, it, det)
            items.append(it)
            crops.append(wire(project, f'i{n}').hex)
    monkeypatch.setattr(registry_module, '_project_ids', {})
    monkeypatch.setattr(merge_job, 'get_class_registry', lambda: ClassRegistry(slug))
    return Merging(project, slug, items, crops)


async def _label_all(m: Merging, context: FoldContext, *, class_id_hint: int | None = 0) -> None:
    async with async_session_factory()() as session, project_tx(session, m.project):
        photos = (
            await session.execute(
                text('SELECT item_key, photo_key FROM items WHERE project_id = :p'),
                {'p': m.project},
            )
        ).all()
        by_item: dict[int, int] = {int(k): int(p) for k, p in photos}
        for key, crop in zip(m.items, m.crops, strict=True):
            view = claim_builders.ItemView(crop, by_item[key], 1, BOX, BOX)
            claims = claim_builders.label(  # label writers send the class's id as the hint
                view, class_name='car', class_id_hint=class_id_hint, op_id=str(uuid.uuid4())
            )
            await apply(session, m.project, claims=claims, item_keys=[key], context=context)


def _context() -> FoldContext:
    from src.domain.fold_state import FoldSettings
    from src.domain.results import DEFAULT_PRECEDENCE

    return FoldContext(FoldSettings('primary', DEFAULT_PRECEDENCE), lambda _readings: None)


async def _by_class(m: Merging, sql: str) -> dict[int, int]:
    async with m.session() as session:
        rows = await session.execute(text(sql), {'p': m.project})
        return {int(k): int(n) for k, n in rows}


async def _assert_views_equal_the_group_by(m: Merging) -> None:
    views = await _by_class(
        m,
        'SELECT coalesce(class_id, -1), sum(n) FROM sum_items_now WHERE project_id = :p '
        'GROUP BY 1 HAVING sum(n) <> 0',
    )
    truth = await _by_class(
        m,
        'SELECT coalesce(class_id, -1), count(*) FROM item_state WHERE project_id = :p GROUP BY 1',
    )
    assert views == truth


def _counting_apply(m: Merging, context: FoldContext, monkeypatch) -> None:
    real = apply

    async def counted(session, project, **kwargs):
        m.chunks += 1
        return await real(session, project, **{**kwargs, 'context': context})

    async def shared_context(_session, _project):
        return context

    monkeypatch.setattr(merge_job, 'fold_context', shared_context)
    monkeypatch.setattr(merge_job, 'apply', counted)


async def test_after_a_merge_every_now_view_equals_the_group_by(merging, monkeypatch) -> None:
    context = _context()
    await _label_all(merging, context)
    _counting_apply(merging, context, monkeypatch)
    monkeypatch.setattr(merge_job, 'CHUNK_ITEMS', 2)
    await _assert_views_equal_the_group_by(merging)

    result = await merge_job.run_class_merge(merging)

    assert result['relabelled'] == ITEMS
    assert merging.chunks == 3
    assert await _by_class(
        merging, 'SELECT class_id, count(*) FROM item_state WHERE project_id = :p GROUP BY 1'
    ) == {1: ITEMS}
    await _assert_views_equal_the_group_by(merging)


async def test_a_merge_killed_after_a_chunk_resumes(merging, monkeypatch) -> None:
    context = _context()
    await _label_all(merging, context)
    _counting_apply(merging, context, monkeypatch)
    monkeypatch.setattr(merge_job, 'CHUNK_ITEMS', 2)
    merging.stop_after = 1
    first = await merge_job.run_class_merge(merging)
    assert first['cancelled'] is True
    assert await _by_class(
        merging, 'SELECT class_id, count(*) FROM item_state WHERE project_id = :p GROUP BY 1'
    ) == {0: 3, 1: 2}
    await _assert_views_equal_the_group_by(merging)

    merging.stop_after = None
    second = await merge_job.run_class_merge(merging)

    assert second['relabelled'] == 3
    await _assert_views_equal_the_group_by(merging)


async def test_a_merge_resolves_the_items_two_classes_could_have_meant(
    merging: Merging,
) -> None:
    """``car`` was renamed and a new class took the name, so a label with no id means either:
    merging the new one into the renamed one leaves one answer, and the merge stores it."""
    registry = ClassRegistry(merging.slug)
    await registry.update_class(0, name='automobile')
    newer = await registry.add_class('car')
    context = _context()
    await _label_all(merging, context, class_id_hint=None)
    stored = (
        'SELECT coalesce(class_id, -1), count(*) FROM item_state WHERE project_id = :p GROUP BY 1'
    )
    assert await _by_class(merging, stored) == {-1: ITEMS}
    merging.params = {'source_id': newer, 'target_id': 0}

    result = await merge_job.run_class_merge(cast('Any', merging))

    assert result['relabelled'] == 0
    assert await _by_class(merging, stored) == {0: ITEMS}
    await _assert_views_equal_the_group_by(merging)


# --- plans -------------------------------------------------------------------------------------


class _Recorder:
    """Stands in for the session: keeps the statements the repository functions send."""

    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.statements.append((statement, params))

        class _Rows:
            def __iter__(self):
                return iter(())

            def scalar_one(self) -> int:
                return 0

        return _Rows()


PLAN_ROWS = 100_000


def _seed_plan_project(conn: Any) -> uuid.UUID:
    project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
    # a registry of 1,000 classes; item keys are global, so each project takes its own block
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, class_id, class_unresolved, class_validated, '
        'region_revision, created_at, updated_at) '
        "SELECT %s + n, %s, n, gen_random_uuid(), '{0,0,1,1}', 1, 1, 'detector', 1, "
        'CASE WHEN n %% 10 <> 1 THEN n %% 1000 END, n %% 100 = 1, n %% 2 = 0, 1, now(), '
        "now() - n * interval '1 second' FROM generate_series(1, %s) AS n",
        (secrets.randbelow(10**6) * PLAN_ROWS + 9_000_000, project, PLAN_ROWS),
    )
    fill_item_summary(conn, project)
    return project


def _seed_deltas(conn: Any, projects: list[uuid.UUID]) -> None:
    # the deltas the compactor has not yet folded (it folds at 10,000), for these projects and for a
    # deployment of 200 more, so that one project's deltas are a small part of the table
    conn.execute(
        'INSERT INTO sum_deltas (project_id, kind, n) SELECT p, 1, 1 FROM '
        '(SELECT unnest(%s::uuid[]) AS p UNION ALL SELECT gen_random_uuid() FROM generate_series(1, 200)) q, '
        'generate_series(1, 250)',
        (projects,),
    )
    conn.execute('VACUUM ANALYZE sum_deltas')


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        # foreign keys are off for this seeding connection only
        conn.execute('SET session_replication_role = replica')
        projects = [_seed_plan_project(conn), _seed_plan_project(conn)]
        project = projects[1]
        _seed_deltas(conn, projects)
        conn.execute('ANALYZE')
        yield conn, project


@pytest.mark.parametrize('class_id', [0, None], ids=['of-a-class', 'unresolved'])
async def test_the_chunk_read_uses_x2_and_no_sequential_scan(planner, class_id) -> None:
    import datetime as dt

    conn, project = planner
    recorder = _Recorder()
    session = cast('AsyncSession', recorder)
    after = (dt.datetime.now(dt.UTC), uuid.uuid4())
    await class_repo.class_item_chunk(
        session, project, class_id, validated=False, after=after, limit=1000
    )
    [(statement, params)] = recorder.statements

    plan = plan_of(conn, statement, params)

    assert_plan(plan, ('ix_item_state_class_updated',))
    assert 'Seq Scan' not in plan, plan


async def test_the_class_counts_read_the_summary_by_primary_key(planner) -> None:
    conn, project = planner
    recorder = _Recorder()
    await class_repo.class_item_counts(cast('AsyncSession', recorder), project, 0)

    for statement, params in recorder.statements:
        plan = plan_of(conn, statement, params)
        assert_plan(plan, ('pk_sum_items', 'pk_sum_deltas'))
        assert 'Seq Scan' not in plan, plan


async def test_a_rename_leaves_every_label_on_its_class_at_the_next_fold(merging) -> None:
    context = _context()
    await _label_all(merging, context)
    project = merging.project
    async with merging.session() as session:
        await class_repo.update_class(session, project, 0, name='automobile')
        await apply(session, project, claims=[], item_keys=merging.items, context=context)

    async with merging.session() as session:
        rows = await session.execute(
            text(
                'SELECT DISTINCT class_id, class_unresolved FROM item_state WHERE project_id = :p'
            ),
            {'p': project},
        )
        assert [(r.class_id, r.class_unresolved) for r in rows] == [(0, False)]


async def test_items_labelled_before_a_rename_follow_it_through_a_merge(
    merging, monkeypatch
) -> None:
    context = _context()
    await _label_all(merging, context)
    project = merging.project
    async with merging.session() as session:
        await class_repo.update_class(session, project, 0, name='automobile')
        await class_repo.add_class(session, project, 'car')  # a new class takes the old name
        await class_repo.merge_class(session, project, 0, 1)
    _counting_apply(merging, context, monkeypatch)

    await merge_job.run_class_merge(merging)

    async with merging.session() as session:
        rows = await session.execute(
            text(
                'SELECT DISTINCT class_id, class_unresolved FROM item_state WHERE project_id = :p'
            ),
            {'p': project},
        )
        assert [(r.class_id, r.class_unresolved) for r in rows] == [(1, False)]
