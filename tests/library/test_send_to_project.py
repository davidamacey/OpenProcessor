"""Send a library selection to a labelling project: the dry run's counts, the refusals, and (with the
job) the copy through the combine's one page step (database tests, pending the wave run).

The source is a ``RecordWorld`` project seeded through the production ingest and label paths, so the
photos, objects and class names are real rows; the world's projects are workspace rows, which the
service does not check on the source side (the route's ``require_library`` guard does).
"""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import insert_row, sql
from psycopg.types.json import Jsonb

from src.core.exceptions import RequestRejectedError
from src.db.repos.photo_state import store_photo_states
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_people import (
    ExistingProjectTarget,
    NewProject,
    NewProjectTarget,
    SendToProjectRequest,
)
from src.services.classes import registry as class_registry
from src.services.library import send_to_project as send
from src.services.projects.combine import record_copy
from src.tasks.runtime.context import JobResult
from tests.projects.combine.world import FakeCombineContext, RecordWorld


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from src.config.projects import ProjectStatus

pytestmark = pytest.mark.db

CAR = {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'car'}
TRUCK = {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'truck'}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_registry: Any) -> RecordWorld:
    return RecordWorld(tmp_path, monkeypatch, pg_registry)


def _id(world: RecordWorld, slug: str) -> uuid.UUID:
    project = world.records[slug].id
    assert project is not None
    return project


def _request(world: RecordWorld, target: Any, **more: Any) -> SendToProjectRequest:
    return SendToProjectRequest(
        selection=LibrarySelection(image_ids=list(world.images('lib'))),
        target=target,
        dry_run=True,
        **more,
    )


async def _library(world: RecordWorld) -> None:
    """The source library: three photos, each with the ``photo_state`` row a library's ingest folds for it
    (a library photo always has one, and the clauses of a send read it: a photo without one is not in view)."""
    await world.project('lib', ['car', 'truck'])
    await world.add_image('lib', seed=1, items=[CAR, TRUCK])
    await world.add_image('lib', seed=2, items=[CAR])
    await world.add_image('lib', seed=3, items=[TRUCK])
    library = _id(world, 'lib')
    keys = [
        r[0] for r in sql(world.pg, 'SELECT photo_key FROM photos WHERE project_id = %s', library)
    ]
    async with async_session_factory()() as session, project_tx(session, library):
        await store_photo_states(session, library, keys)


@pytest.mark.asyncio
async def test_a_dry_run_counts_the_photos_the_target_lacks_and_the_classes_by_name(
    world: RecordWorld,
) -> None:
    await _library(world)
    await world.project('cars', ['truck', 'car'])  # the same names, other numbers
    await world.add_image('cars', seed=3, items=[])  # already holds photo 3 by content
    before = world.snapshot('lib')

    answer = await send.send_to_project(
        _id(world, 'lib'), _request(world, ExistingProjectTarget(slug='cars'))
    )

    assert (answer.dry_run, answer.job_id, answer.n_left_out_by_rules) == (True, None, 0)
    assert answer.n_photos == 2
    assert answer.n_items == 3
    assert [(c.class_name, c.count) for c in answer.classes] == [('car', 2), ('truck', 1)]
    assert world.snapshot('lib') == before


@pytest.mark.asyncio
async def test_a_trashed_photo_named_by_id_is_left_out_and_counted_a_hidden_one_is_sent(
    world: RecordWorld,
) -> None:
    await _library(world)
    await world.project('cars', ['car', 'truck'])
    library = _id(world, 'lib')
    assert sql(world.pg, 'SELECT count(*) FROM photo_state WHERE project_id = %s', library) == [
        (3,)
    ]
    ((low, high),) = sql(
        world.pg,
        'SELECT min(photo_key), max(photo_key) FROM photo_state WHERE project_id = %s',
        library,
    )
    sql(
        world.pg,
        'UPDATE photo_state SET trashed_at = now() WHERE project_id = %s AND photo_key = %s',
        library,
        low,
    )
    sql(
        world.pg,
        'UPDATE photo_state SET hidden = true WHERE project_id = %s AND photo_key = %s',
        library,
        high,
    )

    answer = await send.send_to_project(
        library, _request(world, ExistingProjectTarget(slug='cars'))
    )

    assert (answer.n_photos, answer.n_left_out_trashed, answer.n_left_out_by_rules) == (2, 1, 0)


@pytest.mark.asyncio
async def test_a_dry_run_without_items_counts_photos_only(world: RecordWorld) -> None:
    await _library(world)
    await world.project('cars', ['car'])

    answer = await send.send_to_project(
        _id(world, 'lib'),
        _request(world, ExistingProjectTarget(slug='cars'), include_items=False),
    )

    assert (answer.n_photos, answer.n_items, answer.classes) == (3, 0, [])


@pytest.mark.asyncio
async def test_a_new_target_holds_nothing_so_every_photo_counts(world: RecordWorld) -> None:
    await _library(world)
    target = NewProjectTarget(new=NewProject(slug='fresh', display_name='Fresh'))

    answer = await send.send_to_project(_id(world, 'lib'), _request(world, target))

    assert (answer.n_photos, answer.n_items) == (3, 4)


@pytest.mark.asyncio
async def test_a_target_that_is_a_library_is_refused(world: RecordWorld) -> None:
    await _library(world)
    other = await world.project('memories', [])
    world.records['memories'] = dataclasses.replace(other, kind='library')

    with pytest.raises(RequestRejectedError) as refused:
        await send.send_to_project(
            _id(world, 'lib'), _request(world, ExistingProjectTarget(slug='memories'))
        )

    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'target_is_library'
    assert 'reason' not in refused.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'code'),
    [
        ('building', 'project_building'),
        ('deleting', 'project_deleting'),
        ('archived', 'project_archived'),
        ('failed', 'project_failed'),
    ],
)
async def test_a_target_that_is_not_active_is_refused(
    world: RecordWorld, status: str, code: str
) -> None:
    await _library(world)
    await world.project('busy', [], status=status)

    with pytest.raises(RequestRejectedError) as refused:
        await send.send_to_project(
            _id(world, 'lib'), _request(world, ExistingProjectTarget(slug='busy'))
        )

    assert (refused.value.status_code, refused.value.detail['error']) == (409, code)


@pytest.mark.asyncio
async def test_an_unknown_target_and_a_taken_new_slug_are_refused(
    world: RecordWorld,
) -> None:
    await _library(world)
    library = _id(world, 'lib')

    with pytest.raises(RequestRejectedError) as unknown:
        await send.send_to_project(library, _request(world, ExistingProjectTarget(slug='nope')))
    taken = NewProjectTarget(new=NewProject(slug='lib', display_name='Again'))
    with pytest.raises(RequestRejectedError) as clash:
        await send.send_to_project(library, _request(world, taken))

    assert unknown.value.detail['error'] == 'project_not_found'
    assert clash.value.detail['error'] == 'slug_taken'


@pytest.mark.asyncio
async def test_a_selection_over_the_bound_is_refused_and_a_photo_without_content_hash_too(
    world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _library(world)
    await world.project('cars', [])
    library = _id(world, 'lib')
    request = _request(world, ExistingProjectTarget(slug='cars'))

    monkeypatch.setattr(send, 'MAX_SEND_PHOTOS', 2)
    with pytest.raises(RequestRejectedError) as large:
        await send.send_to_project(library, request)
    monkeypatch.setattr(send, 'MAX_SEND_PHOTOS', 50_000)
    sql(world.pg, 'UPDATE photos SET content_sha256 = NULL WHERE project_id = %s', library)
    with pytest.raises(RequestRejectedError) as unhashed:
        await send.send_to_project(library, request)

    assert (large.value.detail['error'], large.value.detail['limit']) == ('send_too_large', 2)
    assert unhashed.value.detail['error'] == 'photo_unhashed'
    assert (large.value.status_code, unhashed.value.status_code) == (422, 422)


class _SendCtx(FakeCombineContext):
    """The fake job context with the one thing the send job reads from the database: its session."""

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        async with async_session_factory()() as session, project_tx(session, self.project_id):
            yield session


async def _run_part(
    world: RecordWorld,
    target: str,
    image_ids: list[str],
    *,
    then_status: ProjectStatus | None = None,
) -> tuple[send.SendCounts, dict[str, Any] | None, _SendCtx]:
    """One part of a send as the worker runs it: the plan the request makes, a ``jobs`` row in the
    library's scope with the combine run beside it, then the job body."""
    library = _id(world, 'lib')
    # the job creates the target's classes through the production registry
    world.monkeypatch.setattr(class_registry, '_project_ids', {})
    world.monkeypatch.setitem(
        class_registry._registries, target, class_registry.ClassRegistry(target)
    )
    request = SendToProjectRequest(
        selection=LibrarySelection(image_ids=image_ids),
        target=ExistingProjectTarget(slug=target),
        dry_run=False,
    )
    resolved = await send.resolve_photos_to_send(library, request.selection)
    counts = await send.count_send(library, _id(world, target), resolved.keys, include_items=True)
    plan = await send.plan_send(library, request, resolved, counts)
    if then_status is not None:  # the target changed between the request and the job
        world.records[target] = dataclasses.replace(world.records[target], status=then_status)
    job_id = insert_row(world.pg, library, 'running', kind='library_send')
    sql(
        world.pg,
        'INSERT INTO combine_runs (job_id, target_project_id, holdout_mode, class_mapping) '
        'VALUES (%s, %s, %s, %s)',
        job_id,
        plan.target.id,
        'drop',
        Jsonb(plan.document),
    )
    ctx = _SendCtx(plan.params, job_id=job_id, project_id=library, project_slug='lib')
    # the job's registered handler, as the worker runs it (each page read again by the rules)
    done = await send.run_library_send(ctx)
    assert not isinstance(done, JobResult), done  # no photo failed: the job ends completed
    return counts, done, ctx


def _held(world: RecordWorld, slug: str) -> dict[str, int]:
    project = _id(world, slug)
    return {
        'photos': sql(world.pg, 'SELECT count(*) FROM photos WHERE project_id = %s', project)[0][0],
        'items': sql(world.pg, 'SELECT count(*) FROM items WHERE project_id = %s', project)[0][0],
    }


@pytest.mark.asyncio
async def test_a_photo_the_rules_take_after_the_request_is_not_copied_and_is_counted(
    world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit L6: the job reads each page again through ``still_sendable``; a photo it no longer
    keeps stays behind and counts as left out by the rules (the real clauses are proven by
    ``test_send_to_project_exclusions.py::test_a_rule_enabled_after_the_request_is_applied_at_the_copy``)."""
    await _library(world)
    await world.project('cars', [])
    ids = list(world.images('lib'))
    library = _id(world, 'lib')
    (taken,) = sql(
        world.pg,
        "SELECT photo_key FROM photos WHERE project_id = %s AND encode(uuid_send(image_id), 'hex') = %s",
        library,
        ids[1],
    )[0]

    async def keep(_session: Any, project: uuid.UUID, keys: Any) -> list[int]:
        assert project == library
        return [k for k in keys if k != taken]

    monkeypatch.setattr(send, 'still_sendable', keep)
    _, result, _ = await _run_part(world, 'cars', ids)

    assert result is not None
    assert (result['n_photos_copied'], result['n_left_out_by_rules']) == (2, 1)
    assert _held(world, 'cars')['photos'] == 2


@pytest.mark.asyncio
async def test_the_job_copies_what_the_dry_run_counted_with_provenance_and_names(
    world: RecordWorld,
) -> None:
    await _library(world)
    await world.project('cars', ['truck'])  # lacks 'car': it crosses by name
    await world.add_image('cars', seed=3, items=[])  # photo 3 is already there by content
    before = world.snapshot('lib')
    ids = list(world.images('lib'))

    counts, result, _ = await _run_part(world, 'cars', ids)

    assert result == {
        'n_photos_copied': len(counts.new_keys),
        'n_photos_failed': 0,
        'n_items_copied': counts.n_items,
        'n_classes_copied': len(counts.classes),
        'n_left_out_by_rules': 0,
        # the library holds no video and no still item, so none of the stills of a send is copied or fails
        'n_still_items_copied': 0,
        'n_video_stills_copied': 0,
        'n_video_stills_failed': 0,
    }
    assert (result['n_photos_copied'], result['n_items_copied']) == (2, 3)
    assert _held(world, 'cars') == {'photos': 3, 'items': 3}
    assert set(world.registry_ids('cars')) >= {'car', 'truck'}
    origins = sql(
        world.pg,
        "SELECT origin_project_slug, count(*) FROM photo_provenance WHERE project_id = %s AND kind = 'combine' "
        'GROUP BY origin_project_slug',
        _id(world, 'cars'),
    )
    assert origins == [('lib', 2)]
    assert world.snapshot('lib') == before


@pytest.mark.asyncio
async def test_two_parts_with_overlapping_photos_land_each_photo_once(world: RecordWorld) -> None:
    await _library(world)
    await world.project('cars', [])
    ids = list(world.images('lib'))

    (_, one, _), (_, two, _) = await asyncio.gather(
        _run_part(world, 'cars', ids[:2]), _run_part(world, 'cars', ids[1:])
    )

    assert one is not None
    assert two is not None
    assert _held(world, 'cars') == {'photos': 3, 'items': 4}
    assert one['n_photos_copied'] + two['n_photos_copied'] == 3
    assert one['n_items_copied'] + two['n_items_copied'] == 4
    assert set(world.registry_ids('cars')) == {'car', 'truck'}


@pytest.mark.asyncio
@pytest.mark.parametrize('when', ['before the page is read', 'between its plan and its write'])
async def test_a_photo_another_part_stored_first_is_neither_failed_nor_copied_twice(
    world: RecordWorld, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    await _library(world)
    await world.project('cars', [])
    ids = list(world.images('lib'))
    step = '_read_plan' if when.startswith('before') else 'place_files'
    real = getattr(record_copy, step)
    first: list[dict[str, Any] | None] = []

    async def after_the_other_part(*args: Any) -> Any:
        if not first:
            first.append(None)
            _, first[0], _ = await asyncio.create_task(_run_part(world, 'cars', ids[:2]))
        return await real(*args)

    monkeypatch.setattr(record_copy, step, after_the_other_part)

    _, second, _ = await _run_part(world, 'cars', ids[1:])

    assert first[0] is not None
    assert second is not None
    assert (first[0]['n_photos_copied'], second['n_photos_copied']) == (2, 1)
    assert (second['n_photos_failed'], second['n_items_copied']) == (0, 1)
    assert _held(world, 'cars') == {'photos': 3, 'items': 4}


@pytest.mark.asyncio
async def test_a_part_posted_while_the_project_is_being_made_waits_for_it_then_copies(
    world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.projects.combine import job

    await _library(world)
    target = await world.project('cars', [], status='building')
    world.records['cars'] = dataclasses.replace(target, origin={'kind': 'send', 'sources': ['lib']})
    waits: list[float] = []

    async def made_active(delay: float) -> None:
        waits.append(delay)
        world.records['cars'] = dataclasses.replace(world.records['cars'], status='active')

    monkeypatch.setattr(job.asyncio, 'sleep', made_active)

    _, result, ctx = await _run_part(world, 'cars', list(world.images('lib')))

    assert waits == [2.0]
    assert 'waiting_for_target' in ctx.stages
    assert result is not None
    assert result['n_photos_copied'] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['failed', 'deleting'])
async def test_a_part_whose_target_failed_or_is_being_deleted_fails_with_that_reason(
    world: RecordWorld, status: ProjectStatus
) -> None:
    from src.services.projects.combine.job import CombineJobError

    await _library(world)
    await world.project('cars', [])

    with pytest.raises(CombineJobError, match=status):
        await _run_part(world, 'cars', list(world.images('lib')), then_status=status)


@pytest.mark.asyncio
async def test_a_real_send_stores_its_job_in_the_library_and_its_run_rows_in_the_target(
    world: RecordWorld, producer: Any, wakes: Any
) -> None:
    """The job belongs to the library, the combine run to the target (``combine_runs`` is secured on
    ``target_project_id``): the rows land in one transaction, each in the scope its policy names, and
    row-level security stays forced on both tables."""
    await _library(world)
    await world.project('cars', ['car'])
    library, target = _id(world, 'lib'), _id(world, 'cars')

    answer = await send.send_to_project(
        library,
        _request(world, ExistingProjectTarget(slug='cars')).model_copy(update={'dry_run': False}),
    )

    job_id = uuid.UUID(str(answer.job_id))
    assert producer.sent() == [str(job_id)]
    assert sql(world.pg, 'SELECT kind, project_id FROM jobs WHERE id = %s', job_id) == [
        ('library_send', library)
    ]
    assert sql(
        world.pg,
        'SELECT target_project_id, holdout_mode FROM combine_runs WHERE job_id = %s',
        job_id,
    ) == [(target, 'drop')]
    assert sql(
        world.pg,
        'SELECT source_project_id, source_slug FROM combine_sources WHERE job_id = %s',
        job_id,
    ) == [(library, 'lib')]
    assert sql(
        world.pg,
        'SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class '
        "WHERE relname IN ('combine_runs', 'combine_sources') ORDER BY relname",
    ) == [('combine_runs', True, True), ('combine_sources', True, True)]
