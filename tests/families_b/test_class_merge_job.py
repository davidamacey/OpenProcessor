"""The class merge: its job body over the record (offline) and its queueing route (database).

``POST /classes/merge`` queues a ``class_merge`` job (one row, one message, 409 while busy); the
job re-folds the items of the source class in chunks through ``apply()`` and adds no claim.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry
from families_b.support import project
from fixtures.job_rows import sql
from jobs_fakes import FakeJobContext

from src.db.repos.classes import ClassItemCounts
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.classes import merge_job
from src.services.classes.registry import ClassRegistry
from src.services.record.apply import FoldContext


# --- the job body, with the record replaced by a dictionary ---------------------------------------

T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


class World:
    """Items by key: ``[class_id, validated, updated_at, crop_id, holdout]``; the fakes keep the
    order and the keyset rule of ``class_item_chunk`` and the effect of ``apply`` on the class."""

    def __init__(self, source: int, target: int, count: int, validated_every: int = 0) -> None:
        self.source, self.target = source, target
        self.items = {
            key: [
                source,
                bool(validated_every) and key % validated_every == 0,
                T0 + dt.timedelta(seconds=key),
                uuid.UUID(int=key),
                False,
            ]
            for key in range(1, count + 1)
        }
        self.chunks: list[list[int]] = []
        self.moves = True
        self.contexts = 0
        self.consensus = lambda _readings: None

    def on_source(self) -> int:
        return sum(1 for row in self.items.values() if row[0] == self.source)

    async def chunk(self, _session, _project, class_id, *, validated, after, limit):
        rows = [
            (key, row[2], row[3])
            for key, row in self.items.items()
            if row[0] == class_id and row[1] == validated
        ]
        rows.sort(key=lambda r: (r[1], r[2]), reverse=True)
        if after is not None:
            rows = [r for r in rows if (r[1], r[2]) < after]
        return rows[:limit]

    async def counts(self, _session, _project, class_id):
        mine = [r for r in self.items.values() if r[0] == class_id]
        return ClassItemCounts(
            holdout=sum(1 for r in mine if r[4]),
            relabel=sum(1 for r in mine if not r[4]),
            validated=sum(1 for r in mine if r[1] and not r[4]),
        )

    async def fold_context(self, _session, _project):
        self.contexts += 1
        return FoldContext(FoldSettings('primary', DEFAULT_PRECEDENCE), self.consensus)

    async def apply(self, _session, _project, *, item_keys, context):
        keys = sorted(item_keys)
        self.chunks.append(keys)
        for key in keys:
            if self.moves and self.items[key][0] in (self.source, None):  # None: unresolved
                self.items[key][0] = self.target
        return SimpleNamespace(locked=tuple(keys))


class FakeCtx(FakeJobContext):
    def __init__(self, params: dict[str, Any], stop_after_chunks: int | None = None) -> None:
        super().__init__(params)
        self.stop_after_chunks = stop_after_chunks
        self.world: World | None = None

    def cancelled(self) -> bool:
        return (
            self.stop_after_chunks is not None
            and self.world is not None
            and len(self.world.chunks) >= self.stop_after_chunks
        )


@pytest.fixture
def merge(monkeypatch):
    """``(world, ctx_for, registry)``: two classes (0 merges into 1) and 2,500 items on class 0."""
    registry = use_registry(InMemoryRegistry())
    source, target = registry.add('sedan'), registry.add('coupe')
    world = World(source, target, 2500, validated_every=5)
    monkeypatch.setattr(merge_job, 'class_item_chunk', world.chunk)
    monkeypatch.setattr(merge_job, 'class_item_counts', world.counts)
    monkeypatch.setattr(merge_job, 'apply', world.apply)
    monkeypatch.setattr(merge_job, 'fold_context', world.fold_context)

    def ctx_for(stop_after_chunks: int | None = None) -> FakeCtx:
        ctx = FakeCtx({'source_id': source, 'target_id': target}, stop_after_chunks)
        ctx.world = world
        return ctx

    return world, ctx_for, registry


@pytest.mark.asyncio
async def test_the_job_folds_the_source_items_in_chunks_and_none_stays(merge) -> None:
    world, ctx_for, registry = merge
    ctx = ctx_for()

    result = await merge_job.run_class_merge(ctx)

    assert [len(c) for c in world.chunks] == [1000, 1000, 500]
    assert sorted(k for c in world.chunks for k in c) == list(range(1, 2501))  # each item once
    assert result == {
        'source_id': world.source,
        'target_id': world.target,
        'relabelled': 2500,
        'cancelled': False,
    }
    assert world.on_source() == 0
    merged = registry.get(world.source)
    assert merged is not None
    assert merged.merged_into == world.target
    assert ctx.progress_calls[-1] == (2500, 2500, 'relabel')


@pytest.mark.asyncio
async def test_an_item_with_box_readings_folds_under_the_shared_text_consensus(
    merge, monkeypatch
) -> None:
    world, ctx_for, _registry = merge
    seen: list[Any] = []

    def consensus(readings):
        seen.append(readings)

    world.consensus = consensus
    applied = world.apply

    async def apply_with_readings(session, project, *, item_keys, context):
        context.text_consensus(['a box reading'])
        return await applied(session, project, item_keys=item_keys, context=context)

    monkeypatch.setattr(merge_job, 'apply', apply_with_readings)

    result = await merge_job.run_class_merge(ctx_for())

    assert result['relabelled'] == 2500
    assert world.contexts == 1
    assert seen


@pytest.mark.asyncio
async def test_an_empty_source_builds_no_fold_context(merge) -> None:
    world, ctx_for, _registry = merge
    world.items.clear()

    result = await merge_job.run_class_merge(ctx_for())

    assert result['relabelled'] == 0
    assert world.contexts == 0


@pytest.mark.asyncio
async def test_a_job_killed_after_a_chunk_resumes_with_the_items_still_on_the_source(merge) -> None:
    world, ctx_for, _registry = merge
    first = await merge_job.run_class_merge(ctx_for(stop_after_chunks=1))
    assert first['cancelled'] is True
    assert first['relabelled'] == 1000
    assert world.on_source() == 1500

    second = await merge_job.run_class_merge(ctx_for())

    assert second['cancelled'] is False
    assert second['relabelled'] == 1500  # the replay does not touch the 1,000 already folded
    assert world.on_source() == 0
    folded = [k for c in world.chunks for k in c]
    assert sorted(folded) == list(range(1, 2501))


@pytest.mark.asyncio
async def test_a_replayed_merge_of_an_empty_source_folds_nothing(merge) -> None:
    world, ctx_for, _registry = merge
    await merge_job.run_class_merge(ctx_for())
    world.chunks.clear()

    again = await merge_job.run_class_merge(ctx_for())

    assert again['relabelled'] == 0
    assert world.chunks == []


@pytest.mark.asyncio
async def test_frozen_holdout_items_refuse_the_merge_before_the_registry_changes(merge) -> None:
    world, ctx_for, registry = merge
    world.items[7][4] = True

    with pytest.raises(merge_job.ClassMergeError, match='1 frozen test_holdout'):
        await merge_job.run_class_merge(ctx_for())

    assert world.chunks == []
    source = registry.get(world.source)
    assert source is not None
    assert source.merged_into is None


@pytest.mark.asyncio
async def test_a_merge_folds_the_items_no_class_could_be_told_for(merge) -> None:
    """The two classes a label's name could mean may be one after the merge."""
    world, ctx_for, _registry = merge
    unresolved = (7, 10)  # one validated, one not
    for key in unresolved:
        world.items[key][0] = None

    result = await merge_job.run_class_merge(ctx_for())

    assert result['relabelled'] == 2498  # they were never items of the source
    assert world.chunks[-2:] == [[7], [10]]
    assert [world.items[key][0] for key in unresolved] == [world.target, world.target]


@pytest.mark.asyncio
async def test_an_unknown_class_fails_the_job(merge) -> None:
    _world, ctx_for, _registry = merge
    ctx = ctx_for()
    ctx.params = {'source_id': 41, 'target_id': 42}

    with pytest.raises(merge_job.ClassMergeError, match='not in the registry'):
        await merge_job.run_class_merge(ctx)


@pytest.mark.asyncio
async def test_items_a_fold_leaves_on_the_source_fail_the_job_instead_of_ending_it(merge) -> None:
    world, ctx_for, _registry = merge
    world.moves = False

    with pytest.raises(merge_job.ClassMergeError, match='still has 2500 item'):
        await merge_job.run_class_merge(ctx_for())

    assert len(world.chunks) == 3 * merge_job.MAX_PASSES


# --- the route and the registered task, over a database --------------------------------------------


async def _two_classes(slug: str) -> tuple[int, int]:
    reg = ClassRegistry(slug)
    return await reg.add_class('sedan'), await reg.add_class('coupe')


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_merge_route_queues_one_job_and_sends_one_message(
    app, client, pg, producer
) -> None:
    slug, pid = project(app, pg)
    a, b = await _two_classes(slug)

    reply = await client.post(
        f'/curation/projects/{slug}/classes/merge', json={'source_id': a, 'target_id': b}
    )
    assert reply.status_code == 202, reply.text
    job_id = reply.json()['id']
    assert reply.json()['status'] == 'queued'
    assert reply.json()['kind'] == 'class_merge'
    assert producer.sent() == [job_id]
    rows = sql(pg, 'SELECT kind, status, params FROM jobs WHERE project_id = %s', pid)
    assert rows == [('class_merge', 'queued', {'source_id': a, 'target_id': b})]
    merged = (await ClassRegistry(slug).snapshot()).get(a)
    assert merged is not None
    assert merged.merged_into is None  # the registry changes in the job, not the request


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_second_merge_while_one_is_active_is_409_job_busy(
    app, client, pg, producer
) -> None:
    slug, _pid = project(app, pg)
    a, b = await _two_classes(slug)
    url = f'/curation/projects/{slug}/classes/merge'
    first = await client.post(url, json={'source_id': a, 'target_id': b})
    again = await client.post(url, json={'source_id': b, 'target_id': a})
    assert first.status_code == 202
    assert again.status_code == 409
    assert again.json()['detail']['error'] == 'job_busy'
    assert producer.sent() == [first.json()['id']]


@pytest.mark.db
@pytest.mark.asyncio
async def test_broker_down_is_503_queue_unavailable_and_the_row_fails(
    app, client, pg, producer
) -> None:
    slug, pid = project(app, pg)
    a, b = await _two_classes(slug)
    producer.fail_send = True
    reply = await client.post(
        f'/curation/projects/{slug}/classes/merge', json={'source_id': a, 'target_id': b}
    )
    assert reply.status_code == 503
    assert reply.json()['detail']['error'] == 'queue_unavailable'
    assert sql(pg, 'SELECT status FROM jobs WHERE project_id = %s', pid) == [('failed',)]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_frozen_holdout_crop_refuses_the_merge_before_any_job(
    app, client, pg, producer, monkeypatch
) -> None:
    from src.routers.curation import classes_merge

    async def counted(_session, _class_id) -> ClassItemCounts:
        return ClassItemCounts(holdout=1, relabel=0, validated=0)

    monkeypatch.setattr(classes_merge, 'class_counts', counted)
    slug, pid = project(app, pg)
    a, b = await _two_classes(slug)
    reply = await client.post(
        f'/curation/projects/{slug}/classes/merge', json={'source_id': a, 'target_id': b}
    )
    assert reply.status_code == 409
    assert sql(pg, 'SELECT count(*) FROM jobs WHERE project_id = %s', pid) == [(0,)]


@pytest.mark.db
@pytest.mark.asyncio
async def test_cancel_while_queued_cancels_the_merge_job(app, client, pg, producer) -> None:
    from src.db.session import async_session_factory
    from src.services.jobs.service import cancel_job

    slug, pid = project(app, pg)
    a, b = await _two_classes(slug)
    reply = await client.post(
        f'/curation/projects/{slug}/classes/merge', json={'source_id': a, 'target_id': b}
    )
    import uuid

    async with async_session_factory()() as session:
        await cancel_job(session, uuid.UUID(reply.json()['id']), pid, requested_by='test')
    assert sql(pg, 'SELECT status FROM jobs WHERE project_id = %s', pid) == [('cancelled',)]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_registered_task_merges_an_empty_source_through_the_wrapper(
    app, client, pg, producer, worker_app, monkeypatch
) -> None:
    import asyncio

    from families_b.support import bind_worker_to

    slug, _pid = project(app, pg)
    a, b = await _two_classes(slug)
    reply = await client.post(
        f'/curation/projects/{slug}/classes/merge', json={'source_id': a, 'target_id': b}
    )
    job_id = reply.json()['id']
    bind_worker_to(monkeypatch, app)

    outcome = await asyncio.to_thread(
        worker_app.tasks['op.families_b.class_merge'].apply, args=[job_id], task_id=job_id
    )

    assert outcome.successful(), outcome.traceback
    [(status, result)] = sql(pg, 'SELECT status, result FROM jobs WHERE id = %s', uuid.UUID(job_id))
    assert status == 'completed'
    assert result == {'source_id': a, 'target_id': b, 'relabelled': 0, 'cancelled': False}
    merged = (await ClassRegistry(slug).snapshot()).get(a)
    assert merged is not None
    assert merged.merged_into == b
    assert merged.deprecated is True
