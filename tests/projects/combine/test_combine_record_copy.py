"""A combine page on the record: what the target folds to equals what the source folds to (needs
PostgreSQL 18; pending the wave run).

Sources are seeded through the production paths (``RecordWorld``); a page of each is read with
``source.read_page`` and written with ``record_copy.copy_page``. The checks are on the folded
state (``item_state``, ``box_state``) of the target against the source, never on the rows the copy
wrote, and on the claims' operations.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import insert_row, sql

from projects.combine.record_world import RecordWorld
from src.db.session import async_session_factory, project_tx
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.projects.combine import record_copy, source
from src.services.projects.combine.mapping import CombineMapping
from src.services.record.human import open_operation


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.db

PARITY = (
    'c.name, s.class_source, s.label_source, s.class_validated, s.excluded, s.excluded_reason, '
    's.holdout, s.review_dismissed_at IS NOT NULL, s.vlm_suggestion_dismissed, s.needs_new_class, '
    's.probe_dismissed_class, s.audit_sample, s.audit_outcome, s.region_status, '
    's.region_validated, s.region_set_complete, s.region_count, s.bbox::text'
)
STATE = (
    f'SELECT i.crop_id::text, {PARITY} FROM item_state s JOIN items i USING (item_key) '
    'LEFT JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
    'WHERE s.project_id = %s ORDER BY i.crop_id'
)
BOXES = (
    'SELECT i.crop_id::text, b.box_id, b.state, b.bbox::text, b.text FROM box_state b '
    'JOIN items i USING (item_key) WHERE b.project_id = %s ORDER BY i.crop_id, b.box_id'
)


@pytest.fixture
def record_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_env: Any, bound_async_engine: Any
) -> RecordWorld:
    return RecordWorld(tmp_path, monkeypatch, pg_env)


class Job:
    """One combine job over the world's projects: its target, context and the page writer."""

    def __init__(
        self, world: RecordWorld, sources: list[str], target: str, classes: list[str], **extra: Any
    ) -> None:
        self.world = world
        self.slugs = sources
        self.target_slug = target
        self.classes = classes
        self.extra = extra
        self.job_id = uuid.uuid4()
        self.counts: dict[str, int] = {}

    async def start(self) -> None:
        world = self.world
        target = await world.project(self.target_slug, self.classes)
        # the provenance rows name the job's ``combine_runs`` row, which names a ``jobs`` row
        self.job_id = insert_row(world.pg, target.id, 'running', kind='combine')
        sql(
            world.pg,
            'INSERT INTO combine_runs (job_id, target_project_id, holdout_mode, class_mapping) '
            "VALUES (%s, %s, 'union', '{}'::jsonb)",
            self.job_id,
            target.id,
        )
        ids = world.registry_ids(self.target_slug)
        per_source = {
            s: {c: MapTarget('item', ids[c], c) for c in world.registry_ids(s)} for s in self.slugs
        }
        mapping = CombineMapping(self.classes, per_source)
        ops = tuple(record_copy.source_op_id(self.job_id, n) for n in range(len(self.slugs)))
        assert target.id is not None
        async with async_session_factory()() as session, project_tx(session, target.id):
            for n, slug in enumerate(self.slugs):
                await open_operation(
                    session,
                    target.id,
                    kind=record_copy.OPERATION_KIND,
                    created_by='combine',
                    params={'job_id': str(self.job_id), 'source': slug, 'index': n},
                    op_id=ops[n],
                    job_id=None,
                )
            analyser = await record_copy.proposed_analyser_id(session, self.job_id)
        self.ctx = record_copy.PageContext(
            target=target,
            job_id=self.job_id,
            sources=tuple(world.records[s] for s in self.slugs),
            op_ids=ops,
            mapping=mapping,
            target_ids=ids,
            vector_plan={},
            location_policy='store_coarse',
            proposed_analyser=analyser,
            dedup_iou=0.9,
            holdout=self.extra.get('holdout', 'preserve_union'),
        )

    async def copy(self, index: int) -> record_copy.PageResult:
        """Every page of source ``index`` (one page here); the counters add up in ``self.counts``."""
        page = await source.read_page(
            self.ctx.sources[index], after=0, limit=200, include='all', with_vectors=False
        )
        with self.world.bound(self.target_slug):  # the job runs in the target's scope
            result = await record_copy.copy_page(self.ctx, index, page)
        for key, n in result.counts.items():
            self.counts[key] = self.counts.get(key, 0) + n
        return result


def _fold(world: RecordWorld, slug: str) -> dict[str, tuple[Any, ...]]:
    rows = sql(world.pg, STATE, world.records[slug].id)
    return {r[0].replace('-', ''): r[1:] for r in rows}


def _boxes(world: RecordWorld, slug: str) -> dict[tuple[str, str], tuple[Any, ...]]:
    rows = sql(world.pg, BOXES, world.records[slug].id)
    return {(r[0].replace('-', ''), r[1]): r[2:] for r in rows}


def _test_split(world: RecordWorld, slug: str) -> set[str]:
    """The crop ids on photos an import put in the ``test`` split: a combine holds them out (D11)."""
    rows = sql(
        world.pg,
        'SELECT i.crop_id::text FROM items i JOIN photo_provenance v ON v.photo_key = i.photo_key '
        "AND v.kind = 'import' WHERE i.project_id = %s AND v.dataset_split = 'test'",
        world.records[slug].id,
    )
    return {r[0].replace('-', '') for r in rows}


@pytest.mark.asyncio
async def test_a_combined_item_folds_in_the_target_as_it_did_in_the_source(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('par-a', ['car', 'truck'])
    image, (labelled, frozen, machine) = await world.add_image(
        'par-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'truck'},
            {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'car', 'holdout': True},
            {'bbox': [0.2, 0.6, 0.4, 0.9]},
        ],
    )
    drawn = await world.draw('par-a', image, [0.6, 0.1, 0.9, 0.3], 'car')
    await world.project('par-b', ['truck', 'car'])
    await world.import_dataset(
        'par-b',
        {
            'train': {'one': ['0 0.5 0.5 0.2 0.2'], 'blank': []},
            'test': {'two': ['1 0.4 0.4 0.2 0.2']},
        },
        ['truck', 'car'],
    )
    before = {s: world.snapshot(s) for s in ('par-a', 'par-b')}

    job = Job(world, ['par-a', 'par-b'], 'par-t', ['car', 'truck'])
    await job.start()
    first = await job.copy(0)
    second = await job.copy(1)

    assert first.counts['images_copied'] == 1
    assert first.counts['items_copied'] == 4
    assert second.counts['images_copied'] == 3
    target = _fold(world, 'par-t')
    held_out = _test_split(world, 'par-b')
    assert held_out
    for slug in ('par-a', 'par-b'):
        for crop, row in _fold(world, slug).items():
            if crop in held_out:  # the one named difference: a test-split photo is held out (D11)
                assert target[crop][:6] + target[crop][7:] == row[:6] + row[7:]
                assert target[crop][6] is True
            else:
                assert target[crop] == row, (slug, crop)
    assert set(target) >= {labelled, frozen, machine, drawn}
    # a person's label stays a person's: it ranks and locks as one
    assert target[labelled][1] == 'human'
    assert target[frozen][6] is True
    assert _boxes(world, 'par-a').items() <= _boxes(world, 'par-t').items()
    # the sources are unchanged
    assert {s: world.snapshot(s) for s in ('par-a', 'par-b')} == before
    # one operation per (job, source); every claim of a source sits under its own
    ops = sql(
        world.pg,
        "SELECT op_id, actor_kind, count(*) FROM claims WHERE project_id = %s AND actor_kind = 'combine' "
        'GROUP BY op_id, actor_kind',
        world.records['par-t'].id,
    )
    assert {o[0] for o in ops} <= set(job.ctx.op_ids)
    assert len(job.ctx.op_ids) == len(set(job.ctx.op_ids)) == 2


@pytest.mark.asyncio
async def test_a_page_written_twice_writes_the_same_claims_and_counters(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('rep-a', ['car'])
    await world.add_image(
        'rep-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'car', 'holdout': True},
            {'bbox': [0.5, 0.5, 0.9, 0.9]},
        ],
    )
    job = Job(world, ['rep-a'], 'rep-t', ['car'])
    await job.start()
    first = await job.copy(0)
    target = world.records['rep-t'].id
    claims = sql(world.pg, 'SELECT count(*) FROM claims WHERE project_id = %s', target)
    state = _fold(world, 'rep-t')
    again = await job.copy(0)
    assert sql(world.pg, 'SELECT count(*) FROM claims WHERE project_id = %s', target) == claims
    assert _fold(world, 'rep-t') == state
    assert again.claims == 0
    assert again.counts['images_copied'] == first.counts['images_copied'] == 1
    assert again.counts['items_copied'] == first.counts['items_copied'] == 2


@pytest.mark.asyncio
async def test_a_duplicate_photo_with_another_class_is_a_conflict_the_first_source_keeps(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('dup-a', ['car', 'truck'])
    await world.project('dup-b', ['car', 'truck'])
    box = [0.1, 0.1, 0.5, 0.5]
    _, (one,) = await world.add_image('dup-a', seed=7, items=[{'bbox': box, 'cls': 'car'}])
    _, (two,) = await world.add_image('dup-b', seed=7, items=[{'bbox': box, 'cls': 'truck'}])
    job = Job(world, ['dup-a', 'dup-b'], 'dup-t', ['car', 'truck'])
    await job.start()
    await job.copy(0)
    second = await job.copy(1)
    assert second.counts['images_duplicate'] == 1
    assert second.counts['items_conflicts'] == 1
    folded = _fold(world, 'dup-t')
    assert folded[one][0] == 'car'
    assert two not in folded or two == one
    assert sql(
        world.pg,
        'SELECT combine_conflict FROM item_state WHERE project_id = %s',
        world.records['dup-t'].id,
    ) == [(True,)]
