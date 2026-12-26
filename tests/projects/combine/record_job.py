"""One combine job over a ``RecordWorld`` (db tests): its target, the page context and the page writer,
and the reads that compare a target's folded state with a source's.

The checks are on the folded state (``item_state``, ``box_state``), never on the rows the copy wrote.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from fixtures.job_rows import insert_row, sql

from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.fold_load import load_registry
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Role
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.projects.combine import record_copy, region_seed, source, vector_copy
from src.services.projects.combine.mapping import CombineMapping
from src.services.record.human import open_operation

from .record_seed import region_profile


if TYPE_CHECKING:
    from src.services.projects.combine.models import HoldoutMode

    from .world import RecordWorld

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


class Job:
    """One combine job over the world's projects: its target, context and the page writer.

    ``region`` names the source classes that map to a region class, ``vectors`` reads and copies
    the source vectors (the target's spaces are the default ones, the same keys as the sources'),
    ``profile`` activates a region profile in the target (a source that holds box texts has one)."""

    def __init__(
        self,
        world: RecordWorld,
        sources: list[str],
        target: str,
        classes: list[str],
        *,
        region: tuple[str, ...] = (),
        vectors: bool = False,
        location_policy: str = 'store_coarse',
        holdout: HoldoutMode = 'preserve_union',
        profile: bool = False,
    ) -> None:
        self.world = world
        self.slugs = sources
        self.target_slug = target
        self.classes = classes
        self.region = region
        self.vectors = vectors
        self.location_policy = location_policy
        self.holdout = holdout
        self.profile = profile
        self.job_id = uuid.uuid4()
        self.counts: dict[str, int] = {}

    async def start(self) -> None:
        world = self.world
        target = await world.project(self.target_slug, self.classes)
        if self.profile:
            await region_profile(world, self.target_slug)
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
            s: {
                c: MapTarget('region') if c in self.region else MapTarget('item', ids[c], c)
                for c in world.registry_ids(s)
            }
            for s in self.slugs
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
        registries = {}
        for slug in self.slugs:
            source_id = world.records[slug].id
            assert source_id is not None
            async with async_session_factory()() as session, project_tx(session, source_id):
                registries[slug] = await load_registry(session, source_id)
        self.ctx = record_copy.PageContext(
            target=target,
            job_id=self.job_id,
            sources=tuple(world.records[s] for s in self.slugs),
            op_ids=ops,
            mapping=mapping,
            target_ids=ids,
            source_registries=registries,
            vector_plan=await self._vector_plan() if self.vectors else {},
            location_policy=self.location_policy,
            proposed_analyser=analyser,
            dedup_iou=0.9,
            holdout=self.holdout,
            texts_admitted=True,
            region_parents=await self._region_parents(),
        )

    async def _region_parents(self) -> tuple[str, ...] | None:
        with self.world.bound(self.target_slug):
            return await region_seed.region_parents()

    async def _vector_plan(self) -> Any:
        """The plan the switch builds: the target's live primary space of each source kind."""
        first, target = self.world.records[self.slugs[0]], self.world.records[self.target_slug]
        assert first.id is not None
        assert target.id is not None
        async with async_session_factory()() as session, project_tx(session, first.id):
            held = await list_spaces(session, first.id)
        async with async_session_factory()() as session, project_tx(session, target.id):
            live = await list_spaces(session, target.id)
        return vector_copy.vector_plan(
            {s.target: s.space_key for s in held if s.role is Role.PRIMARY}, live
        )

    async def copy(self, index: int) -> record_copy.PageResult:
        """Every page of source ``index`` (one page here); the counters add up in ``self.counts``."""
        page = await source.read_page(
            self.ctx.sources[index],
            after=0,
            limit=200,
            include='all',
            with_vectors=self.vectors,
        )
        with self.world.bound(self.target_slug):  # the job runs in the target's scope
            result = await record_copy.copy_page(self.ctx, index, page)
        for key, n in result.counts.items():
            self.counts[key] = self.counts.get(key, 0) + n
        return result


def fold(world: RecordWorld, slug: str) -> dict[str, tuple[Any, ...]]:
    """The folded state of every item of the project, by crop id, on the compared columns."""
    rows = sql(world.pg, STATE, world.records[slug].id)
    return {r[0].replace('-', ''): r[1:] for r in rows}


def boxes(world: RecordWorld, slug: str) -> dict[tuple[str, str], tuple[Any, ...]]:
    """The folded boxes by (crop id, box id): state, bbox, text."""
    rows = sql(world.pg, BOXES, world.records[slug].id)
    return {(r[0].replace('-', ''), r[1]): r[2:] for r in rows}


def held_out_by_split(world: RecordWorld, slug: str) -> set[str]:
    """The crop ids on photos an import put in the ``test`` split: a combine holds them out (D11)."""
    rows = sql(
        world.pg,
        'SELECT i.crop_id::text FROM items i JOIN photo_provenance v ON v.photo_key = i.photo_key '
        "AND v.kind = 'import' WHERE i.project_id = %s AND v.dataset_split = 'test'",
        world.records[slug].id,
    )
    return {r[0].replace('-', '') for r in rows}
