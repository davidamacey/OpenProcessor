"""Fakes for the auto-label loop tests: a world of clustered items with a ground-truth class
each, a deterministic VLM whose accuracy is set per class, and a helper that runs one loop
over them with the real driver, evaluator and writer, and the loop's record in PostgreSQL.

Nothing here is the code under test: the item store is the query-capable fake OpenSearch and
the VLM is a labeler object answering from the ground truth.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import sys
import uuid
from collections.abc import Callable, Mapping
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import psycopg
from _class_registry_fake import InMemoryRegistry, use_registry
from fixtures.job_rows import seed_default_spaces
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from curation.query_fakes import QueryFakeOpenSearch
from src.clients.storage.roots import RootedStore
from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project, current_project_id
from src.config.projects import new_project_record, resources_for_new
from src.db import session as db
from src.db.engine import bind_async_engine
from src.db.repos import assist_loop as budget_repo, assist_loop_record as rows
from src.db.repos.photo_reads import CropSource, PhotoSource
from src.domain.loop_tree import root_path
from src.services.curation.assist.slot_write import RunMeta
from src.services.curation.assist_loop import propagate as propagate_module
from src.services.curation.assist_loop.audit import AuditJudge, Auditor, AuditParams
from src.services.curation.assist_loop.budget import BudgetLimits, LoopBudget
from src.services.curation.assist_loop.driver import (
    LoopDeps,
    LoopOutcome,
    LoopParams,
    finish,
    prepare,
    schedule,
)
from src.services.curation.assist_loop.evaluate import VlmAsker
from src.services.curation.assist_loop.node_step import RunControl
from src.services.curation.assist_loop.partition import PartitionReader, PartitionScope, RootReader
from src.services.curation.assist_loop.record import LoopRecord
from src.services.curation.assist_loop.snapshots import SnapshotStore
from src.services.curation.derived_files import DerivedPhoto
from src.services.curation.vlm_class_batch import class_context
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_models import VlmClassPrediction
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK
from src.services.record.human import open_operation


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Iterator

    import pytest
    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _research_seed import make_identity, make_loop_run, make_partition, make_project


ITEMS = base_curation_config().items_index
CLASSES = ('car', 'truck', 'bus', 'van', 'tractor')
CREATED_AT = '2026-10-28T00:00:00+00:00'
BOXES = [{'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.5, 0.5], 'state': 'proposed'}]


def unit(*parts: object) -> float:
    """A uniform number in [0, 1) fixed by ``parts``."""
    digest = hashlib.sha256(':'.join(map(str, parts)).encode()).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


class FakeVlm:
    """Answers each crop with its true class with probability ``accuracy[class]`` (one fixed
    draw per crop, so a crop always gets the same answer), else with ``confusion[class]``;
    ``fail_rate`` of the crops get a failed request. ``answers`` pins individual crops."""

    def __init__(
        self,
        truth: Mapping[str, str],
        *,
        accuracy: float | Mapping[str, float] = 1.0,
        confusion: Mapping[str, str] | None = None,
        fail_rate: float = 0.0,
        seed: int = 0,
        answers: Mapping[str, str | None] | None = None,
        model: str = 'fake-vlm',
        usage_per_image: tuple[int, int] | None = None,
    ) -> None:
        self.truth = truth
        self.accuracy = accuracy
        self.confusion = dict(confusion or {})
        self.fail_rate = fail_rate
        self.seed = seed
        self.answers = dict(answers or {})
        self._pack = GENERIC_ITEM_PACK
        self.identity = VlmIdentity(endpoint_ref=f'{model}@1', model=model)
        self.asked: list[str] = []
        self.requests = 0
        self.before_answer: Callable[[list[str]], None] | None = None
        self.usage_per_image = usage_per_image
        """``(prompt, completion)`` tokens the fake endpoint reports per image; ``None``: no usage."""

    def _accuracy(self, cls: str) -> float:
        if isinstance(self.accuracy, Mapping):
            return float(self.accuracy.get(cls, 1.0))
        return float(self.accuracy)

    def _wrong(self, cls: str) -> str:
        if cls in self.confusion:
            return self.confusion[cls]
        others = [c for c in CLASSES if c != cls]
        return others[0]

    def answer_for(self, crop_id: str) -> str | None:
        """The class this VLM names for ``crop_id``; ``None`` for a failed request."""
        if crop_id in self.answers:
            return self.answers[crop_id]
        if unit(self.seed, 'fail', crop_id) < self.fail_rate:
            return None
        cls = self.truth[crop_id]
        return cls if unit(self.seed, 'right', crop_id) < self._accuracy(cls) else self._wrong(cls)

    async def label_or_propose_batch(
        self, crops: list[Any], _class_names: list[str], *, class_catalog: Any = None
    ) -> list[VlmClassPrediction]:
        del class_catalog
        ids = [c.img_id for c in crops]
        if self.usage_per_image is not None:
            from src.services.labeling.vlm_usage import record_call

            prompt, completion = self.usage_per_image
            await record_call(
                endpoint_name='fake',
                source=None,
                payload={},
                response={
                    'usage': {
                        'prompt_tokens': prompt * len(ids),
                        'completion_tokens': completion * len(ids),
                    }
                },
            )
        self.asked.extend(ids)
        self.requests += 1
        if self.before_answer is not None:
            self.before_answer(ids)
        await asyncio.sleep(0)
        out = []
        for crop_id in ids:
            name = self.answer_for(crop_id)
            if name is None:
                out.append(
                    VlmClassPrediction(
                        img_id=crop_id, class_name='', confidence='low', failure='request_failed'
                    )
                )
            else:
                out.append(VlmClassPrediction(img_id=crop_id, class_name=name, confidence='high'))
        return out


@dataclass
class World:
    """Items in candidate clusters, each with a true class and an embedding near its class.

    A cluster is named by its display number (what a node path ``r<number>`` carries). The
    world serves its clusters as a partition of a project with :meth:`serve`, which stamps the
    partition fields on the items the way the projection does.
    """

    registry: InMemoryRegistry
    os: QueryFakeOpenSearch = field(default_factory=lambda: QueryFakeOpenSearch({ITEMS: {}}))
    truth: dict[str, str] = field(default_factory=dict)
    number_of: dict[str, int] = field(default_factory=dict)
    """Display number of each crop's cluster."""
    uids: dict[int, uuid.UUID] = field(default_factory=dict)
    """Cluster uid of each display number, set when the world is served."""
    served: dict[uuid.UUID, uuid.UUID] = field(default_factory=dict)
    """Partition id the world serves, per project."""
    write_double: Any = None
    """The propagation write as this world's documents take it (set by :func:`make_world`)."""
    written_by_double: Any = None
    """The read of what a loop already propagated, over the same documents."""
    assist_answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    """The assist answer rows the chunk wrote, by crop id (the last write wins)."""

    def add_item(self, crop_id: str, cluster: int, truth: str, **fields: Any) -> None:
        axis = CLASSES.index(truth)
        rng = np.random.default_rng(int(unit('emb', crop_id) * 2**31))
        vector = np.zeros(8)
        vector[axis] = 1.0
        vector = vector + rng.normal(0, 0.03, 8)
        doc: dict[str, Any] = {
            'crop_id': crop_id,
            'image_id': f'img-{crop_id}',
            'image_path': '/data/frame.jpg',
            'bbox_norm': [0.1, 0.1, 0.9, 0.9],
            'class_id': None,
            'class_name': None,
            'class_source': 'item_proposal',
            'label_source': None,
            'class_validated': False,
            'region_boxes': copy.deepcopy(BOXES),
            'pe_embedding': vector.tolist(),
            'updated_at': '2026-10-01T00:00:00+00:00',
        }
        doc.update(fields)
        self.os.docs(ITEMS)[crop_id] = doc
        self.truth[crop_id] = truth
        self.number_of[crop_id] = cluster

    def add_cluster(self, cluster: int, mix: Mapping[str, int], *, prefix: str) -> list[str]:
        ids = []
        for cls, count in mix.items():
            for i in range(count):
                crop_id = f'{prefix}-{cls}-{i:04d}'
                self.add_item(crop_id, cluster, cls)
                ids.append(crop_id)
        return ids

    def serve(self, env: LoopEnv) -> uuid.UUID:
        """Record the world's clusters as the ready, serving partition of ``env``'s project and
        stamp the items with it (once per project). Display numbers are the world's own."""
        if env.project in self.served:
            return self.served[env.project]
        numbers = sorted(set(self.number_of.values()))
        with psycopg.connect(env.pg.conninfo('super'), autocommit=True) as conn:
            partition = make_partition(conn, env.project)
            for number in numbers:
                uid = make_identity(conn, env.project)
                self.uids[number] = uid
                conn.execute(
                    'INSERT INTO partition_clusters (partition_id, cluster_uid, display_no, '
                    "transition, size) VALUES (%s, %s, %s, 'new', %s)",
                    (
                        partition,
                        uid,
                        number,
                        sum(1 for n in self.number_of.values() if n == number),
                    ),
                )
            with conn.cursor() as cur:
                cur.executemany(
                    'INSERT INTO cluster_memberships (partition_id, subject_key, cluster_uid, state) '
                    'VALUES (%s, %s, %s, %s)',
                    [
                        (
                            partition,
                            subject_key,  # a stand-in: the fake world has no item keys
                            self.uids[n],
                            self.doc(key).get('cluster_state', 'assigned'),
                        )
                        for subject_key, (key, n) in enumerate(self.number_of.items(), start=1)
                    ],
                )
            conn.execute(
                "UPDATE cluster_partitions SET status = 'ready' WHERE id = %s", (partition,)
            )
            conn.execute(
                'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
                "serving_partition_id, pending_partition_id, updated_by) VALUES (%s, 'item', "
                "'class', 'f', %s, %s, 'test')",
                (env.project, partition, partition),
            )
        self._stamp(partition)
        self.served[env.project] = partition
        return partition

    def _stamp(self, partition: uuid.UUID) -> None:
        for key, number in self.number_of.items():
            doc = self.os.docs(ITEMS)[key]
            doc.update(
                cluster_partition_id=str(partition),
                cluster_uid=str(self.uids[number]),
                cluster_state=doc.get('cluster_state', 'assigned'),
                cluster_assigned_by='run',
            )

    def reader(self, env: LoopEnv, record: LoopRecord) -> PartitionReader:
        """The loop's real reader over this world, bound to the partition the run pinned (none
        yet on a first slice, which pins the serving one)."""
        self.serve(env)
        return PartitionReader.for_run(
            self.os,
            record.sessions,
            project=env.project,
            pinned=record.run.pinned,
        )

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self.os.docs(ITEMS))

    def restore(self, docs: dict[str, dict[str, Any]]) -> None:
        self.os.store[ITEMS] = copy.deepcopy(docs)
        self.os.seq.clear()
        # A snapshot taken before the world was served has no partition stamp; the partition rows
        # live in PostgreSQL and survive the restore, so the items get the stamp back.
        for partition in self.served.values():
            self._stamp(partition)

    def doc(self, crop_id: str) -> dict[str, Any]:
        return self.os.docs(ITEMS)[crop_id]

    def class_id(self, name: str) -> int:
        return next(c.class_id for c in self.registry.load().classes if c.class_name == name)


class WorldRoots:
    """``root_of`` over the world's own cluster assignment, for tests of propagation alone."""

    def __init__(self, world: World) -> None:
        self.world = world

    async def root_of(self, ids: Any) -> dict[str, str]:
        return {i: root_path(self.world.number_of[i]) for i in ids if i in self.world.number_of}


def make_world(monkeypatch: pytest.MonkeyPatch) -> World:
    """A world whose registry holds :data:`CLASSES`, installed as the bound project's. The record
    is the database's own tests: here a propagation's write is a double that applies the same
    rule to the documents (``_propagation_builder`` is tested on its own)."""
    from src.services.curation.assist_loop import propagate

    registry = InMemoryRegistry()
    for name in CLASSES:
        registry.add(name)
    use_registry(registry)
    world = World(registry)

    async def written(ids: list[str], label: Any, _job_id: Any) -> Any:
        landed: list[str] = []
        locked = 0
        for crop_id in ids:
            doc = world.doc(crop_id)
            if (
                doc.get('class_validated')
                or doc.get('test_holdout')
                or doc.get('class_excluded')
                or str(doc.get('class_source') or '').startswith('human')
            ):
                locked += 1
                continue
            doc.update(
                class_id=label.class_id,
                class_name=label.class_name,
                class_source='assist_propagated',
                class_validated=False,
                class_detector_version=label.run_id,
            )
            landed.append(crop_id)
        # the node row's label_op_id is a foreign key: the double records the operation's row too
        project = current_project_id()
        async with db.async_session_factory()() as session, db.project_tx(session, project):
            op_id = await open_operation(
                session,
                project,
                kind='assist_loop_propagate',
                created_by=label.writer,
                params={'selected': len(ids)},
            )
        return propagate._Written(landed, locked, str(op_id))

    async def written_by(ids: Any, writer: str) -> set[str]:
        run_id = writer.partition(':')[2]
        return {
            i
            for i in ids
            if world.doc(i).get('class_source') == 'assist_propagated'
            and world.doc(i).get('class_detector_version') == run_id
        }

    async def read_crops(ids: Any) -> dict[str, CropSource]:
        found: dict[str, CropSource] = {}
        for n, crop_id in enumerate(sorted(set(ids))):
            doc = world.os.docs(ITEMS).get(crop_id)
            if doc is None:
                continue
            photo = PhotoSource(n, doc['image_id'], 'a/frame.jpg', 1, '00', None, 10, 10)
            found[crop_id] = CropSource(
                photo,
                n,
                tuple(doc['bbox_norm']),
                doc.get('detector_class_name'),
                doc.get('detector_confidence'),
            )
        return found

    async def write_opinions(_ctx: Any, rows: Mapping[str, dict[str, Any]], _crops: Any) -> int:
        # The record's rule is the fold's (tests/domain/test_vlm_opinion_locks.py): a matched
        # answer is this world's class, any other outcome changes no class.
        for crop_id, row in rows.items():
            if row['outcome'] == 'matched':
                world.doc(crop_id).update(
                    class_id=row['class_id_hint'], class_name=row['class_name'], class_source='vlm'
                )
        return len(rows)

    async def write_answers(_meta: Any, rows: Mapping[str, dict[str, Any]], _crops: Any) -> int:
        world.assist_answers.update(rows)
        return len(rows)

    async def split_by_class_lock(ids: Any) -> tuple[list[str], list[str]]:
        # the columns of CLASS_LOCKED, over this world's documents
        found = [i for i in dict.fromkeys(ids) if i in world.os.docs(ITEMS)]
        locked = [
            i
            for i in found
            if world.doc(i).get('class_validated')
            or world.doc(i).get('test_holdout')
            or str(world.doc(i).get('class_source') or '').startswith('human')
        ]
        return [i for i in found if i not in locked], locked

    from src.services.curation import vlm_class_batch
    from src.services.curation.assist import chunk
    from src.services.curation.assist_loop import audit

    monkeypatch.setattr(chunk, 'write_assist_answers', write_answers)
    monkeypatch.setattr(chunk, 'split_by_class_lock', split_by_class_lock)
    monkeypatch.setattr(
        vlm_class_batch,
        'derived_photo',
        lambda p: DerivedPhoto(p.image_id, f'/data/{p.image_id}.jpg'),
    )
    monkeypatch.setattr(chunk, 'read_crops', read_crops)
    monkeypatch.setattr(chunk, 'write_vlm_opinions', write_opinions)
    monkeypatch.setattr(audit, 'read_crops', read_crops)
    world.write_double = written
    world.written_by_double = written_by
    monkeypatch.setattr(propagate, '_write_recorded', written)
    monkeypatch.setattr(propagate, '_written_by', written_by)
    return world


SLUG = 'loop-test'


@dataclass
class LoopEnv:
    """A project, and where a run's blobs go; runs are made with :meth:`new_run`."""

    pg: PgDatabase
    project: uuid.UUID
    slug: str
    store: RootedStore

    @classmethod
    def make(cls, pg: PgDatabase, tmp_path: Path) -> LoopEnv:
        slug = f'loop-{uuid.uuid4().hex[:8]}'
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            project = make_project(conn, slug)
        # the OCC writers read the project's live embedding spaces to exclude its vectors
        seed_default_spaces(pg, project)
        return cls(pg, project, slug, RootedStore({'projects': tmp_path}))

    @contextmanager
    def bound(self, engine: AsyncEngine) -> Iterator[None]:
        """What a job's entry point binds before the handler runs: its own engine and its project."""
        cfg = base_curation_config()
        # The project's database row (slug, id) for the registry lookups; the in-memory store
        # keeps its documents under the default index names, so those are the resources.
        record = dataclasses.replace(
            new_project_record(self.slug, cfg),
            id=self.project,
            resources=resources_for_new('default', cfg),
        )
        with bind_async_engine(engine), bind_project(record):
            yield

    def new_run(
        self,
        *,
        max_crops: int = 100_000,
        max_requests: int | None = None,
        max_wall_s: float | None = None,
        images_per_call: int = 4,
        vlm_concurrency: int = 4,
        audit_max_crops: int = 500,
    ) -> RunRef:
        """A running job (fencing token 1) with its run and budget rows."""
        limits = BudgetLimits.from_request(
            max_vlm_crops=max_crops,
            max_vlm_requests=max_requests,
            max_wall_s=max_wall_s,
            images_per_call=images_per_call,
            vlm_concurrency=vlm_concurrency,
            audit_max_crops=audit_max_crops,
        )
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            run = make_loop_run(conn, self.project)
            job = conn.execute(  # type: ignore[index]
                'SELECT job_id FROM assist_loop_runs WHERE id = %s', (run,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO assist_loop_iterations (run_id, ordinal, status) VALUES (%s, 1, 'open')",
                (run,),
            )
            conn.execute(
                "UPDATE jobs SET status = 'running', fencing_token = 1, attempt = 1, "
                "owner = 'test', started_at = now(), heartbeat_at = now(), "
                "lease_expires_at = now() + interval '1 hour' WHERE id = %s",
                (job,),
            )
        return RunRef(run, job, 1, limits)

    async def sessions_for(self, engine: Any) -> Callable[[], Any]:
        @asynccontextmanager
        async def sessions() -> AsyncIterator[AsyncSession]:
            async with (
                AsyncSession(engine, expire_on_commit=False) as session,
                db.project_tx(session, self.project),
            ):
                yield session

        return sessions


@dataclass
class RunRef:
    run_id: uuid.UUID
    job_id: uuid.UUID
    token: int
    limits: BudgetLimits
    cancel: bool = False
    pause: bool = False
    seeded: bool = False


@dataclass
class Run:
    outcome: LoopOutcome
    record: LoopRecord
    budget: LoopBudget
    ref: RunRef


def loop_params(**over: Any) -> LoopParams:
    options: dict[str, Any] = {
        'seed': 0,
        'theta': 0.9,
        'alpha': 0.05,
        'max_dissent': 1,
        'max_depth': 3,
        'branching': 4,
        'min_node_size': 40,
        'node_concurrency': 4,
        'images_per_call': 4,
        'on_budget': 'complete',
    }
    options.update(over)
    return LoopParams(**options)


async def noop_progress(*_a: Any) -> None:
    return None


async def build_deps(
    world: World,
    vlm: FakeVlm,
    lp: LoopParams,
    record: LoopRecord,
    budget: LoopBudget,
    *,
    vlm_concurrency: int = 4,
    reader: RootReader,
    audit: AuditParams | None = None,
    judge: FakeVlm | None = None,
) -> LoopDeps:
    """The loop's dependencies over the fake world and the fake VLMs."""
    ctx = await class_context(vlm, revision=None)
    meta = RunMeta(
        run_id=record.loop_id,
        created_at=CREATED_AT,
        vlm_endpoint=vlm.identity.endpoint_ref,
        vlm_model=vlm.identity.model,
        prompt_pack=GENERIC_ITEM_PACK.name,
        prompt_pack_revision=None,
    )
    deps = LoopDeps(
        opensearch=world.os,
        reader=reader,
        embedding_field='pe_embedding',
        asker=VlmAsker(
            world.os,
            ctx,
            meta,
            images_per_call=lp.images_per_call,
            semaphore=asyncio.Semaphore(vlm_concurrency),
        ),
    )
    if audit is not None and judge is not None:
        deps.auditor = Auditor(
            record,
            budget,
            AuditJudge(
                world.os,
                await class_context(judge, revision=None),
                images_per_call=lp.images_per_call,
                semaphore=asyncio.Semaphore(vlm_concurrency),
            ),
            audit,
            seed=lp.seed,
        )
    return deps


async def run_bound[T](env: LoopEnv, awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` as a job body runs: on its own engine, with the project bound."""
    engine = create_async_engine(env.pg.url('app'), poolclass=NullPool)
    try:
        with env.bound(engine):
            return await awaitable
    finally:
        await engine.dispose()


async def drive(
    world: World,
    env: LoopEnv,
    vlm: FakeVlm,
    *,
    ref: RunRef | None = None,
    max_crops: int = 100_000,
    max_requests: int | None = None,
    max_wall_s: float | None = None,
    vlm_concurrency: int = 4,
    scope: PartitionScope | None = None,
    clock: Callable[[], float] | None = None,
    wrap_reader: Callable[[PartitionReader], RootReader] | None = None,
    audit: AuditParams | None = None,
    judge: FakeVlm | None = None,
    audit_max_crops: int = 500,
    slice_due: Callable[[], bool] | None = None,
    arm: Callable[[LoopRecord], None] | None = None,
    **params: Any,
) -> Run:
    """Run one slice of a loop (a new one, or ``ref``'s) to its stop."""
    lp = loop_params(**params)
    ref = ref or env.new_run(
        max_crops=max_crops,
        max_requests=max_requests,
        max_wall_s=max_wall_s,
        images_per_call=lp.images_per_call,
        vlm_concurrency=vlm_concurrency,
        audit_max_crops=audit_max_crops,
    )
    engine = create_async_engine(env.pg.url('app'), poolclass=NullPool)
    binding = ExitStack()
    binding.enter_context(env.bound(engine))
    # two worlds in one test: each slice writes into its own world's documents
    binding.enter_context(patch.object(propagate_module, '_write_recorded', world.write_double))
    binding.enter_context(patch.object(propagate_module, '_written_by', world.written_by_double))
    try:
        sessions = await env.sessions_for(engine)
        async with sessions() as session:
            row = await session.run_sync(lambda s: rows.run_by_id(s, ref.run_id))
            if not ref.seeded:
                await session.run_sync(
                    lambda s: budget_repo.seed_budgets(s, ref.run_id, ref.limits.seed())
                )
                ref.seeded = True
        assert row is not None
        row = replace_run(row, seed=lp.seed)
        record = LoopRecord(
            sessions,
            row,
            token=ref.token,
            snapshots=SnapshotStore(SLUG, ref.run_id, store=env.store),
        )
        if arm is not None:
            arm(record)
        budget = LoopBudget(record, **({'clock': clock} if clock else {}))
        await budget.start_slice()
        real = world.reader(env, record)
        deps = await build_deps(
            world,
            vlm,
            lp,
            record,
            budget,
            vlm_concurrency=vlm_concurrency,
            reader=wrap_reader(real) if wrap_reader else real,
            audit=audit,
            judge=judge,
        )
        control = RunControl(
            cancelled=lambda: ref.cancel,
            paused=lambda: ref.pause,
            slice_due=slice_due or (lambda: False),
            progress=noop_progress,
        )
        loop_run = await prepare(
            record,
            lp,
            deps,
            budget,
            scope or PartitionScope(cluster_uids=None, min_root_size=40),
            control,
        )
        outcome = await schedule(loop_run)
        await finish(loop_run, outcome)
        return Run(outcome, record, budget, ref)
    finally:
        binding.close()
        await engine.dispose()


def replace_run(row: rows.RunRow, **over: Any) -> rows.RunRow:
    return dataclasses.replace(row, **over)


def decisions(record: LoopRecord) -> dict[str, str]:
    """Final decision kind per node path."""
    return {
        path: node.decision['kind']
        for path, node in record.tree.nodes.items()
        if node.decision is not None and node.step == 'done'
    }


async def reload(env: LoopEnv, ref: RunRef) -> LoopRecord:
    """A fresh record over the run's rows, as a new slice would load them."""
    engine = create_async_engine(env.pg.url('app'), poolclass=NullPool)
    try:
        sessions = await env.sessions_for(engine)
        async with sessions() as session:
            row = await session.run_sync(lambda s: rows.run_by_id(s, ref.run_id))
        assert row is not None
        record = LoopRecord(
            sessions,
            row,
            token=ref.token,
            snapshots=SnapshotStore(SLUG, ref.run_id, store=env.store),
        )
        await record.load()
        return record
    finally:
        await engine.dispose()


def propagated_ids(record: LoopRecord) -> dict[str, list[str]]:
    import asyncio as _a

    return {
        path: sorted(_a.run(record.written_ids(node)))
        for path, node in record.tree.nodes.items()
        if node.propagated is not None
    }


def without_times(value: Any) -> Any:
    """``value`` with every timestamp key (``at``, ``*_at``, ``wall_s``) dropped, recursively."""
    if isinstance(value, dict):
        return {
            k: without_times(v)
            for k, v in value.items()
            if k not in ('at', 'wall_s') and not k.endswith('_at')
        }
    if isinstance(value, list):
        return [without_times(v) for v in value]
    return value


def counts_of(env: LoopEnv, run: Run) -> dict[str, Any]:
    """The iteration row's counts (the per-level rows and totals the status routes serve)."""
    import psycopg

    with psycopg.connect(env.pg.conninfo('super'), autocommit=True) as conn:
        found = conn.execute(
            'SELECT counts FROM assist_loop_iterations WHERE run_id = %s', (run.ref.run_id,)
        ).fetchone()
    assert found is not None
    return dict(found[0])
