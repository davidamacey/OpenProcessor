"""A multi-project world for combine tests on the record (db tests, a real migrated database).

Every project has its real ``projects`` row, default embedding spaces and vector tables. A source
is seeded through the production paths, never by inserting rows: photos through the ingest commit
(``CurationIngestService.ingest_one`` with the engine fakes of the import harness), a person's edits
through ``run_act`` (the harness's ``person_label``, ``person_holdout``), a drawn item through
``create_drawn_item``, import labels, splits and negative frames through a real dataset import.

``run_job`` runs the combine job body as a worker does after ``start`` created the target: the
preview, the plan documents, then ``run_combine`` over a recording job context.
"""

from __future__ import annotations

import dataclasses
import io
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from _records_world import _create_vector_tables, make_project_row, project_lock_key
from curation.dataset_import import harness as import_harness
from curation.dataset_import.harness import Harness, map_all, write_yolo_splits
from curation.engine_answer import DEFAULT_CANVAS
from curation.engine_fakes import Engine
from fixtures.job_rows import insert_row, seed_default_spaces, sql
from PIL import Image
from psycopg.types.json import Jsonb

from src.clients import photo_path
from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, new_project_record
from src.services.classes import registry as class_registry
from src.services.curation.image_item_write import create_drawn_item
from src.services.curation.location_policy_store import get_location_policy
from src.services.embedding_spaces import resolve
from src.services.projects import lifecycle, registry as registry_module
from src.services.projects.combine.models import CombineRequest
from src.services.projects.combine.runs import holdout_column
from src.services.projects.registry import ProjectRegistry


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from src.domain.capture_metadata import CaptureMetadata
    from src.services.projects.registry import ProjectSource
    from src.tasks.runtime.context import JobContext

DET_SCORE = 0.9
SIDE = 64
_COUNTS = {
    'photos': 'SELECT count(*) FROM photos WHERE project_id = %s',
    'items': 'SELECT count(*) FROM items WHERE project_id = %s',
    'claims': 'SELECT count(*) FROM claims WHERE project_id = %s',
    'photo_provenance': 'SELECT count(*) FROM photo_provenance WHERE project_id = %s',
}


class StubRegistry(ProjectRegistry):
    """The project registry over a fixed set of records."""

    def __init__(self, records: dict[str, ProjectRecord]) -> None:
        super().__init__(cast('ProjectSource', lambda: None))
        self.records = records

    async def ensure_fresh(self) -> None:
        return None

    def get(self, slug: str) -> ProjectRecord | None:
        return self.records.get(slug)

    async def lookup(self, slug: str) -> ProjectRecord | None:
        return self.records.get(slug)

    def snapshot(self) -> dict[str, ProjectRecord]:
        return dict(self.records)


async def _no_capacity(_client: Any) -> list[dict[str, str]]:
    return []


class BoxesEngine(Engine):
    """An engine whose detections are the boxes a test sets (fractions of the detector canvas): a
    square photo gets them back unchanged, so a spec's box is the item's box."""

    def __init__(self) -> None:
        super().__init__('ok', {})
        self.read_sizes = True
        self.det_class = 0
        self.boxes: list[tuple[float, float, float, float]] = []

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> Any:
        self.detections = np.array(
            [
                [
                    x1 * DEFAULT_CANVAS,
                    y1 * DEFAULT_CANVAS,
                    x2 * DEFAULT_CANVAS,
                    y2 * DEFAULT_CANVAS,
                    DET_SCORE,
                    self.det_class,
                ]
                for x1, y1, x2, y2 in self.boxes
            ],
            np.float32,
        ).reshape(-1, 6)
        return await super().infer(model, inputs, outputs, **kw)


def square_jpeg(seed: int) -> bytes:
    """A decodable square JPEG whose bytes differ per ``seed`` (the same seed in two projects is
    the same content)."""
    buf = io.BytesIO()
    Image.new('RGB', (SIDE, SIDE), color=(seed * 7 % 256, seed * 13 % 256, seed * 29 % 256)).save(
        buf, format='JPEG'
    )
    return buf.getvalue()


class RecordWorld:
    """Projects on the test database, each seeded and read through its own bound harness."""

    def __init__(self, tmp_path: Path, monkeypatch: Any, pg: Any) -> None:
        self.tmp = tmp_path
        self.pg = pg
        self.monkeypatch = monkeypatch
        import_harness.PG = pg
        self.records: dict[str, ProjectRecord] = {}
        self.registry = StubRegistry(self.records)
        monkeypatch.setattr(registry_module, '_REGISTRY', self.registry)
        # no search cluster: the shard-budget check of the target answers nothing
        monkeypatch.setattr(lifecycle, '_capacity_error_or_warning', _no_capacity)
        self._harnesses: dict[str, Harness] = {}
        self._seed = 0
        self.settled: list[bool] = []
        """What each ``settle`` of a ``run_job`` was told (``True`` finished, ``False`` failed),
        a refused one included."""

    # ------------------------------------------------------------ projects

    async def project(
        self, slug: str, classes: list[str], *, status: str = 'active'
    ) -> ProjectRecord:
        """A project with its row, default spaces, vector tables and ``classes`` (class ids in
        list order, so two projects can number one name differently)."""
        record = new_project_record(slug, base_curation_config(), status=status)  # type: ignore[arg-type]
        data = self.tmp / 'projects_data' / slug
        resources = dataclasses.replace(
            record.resources,
            class_registry_path=data / 'class_registry.json',
            upload_root=self.tmp / 'uploads' / slug,
            project_state_dir=self.tmp / 'state' / 'projects' / slug,
            export_root=data / 'exports',
        )
        resources.upload_root.mkdir(parents=True, exist_ok=True)
        resources.project_state_dir.mkdir(parents=True, exist_ok=True)
        project_id = make_project_row(self.pg, slug)
        seed_default_spaces(self.pg, project_id)
        lock_key = project_lock_key(self.pg, project_id)
        await _create_vector_tables(lock_key, project_id)
        resolve.clear_cache()
        record = dataclasses.replace(record, resources=resources, id=project_id, lock_key=lock_key)
        self.records[slug] = record
        with self.bound(slug) as harness:
            harness.registry.seed(list(classes))
            harness.sync_classes()
        return record

    @contextmanager
    def bound(self, slug: str) -> Iterator[Harness]:
        """``slug`` bound as the current project, with the harness that seeds and reads it."""
        record = self.records[slug]
        with bind_project(record):
            harness = self._harnesses.get(slug)
            if harness is None:
                harness = Harness(self.tmp, self.monkeypatch, root=self.tmp)
                harness.engine = BoxesEngine()
                harness.engine.embed_dim = harness.pe.dim
                harness.service.frame_engine = harness.engine
                # a photo's position is kept as the project's policy says (the factory's wiring)
                self.monkeypatch.setattr(harness.service, '_location_policy', get_location_policy)
                # the class routes' services (a drawn item's class lookup) resolve the slug's registry
                self.monkeypatch.setitem(class_registry._registries, slug, harness.registry)
                self._harnesses[slug] = harness
            self.monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: harness.front)
            yield harness

    def registry_ids(self, slug: str) -> dict[str, int]:
        """The project's class ids by name, as the class rows hold them."""
        rows = sql(
            self.pg,
            'SELECT name, class_id FROM project_classes WHERE project_id = %s',
            self.records[slug].id,
        )
        return dict(rows)

    # -------------------------------------------------------------- images

    def next_seed(self) -> int:
        self._seed += 1
        return self._seed

    async def add_image(
        self,
        slug: str,
        *,
        seed: int | None = None,
        items: list[dict[str, Any]] | None = None,
        data: bytes | None = None,
        uploaded: bool = False,
        capture: CaptureMetadata | None = None,
    ) -> tuple[str, list[str]]:
        """Ingest a real file as ``slug``'s photo, the detector finding one box per spec, then a
        person's edits per spec. Returns the image id and the crop id of each spec in order.

        A spec takes ``bbox`` (x1, y1, x2, y2), ``cls`` (a person labels the item with that class
        name), ``holdout`` (a person freezes it). ``seed`` fixes the bytes, ``data`` replaces them.
        ``uploaded`` stores the file where a dataset import keeps its copy (the project's own
        upload folder, key ``source/project_state/<slug>/uploads/...``); ``capture`` is what the
        front's capture reader answers for the file."""
        specs = items or []
        seed = self.next_seed() if seed is None else seed
        if uploaded:
            path = self.records[slug].resources.project_state_dir / 'uploads' / 'datasets' / 'x1'
            path = path / f'seed_{seed}.jpg'
        else:
            path = self.tmp / 'files' / slug / f'seed_{seed}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(square_jpeg(seed) if data is None else data)
        with self.bound(slug) as harness:
            before = set(harness.photo_keys)
            engine = harness.engine
            assert isinstance(engine, BoxesEngine)
            engine.boxes = [tuple(s['bbox']) for s in specs]
            photo = harness.photo(path)
            if capture is not None:
                harness.front.captures[photo.key] = capture
            result = await harness.service.ingest_one(photo, str(path.resolve()))
            assert result.status == 'success', result
            (image_id,) = set(harness.photo_keys) - before
            by_box = {
                tuple(round(v, 3) for v in d['bbox_norm']): crop
                for crop, d in harness.items.items()
                if d['image_id'] == image_id
            }
            crops = [by_box[tuple(round(v, 3) for v in s['bbox'])] for s in specs]
            for crop, spec in zip(crops, specs, strict=True):
                if spec.get('cls'):
                    await harness.person_label([crop], spec['cls'])
                if spec.get('holdout'):
                    await harness.person_holdout([crop])
        return image_id, crops

    async def draw(self, slug: str, image_id: str, bbox: list[float], cls: str) -> str:
        """A person draws an item with no detection behind it; its crop id."""
        with self.bound(slug) as harness:
            harness.sync_classes()
            drawn = await create_drawn_item(
                image_id=image_id, bbox=bbox, class_name=cls, request_id=uuid.uuid4()
            )
        return str(drawn.item['crop_id'])

    async def import_dataset(
        self, slug: str, splits: dict[str, dict[str, list[str] | None]], names: list[str]
    ) -> None:
        """A real YOLO import: ``splits`` maps a split name to ``{stem: label rows}`` (``[]`` is a
        reviewed negative frame, ``None`` no label file). Classes the project lacks are created."""
        root = self.tmp / 'datasets' / slug / uuid.uuid4().hex[:8]
        write_yolo_splits(root, names=names, splits=splits)
        with self.bound(slug) as harness:
            request = harness.request(root, map_all(harness.registry, *names))
            await harness.run(request)

    # --------------------------------------------------------------- reads

    def items(self, slug: str) -> dict[str, dict[str, Any]]:
        """The visible items by crop id, in the harness's field names."""
        with self.bound(slug) as harness:
            return harness.items

    def images(self, slug: str) -> dict[str, dict[str, Any]]:
        """The photos by image id, with the import's provenance row."""
        with self.bound(slug) as harness:
            return harness.images

    def embedded(self, slug: str) -> set[str]:
        """The crop ids that have an item vector in the project."""
        with self.bound(slug) as harness:
            return harness.embedded_items()

    def snapshot(self, slug: str) -> dict[str, Any]:
        """What a read of the project must leave alone: row counts and a digest of the folded
        items (a source is compared before and after a combine)."""
        project = self.records[slug].id
        counts = {
            name: sql(self.pg, statement, project)[0][0] for name, statement in _COUNTS.items()
        }
        state = sql(
            self.pg,
            "SELECT md5(string_agg(concat_ws('|', item_key, class_id, class_source, "
            "class_validated, excluded, holdout, bbox::text), ',' ORDER BY item_key)) "
            'FROM item_state WHERE project_id = %s',
            project,
        )[0][0]
        return {**counts, 'item_state': state}

    # ------------------------------------------------------------- request

    def request(
        self,
        sources: list[str],
        mapping: dict[str, list[dict[str, Any]]],
        *,
        target: str = 'combined',
        **extra: Any,
    ) -> CombineRequest:
        include = extra.pop('include', {})
        return CombineRequest.model_validate(
            {
                'target': {'slug': target, 'display_name': target},
                'sources': [
                    {'project': s, 'include': {'label_states': include.get(s, 'all')}}
                    for s in sources
                ],
                'class_mapping': mapping,
                **extra,
            }
        )


class KilledError(Exception):
    """A worker that died between a page's commit and its checkpoint."""


class FakeJobContext:
    """The slice of ``JobContext`` the combine body uses, recording what it writes.

    ``cancel_after`` cancels once that many checkpoints were written (a cancel request the
    heartbeat would have delivered); ``kill_at`` raises :class:`KilledError` in the checkpoint of that
    number (counted from 1), before it is recorded; ``resume_from`` is the cursor a previous
    attempt left."""

    def __init__(
        self,
        params: dict[str, Any],
        *,
        job_id: uuid.UUID,
        project_id: uuid.UUID,
        project_slug: str,
        resume_from: Any = None,
        cancel_after: int | None = None,
        kill_at: int | None = None,
    ) -> None:
        self.job_id = job_id
        self.project_id = project_id
        self.project_slug = project_slug
        self.params = params
        self.resume_from = resume_from
        self.cursor: Any = resume_from
        self.checkpoints: list[Any] = []
        self.stages: list[str | None] = []
        self.progress_calls: list[tuple[int, int | None]] = []
        self.lease_lost = False
        self._cancel_after = cancel_after
        self._kill_at = kill_at
        self._tries = 0

    def cancelled(self) -> bool:
        return self._cancel_after is not None and len(self.checkpoints) >= self._cancel_after

    def lost(self) -> bool:
        return self.lease_lost

    async def progress(
        self,
        done: int,
        total: int | None = None,
        stage: str | None = None,
        counters: Any = None,
        *,
        force: bool = False,
    ) -> None:
        del counters, force
        self.stages.append(stage)
        self.progress_calls.append((done, total))

    async def checkpoint(self, cursor: Any) -> None:
        self._tries += 1
        if self._kill_at == self._tries:
            raise KilledError
        self.cursor = cursor
        self.checkpoints.append(cursor)


@dataclasses.dataclass
class Run:
    """How one run of the body ended: its context, its result (``None`` when it stopped) and the
    error it raised, if any."""

    ctx: FakeJobContext
    params: dict[str, Any]
    document: dict[str, Any]
    target: ProjectRecord
    result: dict[str, Any] | None
    error: BaseException | None = None

    @property
    def status(self) -> str:
        if self.error is not None:
            return 'failed'
        if self.result is None:
            return 'cancelled' if self.ctx.cancelled() else 'stopped'
        return 'completed'

    @property
    def report(self) -> dict[str, Any]:
        return (self.result or {}).get('report', {})


async def run_job(
    world: RecordWorld,
    request: CombineRequest,
    *,
    resume: Run | None = None,
    cancel_after: int | None = None,
    kill_at: int | None = None,
    lease_lost: bool = False,
    settle_error: Exception | None = None,
    location_policy: str = 'store',
) -> Run:
    """Preview, plan and run the job body as a worker does once ``start`` created the target: the
    target (``building``), its ``jobs`` row and its ``combine_runs`` row are made here, the
    lifecycle writes and the queueing are not part of the body. ``resume``: the earlier run to
    continue from its checkpoint, on its own plan and job."""
    from src.services.projects.combine import service
    from src.services.projects.combine.execute import load_plan, plan_documents, run_combine

    if resume is None:
        result, analysis = await service.preview(None, request)
        assert result.ok, result.errors
        assert analysis is not None
        params, document = plan_documents(analysis, result.preview_sha)
        sources = analysis.records
        target = await world.project(request.target.slug, [], status='building')
        assert target.id is not None
        # the body creates the target's classes itself, through the production registry
        world.monkeypatch.setattr(class_registry, '_project_ids', {})  # ids of earlier tests' rows
        world.monkeypatch.setitem(
            class_registry._registries, target.slug, class_registry.ClassRegistry(target.slug)
        )
        job_id = insert_row(world.pg, target.id, 'running', kind='combine')
        sql(
            world.pg,
            'INSERT INTO combine_runs (job_id, target_project_id, holdout_mode, class_mapping) '
            'VALUES (%s, %s, %s, %s)',
            job_id,
            target.id,
            holdout_column(request.holdout),
            Jsonb(document),
        )
        ctx = FakeJobContext(
            params,
            job_id=job_id,
            project_id=target.id,
            project_slug=target.slug,
            cancel_after=cancel_after,
            kill_at=kill_at,
        )
    else:
        params, document, target = resume.params, resume.document, resume.target
        sources = [world.records[s.project] for s in load_plan(params, document).request.sources]
        ctx = FakeJobContext(
            params,
            job_id=resume.ctx.job_id,
            project_id=resume.ctx.project_id,
            project_slug=target.slug,
            resume_from=resume.ctx.cursor,
            cancel_after=cancel_after,
            kill_at=kill_at,
        )

    async def settle(ok: bool) -> None:
        world.settled.append(ok)
        if settle_error is not None:
            raise settle_error

    ctx.lease_lost = lease_lost
    run = Run(ctx, params, document, target, None)
    try:
        run.result = await run_combine(
            cast('JobContext', ctx),
            None,
            plan=load_plan(params, document),
            sources=sources,
            target=target,
            settle=settle,
            location_policy=location_policy,
        )
    except Exception as exc:
        run.error = exc
    return run
