"""Run a real import end to end against the in-memory fakes and a real database.

The harness builds exactly what the job builds (``prepare_import`` -> pinned mapping ->
``ImportContext`` -> ``run_import_job`` -> ``finish``) with the OpenSearch, the frame engine and
PE-encoder I/O boundary faked. The ``dataset_imports`` row and the ledger are real rows in the
test database (a ``db`` test: ``pytestmark = pytest.mark.db``), so a test exercises the
production importer and ledger, not a stand-in.
"""

from __future__ import annotations

import dataclasses
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from _class_registry_fake import InMemoryRegistry
from _content_fake import PhotoFront
from _region_profile_fixture import register_profile
from fixtures.job_rows import sql
from integration.ingest_fakes import FakeModelPool, FakePEEncoder, planted_box_engine
from PIL import Image

from curation.ingest_fakes import bound_recipe
from src.clients import photo_path, photo_path_keys
from src.clients.pe_encoder import PE_EMBEDDING_DIM
from src.config import CurationConfig, DetectionProfile, get_curation_config
from src.config.project_context import current_project_id
from src.db.models.datasets import DatasetImport
from src.domain import claim_builders, claim_builders_region
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.region_edit_rules import BoxEdit
from src.services.curation import region_box_edits
from src.services.curation.dataset_import import rows as import_rows, runner
from src.services.curation.dataset_import.context import ImportContext
from src.services.curation.dataset_import.job import ImportRunError, finish
from src.services.curation.dataset_import.mapping import ClassMappingEntry
from src.services.curation.dataset_import.options import (
    DatasetImportOptions,
    DatasetImportRequest,
    DatasetSource,
)
from src.services.curation.dataset_import.paths import dataset_path_guard
from src.services.curation.dataset_import.prepare import (
    materialize_created_classes,
    pin_project_view,
    prepare_import,
)
from src.services.curation.ingest import CurationIngestService
from src.services.record.human import Act, run_act


PG: Any = None
"""The test database, set by the directory's conftest."""


class FakeRun:
    """The slice of the job context the loop uses: ``cancel_after`` cancels once that many
    progress snapshots were written."""

    def __init__(self, cancel_after: int | None = None) -> None:
        self.snapshots: list[dict[str, Any]] = []
        self._cancel_after = cancel_after

    def cancelled(self) -> bool:
        return self._cancel_after is not None and len(self.snapshots) >= self._cancel_after

    async def progress(
        self,
        done: int,
        total: int | None = None,
        stage: str | None = None,
        counters: Any = None,
        *,
        force: bool = False,
    ) -> None:
        self.snapshots.append(
            {'done': done, 'total': total, 'stage': stage, 'counters': dict(counters or {})}
        )


class _JobState:
    """What the old per-import state file served to a test: status, report, run facts."""

    def __init__(self, handle: ImportHandle) -> None:
        self._handle = handle

    def read(self) -> dict[str, Any]:
        [(report, scan)] = sql(
            PG,
            'SELECT report, scan FROM dataset_imports WHERE id = %s',
            uuid.UUID(self._handle.import_id),
        )
        return {
            **(scan or {}),
            'report': {k: v for k, v in (report or {}).items() if k != 'job_issues'} or None,
            'job_issues': (report or {}).get('job_issues') or [],
            'status': self._handle.status,
            'error': self._handle.error,
        }


class ImportHandle(import_rows.Ledger):
    """One import's ledger (what ``undo_import`` reads) with the facts a test asserts on."""

    def __init__(self, import_id: uuid.UUID) -> None:
        super().__init__(import_rows.project_sessions(), import_id)
        self.status = 'queued'
        self.error: str | None = None
        self.snapshots: list[dict[str, Any]] = []
        self.job = _JobState(self)

    def ledger_rows(self) -> list[dict[str, Any]]:
        found = sql(
            PG,
            'SELECT image_key, status, photo_key, error, detail FROM dataset_import_images '
            "WHERE import_id = %s ORDER BY (detail->>'ord')::int",
            uuid.UUID(self.import_id),
        )
        return [import_rows.legacy_row(*r) for r in found]

    def read_mapping(self) -> dict[str, Any]:
        [(mapping,)] = sql(
            PG, 'SELECT mapping FROM dataset_imports WHERE id = %s', uuid.UUID(self.import_id)
        )
        return dict(mapping)


def write_image(path: Path, size: tuple[int, int] = (100, 100), color: str = 'red') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, color=color).save(path, format='JPEG')


def write_yolo(
    root: Path,
    *,
    names: dict[int, str] | list[str],
    images: dict[str, list[str] | None],
    split: str = 'train',
    extra_yaml: str = '',
) -> None:
    """``images``: stem -> label rows (``None`` = no label file, ``[]`` = a
    reviewed negative)."""
    root.mkdir(parents=True, exist_ok=True)
    items = names.items() if isinstance(names, dict) else enumerate(names)
    names_yaml = '\n'.join(f'  {i}: {n}' for i, n in items)
    (root / 'data.yaml').write_text(f'{split}: images/{split}\n{extra_yaml}names:\n{names_yaml}\n')
    (root / f'labels/{split}').mkdir(parents=True, exist_ok=True)
    for i, (stem, rows) in enumerate(images.items()):
        write_image(
            root / f'images/{split}/{stem}.jpg', color=['red', 'green', 'blue', 'white'][i % 4]
        )
        if rows is not None:
            (root / f'labels/{split}/{stem}.txt').write_text(''.join(r + '\n' for r in rows))


def write_yolo_splits(
    root: Path, *, names: list[str], splits: dict[str, dict[str, list[str] | None]]
) -> None:
    """A YOLO dataset with several splits (``write_yolo`` writes one)."""
    root.mkdir(parents=True, exist_ok=True)
    names_yaml = '\n'.join(f'  {i}: {n}' for i, n in enumerate(names))
    keys = '\n'.join(f'{split}: images/{split}' for split in splits)
    (root / 'data.yaml').write_text(f'{keys}\nnames:\n{names_yaml}\n')
    index = 0
    for split, images in splits.items():
        (root / f'labels/{split}').mkdir(parents=True, exist_ok=True)
        for stem, rows in images.items():
            write_image(
                root / f'images/{split}/{stem}.jpg',
                size=(100 + index, 100),  # distinct bytes per image: no dedup
                color=['red', 'green', 'blue', 'white'][index % 4],
            )
            index += 1
            if rows is not None:
                (root / f'labels/{split}/{stem}.txt').write_text(''.join(r + '\n' for r in rows))


class WidePEEncoder(FakePEEncoder):
    """The ingest fake at the vector tables' width (they hold ``PE_EMBEDDING_DIM`` values,
    the shared fake answers 2)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    async def embed_crops(self, crops: list[Any], max_batch: int = 32) -> Any:
        return np.tile(self._unit(0), (len(crops), 1))

    async def embed_whole_frame_image(self, img: Any) -> Any:
        self.whole_frame_sizes.append(img.size)
        return self._unit(1)

    def _unit(self, axis: int) -> Any:
        vec = np.zeros(self.dim, dtype=np.float32)
        vec[axis] = 1.0
        return vec


class Harness:
    def __init__(
        self, tmp_path: Path, monkeypatch: Any, *, detections: Any = None, root: Path | None = None
    ) -> None:
        from src.services.curation import image_serving

        self.tmp = tmp_path
        import src.config.curation_accessors as curation_config_mod

        monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
        monkeypatch.setenv('OP_SOURCE_ROOT', str((root or tmp_path).resolve()))
        curation_config_mod.base_curation_config.cache_clear()
        monkeypatch.setattr(
            image_serving,
            '_configured_roots',
            lambda config=None: ((root or tmp_path).resolve(),),
        )
        self.registry = InMemoryRegistry(tmp_path)
        self.model_server = FakeModelPool()
        if detections is not None:
            self.model_server = detections
        cfg = get_curation_config()
        self.pe = WidePEEncoder(PE_EMBEDDING_DIM)
        self.cfg = dataclasses.replace(
            cfg if isinstance(cfg, CurationConfig) else CurationConfig(),
        )
        self.profile = DetectionProfile(
            name='primary', detector_model='fake_item_detector', assigns_class=False
        )
        self.service = CurationIngestService(
            model_pool=self.model_server,
            registry=self.registry,
            profile=self.profile,
            pe_encoder=self.pe,
            config=self.cfg,
            recipe=bound_recipe(),
        )
        # the import reads no picture: the front names each file's key and the engine reads it
        front = PhotoFront((root or tmp_path).resolve())
        monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
        self.front = front
        self.engine = planted_box_engine()
        self.engine.embed_dim = self.pe.dim
        self.service.frame_engine = self.engine
        self.guard = dataset_path_guard()
        self.last_store: ImportHandle | None = None
        self.pending: list[str] = []

    def photo(self, path: Path) -> PhotoFile:
        """The stored file at ``path`` as the front describes it, for ``ingest_one``."""
        resolved = path.resolve()
        return PhotoFile(
            photo_path_keys.file_key(str(resolved)), ContentRef.of_bytes(resolved.read_bytes())
        )

    def sync_classes(self) -> None:
        """Write the harness registry's classes into the project's class rows (the fold and the
        claims read ``project_classes``, not the in-memory registry); idempotent."""
        project = current_project_id()
        doc = self.registry.load()
        sql(
            PG,
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, %s) '
            'ON CONFLICT (project_id) DO UPDATE SET next_class_id = EXCLUDED.next_class_id',
            project,
            doc.next_class_id,
        )
        for entry in doc.classes:
            key = re.sub(r'[^a-z0-9_]+', '_', entry.class_name.lower())
            sql(
                PG,
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                'VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING',
                project,
                entry.class_id,
                entry.class_name,
                key,
            )

    def item_keys(self) -> list[int]:
        """The integer keys of every visible item, in key order."""
        return [
            r[0]
            for r in sql(
                PG,
                'SELECT item_key FROM item_state WHERE excluded = false AND project_id = %s '
                'ORDER BY item_key',
                current_project_id(),
            )
        ]

    @property
    def items(self) -> dict[str, dict[str, Any]]:
        """Every item the record shows (excluded ones are gone for a person), by wire crop id, in
        the field names the tests assert on."""
        return self._item_docs(excluded=False)

    @property
    def excluded_items(self) -> dict[str, dict[str, Any]]:
        """The items an exclusion (a newer import's reconcile, a person's delete) hides."""
        return self._item_docs(excluded=True)

    def _item_docs(self, *, excluded: bool) -> dict[str, dict[str, Any]]:
        rows = sql(
            PG,
            'SELECT i.crop_id::text, p.image_id::text, s.class_id, c.name, s.class_source, '
            's.label_source, s.class_validated, s.holdout, s.bbox, s.import_ids, '
            's.region_status, s.region_validated, s.region_verifier, s.item_key, '
            'v.dataset_split, '
            '(s.class_id IS NULL AND EXISTS (SELECT 1 FROM detections d '
            'WHERE d.item_key = s.item_key AND d.import_id IS NOT NULL)), '
            "v.source_stem, COALESCE(v.label_state = 'negative', false), "
            'EXISTS (SELECT 1 FROM detections d '
            'WHERE d.item_key = s.item_key AND d.import_id IS NOT NULL), '
            '(SELECT d.import_id::text FROM detections d JOIN analysers a '
            'ON a.analyser_id = d.analyser_id WHERE d.item_key = s.item_key '
            "AND d.import_id IS NOT NULL AND a.kind <> 'import' LIMIT 1) "
            'FROM item_state s JOIN items i ON i.item_key = s.item_key '
            'JOIN photos p ON p.photo_key = s.photo_key '
            'LEFT JOIN project_classes c ON c.project_id = s.project_id AND c.class_id = s.class_id '
            "LEFT JOIN photo_provenance v ON v.photo_key = s.photo_key AND v.kind = 'import' "
            'WHERE s.excluded = %s AND s.project_id = %s ORDER BY s.item_key',
            excluded,
            current_project_id(),
        )
        boxes = self._boxes_of([r[13] for r in rows])
        chains = self._proposal_chains([r[13] for r in rows])
        docs: dict[str, dict[str, Any]] = {}
        for r in rows:
            crop = r[0].replace('-', '')
            docs[crop] = {
                'crop_id': crop,
                'image_id': r[1].replace('-', ''),
                'class_id': r[2],
                'class_name': r[3],
                'class_source': r[4],
                'label_source': r[5],
                'class_validated': r[6],
                'test_holdout': r[7],
                'bbox_norm': list(r[8]),
                'import_ids': [str(u) for u in r[9] or ()],
                'region_status': r[10],
                'region_validated': r[11],
                'region_verifier': r[12],
                'region_boxes': boxes.get(r[13], []),
                'dataset_split': r[14],
                'import_standalone_region': r[15],
                'import_source_stem': r[16],
                'on_negative_frame': r[17],
                'has_import_detection': r[18],
                'proposed_by_import': r[19],
                'proposal_chain': chains.get(r[13], []),
            }
        return docs

    @staticmethod
    def _proposal_chains(item_keys: list[int]) -> dict[int, list[str]]:
        """The ``proposal`` notes of each item, oldest first (the wire ``proposal_chain``)."""
        if not item_keys:
            return {}
        out: dict[int, list[str]] = {}
        for key, note in sql(
            PG,
            "SELECT item_key, body->>'note' FROM item_notes "
            "WHERE item_key = ANY(%s) AND kind = 'proposal' ORDER BY note_key",
            item_keys,
        ):
            out.setdefault(key, []).append(note)
        return out

    @staticmethod
    def _boxes_of(item_keys: list[int]) -> dict[int, list[dict[str, Any]]]:
        if not item_keys:
            return {}
        out: dict[int, list[dict[str, Any]]] = {}
        for key, box_id, bbox, state, score, detector, source, reason in sql(
            PG,
            'SELECT item_key, box_id, bbox, state, score, detector, source, rejection_reason '
            'FROM box_state '
            'WHERE item_key = ANY(%s) ORDER BY item_key, ordinal',
            item_keys,
        ):
            out.setdefault(key, []).append(
                {
                    'box_id': box_id,
                    'bbox_norm': list(bbox),
                    'state': state,
                    'score': score,
                    'detector': detector,
                    'source': source,
                    'rejection_reason': reason,
                }
            )
        return out

    def embedded_items(self) -> set[str]:
        """The wire crop ids that have a vector in an item vector table of the project."""
        tables = [
            r[0]
            for r in sql(
                PG,
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'vec' "
                "AND table_name LIKE 'v%%\\_i\\_%%'",
            )
        ]
        found: set[str] = set()
        for table in tables:
            for (crop,) in sql(
                PG,
                f'SELECT i.crop_id::text FROM vec."{table}" v '  # catalogue names
                'JOIN items i ON i.item_key = v.subject_key WHERE i.project_id = %s',
                current_project_id(),
            ):
                found.add(crop.replace('-', ''))
        return found

    def claim_kinds(self, import_id: str) -> list[str]:
        """The kinds of the claims (withdrawals excluded) the import's operation wrote, sorted."""
        return sorted(
            r[0]
            for r in sql(
                PG,
                "SELECT kind FROM claims WHERE op_id = %s AND kind <> 'withdraw'",
                uuid.UUID(import_id),
            )
        )

    def claim_count(self, import_id: str) -> int:
        """How many claims the import's operation wrote; a resume that wrote an act twice would
        raise it."""
        return len(self.claim_kinds(import_id))

    @property
    def photo_keys(self) -> dict[str, int]:
        """The photo key of every photo of the project by wire image id."""
        return {
            image.replace('-', ''): key
            for image, key in sql(
                PG,
                'SELECT image_id::text, photo_key FROM photos WHERE project_id = %s',
                current_project_id(),
            )
        }

    @property
    def images(self) -> dict[str, dict[str, Any]]:
        """Every photo of the project by wire image id, with the import's provenance row."""
        docs: dict[str, dict[str, Any]] = {}
        for image, split, stem, state, negative_for in sql(
            PG,
            'SELECT p.image_id::text, v.dataset_split, v.source_stem, v.label_state, '
            'v.negative_for FROM photos p '
            "LEFT JOIN photo_provenance v ON v.photo_key = p.photo_key AND v.kind = 'import' "
            'WHERE p.project_id = %s ORDER BY p.photo_key',
            current_project_id(),
        ):
            wire = image.replace('-', '')
            docs[wire] = {
                'image_id': wire,
                'dataset_split': split,
                'import_source_stem': stem,
                'import_label_state': state,
                'negative_for': list(negative_for or ()),
            }
        return docs

    async def person(
        self,
        kind: str,
        crop_ids: list[str],
        build_for: Any,
        *,
        params: dict[str, Any] | None = None,
    ) -> None:
        """A person's edit on the record: one act of a human operation (``run_act``), the way a
        test seeds "a person labelled / froze / drew this item" before an import or an undo."""
        self.sync_classes()
        await run_act(
            current_project_id(),
            crop_ids,
            kind=kind,
            created_by='human:test',
            params=params or {},
            build_for=build_for,
        )

    async def person_label(self, crop_ids: list[str], class_name: str) -> None:
        """A person says ``class_name`` on the items."""
        entry = next(c for c in self.registry.load().classes if c.class_name == class_name)

        async def build_for(_session: Any, op_id: str) -> Any:
            def build(seen: Any) -> Act:
                return Act(
                    claim_builders.label(
                        seen.view,
                        class_name=class_name,
                        class_id_hint=entry.class_id,
                        op_id=op_id,
                    )
                )

            return build

        await self.person('label', crop_ids, build_for)

    async def person_holdout(self, crop_ids: list[str]) -> None:
        """A curator's freeze (a ``holdout_frozen`` claim of a person) on the items."""

        async def build_for(_session: Any, op_id: str) -> Any:
            def build(seen: Any) -> Act:
                return Act(
                    claim_builders.holdout_freeze(
                        seen.view, freeze_id=str(uuid.uuid4()), machine_class=None, op_id=op_id
                    )
                )

            return build

        await self.person('holdout_freeze', crop_ids, build_for)

    async def person_region_box(
        self, crop_ids: list[str], bbox_norm: list[float], state: str = 'accepted'
    ) -> None:
        """A person adds a region box to the items' sets (a ``PUT /crops/{id}/regions`` of the
        boxes shown plus one more)."""

        async def build_for(_session: Any, op_id: str) -> Any:
            def build(seen: Any) -> Act:
                shown = region_box_edits.shown_boxes(seen)
                edits = [
                    *(BoxEdit(b.box_id) for b in shown),
                    BoxEdit(None, (bbox_norm[0], bbox_norm[1], bbox_norm[2], bbox_norm[3]), state),
                ]
                write = claim_builders_region.put_regions(
                    seen.view,
                    shown,
                    edits,
                    box_seq=region_box_edits.box_seq_of(seen),
                    region_seq=seen.state.region_seen_seq,
                    op_id=op_id,
                )
                return Act(claims=write.drafts)

            return build

        await self.person('region_edit', crop_ids, build_for)

    async def person_box_state(self, crop_ids: list[str], box_id: str, state: str) -> None:
        """A person's verdict on one box (a ``PATCH /crops/{id}/regions/{box_id}``)."""

        async def build_for(_session: Any, op_id: str) -> Any:
            return region_box_edits.patch_builder(
                box_id, state=state, text=None, expected_revision=None, op_id=op_id
            )

        await self.person('region_edit', crop_ids, build_for)

    async def person_region_status(self, crop_ids: list[str], status: str) -> None:
        """A person's whole-set verdict on the items' regions (a ``PATCH .../region_meta``)."""

        async def build_for(_session: Any, op_id: str) -> Any:
            return region_box_edits.status_builder(
                status, rejection_reason=None, expected_revision=None, op_id=op_id
            )

        await self.person('region_verdict', crop_ids, build_for)

    def request(
        self,
        root: Path,
        mapping: list[ClassMappingEntry] | None = None,
        *,
        accept: bool = False,
        **options: Any,
    ) -> DatasetImportRequest:
        return DatasetImportRequest(
            source=DatasetSource(path=str(root)),
            mapping=mapping or [],
            accept_suggestions=accept,
            options=DatasetImportOptions(**options),
        )

    async def prepare(self, request: DatasetImportRequest):
        return await prepare_import(
            request, pin_project_view(self.registry.load()), path_guard=self.guard
        )

    async def begin(self, request: DatasetImportRequest, prepared: Any) -> ImportHandle:
        """What a start persists: the import row (request, pinned mapping, scan facts)."""
        self.sync_classes()
        import_id = uuid.uuid4()
        async with import_rows.project_sessions()() as session:
            session.add(
                DatasetImport(
                    id=import_id,
                    project_id=current_project_id(),
                    source_key=request.source.path,
                    format=prepared.scan.format,
                    mapping=runner.pinned_mapping(prepared),
                    options=request.model_dump(mode='json'),
                    scan=runner.scan_document(
                        prepared, request, [], freeze_test=runner.freeze_default(prepared, request)
                    ),
                )
            )
        handle = ImportHandle(import_id)
        self.last_store = handle
        return handle

    def context(
        self, store: ImportHandle, request: DatasetImportRequest, prepared: Any
    ) -> ImportContext:
        return ImportContext(
            import_id=store.import_id,
            options=request.options,
            resolved=prepared.resolved,
            profile=prepared.view.profile,
            parents=prepared.parents,
            source_sha=prepared.source_sha,
            source_format=prepared.scan.format,
            source_root=prepared.scan.root,
            service=self.service,
            upload_root=self.tmp / 'uploads',
            export_root=None,
            freeze_test=runner.freeze_default(prepared, request),
            ledger=store,
            enqueue_pending=self._record_pending,
        )

    async def _record_pending(self, image_ids: list[str]) -> None:
        self.pending.extend(image_ids)

    async def _execute(
        self,
        store: ImportHandle,
        ctx: ImportContext,
        entries: list[Any],
        *,
        cancel_after: int | None = None,
    ) -> None:
        """Run the loop and settle the way the job wrapper does; a crash (any exception out of
        the loop) leaves the import ``interrupted``, as the reaper would."""
        control = FakeRun(cancel_after)
        store.status = 'running'
        try:
            outcome = await runner.run_import_job(control, ctx, entries)
            record = await self._record(store)
            result = await finish(store.sessions, ctx, record, outcome, total=len(entries))
        except ImportRunError as exc:
            store.status, store.error = 'failed', str(exc)
            return
        except BaseException:
            store.status = 'interrupted'
            raise
        finally:
            store.snapshots = control.snapshots
        if outcome.cancelled:
            store.status = 'cancelled'
        else:
            with_errors = getattr(result, 'with_errors', False)
            store.status = 'completed_with_errors' if with_errors else 'completed'

    async def _record(self, store: ImportHandle) -> import_rows.ImportRecord:
        async with store.sessions() as session:
            record = await import_rows.get(session, uuid.UUID(store.import_id))
        assert record is not None
        return record

    async def run(
        self,
        request: DatasetImportRequest,
        *,
        after_chunk: Any = None,
        cancel_after: int | None = None,
    ) -> tuple[ImportHandle, Any]:
        prepared = await self.prepare(request)
        assert not prepared.resolved.errors, prepared.resolved.errors
        await materialize_created_classes(prepared.resolved, self.registry)
        self.sync_classes()
        store = await self.begin(request, prepared)
        ctx = self.context(store, request, prepared)
        ctx.after_chunk = after_chunk
        await self._execute(
            store, ctx, runner.ordered_entries(prepared.scan.entries), cancel_after=cancel_after
        )
        return store, ctx

    async def resume(self, store: ImportHandle, request: DatasetImportRequest) -> ImportContext:
        """Resume exactly as the job does at the start of an attempt: the dataset is scanned
        again (and must be unchanged); everything else comes from what the START persisted."""
        record = await self._record(store)
        entries = await runner.rescan(request, record.scan.get('source_sha'), path_guard=self.guard)
        resolved, profile, parents = runner.load_pinned(record.mapping)
        await materialize_created_classes(resolved, self.registry)
        self.sync_classes()
        ctx = ImportContext(
            import_id=store.import_id,
            options=request.options,
            resolved=resolved,
            profile=profile,
            parents=parents,
            source_sha=record.scan['source_sha'],
            source_format=record.scan['source_format'],
            source_root=Path(record.scan['source_root']),
            service=self.service,
            upload_root=self.tmp / 'uploads',
            export_root=None,
            freeze_test=bool(record.scan.get('freeze_test')),
            ledger=store,
            enqueue_pending=self._record_pending,
        )
        await self._execute(store, ctx, entries)
        return ctx

    async def undo(self, import_id: str, **kwargs: Any):
        """Undo the import as the job does, with the harness's class registry."""
        from src.services.curation.dataset_import.undo import undo_record

        self.sync_classes()
        return await undo_record(import_id, registry=self.registry, **kwargs)


def map_all(registry: InMemoryRegistry, *names: str) -> list[ClassMappingEntry]:
    """``map`` each name to its registry class, ``create`` the ones missing."""
    existing = {c.class_name: c.class_id for c in registry.load().classes}
    out = []
    for name in names:
        if name in existing:
            out.append(ClassMappingEntry(dataset_class=name, action='map', class_id=existing[name]))
        else:
            out.append(ClassMappingEntry(dataset_class=name, action='create', new_class_name=name))
    return out


def activate_region_profile(
    name: str = 'wheel_profile',
    region_class_name: str = 'wheel',
    parent_classes: tuple[str, ...] = (),
) -> None:
    """Register ``name`` as the active region profile (the conftest resets the
    registry after each test)."""

    register_profile(
        DetectionProfile(
            name=name,
            region_class_name=region_class_name,
            parent_classes=frozenset(parent_classes),
        ),
        default=True,
    )
