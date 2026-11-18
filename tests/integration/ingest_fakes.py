"""Shared fakes for the curation ingest integration tests.

Fakes the OpenSearch / Triton / PE-encoder I/O boundary (per this repo's
house rule: don't add the repo's first live-stack dependency) so ingest
can run through the real app and the real
``CurationIngestService``. Used by ``test_ingest_roundtrip.py`` (path
ingest), ``test_ingest_upload.py`` (byte upload) and the dataset-import
tests (``tests/curation/dataset_import/``, ``test_class_identity_e2e.py``).
"""

from __future__ import annotations

import io
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from curation.engine_fakes import Engine, PlantedBoxEngine
from fastapi.testclient import TestClient
from fused_output import GpuDecodeAbsent, fused_tensor
from PIL import Image

from src.domain.location_policy import DEFAULT_LOCATION_POLICY


if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest


#: The default primary profile's network input size.
_NET = 640


def jpeg_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(200, 300, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode='RGB').save(buf, format='JPEG', quality=95)
    return buf.getvalue()


class FakeInferResult:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self._outputs = outputs

    def as_numpy(self, name: str) -> np.ndarray:
        return self._outputs[name]


class FakeTritonPool(GpuDecodeAbsent):
    """One detection per image, box (0.1, 0.1, 0.5, 0.5) of the network input, class 0.

    Replies with one row per *requested* image so the batched ingest path
    (``ingest_batch`` stacks N images into one call) is exercised end to
    end rather than silently reading row 0 N times.
    """

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    async def is_model_ready(self, model_name: str) -> bool:
        return True  # the engine stage asks that the detector and PE encoder are loaded

    async def get_model_input_datatype(self, model_name: str) -> str:
        return 'UINT8'

    async def infer(self, model_name: str, inputs: list, outputs: list) -> FakeInferResult:
        batch = int(inputs[0].shape()[0])
        self.batch_sizes.append(batch)
        return FakeInferResult(
            {'output0': fused_tensor([(0.1, 0.1, 0.5, 0.5, 0.95, 0)], net=_NET, batch=batch)}
        )


def file_engine() -> Engine:
    """The frame engine fake for tests that ingest real files: it reads each file's size, and
    answers class 0 with the PE encoder fake's vector width."""
    engine = Engine('ok', {})
    engine.read_sizes = True
    engine.embed_dim = 2
    engine.det_class = 0
    return engine


def planted_box_engine() -> PlantedBoxEngine:
    """:func:`file_engine` whose one detection is box (0.1, 0.1, 0.5, 0.5) of the detector canvas, as
    the fake Triton detector planted it."""
    engine = PlantedBoxEngine()
    engine.embed_dim = 2
    engine.det_class = 0
    return engine


class FakePEEncoder:
    """Records which whole-frame path was taken: from a server-side path, or
    from the in-memory bytes (byte-upload ingest)."""

    text_ready = False

    def __init__(self) -> None:
        self.whole_frame_sizes: list[tuple[int, int]] = []

    async def embed_crops(self, crops: list[np.ndarray], max_batch: int = 32) -> np.ndarray:
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(crops), 1))

    async def embed_whole_frame_image(self, img: Any) -> np.ndarray:
        self.whole_frame_sizes.append(img.size)
        return np.array([0.0, 1.0], dtype=np.float32)


class FakeClassEntry:
    def __init__(self, class_id: int, class_name: str) -> None:
        self.class_id = class_id
        self.class_name = class_name
        self.group = 'unknown'
        self.deprecated = False


class FakeRegistryFile:
    """A registry document snapshot: ``classes`` and ``get``."""

    def __init__(self) -> None:
        self.classes = [FakeClassEntry(0, 'widget')]

    def get(self, class_id: int) -> FakeClassEntry | None:
        for c in self.classes:
            if c.class_id == class_id:
                return c
        return None


class FakeRegistry:
    """The class registry store: the ingest service factory asks it for a snapshot."""

    async def snapshot(self, *_a: Any, **_k: Any) -> FakeRegistryFile:
        return FakeRegistryFile()


class FakeOpenSearch:
    """Just enough of AsyncOpenSearch for ingest + /crops + /ingest/status.

    ``near_real_time=True`` models OpenSearch's refresh semantics: a
    document written by ``bulk`` is invisible to ``search``
    until ``indices.refresh`` runs (``get``/``mget`` stay real-time, as in
    OpenSearch). The default keeps every write immediately searchable.
    """

    def __init__(self, *, near_real_time: bool = False) -> None:
        self.images: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.near_real_time = near_real_time
        self._searchable: dict[str, set[str]] = {'images': set(), 'items': set()}
        self.refresh_calls: list[str] = []
        self.indices = self._Indices(self)

    class _Indices:
        def __init__(self, outer: FakeOpenSearch) -> None:
            self._outer = outer

        async def exists(self, index: str) -> bool:
            return True

        async def create(self, index: str, body: dict) -> dict:
            return {'acknowledged': True}

        async def refresh(self, index: str) -> dict:
            self._outer.refresh_calls.append(index)
            self._outer._searchable['images'] = set(self._outer.images)
            self._outer._searchable['items'] = set(self._outer.items)
            return {'_shards': {}}

    def _view(self, store: str) -> dict[str, dict[str, Any]]:
        docs = self.images if store == 'images' else self.items
        if not self.near_real_time:
            return docs
        return {k: d for k, d in docs.items() if k in self._searchable[store]}

    def _items_index(self) -> str:
        from src.config import get_curation_config

        return get_curation_config().items_index

    async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        query = body.get('query') or {}
        # label_import's images-index lookup by exact source path.
        # /ingest/path_lookup's bulk existence check.
        path_terms = (query.get('terms') or {}).get('image_path')
        if path_terms is not None:
            wanted = set(path_terms)
            hits = [
                {'_id': d.get('image_id', k), '_source': d}
                for k, d in self._view('images').items()
                if d.get('image_path') in wanted
            ]
            return {'hits': {'hits': hits}}
        # /ingest/objects: exact object references already stored.
        sid_terms = (query.get('terms') or {}).get('source_identifier')
        if sid_terms is not None:
            wanted_ids = set(sid_terms)
            hits = [
                {'_id': d.get('image_id', k), '_source': d}
                for k, d in self._view('images').items()
                if d.get('source_identifier') in wanted_ids
            ]
            return {'hits': {'hits': hits}}
        # BA-1: /ingest/path_lookup matches on image_path OR
        # source_identifier -- {'bool': {'should': [{'terms':
        # {'image_path': [...]}}, {'terms': {'source_identifier': [...]}}]}}.
        should = (query.get('bool') or {}).get('should')
        if should is not None and any('image_path' in (c.get('terms') or {}) for c in should):
            wanted_by_field: dict[str, set[str]] = {}
            for clause in should:
                for field, values in (clause.get('terms') or {}).items():
                    wanted_by_field.setdefault(field, set()).update(values)
            hits = [
                {'_id': d.get('image_id', k), '_source': d}
                for k, d in self._view('images').items()
                if any(d.get(field) in values for field, values in wanted_by_field.items())
            ]
            return {'hits': {'hits': hits}}
        path_term = (query.get('term') or {}).get('image_path')
        if path_term is not None:
            hits = [
                {'_id': d.get('image_id', k), '_source': d}
                for k, d in self._view('images').items()
                if d.get('image_path') == path_term
            ]
            return {'hits': {'hits': hits[:1]}}
        # label_import's items-by-image_id lookup (bool/filter term).
        musts = (query.get('bool') or {}).get('filter') or []
        image_id = next(
            (m['term']['image_id'] for m in musts if (m.get('term') or {}).get('image_id')), None
        )
        if image_id is not None:
            hits = [
                {'_id': k, '_source': d}
                for k, d in self._view('items').items()
                if d.get('image_id') == image_id and not d.get('test_holdout')
            ]
            return {'hits': {'hits': hits, 'total': {'value': len(hits)}}}
        # /curation/crops style query -- return every non-holdout item.
        if index == self._items_index():
            hits = [{'_id': k, '_source': d} for k, d in self._view('items').items()]
            size = body.get('size', len(hits))
            return {
                'hits': {'hits': hits[:size], 'total': {'value': len(hits)}},
            }
        # /curation/ingest/status style aggregation query over images.
        return {'hits': {'hits': [], 'total': {'value': len(self.images)}}, 'aggregations': {}}

    async def mget(
        self,
        *,
        body: dict[str, Any],
        index: str | None = None,
        _source_excludes: list[str] | None = None,
        _source_includes: list[str] | None = None,
        _source: Any = None,
    ) -> dict[str, Any]:
        # Two shapes land here: the {'ids': [...]} shape used directly by
        # this module's own callers, and mget_crops' {'docs': [{'_id':...,
        # '_index':...}, ...]} shape (used by occ_update_bulk). An ``index`` other than
        # the items index reads the images docs, by id and so without a refresh.
        ids = body['ids'] if 'ids' in body else [d['_id'] for d in body['docs']]
        if index is not None and index != self._items_index():
            return {
                'docs': [
                    {'_id': i, 'found': True, '_source': self.images[i]}
                    if i in self.images
                    else {'_id': i, 'found': False}
                    for i in ids
                ]
            }
        docs = []
        for doc_id in ids:
            if doc_id in self.items:
                docs.append(
                    {
                        '_id': doc_id,
                        'found': True,
                        '_source': self.items[doc_id],
                        '_seq_no': 1,
                        '_primary_term': 1,
                    }
                )
            else:
                docs.append({'_id': doc_id, 'found': False})
        return {'docs': docs}

    async def bulk(
        self,
        *,
        body: list[dict[str, Any]],
        refresh: bool | str = False,
    ) -> dict[str, Any]:

        items_index = self._items_index()
        result_items = []
        for action, doc in zip(body[0::2], body[1::2], strict=True):
            if 'index' in action:
                meta = action['index']
                if meta['_index'] == items_index:
                    store = self.items
                else:
                    store = self.images
                store[meta['_id']] = doc
                result_items.append({'index': {'_id': meta['_id'], 'status': 201}})
            elif 'update' in action:
                meta = action['update']
                store = self.items if meta['_index'] == items_index else self.images
                store.setdefault(meta['_id'], {}).update(doc.get('doc', {}))
                result_items.append({'update': {'_id': meta['_id'], 'status': 200}})
            elif 'create' in action:
                # A create on an existing _id is a 409 and writes nothing, on any index.
                meta = action['create']
                store = self.items if meta['_index'] == items_index else self.images
                if meta['_id'] in store:
                    result_items.append({'create': {'_id': meta['_id'], 'status': 409}})
                else:
                    store[meta['_id']] = doc
                    result_items.append({'create': {'_id': meta['_id'], 'status': 201}})
        errors = any(next(iter(i.values()))['status'] >= 300 for i in result_items)
        return {'errors': errors, 'items': result_items}

    async def update(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.items.setdefault(id, {}).update(body['doc'])
        return {'_id': id, 'result': 'updated', '_seq_no': 2, '_primary_term': 1}

    async def get(
        self,
        *,
        index: str,
        id: str,
        _source_excludes: list[str] | None = None,
        ignore: Any = None,
    ) -> dict[str, Any]:
        return {'_id': id, '_source': self.items.get(id, {}), '_seq_no': 1, '_primary_term': 1}

    async def count(self, index: str, body: dict | None = None) -> dict[str, Any]:
        return {'count': len(self.items)}


@contextmanager
def curation_app(
    fake_opensearch: FakeOpenSearch,
    fake_triton: FakeTritonPool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    registry: Any = None,
    pe_encoder: Any = None,
    state_dir: Path | None = None,
    engine: Engine | None = None,
) -> Iterator[TestClient]:
    """The real app with the OpenSearch/Triton/PE/registry boundary faked.

    ``registry='project'`` leaves the class registry unfaked: each request
    resolves the bound project's own ``class_registry.json``, as in
    production. ``engine`` is the fake frame engine (default: :func:`file_engine`). ``state_dir`` replaces the shared ``$TMP/op_test_state``."""
    import src.app.resources as resources_module
    import src.main as main_module
    from src.config.project_context import current_project
    from src.core.dependencies import get_async_triton, get_opensearch
    from src.routers.curation._common import _raw_opensearch_dep, _registry_dep

    # the registry's project has no database row, so no key for the engine's derived files
    monkeypatch.setattr(current_project().record, 'lock_key', 12, raising=False)
    reg = registry if registry is not None else FakeRegistry()
    per_project_registry = registry == 'project'
    main_module.app.dependency_overrides[get_opensearch] = lambda: fake_opensearch
    main_module.app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_opensearch
    main_module.app.dependency_overrides[get_async_triton] = lambda: fake_triton
    if not per_project_registry:
        main_module.app.dependency_overrides[_registry_dep] = lambda: reg

    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'fake_item_detector')
    # The lifespan sizes its thread and Triton pools as a share of the deployment totals, which
    # needs the API worker count; 32 is the shipping count the totals are sized for.
    monkeypatch.setenv('WEB_CONCURRENCY', '32')

    async def no_active_profile() -> None:
        # The lifespan builds the Triton router from the active serving profile (a settings row);
        # these tests run with no database, so none is active and the router is the single server.
        return None

    monkeypatch.setattr('src.services.serving_router.active_serving_profile', no_active_profile)

    async def default_policy(**_kw: Any) -> tuple[str, int]:
        # The project's location policy is a settings row; these tests run with no database.
        return DEFAULT_LOCATION_POLICY, 0

    monkeypatch.setattr(
        'src.services.curation.location_policy_store.read_location_policy', default_policy
    )
    # ingest.py's service factory reaches AppResources.async_triton_pool /
    # app.state.pe_encoder directly (not via FastAPI Depends()), and the
    # lifespan startup below unconditionally (re)builds both -- so these
    # must be patched AFTER entering the TestClient context, not before.
    monkeypatch.setattr(resources_module, 'get_async_triton_pool', lambda: fake_triton)
    # every photo goes through the frame engine; this one reads each file's size and answers with
    # the PE encoder fake's vector width
    frame_engine = engine or file_engine()
    monkeypatch.setattr(resources_module, 'get_frame_engine_pool', lambda: frame_engine)
    # These tests ingest images written under the system temp dir; declare it
    # the deployment's source root, as a real deployment declares its image
    # store (OP_SOURCE_ROOT), so path-based ingest accepts them.
    from src.services.curation import image_serving

    temp_root = Path(tempfile.gettempdir()).resolve()
    monkeypatch.setattr(image_serving, '_configured_roots', lambda config=None: (temp_root,))

    # BA-1: POST /ingest/upload persists bytes under the project's upload
    # root ($OP_STATE_DIR/projects/<project>/uploads) -- give it a real,
    # writable state dir under the same temp root the source-path tests
    # already declare servable, and force the process-wide config
    # singleton to rebuild so it picks this env var up.
    import src.config.curation_accessors as curation_config_mod

    monkeypatch.setenv('OP_STATE_DIR', str(state_dir or temp_root / 'op_test_state'))
    monkeypatch.setattr(curation_config_mod, '_default_curation_config', None)

    try:
        with TestClient(main_module.app) as c:
            main_module.app.state.pe_encoder = pe_encoder or FakePEEncoder()
            yield c
    finally:
        main_module.app.dependency_overrides.clear()
