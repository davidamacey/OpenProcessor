"""Shared fakes for the curation ingest integration tests.

Fakes the OpenSearch / frame engine / PE-encoder I/O boundary (per this repo's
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
from curation.ingest_fakes import project_has_no_stored_choice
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


class FakeModelPool(GpuDecodeAbsent):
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
    the fake frame engine detector planted it."""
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


@contextmanager
def curation_app(
    fake_pool: FakeModelPool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    registry: Any = None,
    pe_encoder: Any = None,
    state_dir: Path | None = None,
    engine: Engine | None = None,
) -> Iterator[TestClient]:
    """The real app with the frame engine/PE/registry boundary faked.

    ``registry='project'`` leaves the class registry unfaked: each request
    resolves the bound project's own ``class_registry.json``, as in
    production. ``engine`` is the fake frame engine (default: :func:`file_engine`). ``state_dir`` replaces the shared ``$TMP/op_test_state``."""
    import src.app.resources as resources_module
    import src.main as main_module
    from src.config.project_context import current_project
    from src.core.dependencies import get_async_frame_engine
    from src.routers.curation._common import _registry_dep

    # the registry's project has no database row, so no key for the engine's derived files
    monkeypatch.setattr(current_project().record, 'lock_key', 12, raising=False)
    reg = registry if registry is not None else FakeRegistry()
    per_project_registry = registry == 'project'
    main_module.app.dependency_overrides[get_async_frame_engine] = lambda: fake_pool
    if not per_project_registry:
        main_module.app.dependency_overrides[_registry_dep] = lambda: reg

    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'fake_item_detector')
    # The lifespan sizes its thread and model pools as a share of the deployment totals, which
    # needs the API worker count; 32 is the shipping count the totals are sized for.
    monkeypatch.setenv('WEB_CONCURRENCY', '32')

    async def no_active_profile() -> None:
        # The lifespan builds the frame engine router from the active serving profile (a settings row);
        # these tests run with no database, so none is active and the router is the single server.
        return None

    monkeypatch.setattr('src.services.serving_router.active_serving_profile', no_active_profile)

    async def default_policy(**_kw: Any) -> tuple[str, int]:
        # The project's location policy is a settings row; these tests run with no database.
        return DEFAULT_LOCATION_POLICY, 0

    monkeypatch.setattr(
        'src.services.curation.location_policy_store.read_location_policy', default_policy
    )
    # the project's processing choice is a settings row too: the project never stored one (everything runs)
    project_has_no_stored_choice(monkeypatch)
    # ingest.py's service factory reaches AppResources.async_model_pool /
    # app.state.pe_encoder directly (not via FastAPI Depends()), and the
    # lifespan startup below unconditionally (re)builds both -- so these
    # must be patched AFTER entering the TestClient context, not before.
    monkeypatch.setattr(resources_module, 'get_async_model_pool', lambda: fake_pool)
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
    curation_config_mod.base_curation_config.cache_clear()

    try:
        with TestClient(main_module.app) as c:
            main_module.app.state.pe_encoder = pe_encoder or FakePEEncoder()
            yield c
    finally:
        main_module.app.dependency_overrides.clear()
