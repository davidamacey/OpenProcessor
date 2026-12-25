"""Fakes shared by the ingest tests: class registry, model pool, PE encoder and the service factory."""

from __future__ import annotations

import io
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
from _switch_sets import faces_switch
from PIL import Image

from src.config import CurationConfig, DetectionProfile
from src.config.project_context import current_project
from src.db.repos.settings import SettingsRow
from src.domain.processing_choice import ProcessingStage, narrow, stored_choice
from src.services.core_encoder import install_encoder
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_recipe import IngestRecipe, curation_recipe
from tests._fake_args import fake_as


#: The network input size of the primary profile these tests build.
PRIMARY_NET = 320


@dataclass
class _FakeClassEntry:
    class_id: int
    class_name: str
    deprecated: bool = False
    group: str | None = None
    merged_into: int | None = None
    former_names: list[str] = field(default_factory=list)


class FakeClassRegistry:
    """The registry snapshot the ingest service is handed: ``classes`` and ``get``."""

    def __init__(self, entries: list[_FakeClassEntry] | None = None) -> None:
        self.classes = entries or []

    def get(self, class_id: int) -> _FakeClassEntry | None:
        for c in self.classes:
            if c.class_id == class_id:
                return c
        return None


class FakeModelPool:
    """The model server of an ingest test. Detection runs in the frame engine, so the pool only
    reports its models loaded; ``detections`` (``(x1, y1, x2, y2, score, class_id)``, box
    coordinates as fractions of the network input square) is what the test's fake engine answers
    (``DetectionsEngine``), and ``calls`` stays empty: the API calls no detector."""

    def __init__(self, detections: list[tuple[float, float, float, float, float, int]]) -> None:
        self.detections = detections
        self.calls: list[str] = []
        self.batch_sizes: list[int] = []


class FakePEEncoder:
    def __init__(self) -> None:
        self.embed_crops_calls: list[int] = []

    async def embed_crops(self, crops: list[np.ndarray], max_batch: int = 32) -> np.ndarray:
        self.embed_crops_calls.append(len(crops))
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(crops), 1))

    async def embed_whole_frame_image(self, img: Any) -> np.ndarray:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _jpeg_bytes(size: tuple[int, int] = (400, 300), seed: int = 0) -> bytes:
    """A textured (non-flat) RGB JPEG so Laplacian-variance blur metrics are non-zero."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode='RGB')
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=95)
    return buf.getvalue()


def _two_class_registry() -> FakeClassRegistry:
    """Class ids must be dense 0..N-1 — the YOLO label parser rejects
    ``cls_id >= len(registry.classes)``."""
    return FakeClassRegistry([_FakeClassEntry(0, 'gadget'), _FakeClassEntry(1, 'widget')])


def _attach_engine(
    svc: CurationIngestService,
    model_server: FakeModelPool,
    detections: list[tuple[float, float, float, float, float, int]] | None,
) -> None:
    """Every photo of an ingest goes through the frame engine: the fake one answers ``detections``
    (fractions of the network square, as ``FakeModelPool`` takes them) for every photo, and
    the frame engine has the encoders loaded."""
    from curation.engine_fakes import DetectionsEngine

    if detections is not None:
        model_server.detections = detections
    svc.frame_engine = DetectionsEngine(model_server, PRIMARY_NET)

    async def is_model_ready(_model: str) -> bool:
        return True

    async def load_model(_model: str) -> None:
        return None

    loose = cast('Any', model_server)
    loose.is_model_ready = is_model_ready
    loose.load_model = load_model


def _make_service(
    *,
    detections: list[tuple[float, float, float, float, float, int]] | None = None,
    registry: FakeClassRegistry | None = None,
    confidence_floor: float = 0.5,
    batch_limit: int = 8,
    detector_version: str = '1',
    later_profiles: tuple[DetectionProfile, ...] = (),
    kind: Literal['library', 'workspace'] | None = None,
) -> tuple[CurationIngestService, FakeModelPool]:
    model_server = FakeModelPool(
        detections if detections is not None else [(0.05, 0.05, 0.6, 0.6, 0.9, 1)],
    )
    reg = registry or FakeClassRegistry([_FakeClassEntry(1, 'widget')])
    # These tests exercise a primary whose label space IS the registry.
    profile = DetectionProfile(
        name='primary',
        detector_model='primary_end2end',
        assigns_class=True,
        detector_version=detector_version,
        input_size=PRIMARY_NET,
        confidence_floor=confidence_floor,
        batch_limit=batch_limit,
    )
    svc = CurationIngestService(
        model_pool=model_server,
        registry=cast('Any', reg),
        profile=profile,
        later_profiles=later_profiles,
        pe_encoder=FakePEEncoder(),
        config=CurationConfig(),
        recipe=bound_recipe(kind=kind),
    )
    _attach_engine(svc, model_server, detections)
    return svc, model_server


def bound_recipe(
    *stages_off: ProcessingStage, kind: Literal['library', 'workspace'] | None = None
) -> IngestRecipe:
    """The recipe of the bound project (or of a ``kind`` the test names, for a library plan built
    under the default workspace binding), as ``project_recipe`` builds it for a project that never
    stored a choice (``full``): a library's with the install's encoder, a workspace's with PE. Each of
    ``stages_off`` is turned off, with the stages that need it (a request's override)."""
    kind = kind or current_project().record.kind
    choice = stored_choice(
        kind,
        None,
        allowed=faces_switch(True),
        on=faces_switch(None if kind == 'workspace' else True),
    )
    if stages_off:
        choice = narrow(choice, dict.fromkeys(stages_off, False)).choice
    return curation_recipe(install_encoder() if kind == 'library' else None, choice)


async def adopted_context(
    svc: CurationIngestService,
    file: Any,
    image_path: str,
    source: str,
    items: list[Any],
    *,
    size: tuple[int, int] = (400, 300),
) -> Any:
    """The context a dataset import or a reprocess hands to ``index_items``: the file identified
    with ``adopt_existing`` and the engine's products for the ``items`` boxes."""
    from src.services.curation.engine_detect import frame_for_items
    from src.services.curation.ingest import ImageIdentity

    identity = await svc.identify(file.content, image_path, None, adopt_existing=True)
    assert isinstance(identity, ImageIdentity)
    ctx = svc.context_for(
        identity, file.content, image_path, source, width=size[0], height=size[1], decode_route=''
    )
    ctx.gpu_frame = await frame_for_items(
        svc,
        file,
        items,
        width=size[0],
        height=size[1],
        image_id=ctx.image_id,
        whole_frame=ctx.created,
    )
    return ctx


class _NoSession:
    """A session context that opens nothing: the stand-in of ``processing_store.read`` ignores it."""

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


def project_has_no_stored_choice(monkeypatch: Any) -> None:
    """``project_recipe`` for a bound project that never stored a choice (``full``), with no database:
    the stored-choice read answers the default and the session opens nothing."""
    from types import SimpleNamespace

    from src.services.curation import ingest_library_settings
    from src.services.curation.processing_store import StoredProcessing

    async def read(_session: Any, _project: Any, kind: Any) -> StoredProcessing:
        faces = None if kind == 'workspace' else True
        choice = stored_choice(kind, None, allowed=faces_switch(True), on=faces_switch(faces))
        return StoredProcessing(
            choice, 1, fake_as(SettingsRow, SimpleNamespace(library={}, processing=None))
        )

    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', read)
    monkeypatch.setattr(ingest_library_settings, 'async_session_factory', lambda: _NoSession)
    monkeypatch.setattr(ingest_library_settings, 'current_project_id', lambda: uuid.UUID(int=1))
