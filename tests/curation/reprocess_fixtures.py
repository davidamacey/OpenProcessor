"""Shared builders for the reprocess tests: a fake OpenSearch holding the
bound project's items/images indexes, region-shaped item docs, a servable
image root and an ingest service with fake frame engine/PE."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image

from curation.engine_fakes import DetectionsEngine
from curation.ingest_fakes import bound_recipe
from src.config import DetectionProfile, RegionStatus, get_curation_config
from src.services.curation.ingest import CurationIngestService


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


IMPORT = 'import'

#: The network input size of the primary profile these tests build.
NET = 320

NOW = '2026-11-19T00:00:00+00:00'


def box(
    box_id: str = 'b1',
    *,
    state: str = 'rejected',
    source: str = 'detector',
    detector: str | None = 'det_a',
    reason: str | None = 'aspect',
    bbox: tuple[float, float, float, float] = (0.2, 0.2, 0.4, 0.3),
    score: float = 0.4,
) -> dict[str, Any]:
    return {
        'box_id': box_id,
        'bbox_norm': list(bbox),
        'state': state,
        'score': score,
        'detector': detector,
        'detector_version': '1' if detector else None,
        'source': source,
        'rejection_reason': reason,
    }


def item(
    crop_id: str,
    status: str | None = None,
    *,
    image_id: str = 'img-1',
    boxes: tuple[dict[str, Any], ...] = (),
    validated: bool | None = None,
    verifier: str | None = None,
    class_source: str = 'unlabeled_proposal',
    class_id: int | None = None,
    class_name: str | None = None,
    class_validated: bool = False,
    test_holdout: bool = False,
    history: list[dict[str, Any]] | None = None,
    image_path: str | None = None,
    bbox_norm: tuple[float, float, float, float] = (0.1, 0.1, 0.9, 0.9),
    **extra: Any,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'crop_id': crop_id,
        'image_id': image_id,
        'image_path': image_path or f'/nowhere/{crop_id}.jpg',
        'bbox_norm': list(bbox_norm),
        'class_source': class_source,
        'class_validated': class_validated,
        'test_holdout': test_holdout,
        'region_boxes': list(boxes),
        'region_count': sum(1 for b in boxes if b['state'] == 'accepted'),
        'region_rejected_count': sum(1 for b in boxes if b['state'] == 'rejected'),
    }
    if status is not None:
        doc['region_status'] = status
    if validated is not None:
        doc['region_validated'] = validated
    if verifier is not None:
        doc['region_verifier'] = verifier
    if class_id is not None:
        doc['class_id'] = class_id
        doc['class_name'] = class_name
    if history is not None:
        doc['class_id_history'] = history
    doc.update(extra)
    return doc


class WrittenVectors:
    """What the embed pass stored through the record, by wire id (the write itself is a database
    statement, tested under ``tests/db``): ``crops`` and ``frames`` hold a vector each, ``boxes``
    one per box id."""

    def __init__(self) -> None:
        self.crops: dict[str, list[float]] = {}
        self.boxes: dict[str, dict[str, list[float]]] = {}
        self.frames: dict[str, list[float]] = {}

    async def write(self, writes: Any) -> None:
        self.crops.update({cid: vector for cid, (_box, vector) in writes.crops.items()})
        for cid, entries in writes.boxes.items():
            self.boxes.setdefault(cid, {}).update({bid: vec for bid, _box, vec in entries})
        self.frames.update(writes.frames)


def servable_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Declare ``tmp_path`` the only configured source root (the guard every
    stored ``image_path`` must pass before a reprocess reads it), also the root the photo keys
    (``file_key``, ``key_path``) are made against."""
    from src.config import curation_accessors
    from src.services.curation import image_serving

    root = tmp_path.resolve()
    monkeypatch.setattr(image_serving, '_configured_roots', lambda *_args, **_kwargs: (root,))
    monkeypatch.setenv('OP_SOURCE_ROOT', str(root))
    curation_accessors.base_curation_config.cache_clear()
    return root


def jpeg_bytes(size: tuple[int, int] = (400, 300), seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode='RGB').save(buf, format='JPEG', quality=95)
    return buf.getvalue()


class FakeModelServer:
    """The detections the fake frame engine answers (x1, y1, x2, y2, score, class_id), box
    coordinates as fractions of the network input; ``detections`` can be swapped between calls."""

    def __init__(self, detections: list[tuple[float, float, float, float, float, int]]) -> None:
        self.detections = detections
        self.calls = 0

    async def is_model_ready(self, model_name: str) -> bool:
        return True

    async def load_model(self, model_name: str) -> None:
        return None


class _ServerEngine(DetectionsEngine):
    """The frame engine of the reprocess tests: it answers the detections the test sets on its
    ``FakeModelServer`` and counts each photo as one call."""

    def __init__(self, model_server: FakeModelServer) -> None:
        super().__init__(model_server, NET)

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> Any:
        self.model_server.calls += 1
        return await super().infer(model, inputs, outputs, **kw)


class FakePE:
    def __init__(self) -> None:
        self.crop_calls = 0
        self.frame_calls = 0

    async def embed_crops(self, crops: list[Any], max_batch: int = 32) -> np.ndarray:
        self.crop_calls += len(crops)
        return np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(crops), 1))

    async def embed_whole_frame_image(self, img: Any) -> np.ndarray:
        self.frame_calls += 1
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


class FakeEngineRoute:
    """The embed pass's route in a test: no engine call is made; ``pe`` makes the vectors (its
    ``embed_whole_frame_image`` answers the frame, its ``embed_crops`` one row per box; each box
    arrives as a ``(1, 1, 4)`` array of its stored ``bbox_norm``)."""

    frame_engine = None

    def __init__(self, pe: Any) -> None:
        self.pe = pe


_VECTOR_SOURCE: list[Any] = []


def set_vector_source(pe: Any | None) -> None:
    """The vector source the edit routes embed through (``None``: no engine is open)."""
    _VECTOR_SOURCE[:] = [pe]


def source_route() -> FakeEngineRoute | None:
    pe = _VECTOR_SOURCE[0] if _VECTOR_SOURCE else None
    return None if pe is None else FakeEngineRoute(pe)


async def fake_embed_on_gpu(
    route: Any, _photo: Any, boxes: Any, *, frame: bool = True, specs: Any = None
) -> Any:
    from src.services.curation.reprocess_gpu_embed import StoredBoxVectors

    whole = await route.pe.embed_whole_frame_image(None) if frame else None
    rows = (
        np.asarray(
            await route.pe.embed_crops([np.asarray(b, np.float32).reshape(1, 1, 4) for b in boxes])
        )
        if len(boxes)
        else np.zeros((0, 0), np.float32)
    )
    return StoredBoxVectors(frame=whole, boxes=rows)


async def fake_photo_file_for_key(key: str) -> Any:
    """A file the test wrote under a configured root; ``None`` for a key no root serves or a
    file that is gone."""
    from src.clients import photo_path_keys

    try:
        path = photo_path_keys.key_path(key)
    except photo_path_keys.UnservablePathError:
        return None
    return object() if path.is_file() else None


class _Entry:
    def __init__(self, class_id: int, class_name: str) -> None:
        self.class_id = class_id
        self.class_name = class_name
        self.deprecated = False
        self.group = None


class FakeRegistry:
    """The registry snapshot the ingest service is handed: ``classes`` and ``get``."""

    classes = [_Entry(0, 'gadget'), _Entry(1, 'widget')]

    def get(self, class_id: int) -> _Entry | None:
        return next((c for c in self.classes if c.class_id == class_id), None)


def make_service(model_server: FakeModelServer, pe: FakePE | None = None) -> CurationIngestService:
    profile = DetectionProfile(
        name='primary',
        detector_model='primary_end2end',
        assigns_class=True,
        detector_version='1',
        input_size=NET,
        confidence_floor=0.5,
        batch_limit=8,
    )
    svc = CurationIngestService(
        model_pool=model_server,
        registry=cast('Any', FakeRegistry()),
        profile=profile,
        pe_encoder=pe or FakePE(),
        config=get_curation_config(),
        recipe=bound_recipe(),
    )
    svc.frame_engine = _ServerEngine(model_server)
    return svc


__all__ = [
    'IMPORT',
    'FakeModelServer',
    'FakePE',
    'FakeRegistry',
    'RegionStatus',
    'box',
    'item',
    'jpeg_bytes',
    'make_service',
    'servable_root',
]
