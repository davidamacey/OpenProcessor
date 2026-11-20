"""Shared builders for the reprocess tests: a fake OpenSearch holding the
bound project's items/images indexes, region-shaped item docs, a servable
image root and an ingest service with fake Triton/PE."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image

from curation.engine_fakes import DetectionsEngine
from curation.query_fakes import QueryFakeOpenSearch
from src.config import DetectionProfile, RegionStatus, get_curation_config
from src.config.region_fields import get_region_fields
from src.services.curation.ingest import CurationIngestService


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


F = get_region_fields()

IMPORT = 'import'

#: The network input size of the primary profile these tests build.
NET = 320

NOW = '2026-11-19T00:00:00+00:00'


def items_index() -> str:
    return get_curation_config().items_index


def images_index() -> str:
    return get_curation_config().images_index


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
        F.boxes: list(boxes),
        F.count: sum(1 for b in boxes if b['state'] == 'accepted'),
        F.rejected_count: sum(1 for b in boxes if b['state'] == 'rejected'),
    }
    if status is not None:
        doc[F.status] = status
    if validated is not None:
        doc[F.validated] = validated
    if verifier is not None:
        doc[F.verifier] = verifier
    if class_id is not None:
        doc['class_id'] = class_id
        doc['class_name'] = class_name
    if history is not None:
        doc['class_id_history'] = history
    doc.update(extra)
    return doc


def make_fake(
    items: list[dict[str, Any]], images: list[dict[str, Any]] | None = None
) -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch(
        {
            items_index(): {d['crop_id']: d for d in items},
            images_index(): {d['image_id']: d for d in images or []},
        }
    )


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


def docs(fake: QueryFakeOpenSearch) -> dict[str, dict[str, Any]]:
    return fake.docs(items_index())


def _as_open_vocab_hit(found: Any, row: dict[str, Any], set_name: str, revision: str) -> None:
    """The search fields an open-vocabulary hit's document carried (``open_vocab_run._detected``
    before the record): the set and revision come from the run's ``open_vocab`` analyser."""
    found.class_source = 'open_vocab_target' if row['class_name'] else 'open_vocab_proposal'
    found.class_detector, found.class_detector_version = 'sam3', '1'
    found.extra_fields = {
        'source_prompt': row['prompt'],
        'open_vocab_set': set_name,
        'open_vocab_revision': int(revision),
    }
    outline = row['mask_polygon']
    if outline:
        found.extra_fields['mask_polygon'] = [
            list(p) for p in zip(outline[::2], outline[1::2], strict=True)
        ]


def seed_search_from_record(
    fake: QueryFakeOpenSearch, record: Any, image_id: str, path: str, size: tuple[int, int]
) -> list[str]:
    """The search-index documents of a stored photo and of its items, as ingest wrote them.

    Re-detect, open-vocabulary runs and the geometry lock still read the search index until
    lanes S4b and S8d move them, and ingest now writes only the record: the photo and the items
    ingest stored there are mirrored here, so those readers find them. Returns the item ids.
    """
    from curation.search_docs import search_image_doc, search_item_doc
    from src.services.curation.item_doc import DetectedItem

    width, height = size
    fake.docs(images_index())[image_id] = search_image_doc(
        image_id=image_id,
        image_path=path,
        source=record.photos[image_id].source,
        width=width,
        height=height,
        imohash=record.photos[image_id].imohash.hex(),
        now=NOW,
    )
    origin_of = {key: identity for identity, key in record.analysers.items()}
    ids = record.item_ids_of(image_id)
    for rank, crop_id in enumerate(ids):
        # the latest row of the item: a re-run replaces its analyser's detection
        row = [d for d in record.detections if d['crop_id'] == crop_id][-1]
        x1, y1, x2, y2 = row['bbox']
        kind, name, version = origin_of[row['analyser_id']]
        found = DetectedItem(
            (x1 * width, y1 * height, x2 * width, y2 * height),
            row['confidence'],
            class_id=row['class_id'],
            class_name=row['class_name'],
            class_source='primary_model' if row['class_name'] else 'unlabeled_proposal',
            proposal_name=row['proposal_name'],
            box_detector=name,
            box_detector_version=version,
            class_detector=name if row['class_name'] else None,
            class_detector_version=version if row['class_name'] else None,
        )
        if kind == 'open_vocab':
            _as_open_vocab_hit(found, row, name, version)
        fake.docs(items_index())[crop_id] = search_item_doc(
            crop_id=crop_id,
            image_id=image_id,
            image_path=path,
            source=record.photos[image_id].source,
            bbox_norm=[x1, y1, x2, y2],
            item=found,
            now=NOW,
            rank=rank,
        )
    return ids


def servable_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Declare ``tmp_path`` the only configured source root (the guard every
    stored ``image_path`` must pass before a reprocess reads it)."""
    from src.services.curation import image_serving

    root = tmp_path.resolve()
    monkeypatch.setattr(image_serving, '_configured_roots', lambda *_args, **_kwargs: (root,))
    return root


def jpeg_bytes(size: tuple[int, int] = (400, 300), seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode='RGB').save(buf, format='JPEG', quality=95)
    return buf.getvalue()


class FakeTriton:
    """The detections the fake frame engine answers (x1, y1, x2, y2, score, class_id), box
    coordinates as fractions of the network input; ``detections`` can be swapped between calls."""

    def __init__(self, detections: list[tuple[float, float, float, float, float, int]]) -> None:
        self.detections = detections
        self.calls = 0

    async def is_model_ready(self, model_name: str) -> bool:
        return True

    async def load_model(self, model_name: str) -> None:
        return None


class _TritonEngine(DetectionsEngine):
    """The frame engine of the reprocess tests: it answers the detections the test sets on its
    ``FakeTriton`` and counts each photo as one call."""

    def __init__(self, triton: FakeTriton) -> None:
        super().__init__(triton, NET)

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> Any:
        self.triton.calls += 1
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


async def fake_embed_on_gpu(route: Any, _photo: Any, boxes: Any, *, frame: bool = True) -> Any:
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


async def fake_photo_file_for_path(path: str) -> Any:
    """A file the test wrote under the servable root; ``None`` for any other path."""
    from pathlib import Path

    from src.services.curation.image_serving import is_servable_image_path

    return object() if is_servable_image_path(path) and Path(path).is_file() else None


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


def make_service(
    fake: QueryFakeOpenSearch, triton: FakeTriton, pe: FakePE | None = None
) -> CurationIngestService:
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
        opensearch=fake,
        triton_pool=triton,
        registry=cast('Any', FakeRegistry()),
        profile=profile,
        pe_encoder=pe or FakePE(),
        config=get_curation_config(),
    )
    svc.frame_engine = _TritonEngine(triton)
    return svc


__all__ = [
    'IMPORT',
    'F',
    'FakePE',
    'FakeRegistry',
    'FakeTriton',
    'RegionStatus',
    'box',
    'docs',
    'images_index',
    'item',
    'items_index',
    'jpeg_bytes',
    'make_fake',
    'make_service',
    'seed_search_from_record',
    'servable_root',
]
