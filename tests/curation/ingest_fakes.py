"""Fakes shared by the ingest tests: class registry, Triton pool, PE encoder and the service factory."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from fused_output import GpuDecodeAbsent, fused_tensor
from PIL import Image
from tritonclient.utils import InferenceServerException

from curation.occ_fakes import FakeIngestOpenSearch
from src.config import CurationConfig, DetectionProfile
from src.services.curation.ingest import CurationIngestService


#: The network input size of the primary profile these tests build.
PRIMARY_NET = 320


@dataclass
class _FakeClassEntry:
    class_id: int
    class_name: str
    deprecated: bool = False
    group: str | None = None


class FakeClassRegistry:
    """The registry snapshot the ingest service is handed: ``classes`` and ``get``."""

    def __init__(self, entries: list[_FakeClassEntry] | None = None) -> None:
        self.classes = entries or []

    def get(self, class_id: int) -> _FakeClassEntry | None:
        for c in self.classes:
            if c.class_id == class_id:
                return c
        return None


class FakeInferResult:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self._outputs = outputs

    def as_numpy(self, name: str) -> np.ndarray:
        return self._outputs[name]


class FakeTritonPool(GpuDecodeAbsent):
    """Returns the pre-scripted fused ``output0`` tensor for the primary detector.

    ``detections`` is a list of ``(x1, y1, x2, y2, score, class_id)`` with
    box coordinates as fractions of the network input square; the fake scales
    them to the letterbox pixels (``net`` = the primary profile's ``input_size``)
    the real engine emits.

    The fake honors the *request's* batch dimension — it replies with one
    detection row per input image, exactly as Triton would. Tests assert
    on ``calls`` (one entry per Triton round-trip) and ``batch_sizes`` to
    prove the batch path issues one call for N images rather than N calls.
    """

    def __init__(
        self,
        detections: list[tuple[float, float, float, float, float, int]],
        *,
        fail_on_batch_gt: int | None = None,
    ) -> None:
        self.detections = detections
        self.calls: list[str] = []
        self.batch_sizes: list[int] = []
        self.fail_on_batch_gt = fail_on_batch_gt

    async def is_model_ready(self, model_name: str) -> bool:
        return False

    async def load_model(self, model_name: str) -> None:
        # The GPU image-prep model is not in this fake repository: the CPU decode path runs.
        raise InferenceServerException(f'{model_name}: not in the repository')

    async def get_model_input_datatype(self, model_name: str) -> str:
        return 'UINT8'

    async def infer(self, model_name: str, inputs: list, outputs: list) -> FakeInferResult:
        batch = int(inputs[0].shape()[0]) if hasattr(inputs[0], 'shape') else 1
        if self.fail_on_batch_gt is not None and batch > self.fail_on_batch_gt:
            raise RuntimeError(f'model does not support batch={batch}')
        self.calls.append(model_name)
        self.batch_sizes.append(batch)
        return FakeInferResult(
            {'output0': fused_tensor(self.detections, net=PRIMARY_NET, batch=batch)}
        )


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
    triton: FakeTritonPool,
    detections: list[tuple[float, float, float, float, float, int]] | None,
) -> None:
    """Every photo of an ingest goes through the frame engine: the fake one answers ``detections``
    (fractions of the network square, as ``FakeTritonPool`` takes them) for every photo, and
    Triton has the encoders loaded."""
    from curation.engine_fakes import DetectionsEngine

    if detections is not None:
        triton.detections = detections
    svc.frame_engine = DetectionsEngine(triton, PRIMARY_NET)

    async def is_model_ready(_model: str) -> bool:
        return True

    async def load_model(_model: str) -> None:
        return None

    loose = cast('Any', triton)
    loose.is_model_ready = is_model_ready
    loose.load_model = load_model


def _make_service(
    *,
    detections: list[tuple[float, float, float, float, float, int]] | None = None,
    opensearch: FakeIngestOpenSearch | None = None,
    registry: FakeClassRegistry | None = None,
    confidence_floor: float = 0.5,
    batch_limit: int = 8,
    fail_on_batch_gt: int | None = None,
    detector_version: str = '1',
    later_profiles: tuple[DetectionProfile, ...] = (),
) -> tuple[CurationIngestService, FakeIngestOpenSearch, FakeTritonPool]:
    os_fake = opensearch or FakeIngestOpenSearch()
    triton = FakeTritonPool(
        detections if detections is not None else [(0.05, 0.05, 0.6, 0.6, 0.9, 1)],
        fail_on_batch_gt=fail_on_batch_gt,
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
        opensearch=os_fake,
        triton_pool=triton,
        registry=cast('Any', reg),
        profile=profile,
        later_profiles=later_profiles,
        pe_encoder=FakePEEncoder(),
        config=CurationConfig(),
    )
    _attach_engine(svc, triton, detections)
    return svc, os_fake, triton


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
