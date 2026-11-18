"""The ingest stage timers that name the work which used to run untimed (#210).

Each test drives the real function with fakes at the Triton and OpenSearch boundary and asserts
the stage histogram moved, so a stage that stops being recorded fails here rather than silently
turning back into unattributed API CPU.
"""

from __future__ import annotations

import dataclasses
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from prometheus_client import REGISTRY


async def _no_publish(*_a: object, **_k: object) -> None:
    return None


def _count(stage: str) -> float:
    return REGISTRY.get_sample_value('op_pipeline_stage_seconds_count', {'stage': stage}) or 0.0


def _bytes(stage: str) -> float:
    return REGISTRY.get_sample_value('op_pipeline_stage_bytes_total', {'stage': stage}) or 0.0


def _jpeg(width: int = 96, height: int = 64) -> bytes:
    rng = np.random.default_rng(3)
    buf = io.BytesIO()
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(buf, 'JPEG', quality=90)
    return buf.getvalue()


def test_stage_list_names_the_formerly_untimed_work() -> None:
    from src.utils.stage_timing import STAGES

    assert {
        'pe_preprocess',
        'hash',
        'persist',
        'letterbox',
        'triton_request',
        'whole_frame_preprocess',
        'blur',
        'doc_build',
        'bulk_serialize',
    } <= set(STAGES)
    assert 'resize' not in STAGES


def test_letterbox_is_timed_and_unchanged() -> None:
    from src.services.detection.geometry import letterbox_to_square

    before = _count('letterbox')
    chw, scale, pad = letterbox_to_square(Image.new('RGB', (200, 100), (10, 20, 30)), 64)
    assert chw.shape == (1, 3, 64, 64)
    assert (scale, pad) == (0.32, (0.0, 16.0))
    assert _count('letterbox') - before == 1


def test_file_hash_is_timed() -> None:
    from src.services.near_duplicates.content_key import content_imohash

    data = _jpeg()
    before, nbytes = _count('hash'), _bytes('hash')
    assert content_imohash(data) == content_imohash(data)
    assert _count('hash') - before == 2
    assert _bytes('hash') - nbytes == 2 * len(data)


def test_opensearch_serializer_is_timed_and_encodes_like_the_stock_one() -> None:
    from opensearchpy.serializer import JSONSerializer

    from src.clients.opensearch.serializer import OrjsonSerializer

    doc = {'a': [1.5, 2.0], 'b': 'text', 'c': None}
    before = _count('bulk_serialize')
    assert OrjsonSerializer().dumps(doc) == JSONSerializer().dumps(doc)
    assert _count('bulk_serialize') - before == 1


@pytest.fixture
def index_service(tmp_path):
    from src.config.curation import CurationConfig
    from src.services.curation.ingest_policy import IngestPolicy

    class _Encoder:
        async def embed_crops(self, crops, **_kw):
            return np.ones((len(crops), 1024), dtype=np.float32)

        async def embed_whole_frame_image(self, _img):
            return np.ones(1024, dtype=np.float32)

    async def _bulk_index(
        image_doc, crop_docs, created_ids, *, seed_region=True, repair=None, stale_ids=None
    ):
        return {'crops_created': len(crop_docs)}

    return SimpleNamespace(
        policy=IngestPolicy(),
        profile=SimpleNamespace(batch_limit=16),
        pe_encoder=_Encoder(),
        config=dataclasses.replace(
            CurationConfig(), crop_cache_dir=tmp_path / 'crops', crop_cache_max_bytes=0
        ),
        region_seed_status=None,
        _bulk_index=_bulk_index,
        _publish_created=_no_publish,
    )
