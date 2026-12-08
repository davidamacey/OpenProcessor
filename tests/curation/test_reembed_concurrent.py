"""The embed pass works on several images at once so their crops share engine batches (#216)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from curation.reprocess_fixtures import FakeEngineRoute, item, jpeg_bytes, servable_root
from src.clients.photo_path_keys import file_key
from src.services.curation import reprocess_embed
from src.services.curation.reprocess_embed import EmbedTarget, reembed_items


if TYPE_CHECKING:
    from pathlib import Path


def box_of(i: int) -> tuple[float, float, float, float]:
    return (0.1, 0.1, 0.3 + 0.05 * i, 0.6)


class TaggingPE:
    """An encoder that answers a box with a vector derived from its right edge and counts overlap."""

    def __init__(self, fail_on_path_tag: float | None = None) -> None:
        self.inflight = 0
        self.peak = 0
        self.frame_inflight = 0
        self.fail_tag = fail_on_path_tag

    @staticmethod
    def vector(crop: np.ndarray) -> np.ndarray:
        return np.array([float(crop[..., 2].mean()), 1.0, 0.0], dtype=np.float32)

    async def embed_crops(self, crops: list[np.ndarray], max_batch: int = 32) -> np.ndarray:
        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        try:
            await asyncio.sleep(0.02)
            if self.fail_tag is not None and any(
                abs(float(c[..., 2].mean()) - self.fail_tag) < 1e-6 for c in crops
            ):
                raise RuntimeError('encoder failed')
            return np.stack([self.vector(c) for c in crops])
        finally:
            self.inflight -= 1

    async def embed_whole_frame_image(self, img: Any) -> np.ndarray:
        await asyncio.sleep(0.01)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int = 8) -> list[EmbedTarget]:
    root = servable_root(tmp_path, monkeypatch)
    targets = []
    for i in range(n):
        path = root / f'im{i}.jpg'
        path.write_bytes(jpeg_bytes(seed=i))
        doc = item(
            f'c{i}',
            image_id=f'img-{i}',
            image_path=str(path),
            bbox_norm=box_of(i),
            class_id=1,
            class_name='x',
        )
        targets.append(
            EmbedTarget(
                image_id=f'img-{i}', storage_key=file_key(str(path)), items=[(f'c{i}', doc)]
            )
        )
    return targets


@pytest.mark.asyncio
async def test_images_are_embedded_concurrently_and_each_item_gets_its_own_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written_vectors: Any
) -> None:
    targets = _world(tmp_path, monkeypatch)
    pe = TaggingPE()
    counts = await reembed_items(FakeEngineRoute(pe), targets, parts=frozenset({'crop'}))
    assert counts['crop_written'] == 8
    assert pe.peak > 1  # one image at a time would leave the engine batch at one image's crops
    for i in range(len(targets)):
        np.testing.assert_allclose(
            written_vectors.crops[f'c{i}'], [box_of(i)[2], 1.0, 0.0], atol=1e-6
        )


@pytest.mark.asyncio
async def test_one_images_encoder_failure_stops_the_pass_like_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    targets = _world(tmp_path, monkeypatch, n=3)
    tag = box_of(1)[2]
    with pytest.raises(RuntimeError, match='encoder failed'):
        await reembed_items(
            FakeEngineRoute(TaggingPE(fail_on_path_tag=tag)),
            targets,
            parts=frozenset({'crop'}),
        )


def test_a_reprocess_chunk_holds_several_embed_windows() -> None:
    from src.services.curation import reprocess_images

    assert reprocess_images.CHUNK >= 2 * reprocess_embed._IMAGES_IN_FLIGHT
