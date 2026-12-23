"""The images of one VLM call fit the served context: fewer images per call, never smaller crops."""

from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image

from src.domain.vlm_image_budget import image_tokens, pack_images
from src.services.labeling.vlm_catalog import load_catalog
from src.services.labeling.vlm_client import RETRY_MAX_ATTEMPTS
from src.services.labeling.vlm_endpoint_body import VlmEndpointBody, VlmProbeRecord
from src.services.labeling.vlm_endpoints import VlmEndpoint
from src.services.labeling.vlm_factory import image_limits
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_models import ItemCrop


def _jpeg(size: tuple[int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', size, (90, 90, 90)).save(buf, format='JPEG')
    return buf.getvalue()


@pytest.mark.parametrize(
    ('size', 'tokens'), [((1024, 1024), 1369), ((1024, 683), 925), ((256, 200), 280)]
)
def test_an_image_costs_its_28_px_patches_and_never_less_than_the_fixed_budget(
    size: tuple[int, int], tokens: int
) -> None:
    assert image_tokens(size) == tokens


def test_a_fixed_budget_model_costs_the_same_at_every_size() -> None:
    assert image_tokens((4000, 3000), fixed=280) == image_tokens((256, 256), fixed=280) == 280


def test_packing_keeps_the_order_and_every_image_even_one_above_the_budget() -> None:
    assert pack_images([5, 5, 5, 99, 1, 1, 1, 1], max_images=3, budget=10) == [
        (0, 2),
        (2, 3),
        (3, 4),
        (4, 7),
        (7, 8),
    ]


class _Recorder(VlmLabeler):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            base_url='http://vlm.invalid/v1',
            model='m',
            max_images_per_call=8,
            usage_source=None,
            **kwargs,
        )
        self.images: list[int] = []

    async def _post_chat(
        self,
        payload: dict[str, Any],
        *,
        attempts: int = RETRY_MAX_ATTEMPTS,
        record_usage: bool = True,
    ) -> dict[str, Any]:
        content = payload['messages'][-1]['content']
        self.images.append(sum(1 for part in content if part['type'] == 'image_url'))
        return {'choices': [{'message': {'content': '{"results": []}'}}]}


@pytest.mark.parametrize(
    ('limits', 'calls'),
    [
        ({}, [5, 3]),
        ({'context_tokens': 8192}, [2, 2, 2, 2]),
        ({'fixed_image_tokens': 280}, [8]),
    ],
)
@pytest.mark.asyncio
async def test_a_batch_of_large_crops_is_split_to_fit_the_context(
    limits: dict[str, int], calls: list[int]
) -> None:
    vlm = _Recorder(**limits)
    big = _jpeg((1024, 1024))

    out = await vlm.label_item_batch(
        [ItemCrop(img_id=f'c{i}', jpeg_bytes=big) for i in range(8)], ['car']
    )

    assert sorted(vlm.images, reverse=True) == calls
    assert [p.img_id for p in out] == [f'c{i}' for i in range(8)]


def _endpoint(**probe: Any) -> VlmEndpoint:
    record = VlmProbeRecord(ok=True, probed_at='2026-12-22T00:00:00Z', **probe)
    body = VlmEndpointBody(base_url='http://vlm.invalid/v1', model='local-vlm')
    return VlmEndpoint('v', 'stored', 1, body, 'e', last_probe=record if probe else None)


def test_the_limits_come_from_the_probe_and_the_catalog() -> None:
    assert image_limits(_endpoint()) == (None, None)
    fixed = next(e for e in load_catalog() if e.fixed_image_tokens)
    assert image_limits(_endpoint(root=fixed.hf_repo)) == (16384, 280)
    assert image_limits(_endpoint(root='Qwen/Qwen3-VL-4B-Instruct', max_model_len=8192)) == (
        8192,
        None,
    )
