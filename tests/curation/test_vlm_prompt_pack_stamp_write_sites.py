"""``vlm_prompt_pack`` is stamped onto the
item at every VLM write site: ``/vlm/label_batch``, the assist run's verify action,
the pipeline's inline VLM classification stage, and (the 4th site) the
detection worker's bulk writer (``scripts/curation/worker/bulk_writer.py``),
alongside ``region_profile``/``region_profile_revision``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_models import VlmClassPrediction
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK, prompt_pack_stamp


ITEMS = 'items'


pytestmark = pytest.mark.usefixtures('vlm_env_active')


def _item(crop_id: str, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'image_id': f'img-{crop_id}',
        'image_path': f'/data/{crop_id}.jpg',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        **boxes_write_fields(
            [RegionBox(box_id='b1', bbox_norm=(0.1, 0.1, 0.5, 0.5), state='proposed')],
            current_src={},
        ),
        'class_source': 'item_proposal',
        'class_validated': False,
        **extra,
    }


class _Labeler:
    identity = VlmIdentity('env@None', 'test-vlm')
    _pack = GENERIC_ITEM_PACK
    crop_max_side = None

    async def label_or_propose_batch(
        self, crops: list[Any], _names: list[str], **_k: Any
    ) -> list[Any]:
        return [
            VlmClassPrediction(img_id=c.img_id, class_name='widget', confidence='high')
            for c in crops
        ]

    async def verify_region(self, _crop: Any) -> Any:
        return SimpleNamespace(is_region=True, reason='looks real', confidence='high')


@pytest.mark.asyncio
async def test_label_batch_stamps_vlm_prompt_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stamp is the opinion's analyser: the writer names it from the context's pack stamp."""
    from curation.vlm_record_world import VlmWorld, item
    from src.services.curation.vlm_batch import run_label_batch
    from src.services.curation.vlm_rows import vlm_analyser_key

    world = VlmWorld({'cand': item()})
    world.registry.add('widget')
    world.install(monkeypatch)

    await run_label_batch(_Labeler(), ['cand'])

    (ctx,) = world.contexts
    assert vlm_analyser_key(
        ctx.labeler.identity.model, ctx.pack_stamp, ctx.labeler.identity.endpoint_ref
    ) == (
        ('vlm', 'test-vlm', '1'),
        {
            'prompt_pack': prompt_pack_stamp(GENERIC_ITEM_PACK),
            'vlm_endpoint': ctx.labeler.identity.endpoint_ref,
        },
    )
