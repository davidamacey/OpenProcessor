"""A class-validated item is never sent to the VLM for reclassification."""

from __future__ import annotations

from typing import Any

import pytest

from curation.vlm_record_world import VlmWorld, item
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_models import VlmClassPrediction
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.mark.asyncio
async def test_label_batch_never_sends_a_validated_class_and_records_a_miss_on_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A validated class never reaches the VLM (no spend); an unvalidated item's miss is recorded as
    an unmatched opinion. A class validated after the fetch is the fold's to protect
    (``tests/domain/test_vlm_opinion_locks.py``): the opinion is stored and the class stays."""
    from src.services.curation.vlm_batch import run_label_batch

    ids = ['promoted', 'plain']
    world = VlmWorld(
        {
            'promoted': item(class_source='external_label', class_validated=True),
            'plain': item(),
        }
    )
    world.registry.add('widget')
    world.install(monkeypatch)
    sent: list[str] = []

    class _Labeler:
        identity = VlmIdentity('env@None', 'test-vlm')
        _pack = GENERIC_ITEM_PACK
        crop_max_side = None

        async def label_or_propose_batch(
            self, crops: list[Any], _names: list[str], **_k: Any
        ) -> list[Any]:
            sent.extend(c.img_id for c in crops)
            return [
                VlmClassPrediction(img_id=c.img_id, class_name='zeppelin', confidence='high')
                for c in crops
            ]

    await run_label_batch(_Labeler(), ids)

    assert sent == ['plain']
    assert list(world.written) == ['plain']
    assert world.written['plain']['outcome'] == 'unmatched'
