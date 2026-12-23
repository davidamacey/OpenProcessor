"""A VLM answer from ``POST /vlm/label_batch`` is stored as a class opinion row, one per answer;
it places nothing (the serving partition places an item, not its label)."""

from __future__ import annotations

from typing import Any

import pytest

from curation.vlm_record_world import VlmWorld, item
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_models import VlmClassPrediction
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.mark.asyncio
async def test_label_batch_stores_one_class_opinion_per_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.vlm_batch import run_label_batch

    answers = {'cand': 'widget', 'other_class': 'widget', 'unmatched': 'zeppelin'}
    world = VlmWorld({cid: item() for cid in answers})
    world.registry.add('gadget')
    widget_id = world.registry.add('widget')
    world.install(monkeypatch)

    class _Labeler:
        identity = VlmIdentity('env@None', 'test-vlm')
        _pack = GENERIC_ITEM_PACK
        crop_max_side = None

        async def label_or_propose_batch(
            self, crops: list[Any], _names: list[str], **_k: Any
        ) -> list[Any]:
            return [
                VlmClassPrediction(img_id=c.img_id, class_name=answers[c.img_id], confidence='high')
                for c in crops
            ]

    result = await run_label_batch(_Labeler(), list(answers))

    # An answer is an opinion row; it writes no cluster placement (the serving partition places).
    for cid in ('cand', 'other_class'):
        row = world.written[cid]
        assert (row['outcome'], row['class_name'], row['class_id_hint']) == (
            'matched',
            'widget',
            widget_id,
        )
    assert (world.written['unmatched']['outcome'], world.written['unmatched']['raw_class']) == (
        'unmatched',
        'zeppelin',
    )
    assert (result['predicted'], result['updated']) == (3, 3)


@pytest.mark.asyncio
async def test_label_batch_with_no_classes_is_a_409_not_a_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh project has an empty class registry; the VLM worker still
    finds unlabelled items and calls this route. That must be a clean,
    machine-readable refusal the worker can back off on, not an unhandled
    ValueError (500) retried forever."""
    from src.services.curation.vlm_batch import run_label_batch

    world = VlmWorld({'a': item()})
    world.install(monkeypatch)

    class _NeverCalled:
        identity = VlmIdentity('env@None', 'test-vlm')
        _pack = GENERIC_ITEM_PACK
        crop_max_side = None

        async def label_or_propose_batch(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError('the VLM must not be called with no classes')

    assert await run_label_batch(_NeverCalled(), ['a']) == {'no_classes': True}
    assert world.written == {}
