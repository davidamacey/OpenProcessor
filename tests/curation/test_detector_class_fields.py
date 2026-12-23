"""The detector's own class stays queryable: the ``detections`` row keeps its raw label
(``proposal_name``), its score (``confidence``) and, only when that label resolved to a registry
class, ``class_id`` and ``class_name``.

Written by ingest from the detection itself. No other writer (VLM, human, classifier) touches the
row, so "detector said X, VLM said Y" survives any later relabel. The last tests cover the
search-index fields ``detector_class_*`` (mapping, wire, label writers), which the items index
still serves.
"""

from __future__ import annotations

from typing import Any

import pytest


pytestmark = pytest.mark.usefixtures('offline_photos')

DETECTIONS = [(0.05, 0.05, 0.6, 0.6, 0.9, 1), (0.1, 0.6, 0.4, 0.9, 0.8, 0)]
FIELDS = ('detector_class_name', 'detector_class_id', 'detector_confidence')


@pytest.mark.asyncio
async def test_a_vlm_answer_leaves_the_detector_fields_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The VLM stores an opinion row of its own; the detector's label and score are another analyser's
    result and no column of an opinion names them."""
    from curation.vlm_record_world import VlmWorld, item
    from src.db.models.items import ClassOpinion
    from src.services.curation.vlm_batch import run_label_batch
    from src.services.labeling.vlm_client import VlmIdentity
    from src.services.labeling.vlm_models import VlmClassPrediction
    from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK

    world = VlmWorld({'c1': item(detector_class_name='gadget', detector_confidence=0.42)})
    world.registry.add('gadget')
    world.install(monkeypatch)

    class _Labeler:
        identity = VlmIdentity('env@None', 'test-vlm')
        _pack = GENERIC_ITEM_PACK
        crop_max_side = None

        async def label_or_propose_batch(self, crops: list[Any], *_a: Any, **_k: Any) -> list[Any]:
            return [
                VlmClassPrediction(img_id=c.img_id, class_name='gadget', confidence='high')
                for c in crops
            ]

    await run_label_batch(_Labeler(), ['c1'])

    row = world.written['c1']
    assert (row['class_name'], row['outcome']) == ('gadget', 'matched')  # the VLM did write
    assert set(row) <= {c.name for c in ClassOpinion.__table__.columns}
    assert not any(key.startswith('detector') for key in row)
