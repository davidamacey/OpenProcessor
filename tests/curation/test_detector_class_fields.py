"""The detector's own class stays queryable: the ``detections`` row keeps its raw label
(``proposal_name``), its score (``confidence``) and, only when that label resolved to a registry
class, ``class_id`` and ``class_name``.

Written by ingest from the detection itself. No other writer (VLM, human, classifier) touches the
row, so "detector said X, VLM said Y" survives any later relabel. The last tests cover the
search-index fields ``detector_class_*`` (mapping, wire, label writers), which the items index
still serves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from _content_fake import offline_file
from _embedding_registry_fake import DEFAULT_STATE_FIELDS

from curation.ingest_fakes import FakePEEncoder, FakeTritonPool, _attach_engine, _jpeg_bytes
from curation.occ_fakes import FakeIngestOpenSearch
from curation.test_class_resolution_by_name import _Entry, _Registry
from src.config import CurationConfig, DetectionProfile
from src.services.curation.class_label import ItemLabel, class_label_update
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_policy import DetectFilter, IngestPolicy


@pytest.fixture(autouse=True)
def _labels_inside_the_model_repository(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')

DETECTIONS = [(0.05, 0.05, 0.6, 0.6, 0.9, 1), (0.1, 0.6, 0.4, 0.9, 0.8, 0)]
FIELDS = ('detector_class_name', 'detector_class_id', 'detector_confidence')


def _service(
    tmp_path: Path, *, policy: IngestPolicy, assigns_class: bool, registry: _Registry
) -> tuple[CurationIngestService, FakeIngestOpenSearch]:
    labels = tmp_path / 'labels.txt'
    labels.write_text('gadget\nTraffic Light\n')
    os_fake = FakeIngestOpenSearch()
    profile = DetectionProfile(
        name='item',
        detector_model='proposer',
        assigns_class=assigns_class,
        labels_path=str(labels),
        confidence_floor=0.85,
        input_size=320,
        batch_limit=8,
    )
    triton = FakeTritonPool(DETECTIONS)
    svc = CurationIngestService(
        opensearch=os_fake,
        triton_pool=triton,
        registry=registry,
        profile=profile,
        pe_encoder=FakePEEncoder(),
        config=CurationConfig(),
        policy=policy,
    )
    _attach_engine(svc, triton, DETECTIONS)
    return svc, os_fake


def _by_label(record_rows: Record) -> dict[str, dict[str, Any]]:
    return {d['proposal_name']: d for d in record_rows.detections}


@pytest.mark.asyncio
async def test_a_proposal_keeps_the_detector_label_score_and_no_registry_id(
    tmp_path: Path, record_rows: Record
) -> None:
    svc, _os = _service(
        tmp_path, policy=IngestPolicy(), assigns_class=False, registry=_Registry(_Entry(7, 'x'))
    )
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    rows = _by_label(record_rows)
    assert set(rows) == {'gadget', 'Traffic Light'}  # the raw label stays as lineage
    light = rows['Traffic Light']
    assert light['confidence'] == pytest.approx(0.9)
    # A proposer's class ids are not registry ids: never stored as one.
    assert (light['class_id'], light['class_name']) == (None, None)


@pytest.mark.asyncio
async def test_by_name_resolution_records_the_registry_id_it_resolved_to(
    tmp_path: Path, record_rows: Record
) -> None:
    svc, _os = _service(
        tmp_path,
        policy=IngestPolicy(detect=DetectFilter(class_resolution='by_name')),
        assigns_class=False,
        registry=_Registry(_Entry(4, 'traffic_light')),
    )
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    rows = _by_label(record_rows)
    assert (rows['Traffic Light']['class_id'], rows['Traffic Light']['class_name']) == (
        4,
        'traffic_light',
    )
    assert rows['gadget']['class_id'] is None  # no registry class of that name
    assert rows['gadget']['confidence'] == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_a_class_assigning_detector_below_its_floor_still_records_what_it_said(
    tmp_path: Path, record_rows: Record
) -> None:
    registry = _Registry(_Entry(0, 'gadget'), _Entry(1, 'traffic_light'))
    svc, _os = _service(tmp_path, policy=IngestPolicy(), assigns_class=True, registry=registry)
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    rows = {round(d['confidence'], 2): d for d in record_rows.detections}
    # 0.9 >= floor 0.85: labeled. 0.8 < floor: left an unlabeled low-confidence proposal.
    assert (rows[0.9]['class_id'], rows[0.9]['class_name']) == (1, 'traffic_light')
    assert rows[0.8]['class_id'] is None
    assert rows[0.8]['proposal_name'] == 'gadget'  # what the detector said survives the floor


def _stored_item() -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        'class_id': 3,
        'class_name': 'widget',
        'class_source': 'item_model',
        'label_source': 'item_model',
        'class_validated': False,
        'confidence': 0.9,
        'pe_embedding': [0.1],
        'detector_class_name': 'gadget',
        'detector_class_id': 5,
        'detector_confidence': 0.42,
    }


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


def test_a_human_label_write_does_not_carry_detector_fields() -> None:
    label = ItemLabel.human(class_id=3, class_name='widget', label_source='human', writer='test')
    update = class_label_update(_stored_item(), label)
    assert not set(FIELDS) & update.keys()
    assert update['class_source'] == 'human'  # and it did write the label


def test_the_fields_are_mapped_and_served() -> None:
    from src.clients.curation_opensearch.bodies_core import _items_body
    from src.services.curation.wire import serialize_item

    props = _items_body()['mappings']['properties']
    assert props['detector_class_name'] == {'type': 'keyword'}
    assert props['detector_class_id'] == {'type': 'integer'}
    assert props['detector_confidence'] == {'type': 'float'}
    served = serialize_item(_stored_item(), state_fields=DEFAULT_STATE_FIELDS)
    assert (
        served['detector_class_name'],
        served['detector_class_id'],
        served['detector_confidence'],
    ) == ('gadget', 5, 0.42)
    bare = serialize_item({'crop_id': 'd'}, state_fields=DEFAULT_STATE_FIELDS)
    assert [bare[f] for f in FIELDS] == [None, None, None]


@pytest.mark.asyncio
async def test_mapping_migration_adds_the_fields_to_existing_indexes() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from src.clients.curation_opensearch.items_extra import ensure_items_detector_fields

    client = SimpleNamespace(indices=SimpleNamespace(put_mapping=AsyncMock(return_value={})))
    result = await ensure_items_detector_fields(cast('Any', client))
    assert set(result['fields_added']) == {*FIELDS, 'box_detector', 'box_detector_version'}
