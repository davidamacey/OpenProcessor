"""`detect.class_resolution = by_name` (the default): a detection gets the registry class named
like its own label, written as the detector's own machine label (not a confident one); a class the
registry lacks is created by name; nothing else changes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import (
    FakeModelPool,
    FakePEEncoder,
    _attach_engine,
    _jpeg_bytes,
    bound_recipe,
)
from src.config import CurationConfig, DetectionProfile
from src.domain.ingest_class_sources import (
    DETECTOR_CLASS_SOURCE,
    confident_class_sources,
    is_classifier_class_source,
)
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_policy import (
    DetectFilter,
    IngestPolicy,
    assign_classes_by_name,
    registry_name_index,
)
from src.services.curation.item_doc import DetectedItem


if TYPE_CHECKING:
    from collections.abc import Sequence

    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture(autouse=True)
def _labels_inside_the_model_repository(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))


@dataclass
class _Entry:
    class_id: int
    class_name: str
    deprecated: bool = False
    group: str | None = None
    merged_into: int | None = None
    former_names: tuple[str, ...] = ()


class _Registry:
    """A registry document snapshot: ``classes`` and ``get``."""

    def __init__(self, *entries: _Entry) -> None:
        self.classes = list(entries)

    def get(self, class_id: int) -> _Entry | None:
        return next((c for c in self.classes if c.class_id == class_id), None)


def _item(name: str | None, **kw: Any) -> DetectedItem:
    return DetectedItem(
        bbox_pixel=(0, 0, 10, 10),
        score=0.9,
        class_source='item_proposal',
        proposal_name=name,
        **kw,
    )


def test_a_proposal_gets_the_class_named_like_it_and_keeps_its_label() -> None:
    reg = registry_name_index(
        cast('Any', _Registry(_Entry(4, 'traffic_light'), _Entry(5, 'person')))
    )
    items = [_item('traffic light'), _item('Person'), _item('dog'), _item(None)]
    assert assign_classes_by_name(items, reg) == 2
    assert [(i.class_id, i.class_name) for i in items] == [
        (4, 'traffic_light'),
        (5, 'person'),
        (None, None),
        (None, None),
    ]
    assert items[0].class_source == DETECTOR_CLASS_SOURCE
    assert items[0].proposal_name == 'traffic light'  # lineage kept
    assert items[2].class_source == 'item_proposal'


def test_a_deprecated_or_region_class_never_resolves() -> None:
    reg = registry_name_index(
        cast(
            'Any', _Registry(_Entry(1, 'car', deprecated=True), _Entry(2, 'wheel', group='region'))
        )
    )
    items = [_item('car'), _item('wheel')]
    assert assign_classes_by_name(items, reg) == 0


def test_the_name_of_a_merged_class_resolves_to_the_class_it_was_merged_into() -> None:
    """The same answer adoption and a prompt's target give (``class_of_label``)."""
    reg = registry_name_index(
        cast(
            'Any',
            _Registry(_Entry(3, 'truck'), _Entry(6, 'van', deprecated=True, merged_into=3)),
        )
    )
    item = _item('van')
    assert assign_classes_by_name([item], reg) == 1
    assert (item.class_id, item.class_name) == (3, 'truck')


def test_a_detection_below_the_primary_floor_stays_a_low_confidence_proposal() -> None:
    reg = registry_name_index(cast('Any', _Registry(_Entry(1, 'car'))))
    weak = _item('car')
    weak.class_source = 'item_low_conf'
    assert assign_classes_by_name([weak], reg, 'item_low_conf') == 0
    assert (weak.class_id, weak.class_source) == (None, 'item_low_conf')


def test_an_already_classed_or_labeled_item_is_left_alone() -> None:
    reg = registry_name_index(cast('Any', _Registry(_Entry(1, 'car'))))
    classed = _item('car', class_id=9, class_name='other')
    assert assign_classes_by_name([classed], reg) == 0
    assert classed.class_id == 9


@pytest.mark.asyncio
async def test_the_resolved_source_is_a_guess_the_vlm_and_clustering_still_see(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The detector's class is not a classifier label: the VLM may still label the item and it
    stays in the clustering pool."""
    from curation.autolabel_record_fakes import AutolabelRecord
    from src.services.curation.autolabel.selection import resolve_vlm_selection

    assert not is_classifier_class_source(DETECTOR_CLASS_SOURCE)
    assert DETECTOR_CLASS_SOURCE not in confident_class_sources()
    AutolabelRecord().install(monkeypatch)
    selection = await resolve_vlm_selection(
        class_id=None,
        cluster_uid=None,
        classifier_confidence_skip_vlm=0.8,
        item_filter=None,
        max_vlm_crops=0,
        scope_override=None,
    )
    assert selection.where is not None
    sources = cast('list[str]', selection.where.params['al_classifier_sources'])
    assert DETECTOR_CLASS_SOURCE not in sources


class _Ensurer:
    """Stands in for the registry write: remembers what was asked and hands out the next id."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, wanted: Sequence[tuple[str, str]]) -> dict[str, tuple[int, str]]:
        found: dict[str, tuple[int, str]] = {}
        for name, label in wanted:
            self.asked.append((name, label))
            found[name] = (100 + len(self.asked), name)
        return found


def _service(
    policy: IngestPolicy,
    tmp_path: Any,
    *,
    ensurer: _Ensurer | None = None,
    registry: _Registry | None = None,
) -> CurationIngestService:
    labels = tmp_path / 'labels.txt'
    labels.write_text('gadget\nwidget\n')
    profile = DetectionProfile(
        name='item',
        detector_model='proposer',
        assigns_class=False,
        labels_path=str(labels),
        input_size=320,
        batch_limit=8,
    )
    detections = [(0.05, 0.05, 0.6, 0.6, 0.9, 1), (0.1, 0.6, 0.4, 0.9, 0.8, 0)]
    frame_engine = FakeModelPool(detections)
    svc = CurationIngestService(
        model_pool=frame_engine,
        registry=cast('Any', registry or _Registry(_Entry(7, 'widget'))),
        profile=profile,
        pe_encoder=FakePEEncoder(),
        config=CurationConfig(),
        policy=policy,
        class_ensurer=ensurer,
        recipe=bound_recipe(),
    )
    _attach_engine(svc, frame_engine, detections)
    return svc


def _by_label(record_rows: Record) -> dict[str, dict[str, Any]]:
    return {d['proposal_name']: d for d in record_rows.detections}


@pytest.mark.asyncio
async def test_ingest_gives_the_detector_class_by_default(
    tmp_path: Any, record_rows: Record
) -> None:
    svc = _service(IngestPolicy(), tmp_path)
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    by_label = _by_label(record_rows)
    widget, gadget = by_label['widget'], by_label['gadget']
    assert (widget['class_id'], widget['class_name']) == (7, 'widget')
    # No ensurer wired and no registry class of that name: the row keeps the detector's own label
    # (lineage) with no class id, and the item gets no class opinion: left a proposal, not guessed.
    assert (gadget['class_id'], gadget['class_name']) == (None, 'gadget')
    opinions = {
        d['proposal_name']: [
            (o['source'], o['class_name'], o['class_id_hint'])
            for o in record_rows.opinions[d['crop_id']]
        ]
        for d in record_rows.detections
    }
    assert opinions == {'widget': [('adopted_detector', 'widget', 7)], 'gadget': []}


@pytest.mark.asyncio
async def test_a_project_can_keep_detections_as_proposals(
    tmp_path: Any, record_rows: Record
) -> None:
    ensurer = _Ensurer()
    keep = IngestPolicy(detect=DetectFilter(class_resolution='proposal'))
    svc = _service(keep, tmp_path, ensurer=ensurer)
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    assert all(d['class_id'] is None for d in record_rows.detections)
    assert ensurer.asked == []


@pytest.mark.asyncio
async def test_ingest_creates_the_missing_class_by_name_once(
    tmp_path: Any, record_rows: Record
) -> None:
    ensurer = _Ensurer()
    svc = _service(IngestPolicy(), tmp_path, ensurer=ensurer)
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    await svc.ingest_one(offline_file(_jpeg_bytes(seed=1)), '/tmp/b.jpg')
    # 'widget' is in the registry already; 'gadget' is not, and is created once per service.
    assert ensurer.asked == [('gadget', 'gadget')]
    gadgets = [d for d in record_rows.detections if d['proposal_name'] == 'gadget']
    assert len(gadgets) == 2
    assert {(d['class_id'], d['class_name']) for d in gadgets} == {(101, 'gadget')}


@pytest.mark.asyncio
async def test_a_deprecated_or_region_class_name_is_not_created_again(
    tmp_path: Any, record_rows: Record
) -> None:
    ensurer = _Ensurer()
    registry = _Registry(_Entry(7, 'widget'), _Entry(3, 'gadget', deprecated=True))
    svc = _service(IngestPolicy(), tmp_path, ensurer=ensurer, registry=registry)
    await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    assert ensurer.asked == []
    assert _by_label(record_rows)['gadget']['class_id'] is None
