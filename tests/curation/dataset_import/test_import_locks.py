"""The lock rule inside an import: a human-owned label or box is never
written, whether the human edit landed before the plan or between the plan
and the write."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.dataset_import.harness import Harness, activate_region_profile, map_all, write_yolo
from src.config.region_fields import get_region_fields
from src.domain.region_boxes import read_boxes
from src.services.curation.dataset_import import control
from src.services.curation.dataset_import.item_labels import plan_item_labels
from src.services.curation.dataset_import.mapping import ClassMappingEntry, MapTarget
from src.services.curation.dataset_import.scan import LabelBox


if TYPE_CHECKING:
    from pathlib import Path

BOX = (0.1, 0.1, 0.5, 0.5)
CAR = MapTarget(kind='item', class_id=0, class_name='car')


pytestmark = pytest.mark.db


def _doc(**fields: Any) -> dict[str, Any]:
    from src.services.detection.geometry import crop_id

    return {
        'crop_id': crop_id('img', list(BOX)),
        'image_id': 'img',
        'bbox_norm': list(BOX),
        'class_id': 7,
        'class_name': 'bus',
        **fields,
    }


@pytest.mark.parametrize(
    'fields',
    [
        {'class_source': 'human', 'label_source': 'human', 'test_holdout': True},
        {'class_source': 'vlm', 'label_source': 'vlm', 'test_holdout': True},
        {'class_source': 'external_label', 'label_source': 'import', 'test_holdout': True},
    ],
)
def test_a_frozen_holdout_match_is_never_written(fields: dict[str, Any]) -> None:
    (plan,) = plan_item_labels([_doc(**fields)], [(LabelBox('car', BOX), CAR)], image_id='img')
    assert plan.action == 'locked_conflict'


@pytest.mark.parametrize(
    'fields',
    [
        {'class_source': 'human', 'label_source': 'human'},
        {'class_source': 'human_move', 'label_source': 'human'},
        {'class_source': 'vlm', 'label_source': 'human'},
    ],
)
def test_a_person_owned_match_is_written_and_the_fold_decides(fields: dict[str, Any]) -> None:
    """The import's claim ranks below a person's, so the plan writes it and the fold reports the
    loss (``ApplyOutcome.conflicts``); the plan no longer decides who wins."""
    (plan,) = plan_item_labels([_doc(**fields)], [(LabelBox('car', BOX), CAR)], image_id='img')
    assert plan.action == 'updated'


def test_the_same_class_on_a_human_item_is_a_noop() -> None:
    doc = _doc(class_id=0, class_name='car', class_source='human', label_source='human')
    (plan,) = plan_item_labels([doc], [(LabelBox('car', BOX), CAR)], image_id='img')
    assert plan.action == 'noop'


def test_machine_and_older_import_items_are_updated() -> None:
    machine = _doc(class_source='vlm', label_source='vlm')
    (plan,) = plan_item_labels([machine], [(LabelBox('car', BOX), CAR)], image_id='img')
    assert plan.action == 'updated'
    older_import = _doc(class_source='external_label', label_source='import', class_validated=True)
    (plan,) = plan_item_labels([older_import], [(LabelBox('car', BOX), CAR)], image_id='img')
    assert plan.action == 'updated'  # a newer dataset version may correct an older one


@pytest.mark.asyncio
async def test_region_boxes_are_never_written_over_a_human_box_or_verdict(
    tmp_path: Path, monkeypatch
) -> None:
    activate_region_profile(parent_classes=('car',))
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    mapping = [
        *map_all(h.registry, 'car'),
        ClassMappingEntry(dataset_class='wheel', action='region'),
    ]
    root = tmp_path / 'ds'
    write_yolo(root, names=['car', 'wheel'], images={'a': ['0 0.3 0.3 0.4 0.4']})
    await h.run(h.request(root, map_all(h.registry, 'car')))  # the parent exists, no boxes yet
    (cid,) = h.items
    F = get_region_fields()
    human_box = {
        'box_id': 'b1',
        'bbox_norm': [0.2, 0.2, 0.25, 0.25],
        'state': 'accepted',
        'source': 'human',
        'detector': 'human',
    }
    h.items[cid][F.boxes] = [human_box]
    root2 = tmp_path / 'ds2'
    write_yolo(
        root2, names=['car', 'wheel'], images={'a': ['0 0.3 0.3 0.4 0.4', '1 0.3 0.3 0.05 0.05']}
    )
    (root2 / 'images/train/a.jpg').write_bytes((root / 'images/train/a.jpg').read_bytes())
    store, _ = await h.run(h.request(root2, mapping))
    assert [b.source for b in read_boxes(h.items[cid], F)] == ['human']
    assert store.job.read()['report']['label_conflicts_locked'] == 1
    assert store.job.read()['report']['boxes_written'] == 0


@pytest.mark.asyncio
async def test_an_id_that_is_not_an_import_id_names_no_import(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': ['0 0.3 0.3 0.4 0.4']})
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    assert store is not None
    assert (await control.view_of(store.import_id)).import_id == store.import_id  # type: ignore[union-attr]
    for bad in ('../evil', '..', '.', '', 'evil', 'imp_20260101T000000_aaaaaaaa', '../../x'):
        assert await control.view_of(bad) is None
