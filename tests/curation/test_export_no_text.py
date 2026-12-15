"""No export writer holds a reading of plate text, in any mode (sink S10).

The rows an export builds, the label files it writes and the manifest it reads its rows from carry a
box, a class and an image, never the text read from a box. The test walks every dataclass of the
export row modules and the manifest line the export reads, with a reading in the box it serialises.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from types import SimpleNamespace

import pytest

from src.db.repos.export_reads import _line
from src.db.repos.item_records import BoxRecord, ItemRecord
from src.services.curation import export_rows, export_single_class_rows, export_support
from tests._fake_args import fake_as


CANARY = 'ZZ99QQ88CANARY'


def row_classes() -> list[type]:
    found = [
        cls
        for module in (export_support, export_rows, export_single_class_rows)
        for cls in vars(module).values()
        if isinstance(cls, type)
        and dataclasses.is_dataclass(cls)
        and cls.__module__ == module.__name__
    ]
    assert found, 'no export row dataclass found: the walk checked nothing'
    return found


@pytest.mark.parametrize('cls', row_classes(), ids=lambda c: c.__name__)
def test_no_export_row_has_a_text_field(cls: type) -> None:
    names = [f.name for f in dataclasses.fields(cls)]
    assert not [n for n in names if 'text' in n], names


def manifest_row() -> SimpleNamespace:
    return SimpleNamespace(
        photo_key=1,
        item_key=2,
        image_id=uuid.UUID(int=3),
        crop_id=uuid.UUID(int=4),
        storage_key='k/1.jpg',
        bbox=[0.1, 0.1, 0.9, 0.9],
        class_id=5,
        class_name='car',
        holdout=False,
        dataset_split=None,
        source_stem=None,
        stratum='s',
        hard_negative=False,
        photo_items=1,
        region_status='detected',
    )


def box_with_reading() -> BoxRecord:
    return BoxRecord(
        box_id='b1',
        box_key=7,
        bbox=[0.2, 0.2, 0.4, 0.4],
        state='accepted',
        score=0.9,
        detector='det',
        detector_version='1',
        source=None,
        bbox_correct=None,
        confidence=None,
        rejection_reason=None,
        text=CANARY,
        text_source='ocr',
        text_choice='ocr',
        text_disagreement=False,
        text_fold=CANARY,
        ordinal=0,
        detected_at=None,
        text_frame=CANARY,
    )


def test_a_manifest_line_of_the_region_export_holds_no_reading() -> None:
    region = SimpleNamespace(boxes=[box_with_reading()])
    line = _line(manifest_row(), fake_as(ItemRecord, region))
    assert CANARY not in line
    boxes = json.loads(line)['boxes']
    assert [b['box_id'] for b in boxes] == ['b1']
    assert not [k for b in boxes for k in b if 'text' in k]
