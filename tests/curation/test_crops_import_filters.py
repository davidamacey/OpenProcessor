"""``GET /crops`` import filters: ``import_id``, ``dataset_split``, ``label_source``,
``on_negative_frame``, ``proposed_by_import``.

The route hands each one to the list service as a field of the item filter; what a field matches is
stated in ``tests/storage/test_item_filter_rules.py`` and run against rows in the database tests.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client
from src.db.repos.item_records import DetectionRecord
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CropPage


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

URL = f'{BASE}/crops'
IMPORT = uuid.UUID(int=500)


@pytest.fixture
def script() -> Scripted:
    return Scripted()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, script: Scripted) -> TestClient:
    return scripted_client(monkeypatch, script)


def _asked(client: TestClient, script: Scripted, **params: Any) -> Any:
    r = client.get(URL, params=params)
    assert r.status_code == 200, r.text
    return script.page_calls[-1]['filter']


def test_each_import_param_reaches_the_service_as_its_filter_field(
    client: TestClient, script: Scripted
) -> None:
    assert _asked(client, script, import_id=str(IMPORT)).import_id == str(IMPORT)
    assert _asked(client, script, dataset_split='val').dataset_split == 'val'
    assert _asked(client, script, label_source='import').label_source == 'import'


@pytest.mark.parametrize('wanted', [True, False])
def test_the_two_way_flags_reach_the_service_in_both_directions(
    client: TestClient, script: Scripted, wanted: bool
) -> None:
    assert _asked(client, script, on_negative_frame=wanted).on_negative_frame is wanted
    assert _asked(client, script, proposed_by_import=wanted).proposed_by_import is wanted


def test_a_param_left_out_is_not_a_constraint(client: TestClient, script: Scripted) -> None:
    f = _asked(client, script)
    assert f.is_empty()
    assert f.on_negative_frame is None
    assert f.proposed_by_import is None


def test_filters_combine_in_one_filter(client: TestClient, script: Scripted) -> None:
    f = _asked(
        client,
        script,
        import_id=str(IMPORT),
        on_negative_frame=True,
        proposed_by_import=True,
    )
    assert (f.import_id, f.on_negative_frame, f.proposed_by_import) == (str(IMPORT), True, True)


def test_the_wire_item_carries_the_import_fields(client: TestClient, script: Scripted) -> None:
    detection = DetectionRecord(
        analyser_id=1, bbox=[0.1, 0.1, 0.5, 0.5], class_name=None, class_id=None, confidence=None,
        proposal_name=None, blur_lap_var=None, blur_lap_ratio=None, blur_full_var=None,
        prompt=None, mask_polygon=None, keypoints=None, import_id=IMPORT,
    )  # fmt: skip
    item = replace(
        record(1, import_ids=[IMPORT]),
        detections=(detection,),
        dataset_split='val',
        on_negative_frame=True,
    )
    other = record(2)
    script.page = CropPage([item, other], None, counts(Total.exact(2)))
    served, plain = client.get(URL, params={'import_id': str(IMPORT)}).json()['crops']
    assert served['proposed_by_import'] == str(IMPORT)
    assert served['import_ids'] == [str(IMPORT)]
    assert (served['dataset_split'], served['on_negative_frame']) == ('val', True)
    assert (plain['dataset_split'], plain['on_negative_frame']) == (None, False)
