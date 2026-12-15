"""`GET /crops/locate`: the route answers the service's position with the same filter and sort as
the list. Positions and cursors against real rows are `tests/db/test_item_reads.py`."""

from __future__ import annotations

from typing import Literal

import pytest

from curation.crops_route_fakes import BASE, ListLocation, Scripted, scripted_client
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CropLocation
from src.services.curation.list_locate import Absent


CROP = f'{5:032x}'


def test_a_crop_in_view_serves_its_index_cursors_and_the_capped_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    where = ListLocation(
        index=10_000, total=10_000, cursor_before='before', cursor_after='after',
        previous_id=f'{4:032x}', index_capped=True, total_capped=True,
    )  # fmt: skip
    script = Scripted(location=CropLocation(where, Total(10_000, capped=True)))
    body = (
        scripted_client(monkeypatch, script)
        .get(
            f'{BASE}/crops/locate',
            params={'crop_id': CROP, 'sort': 'confidence:asc', 'class_name': 'car'},
        )
        .json()
    )
    assert body['in_view'] is True
    assert (body['index'], body['index_capped']) == (10_000, True)
    assert (body['total'], body['total_capped'], body['total_unknown']) == (10_000, True, False)
    assert (body['cursor_before'], body['cursor_after']) == ('before', 'after')
    assert body['reason'] is None
    call = script.locate_calls[-1]
    assert call['sort_id'] == 'confidence:asc'
    assert call['filter'].class_names == ['car']
    assert call['crop_id'].hex == CROP


@pytest.mark.parametrize(
    ('reason', 'message'),
    [('filtered_out', 'not in the current filtered view'), ('not_found', 'No such crop')],
)
def test_a_crop_not_in_the_list_says_why(
    monkeypatch: pytest.MonkeyPatch, reason: Literal['not_found', 'filtered_out'], message: str
) -> None:
    script = Scripted(location=CropLocation(Absent(reason), Total.exact(7)))
    body = (
        scripted_client(monkeypatch, script)
        .get(f'{BASE}/crops/locate', params={'crop_id': CROP})
        .json()
    )
    assert body['in_view'] is False
    assert body['index'] is None
    assert (body['cursor_before'], body['cursor_after']) == (None, None)
    assert body['reason'] == reason
    assert message in body['reason_message']
    assert body['total'] == 7


def test_a_computed_order_and_a_bad_crop_id_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    client = scripted_client(monkeypatch, Scripted())
    assert (
        client.get(
            f'{BASE}/crops/locate', params={'crop_id': CROP, 'order': 'outliers'}
        ).status_code
        == 400
    )
    assert client.get(f'{BASE}/crops/locate', params={'crop_id': 'nope'}).status_code == 400
