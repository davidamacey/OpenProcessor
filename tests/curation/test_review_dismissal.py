"""The review-dismissal list.

- ``GET /crops?review_dismissed=true`` lists items hidden from review;
  ``POST /crops/{id}/review_undismiss`` returns one to the queues;
  items carry ``review_dismissed_at``.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CropPage


if TYPE_CHECKING:
    import pytest

DISMISSED_AT = dt.datetime(2026, 9, 1, tzinfo=dt.UTC)


def test_dismissed_list_asks_for_the_dismissed_and_serves_the_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    script.page = CropPage(
        [record(1, review_dismissed_at=DISMISSED_AT)], None, counts(Total.exact(1))
    )
    client = scripted_client(monkeypatch, script)
    r = client.get(f'{BASE}/crops', params={'review_dismissed': 'true'})
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['filter'].review_dismissed is True
    assert r.json()['crops'][0]['review_dismissed_at'] == '2026-09-01T00:00:00+00:00'


def test_a_listed_item_that_is_not_dismissed_serves_no_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    script.page = CropPage([record(1)], None, counts(Total.exact(1)))
    client = scripted_client(monkeypatch, script)
    (served,) = client.get(f'{BASE}/crops', params={'review_dismissed': 'false'}).json()['crops']
    assert script.page_calls[-1]['filter'].review_dismissed is False
    assert served['review_dismissed_at'] is None
