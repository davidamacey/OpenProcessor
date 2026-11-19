"""The item wire reports ``embedding_states`` per space (embeddings plan 5.7), never one
``embedding_state``.

The record carries no vector state until lane S3 (vectors) moves it, so the map is empty here; S3
adds the per-space values with the vector tables.
"""

from __future__ import annotations

import pytest

from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CropPage


@pytest.fixture
def script() -> Scripted:
    return Scripted()


def test_the_list_serves_the_per_space_map_and_no_single_state(
    monkeypatch: pytest.MonkeyPatch, script: Scripted
) -> None:
    script.page = CropPage([record(1), record(2)], None, counts(Total.exact(2)))
    r = scripted_client(monkeypatch, script).get(f'{BASE}/crops')
    assert r.status_code == 200, r.text
    for item in r.json()['crops']:
        assert isinstance(item['embedding_states'], dict)
        assert 'embedding_state' not in item


def test_the_single_item_serves_the_per_space_map_and_no_single_state(
    monkeypatch: pytest.MonkeyPatch, script: Scripted
) -> None:
    script.by_ids = [record(1)]
    r = scripted_client(monkeypatch, script).get(f'{BASE}/crops/{record(1).crop_id.hex}')
    assert r.status_code == 200, r.text
    assert isinstance(r.json()['embedding_states'], dict)
    assert 'embedding_state' not in r.json()
