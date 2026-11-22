"""The item wire reports ``embedding_states`` per space (embeddings plan 5.7), never one
``embedding_state``: the states a record carries from its page read are served as they are, on the
list and on the single item."""

from __future__ import annotations

import dataclasses

import pytest

from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client
from src.db.repos.item_provenance import ItemProvenance
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CropPage


STATES = {'pe_core_v1_1024': 'embedded', 'mobileclip_v1_512': 'not_selected'}


def _with_states(n: int):
    return dataclasses.replace(record(n), provenance=ItemProvenance(embedding_states=STATES))


@pytest.fixture
def script() -> Scripted:
    return Scripted()


def test_the_list_serves_the_per_space_map_and_no_single_state(
    monkeypatch: pytest.MonkeyPatch, script: Scripted
) -> None:
    script.page = CropPage([_with_states(1), record(2)], None, counts(Total.exact(2)))
    r = scripted_client(monkeypatch, script).get(f'{BASE}/crops')
    assert r.status_code == 200, r.text
    first, second = r.json()['crops']
    assert first['embedding_states'] == STATES
    assert second['embedding_states'] == {}
    assert 'embedding_state' not in first


def test_the_single_item_serves_the_per_space_map_and_no_single_state(
    monkeypatch: pytest.MonkeyPatch, script: Scripted
) -> None:
    script.by_ids = [_with_states(1)]
    r = scripted_client(monkeypatch, script).get(f'{BASE}/crops/{record(1).crop_id.hex}')
    assert r.status_code == 200, r.text
    assert r.json()['embedding_states'] == STATES
    assert 'embedding_state' not in r.json()
