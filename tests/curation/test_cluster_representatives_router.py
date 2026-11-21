"""``GET {P}/clusters/representatives``: one page of the serving partition's clusters by live size,
each with its best-scored members, read in one statement."""

from __future__ import annotations

from typing import TYPE_CHECKING

from curation._cluster_cards_helpers import Record, card_row, curation_client, uid


if TYPE_CHECKING:
    import pytest


URL = '/curation/projects/default/clusters/representatives'


def _record(*, filling: bool = False) -> Record:
    return Record([card_row(1, 30), card_row(2, 20), card_row(3, 10)], filling=filling)


def test_the_page_is_keyed_by_cluster_largest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    body = curation_client(monkeypatch, _record()).get(URL, params={'per_cluster': 2}).json()
    assert list(body['clusters']) == [str(uid(1)), str(uid(2)), str(uid(3))]
    assert body['count'] == 3
    assert body['clusters'][str(uid(1))][0]['class_name'] == 'van'


def test_the_offset_and_page_size_bound_the_clusters_read(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record()
    body = (
        curation_client(monkeypatch, record)
        .get(URL, params={'offset': 1, 'max_clusters': 1})
        .json()
    )
    assert list(body['clusters']) == [str(uid(2))]
    assert record.calls['page'][0]['offset'] == 1
    assert record.calls['reps'] == [([uid(2)], 4)]


def test_the_class_filter_is_passed_to_the_read(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record()
    curation_client(monkeypatch, record).get(URL, params={'class_id': 5})
    assert record.calls['page'][0]['class_id'] == 5


def test_a_filling_partition_lists_no_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    body = curation_client(monkeypatch, _record(filling=True)).get(URL).json()
    assert body['clusters'] == {}
    assert body['count'] == 0


def test_an_offset_past_the_limit_is_422_and_zero_is_200(monkeypatch: pytest.MonkeyPatch) -> None:
    client = curation_client(monkeypatch, _record())
    assert client.get(URL, params={'offset': 70_000}).status_code == 422
    assert client.get(URL, params={'offset': 0}).status_code == 200
