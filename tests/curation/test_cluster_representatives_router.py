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


def test_pages_by_cursor_see_every_cluster_once(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record()
    client = curation_client(monkeypatch, record)
    seen: list[str] = []
    params: dict[str, object] = {'max_clusters': 1}
    for _ in range(5):
        body = client.get(URL, params=params).json()
        seen += list(body['clusters'])
        assert 'offset' not in body
        if body['next_cursor'] is None:
            break
        params = {'max_clusters': 1, 'cursor': body['next_cursor']}
    assert seen == [str(uid(1)), str(uid(2)), str(uid(3))]
    assert record.calls['reps'][-1] == ([uid(3)], 4)


def test_a_foreign_cursor_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = curation_client(monkeypatch, _record()).get(URL, params={'cursor': 'garbage'})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'cursor_invalid'


def test_the_class_filter_is_passed_to_the_read(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record()
    curation_client(monkeypatch, record).get(URL, params={'class_id': 5})
    assert record.calls['page'][0]['class_id'] == 5


def test_a_filling_partition_lists_no_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    body = curation_client(monkeypatch, _record(filling=True)).get(URL).json()
    assert body['clusters'] == {}
    assert body['count'] == 0
