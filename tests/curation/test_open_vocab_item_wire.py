"""Open-vocabulary filters of ``GET /crops`` (the item wire is proved in test_wire_ported.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from curation.crops_route_fakes import Scripted, assert_not_moved, refusing_client, scripted_client


if TYPE_CHECKING:
    import pytest

URL = '/curation/projects/default/crops'
POLY = [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5]]


def test_the_open_vocab_filters_wait_for_their_family(monkeypatch: pytest.MonkeyPatch) -> None:
    # lane S8d moves them and restores the rule of the old cases: a set and a prompt narrow the list
    refusing = refusing_client(monkeypatch)
    assert_not_moved(refusing, 'open_vocab', 'open_vocab_set', open_vocab_set='street')
    assert_not_moved(refusing, 'open_vocab', 'source_prompt', source_prompt='traffic cone')


def test_the_class_source_of_a_proposal_reaches_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    r = client.get(URL, params={'class_source': 'open_vocab_proposal'})
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['filter'].class_source == 'open_vocab_proposal'
