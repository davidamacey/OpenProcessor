"""A list whose count missed its budget answers ``total_unknown`` with a total of 0 (by design): every
client that reads a total asks again, and never takes that 0 for a count."""

from __future__ import annotations

import pytest

from tests.scripts._live_clients import (
    PROJECT,
    Answer,
    Api,
    Response,
    live,
    phone_client,
    serve,
    ui,
)


UNKNOWN = {'total': 0, 'total_unknown': True, 'items': []}
KNOWN = {'total': 7, 'total_unknown': False, 'items': []}


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The asks are counted, not waited for: a clock that the sleeps move."""
    import time

    now = [0.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(time, 'sleep', lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setenv('OP_API_KEY', 'op_k')


def test_the_live_tiers_read_asks_until_the_total_is_known() -> None:
    with serve(Answer(200, UNKNOWN), Answer(200, KNOWN)) as (url, seen):
        assert live.api_get(url, PROJECT, '/images?limit=1')['total'] == 7
    assert len(seen) == 2


def test_the_live_tiers_read_never_hands_on_an_unknown_total() -> None:
    with serve(Answer(200, UNKNOWN)) as (url, seen), pytest.raises(AssertionError, match='unknown'):
        live.api_get(url, PROJECT, '/images?limit=1')
    assert len(seen) == 40


def test_the_ui_run_counts_a_cluster_once_the_total_is_known() -> None:
    api = Api(Response(200, UNKNOWN), Response(200, KNOWN))
    assert ui.validated_in_cluster(api, '/p', 'u') == 7
    assert len(api.asked) == 2


def test_the_phone_gate_counts_the_trash_once_the_total_is_known() -> None:
    with serve(Answer(200, UNKNOWN), Answer(200, KNOWN)) as (url, seen):
        assert phone_client(url).trash_count('family') == 7
    assert len(seen) == 2


def test_the_phone_gate_never_reads_an_unknown_trash_as_an_empty_one() -> None:
    with serve(Answer(200, UNKNOWN)) as (url, _seen), pytest.raises(TimeoutError):
        phone_client(url).trash_count('family')
