"""The live tests' client asks again for a list whose total the server could not count in time."""

from __future__ import annotations

import httpx

from tests.live._totals import ASKS, KnownTotalsClient


def _client(bodies: list[dict[str, object]], seen: list[str]) -> KnownTotalsClient:
    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.method)
        return httpx.Response(200, json=bodies[min(len(seen), len(bodies)) - 1])

    return KnownTotalsClient(
        base_url='http://harness', transport=httpx.MockTransport(answer), wait_s=0.0
    )


UNKNOWN: dict[str, object] = {'items': [1], 'total': 0, 'total_unknown': True}
KNOWN: dict[str, object] = {'items': [1], 'total': 1, 'total_unknown': False}


def test_a_list_with_an_unknown_total_is_asked_again_until_it_is_counted() -> None:
    seen: list[str] = []
    with _client([UNKNOWN, UNKNOWN, KNOWN], seen) as client:
        assert client.get('/regions').json() == KNOWN
    assert len(seen) == 3


def test_a_total_that_never_gets_counted_comes_back_unknown() -> None:
    seen: list[str] = []
    with _client([UNKNOWN], seen) as client:
        assert client.get('/regions').json() == UNKNOWN
    assert len(seen) == ASKS


def test_other_answers_and_writes_are_sent_once() -> None:
    seen: list[str] = []
    with _client([UNKNOWN], seen) as client:
        client.post('/regions')
    assert seen == ['POST']
    plain: list[dict[str, object]] = [{'status': 'ok'}]
    for body in ([KNOWN], plain):
        seen.clear()
        with _client(body, seen) as client:
            client.get('/live')
        assert seen == ['GET']
