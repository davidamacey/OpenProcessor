"""A calendar link is fetched only from public https addresses, with redirects re-checked, a size cap and a
timeout; nothing inside the deployment is ever reached and the address never appears in an error."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from src.services.labeling import vlm_url_policy
from src.services.labeling.vlm_pinning import PinnedTransport
from src.services.library.calendar import ics_fetch


if TYPE_CHECKING:
    from collections.abc import Callable

PUBLIC = '93.184.216.34'
SECRET = 'https://cal.example.org/private/TOKEN-CANARY-7Q/anna.ics'
DNS = {
    'cal.example.org': [PUBLIC],
    'other.example.org': [PUBLIC],
    'inside.example.org': ['10.1.2.3'],
    'meta.example.org': ['169.254.169.254'],
    'mixed.example.org': [PUBLIC, '192.168.1.20'],
    'localhost': ['127.0.0.1'],
}


@pytest.fixture(autouse=True)
def world(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """A resolver that knows a few names, and a transport that records what would have been sent."""
    vlm_url_policy.reset_policy_caches()
    monkeypatch.setattr(vlm_url_policy, '_resolve', lambda host: list(DNS.get(host, [])))
    sent: list[httpx.Request] = []
    monkeypatch.setattr(ics_fetch, '_transport_for', lambda host, checked: _Recorder(sent))
    return sent


class _Recorder(httpx.AsyncBaseTransport):
    """Answers every request with what ``answer`` (set per test through ``set_answer``) says."""

    answer: Callable[[httpx.Request], httpx.Response] = staticmethod(lambda r: httpx.Response(404))

    def __init__(self, sent: list[httpx.Request]) -> None:
        self._sent = sent

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self._sent.append(request)
        return type(self).answer(request)


def _answer(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    monkeypatch.setattr(_Recorder, 'answer', staticmethod(handler))


def _fetch(url: str, validator: str | None = None) -> ics_fetch.Fetched:
    return asyncio.run(ics_fetch.fetch(url, validator))


def _refused(url: str) -> ics_fetch.FetchError:
    with pytest.raises(ics_fetch.FetchError) as raised:
        _fetch(url)
    return raised.value


def test_a_public_https_link_is_fetched_and_its_etag_kept(
    monkeypatch: pytest.MonkeyPatch, world: list[httpx.Request]
) -> None:
    _answer(monkeypatch, lambda r: httpx.Response(200, content=b'BEGIN', headers={'ETag': '"v1"'}))
    got = _fetch(SECRET)
    assert (got.body, got.validator) == (b'BEGIN', 'etag:"v1"')
    assert str(world[0].url) == SECRET
    assert 'if-none-match' not in world[0].headers


def test_the_last_modified_date_is_the_validator_when_there_is_no_etag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamp = 'Mon, 01 Jun 2026 00:00:00 GMT'
    _answer(
        monkeypatch, lambda r: httpx.Response(200, content=b'x', headers={'Last-Modified': stamp})
    )
    assert _fetch(SECRET).validator == f'lm:{stamp}'


def test_a_known_validator_is_sent_and_a_304_keeps_it(
    monkeypatch: pytest.MonkeyPatch, world: list[httpx.Request]
) -> None:
    _answer(monkeypatch, lambda r: httpx.Response(304))
    got = _fetch(SECRET, 'etag:"v1"')
    assert (got.body, got.validator) == (None, 'etag:"v1"')
    assert world[0].headers['if-none-match'] == '"v1"'
    _fetch(SECRET, 'lm:Mon, 01 Jun 2026 00:00:00 GMT')
    assert world[1].headers['if-modified-since'] == 'Mon, 01 Jun 2026 00:00:00 GMT'


def test_a_webcal_link_is_fetched_over_https(
    monkeypatch: pytest.MonkeyPatch, world: list[httpx.Request]
) -> None:
    _answer(monkeypatch, lambda r: httpx.Response(200, content=b'x'))
    _fetch('webcal://cal.example.org/a.ics')
    assert str(world[0].url) == 'https://cal.example.org/a.ics'


@pytest.mark.parametrize(
    'url',
    [
        'http://cal.example.org/a.ics',
        'ftp://cal.example.org/a.ics',
        'https://user:pw@cal.example.org/a.ics',
        'https://cal.example.org/a b.ics',
        'https://cal.example.org/a.ics\r\nHost: evil',
        'https://triton-server/a.ics',
        'https://api-py:4603/a.ics',
        'https://postgres/a.ics',
        'https://localhost/a.ics',
        'https://127.0.0.1/a.ics',
        'https://[::1]/a.ics',
        'https://10.0.0.5/a.ics',
        'https://192.168.1.10/a.ics',
        'https://172.17.0.1/a.ics',
        'https://169.254.169.254/latest/meta-data',
        'https://0.0.0.0/a.ics',
        'https://2130706433/a.ics',
        'https://0x7f.0.0.1/a.ics',
        'https://[::ffff:127.0.0.1]/a.ics',
        'https://inside.example.org/a.ics',
        'https://meta.example.org/a.ics',
        'https://mixed.example.org/a.ics',
        '',
    ],
)
def test_an_address_inside_or_malformed_is_refused_before_any_request(
    url: str, world: list[httpx.Request]
) -> None:
    error = _refused(url)
    assert error.code == 'calendar_url_denied'
    assert world == []


def test_a_name_that_does_not_resolve_is_unreachable_not_denied(world: list[httpx.Request]) -> None:
    assert _refused('https://nowhere.example.org/a.ics').code == 'ics_unreachable'
    assert world == []


def test_a_redirect_to_an_internal_address_is_refused_on_the_second_hop(
    monkeypatch: pytest.MonkeyPatch, world: list[httpx.Request]
) -> None:
    _answer(
        monkeypatch,
        lambda r: httpx.Response(302, headers={'Location': 'https://inside.example.org/x'}),
    )
    assert _refused(SECRET).code == 'calendar_url_denied'
    assert len(world) == 1


@pytest.mark.parametrize(
    'target', ['http://other.example.org/a.ics', 'https://triton-server/a.ics', '//10.0.0.5/a.ics']
)
def test_a_redirect_to_plain_http_or_a_service_is_refused(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    _answer(monkeypatch, lambda r: httpx.Response(307, headers={'Location': target}))
    assert _refused(SECRET).code == 'calendar_url_denied'


def test_a_public_redirect_is_followed(
    monkeypatch: pytest.MonkeyPatch, world: list[httpx.Request]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != '/moved/a.ics':
            return httpx.Response(301, headers={'Location': '/moved/a.ics'})
        return httpx.Response(200, content=b'ok')

    _answer(monkeypatch, handler)
    assert _fetch(SECRET).body == b'ok'
    assert [str(r.url) for r in world] == [SECRET, 'https://cal.example.org/moved/a.ics']


def test_redirects_stop_after_the_limit(
    monkeypatch: pytest.MonkeyPatch, world: list[httpx.Request]
) -> None:
    _answer(
        monkeypatch,
        lambda r: httpx.Response(302, headers={'Location': 'https://other.example.org/again'}),
    )
    error = _refused(SECRET)
    assert error.code == 'ics_unreachable'
    assert len(world) == ics_fetch.MAX_REDIRECTS + 1


def test_a_declared_size_over_the_cap_is_refused_without_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _answer(
        monkeypatch,
        lambda r: httpx.Response(
            200, content=b'x', headers={'Content-Length': str(ics_fetch.MAX_BYTES + 1)}
        ),
    )
    assert _refused(SECRET).code == 'ics_too_large'


def test_a_body_over_the_cap_is_cut_off_while_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ics_fetch, 'MAX_BYTES', 1000)
    _answer(monkeypatch, lambda r: httpx.Response(200, content=b'x' * 2000))
    assert _refused(SECRET).code == 'ics_too_large'


@pytest.mark.parametrize('status', [401, 403, 404, 410, 500, 503])
def test_an_error_status_is_unreachable(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    _answer(monkeypatch, lambda r: httpx.Response(status))
    assert _refused(SECRET).code == 'ics_unreachable'


def test_a_timeout_and_a_reset_are_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout('slow', request=request)

    _answer(monkeypatch, boom)
    assert _refused(SECRET).code == 'ics_unreachable'


def test_the_whole_fetch_has_a_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ics_fetch, 'TOTAL_SECONDS', 0.05)

    async def slow(*_: Any) -> Any:
        await asyncio.sleep(5)

    monkeypatch.setattr(ics_fetch, '_hop', slow)
    assert _refused(SECRET).code == 'ics_unreachable'


@pytest.mark.parametrize('status', [200, 302, 404])
def test_no_error_or_log_carries_the_address(
    monkeypatch: pytest.MonkeyPatch, status: int, caplog: pytest.LogCaptureFixture
) -> None:
    _answer(
        monkeypatch,
        lambda r: httpx.Response(status, headers={'Location': 'https://inside.example.org/'}),
    )
    caplog.set_level('DEBUG')
    said = ''
    try:
        _fetch(SECRET)
    except ics_fetch.FetchError as error:
        said = str(error)
    assert 'TOKEN-CANARY-7Q' not in said
    assert 'cal.example.org' not in said
    assert 'TOKEN-CANARY-7Q' not in caplog.text


def test_the_connection_is_pinned_to_the_vetted_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(vlm_url_policy, '_resolve', lambda host: list(DNS.get(host, [])))
    checked = ics_fetch.check_url(SECRET)
    assert checked.addresses == (PUBLIC,)
    assert isinstance(ics_fetch._transport_for('cal.example.org', checked), PinnedTransport)
    literal = ics_fetch.check_url(f'https://{PUBLIC}/a.ics')
    assert literal.addresses is None
    assert ics_fetch._transport_for(PUBLIC, literal) is None
