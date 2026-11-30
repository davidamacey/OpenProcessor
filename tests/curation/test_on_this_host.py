"""``on_this_host``: a picture may go only to an endpoint on this host, the Docker host or loopback. Another
machine of the LAN, a ULA, a CGNAT node (Tailscale), a public address and a name that does not resolve are
refused. Every DNS answer is pinned through the policy's ``_resolve`` seam; nothing touches the network."""

from __future__ import annotations

import pytest

import src.services.labeling.vlm_url_policy as policy
from src.services.labeling.vlm_url_policy import UrlSyntaxError, compute_locality, on_this_host


@pytest.fixture
def dns(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    monkeypatch.setattr(policy, '_resolve', lambda host: list(table.get(host, [])))
    monkeypatch.setattr(policy, '_docker_gateway_addresses', lambda: frozenset({'172.17.0.1'}))
    policy.reset_policy_caches()
    return table


def _here(url: str) -> bool:
    return on_this_host(url, compute_locality(url))


@pytest.mark.parametrize(
    'url',
    [
        'http://vlm:8000/v1',
        'http://vlm:4612/v1',
        'http://openprocessor-vlm-1:8000/v1',
        'http://host.docker.internal:8000/v1',
        'http://172.17.0.1:8000/v1',
        'http://127.0.0.1:8000/v1',
        'http://127.5.4.3:8000/v1',
        'http://[::1]:8000/v1',
        'http://localhost:8000/v1',
        'http://LOCALHOST.:8000/v1',
    ],
)
def test_the_host_the_stack_and_loopback_are_this_host(url: str, dns: dict[str, list[str]]) -> None:
    dns['vlm'] = ['172.20.0.9']
    dns['openprocessor-vlm-1'] = ['172.20.0.9']
    dns['localhost'] = ['127.0.0.1']
    assert _here(url) is True


@pytest.mark.parametrize(
    'url',
    [
        'http://192.168.1.20:8000/v1',
        'http://10.0.0.5:8000/v1',
        'http://172.16.4.4:8000/v1',
        'http://[fd12:3456::7]:8000/v1',
        'http://100.64.0.5:8000/v1',
        'http://100.127.255.254:8000/v1',
        'http://8.8.8.8:8000/v1',
        'http://[2001:4860:4860::8888]:8000/v1',
    ],
)
def test_another_machine_is_not_this_host(url: str, dns: dict[str, list[str]]) -> None:
    assert _here(url) is False


@pytest.mark.parametrize('name', ['nas', 'mac-studio', 'api', 'openprocessor-other-1', 'vlm2'])
def test_a_bare_name_that_is_not_the_stacks_model_service_is_not_this_host(
    name: str, dns: dict[str, list[str]]
) -> None:
    """A LAN machine reached by a bare name (a search domain, mDNS) answers with a private address and no
    dot, so its locality is ``compose``; it is still another machine."""
    dns[name] = ['192.168.1.20']
    url = f'http://{name}:8000/v1'
    assert compute_locality(url) == 'compose'
    assert _here(url) is False


def test_a_dotted_name_that_resolves_to_loopback_is_not_a_loopback_literal(
    dns: dict[str, list[str]],
) -> None:
    dns['vlm.example.com'] = ['127.0.0.1']
    assert _here('http://vlm.example.com:8000/v1') is False


def test_a_name_with_a_public_answer_or_none_is_not_this_host(dns: dict[str, list[str]]) -> None:
    dns['api.example.com'] = ['93.184.216.34']
    dns['mixed.example.com'] = ['192.168.1.5', '93.184.216.34']
    assert _here('http://api.example.com/v1') is False
    assert _here('http://mixed.example.com/v1') is False
    assert _here('http://nowhere.example.com/v1') is False


@pytest.mark.parametrize('locality', ['private', 'external', 'unknown'])
def test_a_locality_other_than_compose_or_host_refuses_a_name_too(
    locality: policy.Locality,
) -> None:
    assert on_this_host('http://vlm.lan:8000/v1', locality) is False


def test_a_url_that_is_not_one_is_not_this_host() -> None:
    assert on_this_host('ftp://localhost/v1', 'host') is False
    assert on_this_host('', 'compose') is False
    with pytest.raises(UrlSyntaxError):
        compute_locality('')
