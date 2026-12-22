"""The port guard of ``scripts/docs/capture_backend_screens.py``: ports 4600-4799 are not captured,
except the ports of one release-round install that the caller names."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.docs import capture_backend_screens as screens


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The parsed arguments of every capture that got past the guard."""
    runs: list[Any] = []
    monkeypatch.setattr(screens, 'capture', runs.append)
    return runs


def _capture(api: str, *extra: str) -> int:
    return screens.main(['capture', '--api', api, '--out', 'unused', *extra])


@pytest.mark.parametrize('port', [4603, 4703])
def test_a_reserved_port_is_refused_without_the_flag(captured: list[Any], port: int) -> None:
    with pytest.raises(SystemExit, match='4600-4799'):
        _capture(f'http://127.0.0.1:{port}')

    assert captured == []


def test_the_named_round_install_is_captured(captured: list[Any]) -> None:
    status = _capture(
        'http://127.0.0.1:4703',
        '--round-install-base',
        '4700',
        '--prometheus',
        'http://localhost:4704',
    )

    assert status == 0
    assert [run.api for run in captured] == ['http://127.0.0.1:4703']


@pytest.mark.parametrize(
    'url',
    [
        'http://127.0.0.1:4603',  # the default stack
        'http://127.0.0.1:4720',  # past the install's 20 ports
        'http://127.0.0.1:8000',  # another stack altogether
        'http://192.0.2.7:4703',  # not this host
    ],
)
def test_the_flag_allows_nothing_but_that_install(captured: list[Any], url: str) -> None:
    with pytest.raises(SystemExit, match='round install at 4700'):
        _capture('http://127.0.0.1:4703', '--round-install-base', '4700', '--grafana', url)

    assert captured == []


@pytest.mark.parametrize('base', [4600, 4590, 4610])
def test_a_base_over_the_default_stacks_ports_is_refused(captured: list[Any], base: int) -> None:
    with pytest.raises(SystemExit, match='default stack'):
        _capture(f'http://127.0.0.1:{base + 13}', '--round-install-base', str(base))

    assert captured == []
