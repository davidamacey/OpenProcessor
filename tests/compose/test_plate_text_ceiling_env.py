"""``OP_PLATE_TEXT_MAX_MODE`` reaches the engine in both layouts: ``off`` there ends the ``Plates`` method for
the apps that call the engine without the API (SECURITY.md, "Privacy: plate text")."""

from __future__ import annotations

import pytest

from compose._helpers import render


NAME = 'OP_PLATE_TEXT_MAX_MODE'
BASE = 'docker-compose.yml'
HOME = 'deploy/compose/docker-compose.home.yml'


@pytest.mark.parametrize(
    ('files', 'api'), [((BASE,), 'api-py'), ((BASE, HOME), 'api')], ids=['base', 'home']
)
def test_the_ceiling_of_the_shell_reaches_the_api_and_the_engine_alike(
    files: tuple[str, ...], api: str
) -> None:
    services = render({NAME: 'off'}, *files, profiles=())
    assert services[api]['environment'][NAME] == 'off'
    assert services['frame-engine']['environment'][NAME] == 'off'
