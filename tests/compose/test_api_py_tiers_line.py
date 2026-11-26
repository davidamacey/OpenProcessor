"""Compose passes the installed tiers to the Python API only (a `${OP_X:-}` line, so a stack without
the variable starts with it empty: https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/)."""

from __future__ import annotations

from compose._helpers import _services


LINE = 'OP_TIERS=${OP_TIERS:-}'


def test_api_py_gets_the_installed_tiers() -> None:
    assert LINE in _services()['api-py']['environment']


def test_no_other_service_gets_them() -> None:
    others = [
        name
        for name, service in _services().items()
        if name != 'api-py' and 'OP_TIERS' in str(service.get('environment', ''))
    ]
    assert others == []
