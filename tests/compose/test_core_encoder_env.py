"""``OP_CORE_ENCODER`` reaches every service that reads it from the caller's shell, not only from ``.env``.

Compose interpolation (https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/)
fills ``${OP_CORE_ENCODER:-}`` from the shell or the project ``.env``; an empty value means "not set"
to the settings reader, so the one default stays in ``src/config/settings.py``.
"""

from __future__ import annotations

import pytest

from compose._helpers import _services


READERS = (
    'api-py',
    'db-migrate',
    'jobs-worker',
    'library-worker',
    'library-scan-worker',
    'periodic-worker',
    'frame-engine',
)
PASS_THROUGH = 'OP_CORE_ENCODER=${OP_CORE_ENCODER:-}'


@pytest.mark.parametrize('service', READERS)
def test_the_service_passes_the_encoder_through_interpolation(service: str) -> None:
    assert PASS_THROUGH in _services()[service]['environment']


def test_an_empty_encoder_means_the_settings_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config.env import env_choice

    monkeypatch.setenv('OP_CORE_ENCODER', '')
    assert env_choice('OP_CORE_ENCODER', ('pe', 'mobileclip'), 'pe') == 'pe'
    monkeypatch.setenv('OP_CORE_ENCODER', 'mobileclip')
    assert env_choice('OP_CORE_ENCODER', ('pe', 'mobileclip'), 'pe') == 'mobileclip'
