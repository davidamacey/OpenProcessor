"""The served label of a session's browser (``src.services.accounts.devices``), on real agent strings."""

from __future__ import annotations

import pytest

from src.services.accounts.devices import device_label


FIREFOX = 'Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0'
IPHONE = (
    'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 '
    '(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1'
)


@pytest.mark.parametrize(
    ('agent', 'label'),
    [
        (FIREFOX, 'Firefox on Linux'),
        (IPHONE, 'Mobile Safari on iOS'),
        ('curl/8.5.0', 'curl'),
        ('', 'Unknown browser'),
        ('python-httpx/0.29.0', 'Unknown browser'),
        ('x' * 600, 'Unknown browser'),
    ],
)
def test_the_label_names_the_browser_and_the_system_only(agent: str, label: str) -> None:
    assert device_label(agent) == label
