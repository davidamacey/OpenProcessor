"""The host's network changing under a browser.

Chromium drops every open connection when the machine's network interfaces change, which Docker does whenever
another stack comes up beside the one under test. No browser switch turns that off.
"""

from __future__ import annotations

from collections.abc import Callable


HOST_NETWORK_CHANGE = 'net::ERR_NETWORK_CHANGED'


def visit_again_after_a_network_change(
    visit: Callable[[], None], failed: list[str], reset: Callable[[], None]
) -> None:
    """Run ``visit``. When it fails and every failed request in ``failed`` is the network changing, ``reset``
    the records and run it once more; the second visit stands as it is."""
    try:
        visit()
    except Exception:
        if not failed or not all(f.endswith(HOST_NETWORK_CHANGE) for f in failed):
            raise
        reset()
        visit()
