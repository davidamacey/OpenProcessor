"""Gate mode for the live pytest tiers (`frontend/e2e/live`, `tests/live`).

Under `OP_E2E_GATE=1` a live tier may not show green with nothing measured: an unreachable stack, a
missing URL or a test that skips for want of data is a RED, unless the skip is on the written list
(`scripts/dev/gate_skips.txt`, the same list `gate_verdict.py` reads). Without the flag everything
skips as before, so a developer's quick run is unchanged. A conftest loads this module by path:

    skip_unless_seeded(reason)   replaces `pytest.skip(reason)` in a data-dependent test
    skip_or_fail(reason)         for a tier-wide precondition (no URL, no health): always a RED in the gate
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NoReturn

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_verdict  # the sibling module, not a package


GATE_ENV = 'OP_E2E_GATE'


def gate_on() -> bool:
    return os.environ.get(GATE_ENV) == '1'


def _current_test() -> str:
    """The running test's node id (pytest sets it for the whole test, set-up and tear-down too)."""
    return os.environ.get('PYTEST_CURRENT_TEST', '').rsplit(' ', 1)[0]


def skip_unless_seeded(reason: str) -> NoReturn:
    """Skip for want of data; under the gate that is a RED unless the written list names it."""
    if gate_on():
        entries = gate_verdict.load_skip_list(gate_verdict.DEFAULT_SKIPS)
        if not gate_verdict.skip_allowed(entries, _current_test(), reason):
            pytest.fail(
                f'{GATE_ENV}=1: skipped for a reason not on scripts/dev/gate_skips.txt: {reason}',
                pytrace=False,
            )
    pytest.skip(reason)


def skip_or_fail(reason: str) -> NoReturn:
    """A precondition of the whole tier (a URL, a healthy stack): a skip outside the gate, a RED in it."""
    if gate_on():
        pytest.fail(f'{GATE_ENV}=1: the live tier cannot run: {reason}', pytrace=False)
    pytest.skip(reason)
