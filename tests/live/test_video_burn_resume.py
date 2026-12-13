"""The video burn-in, resume: a burn stopped after its first part and delivered again reuses that part (plan 15 section 4.11).

Pending the coordinator's GPU window (``tests/live/_burn.py``). Two spans far apart give two burned runs; the first run
stops when the second part starts (the first is staged under ``parts/`` and listed in the checkpoint with its
SHA-256); delivered again with that checkpoint, it burns only the second part and writes the same bytes as an
uninterrupted run.
"""

from __future__ import annotations

import pytest

from tests.live._burn import report


pytestmark = pytest.mark.live


def test_a_redelivered_burn_reuses_its_staged_part_and_writes_the_same_file() -> None:
    found = report('dashcam_h264', mode='resume', two_runs=True)
    assert found['method'] == 'segments'
    assert found['checkpoint'] is not None
    assert len(found['checkpoint']['parts']) == 1
    assert found['burns_whole'] == 2
    assert found['burns_after_resume'] == 1
    assert found['same_bytes']
