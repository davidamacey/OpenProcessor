"""The live route sweep passes a busy answer only when the same read is answered afterwards."""

from __future__ import annotations

import importlib.util
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    'busy_reads', Path(__file__).resolve().parents[2] / 'frontend/e2e/fixtures/busy_reads.py'
)
assert _SPEC is not None
assert _SPEC.loader is not None
busy_reads = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(busy_reads)

URL = 'https://app/curation/projects/p/settings?x=1'
BUSY = {'retry-after': '1'}


def test_a_busy_read_that_is_answered_later_is_no_finding() -> None:
    reads = busy_reads.BusyReads()
    assert reads.refused('GET', URL, '/curation/projects/p/settings', 503, BUSY)
    reads.answered(URL)
    assert reads.unanswered() == []


def test_a_busy_read_that_stays_refused_is_a_finding() -> None:
    reads = busy_reads.BusyReads()
    reads.refused('GET', URL, '/curation/projects/p/settings', 503, BUSY)
    reads.answered('https://app/curation/projects/p/settings?x=2')
    assert reads.unanswered() == [('GET', '/curation/projects/p/settings', 503)]


def test_only_a_503_read_with_retry_after_counts_as_busy() -> None:
    reads = busy_reads.BusyReads()
    assert not reads.refused('GET', URL, '/x', 503, {})
    assert not reads.refused('GET', URL, '/x', 500, BUSY)
    assert not reads.refused('POST', URL, '/x', 503, BUSY)
    assert reads.unanswered() == []
