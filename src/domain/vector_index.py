"""The sizing rules of a space's ``vchordrq`` index (pure: no I/O, no database).

VectorChord's ``vchordrq`` index partitions the vectors into IVF lists fixed at build; a query reads the
``probes`` lists nearest to it and reranks the candidates (https://vchord.pgsty.com/docs/vchord/usage/indexing/,
pgsty/vchord 1.5.0). Three numbers follow from the table's size:

* **lists** by row count, Immich's rule (``server/src/repositories/database.repository.ts``
  ``targetListCount``, read 2026-12-05): one list below 128,000 rows, then the power of two above
  rows / 1,000 up to 2,048,000 rows, then ``2 ** (bit length of sqrt(rows) + 1)``. 1M rows give 1,024
  lists, 10M give 8,192. The vchord docs advise a similar band (N / 500 below 2M, 4 to 8 sqrt(N) up to
  50M); Immich's power of two moves only when a table doubles, so a growing space is rebuilt seldom.
* **a rebuild** when the lists the index was built with are neither the target for the current rows nor
  for 1.2 times them (Immich's ``VECTORCHORD_LIST_SLACK_FACTOR``): new rows join the nearest existing list
  and "the centroids never move", so a space that grew past its band is rebuilt.
* **a first build** for a table with no valid index once it holds more than :data:`INDEX_MIN_ROWS` rows. A
  search reads the rows its filter keeps exactly up to that many (``src/services/vector_index/paths.py``), so an
  index on a table at or below it is never read and only adds work to every insert; a table that passes the
  line is built by the next tick. (Immich indexes every table, empty ones too, with one list below 128,000
  rows; its search has no exact path, so its small tables need the index.) An empty table is left alone: an
  estimate of 0 is also what a table never analysed reports.
* **probes** as a share of the lists, Immich's ``ceil(lists / 8)`` (12.5 %) by default
  (``OP_VECTOR_PROBES_PERCENT``, :mod:`src.services.vector_index.paths`). Our 957k-vector round measured
  0.996 recall@10 at 64 of 1,024 lists for image queries and 0.978 at 256 for text queries
  (docs/research/vector_index_vectorchord.md section 3); 12.5 % covers both until the wave's bench tunes it.

A filtered search reads only the probed lists (``vchordrq.max_probes`` widens only filter-key scans), so
a narrow filter could leave fewer survivors than wanted: :func:`prefilter_probes` raises the probes until
the expected survivors cover the depth asked for, with a safety factor.

The k-means of a build samples ``lists * sampling_factor`` vectors in memory as 32-bit floats
(``max_number_of_samples`` in ``src/index/vchordrq/am/am_build.rs``); :func:`sampling_factor` keeps that
sample within :data:`SAMPLE_BUDGET_BYTES` without going under :data:`MIN_SAMPLING_FACTOR` per list.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


SMALL_TABLE_ROWS = 128_000
POWER_OF_TWO_ROWS = 2_048_000
#: A search that keeps this many rows or fewer reads them exactly, never through the index.
INDEX_MIN_ROWS = 20_000
LIST_SLACK = 1.2
MAX_LISTS = 1 << 24  # vchordrq's own limit on one list count

#: vchordrq's default samples per list; the most a build takes.
MAX_SAMPLING_FACTOR = 256
#: The fewest samples per list a build takes, whatever the budget (FAISS warns below 39 per centroid).
MIN_SAMPLING_FACTOR = 64
#: The memory the k-means sample of one build may take (1 GiB: a 4 GB database container keeps room
#: for its shared buffers and sessions).
SAMPLE_BUDGET_BYTES = 1 << 30
FLOAT_BYTES = 4

#: The window after one failed index run; it doubles with each further failure in a row (the beat runs every ten
#: minutes, so the first retry is the next tick) up to the cap.
RELIST_BACKOFF_BASE_S = 600.0
RELIST_BACKOFF_CAP_S = 6 * 3600.0
#: Runs read per space: enough failures to reach the cap (600 s * 2 ** 6 > 6 h).
RELIST_OUTCOMES_READ = 8

#: Immich's ``ceil(lists / 8)``.
DEFAULT_PROBES_PERCENT = 12.5
#: Expected filtered survivors in the probed lists, as a multiple of the depth asked for.
PREFILTER_SAFETY = 4


def target_lists(rows: int) -> int:
    """The list count for a table of ``rows`` rows (Immich's ``targetListCount``)."""
    if rows < SMALL_TABLE_ROWS:
        return 1
    if rows < POWER_OF_TWO_ROWS:
        return min(MAX_LISTS, 1 << (rows // 1000).bit_length())
    return min(MAX_LISTS, 1 << (math.isqrt(rows).bit_length() + 1))


def needs_new_lists(built_lists: int, rows: int) -> bool:
    """Whether an index built with ``built_lists`` lists should be rebuilt for ``rows`` rows."""
    return built_lists not in (target_lists(rows), target_lists(int(rows * LIST_SLACK)))


def needs_index_work(built_lists: int, rows: int, *, exists: bool, valid: bool) -> bool:
    """Whether a space's index should be (re)built for ``rows`` rows.

    ``built_lists`` is the lists the space's index was built with (its spec). A valid index is judged by its
    lists (:func:`needs_new_lists`). An index that exists but is not valid is an unfinished build: it is
    rebuilt (``CREATE INDEX CONCURRENTLY`` leaves one behind when it fails, and it still costs the inserts
    its upkeep, https://www.postgresql.org/docs/18/sql-createindex.html) unless the table is empty. A table
    with no index gets its first one past :data:`INDEX_MIN_ROWS`.
    """
    if valid:
        return needs_new_lists(built_lists, rows)
    if exists:
        return rows > 0
    return rows > INDEX_MIN_ROWS


def relist_backoff_s(failures: int) -> float:
    """How long a space is left alone after ``failures`` index runs failed in a row: the base window doubled for each
    further failure, never more than :data:`RELIST_BACKOFF_CAP_S` (the usual capped exponential back-off)."""
    if failures <= 0:
        return 0.0
    return min(RELIST_BACKOFF_CAP_S, RELIST_BACKOFF_BASE_S * (1 << min(failures - 1, 16)))


def in_relist_backoff(outcomes: Sequence[tuple[bool, float]], now: float) -> bool:
    """Whether a space's index run is held back. ``outcomes`` are its newest index runs, newest first, as
    (failed, finished-at epoch seconds); the failures counted are the unbroken ones from the newest, and the
    window runs from the newest failure's end."""
    failures = 0
    for failed, _ in outcomes:
        if not failed:
            break
        failures += 1
    if failures == 0:
        return False
    return now < outcomes[0][1] + relist_backoff_s(failures)


def sampling_factor(lists: int, dim: int) -> int:
    """Samples per list for a build of ``lists`` lists of ``dim``-dimension vectors."""
    fits = SAMPLE_BUDGET_BYTES // max(1, lists * dim * FLOAT_BYTES)
    return max(MIN_SAMPLING_FACTOR, min(MAX_SAMPLING_FACTOR, fits))


def probes(lists: int, percent: float) -> int:
    """The lists a plain search reads: ``percent`` of them, at least one, at most all."""
    return max(1, min(lists, math.ceil(lists * percent / 100)))


def prefilter_probes(lists: int, percent: float, *, depth: int, kept: int) -> int:
    """The lists a filtered search reads so that about ``PREFILTER_SAFETY * depth`` of the ``kept``
    filtered rows lie in them (rows spread evenly over the lists), never fewer than :func:`probes`."""
    wanted = math.ceil(lists * PREFILTER_SAFETY * depth / max(1, kept))
    return min(lists, max(probes(lists, percent), wanted))
