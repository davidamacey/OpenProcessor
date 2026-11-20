"""Which of the three search paths a filtered vector search takes (15a section 6.4, plan 15 section 7).

pgvector applies a filter "after the index scan"; with ``hnsw.iterative_scan`` off a scan stops
after ``ef_search`` candidates, and with it on it stops at ``hnsw.max_scan_tuples``
(https://github.com/pgvector/pgvector, "Filtering", "Iterative Index Scans"). The filter fields live
in ``item_state`` and ``cluster_memberships``, so every filtered search is a post-filter join. The
search counts the rows the filter keeps, capped at ``PLAIN_MIN_ROWS``, and picks:

* **exact**, at most ``EXACT_MAX_ROWS`` rows: the filtered rows are read by their key and sorted by
  distance. "Exact indexes work well for conditions that match a low percentage of rows."
* **iterative**, up to ``PLAIN_MIN_ROWS`` rows: ``hnsw.iterative_scan = relaxed_order`` with the scan
  limit raised to ``ITERATIVE_MAX_SCAN_TUPLES``.
* **plain**, above: an ordinary index scan; the filter keeps enough rows that ``ef_search`` candidates
  fill the page.

The three numbers are the starting values of the plan review (an exact fallback near the iterative
scan's default limit of 20,000, a limit sized for a 2,000-deep search at 0.2 % selectivity of 10
million vectors). Gate B's 10-million measurement owns them; a change is one edit here.
"""

from __future__ import annotations

from enum import StrEnum

from src.db.repos.vector_search import ScanSettings


EXACT_MAX_ROWS = 20_000
PLAIN_MIN_ROWS = 200_000
ITERATIVE_MAX_SCAN_TUPLES = 1_000_000
#: ``hnsw.ef_search`` for a plain or iterative scan: the sweep's recall of 0.987 to 0.990 at
#: 160 to 320 (vector_store results, 3b); the search raises it to the depth it asks for.
DEFAULT_EF_SEARCH = 160
MAX_EF_SEARCH = 1_000  # pgvector's own limit on hnsw.ef_search


class SearchPath(StrEnum):
    EXACT = 'exact'
    ITERATIVE = 'iterative'
    PLAIN = 'plain'


def choose_path(filtered_rows: int) -> SearchPath:
    """The path for a filter that keeps ``filtered_rows`` rows (a count capped at ``PLAIN_MIN_ROWS + 1``)."""
    if filtered_rows <= EXACT_MAX_ROWS:
        return SearchPath.EXACT
    if filtered_rows <= PLAIN_MIN_ROWS:
        return SearchPath.ITERATIVE
    return SearchPath.PLAIN


def ef_search_for(depth: int) -> int:
    """``hnsw.ef_search`` for a search that wants ``depth`` rows: at least the sweep's value."""
    return min(max(depth, DEFAULT_EF_SEARCH), MAX_EF_SEARCH)


def scan_settings(path: SearchPath, depth: int) -> ScanSettings:
    """The settings of an index search of ``depth`` rows. Only the iterative path turns
    ``hnsw.iterative_scan`` on (``relaxed_order``: the rows come back approximately in order, and
    the search re-sorts them); a plain scan stops at ``ef_search`` candidates."""
    if path is SearchPath.EXACT:
        msg = 'an exact search does not use the index'
        raise ValueError(msg)
    mode = 'relaxed_order' if path is SearchPath.ITERATIVE else 'off'
    return ScanSettings(ef_search_for(depth), mode, ITERATIVE_MAX_SCAN_TUPLES)
