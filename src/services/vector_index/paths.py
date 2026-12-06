"""Which of the three search paths a filtered vector search takes, and its index settings (15a section 6.4).

The filter fields live in ``item_state``, ``photo_state`` and the other subject tables, not in the vector row,
so VectorChord's filter keys (columns inside the index) do not apply. The search counts the rows the filter
keeps, capped at ``PLAIN_MIN_ROWS``, and picks:

* **exact**, at most ``EXACT_MAX_ROWS`` rows (or when the space has no index yet): the filtered rows are read
  by their key and sorted by distance.
* **prefilter**, up to ``PLAIN_MIN_ROWS`` rows: the vchordrq scan with ``vchordrq.prefilter`` on and the filter
  as a subplan on the vector table's scan, so a candidate the filter drops is never reranked ("checks the
  WHERE condition before reranking each candidate ... helps most when the condition is selective",
  https://vchord.pgsty.com/docs/vchord/usage/filtering/; pgsty/vchord 1.5.0 "RQ prefiltering evaluates
  eligible nonvolatile subqueries during search"). A plain scan reads only its probed lists, so the probes
  rise until the expected survivors cover the depth (:func:`src.domain.vector_index.prefilter_probes`), and a
  short answer falls back to the exact read (``search.search_space``).
* **plain**, above: an ordinary vchordrq scan at the default probes, the filter applied to its rows.

The probes are a share of the index's lists, ``OP_VECTOR_PROBES_PERCENT`` (default 12.5, Immich's
``ceil(lists / 8)``); ``vchordrq.epsilon`` stays at the extension's default 1.9 (higher reranks more). Each is
set for the transaction only (``set_config(..., true)``). The thresholds and the share are the starting values;
the 1M bench (scripts/bench/vectordb/vchord_product.py) owns them, and a change is one edit here or one setting.
"""

from __future__ import annotations

from enum import StrEnum

from src.config.env import env_float
from src.db.repos.vector_search import ScanSettings
from src.domain import vector_index


EXACT_MAX_ROWS = vector_index.INDEX_MIN_ROWS
PLAIN_MIN_ROWS = 200_000
PROBES_PERCENT_ENV = 'OP_VECTOR_PROBES_PERCENT'
#: vchordrq.epsilon's default, written down so a search and the bench name it.
EPSILON = 1.9


class SearchPath(StrEnum):
    EXACT = 'exact'
    PREFILTER = 'prefilter'
    PLAIN = 'plain'


def choose_path(filtered_rows: int) -> SearchPath:
    """The path for a filter that keeps ``filtered_rows`` rows (a count capped at ``PLAIN_MIN_ROWS + 1``)."""
    if filtered_rows <= EXACT_MAX_ROWS:
        return SearchPath.EXACT
    if filtered_rows <= PLAIN_MIN_ROWS:
        return SearchPath.PREFILTER
    return SearchPath.PLAIN


def probes_percent() -> float:
    """``OP_VECTOR_PROBES_PERCENT``: the share of the lists a plain search reads."""
    return env_float(
        PROBES_PERCENT_ENV, vector_index.DEFAULT_PROBES_PERCENT, minimum=0.01, maximum=100.0
    )


def scan_settings(
    path: SearchPath, depth: int, *, kept: int, lists: int, percent: float | None = None
) -> ScanSettings:
    """The vchordrq settings of an index search of ``depth`` rows over an index of ``lists`` lists, for a
    filter that keeps ``kept`` rows."""
    if path is SearchPath.EXACT:
        msg = 'an exact search does not use the index'
        raise ValueError(msg)
    share = probes_percent() if percent is None else percent
    if path is SearchPath.PREFILTER:
        probes = vector_index.prefilter_probes(lists, share, depth=depth, kept=kept)
        return ScanSettings(probes, EPSILON, prefilter=True)
    return ScanSettings(vector_index.probes(lists, share), EPSILON, prefilter=False)
