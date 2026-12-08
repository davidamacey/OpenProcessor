"""The text search configuration of the word search: one name for the copy and every query on it.

``op_simple`` is ``simple`` (no stemming, so a name or a plate matches as written) behind the
``unaccent`` dictionary, so "Sao Paulo" finds "São Paulo" and the other way round. It is created by
revision ``0022_search_unaccent`` (PostgreSQL 18, "unaccent as a text search dictionary":
https://www.postgresql.org/docs/18/unaccent.html). A document and the query that reads it must be
made with the same configuration, so ``photo_search`` is rebuilt whenever this name changes.
"""

from __future__ import annotations


SEARCH_CONFIG = 'op_simple'
