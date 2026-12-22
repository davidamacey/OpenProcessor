"""The words a person types to find something by title: a title picker's prefix query for ``to_tsquery``, and
the excluded words of a search read by ``websearch_to_tsquery``.

A picker filters as the person types, so the last word is a beginning ("sum" finds "Summer"): every
word becomes a prefix term and the terms are ANDed. Only letters and digits survive, so no tsquery
operator can come through the text, and the number of words is bounded.
"""

from __future__ import annotations

import re


MAX_TITLE_WORDS = 8
"""The most words one picker query uses; more are dropped."""
MAX_TITLE_CHARS = 80
"""The longest typed text a route accepts."""

_WORD = re.compile(r'[^\W_]+')
# ``websearch_to_tsquery``: a dash that does not follow a letter or digit excludes the next word or quoted phrase
# (https://www.postgresql.org/docs/18/textsearch-controls.html#TEXTSEARCH-PARSING-QUERIES)
_EXCLUDED = re.compile(r'(?<!\w)-[-\s]*(?:"[^"]*"?|[^\s"]+)')


def without_excluded(typed: str) -> str:
    """``typed`` without the words and quoted phrases it excludes (``-word``)."""
    return ' '.join(_EXCLUDED.sub(' ', typed).split())


def title_prefix_query(typed: str | None) -> str | None:
    """``'sum trip'`` as ``'sum:* & trip:*'``; ``None`` when no word is left to search for."""
    words = _WORD.findall(typed or '')[:MAX_TITLE_WORDS]
    return ' & '.join(f'{w}:*' for w in words) if words else None


def title_matches(typed: str | None, title: str, *, limit: int | None = MAX_TITLE_WORDS) -> bool:
    """Whether every typed word begins a word of ``title`` (the test of :func:`title_prefix_query`, for a
    title that is not stored, such as the Favourites album's); no typed word matches everything. ``limit`` is
    how many typed words are tested, ``None`` for all of them."""
    wanted = [w.casefold() for w in _WORD.findall(typed or '')[:limit]]
    have = [w.casefold() for w in _WORD.findall(title)]
    return all(any(h.startswith(w) for h in have) for w in wanted)
