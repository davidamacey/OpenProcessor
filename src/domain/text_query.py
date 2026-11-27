"""What a typed text query asks for, read the way PostgreSQL's ``websearch_to_tsquery`` reads it.

An exclusion rule of kind ``text`` hands its words to ``websearch_to_tsquery('op_simple', ...)``. In that
syntax unquoted words are all required, ``"a phrase"`` is a phrase, ``or`` joins alternatives and a
leading ``-`` negates the word or phrase that follows; punctuation is dropped. A query with no word
left matches nothing, and a query of negations alone matches every photo that lacks the words:
neither is a rule a person means to save (PostgreSQL docs, section 12.3.2 "Parsing Queries").
"""

from __future__ import annotations

import re


_TERM = re.compile(r'-?"[^"]*"?|-?\S+')
_WORD = re.compile(r'\w')
EMPTY = 'empty'
NEGATION_ONLY = 'negation_only'


def text_query_fault(query: str) -> str | None:
    """:data:`EMPTY` when no term of ``query`` holds a letter or digit, :data:`NEGATION_ONLY` when
    every term that does is negated, else ``None``."""
    positive = negated = False
    for term in _TERM.findall(query):
        if term.lower() == 'or' or _WORD.search(term) is None:
            continue
        if term.startswith('-') and len(term) > 1:
            negated = True
        else:
            positive = True
    if positive:
        return None
    return NEGATION_ONLY if negated else EMPTY
