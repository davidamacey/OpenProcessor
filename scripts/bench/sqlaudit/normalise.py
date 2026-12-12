"""One normaliser for every statement text the audit joins on (plan 18, section 4.4).

The same function runs over a captured text (SQLAlchemy's ``before_cursor_execute``), a static template (the
inventory) and ``stats.pg_stat_statements.query``, so one statement gives one key on all three sides: comments
stripped, whitespace folded, every placeholder (``$n``, ``%(name)s``, ``%s``, ``:name``), number and string
literal replaced by ``?``, and a list of ``?`` folded to one. ``pg_stat_statements`` already replaces literals
by ``$n`` and, from PostgreSQL 18, collapses ``IN`` lists
(https://www.postgresql.org/docs/18/pgstatstatements.html); the folding here makes a driver text with three
bound values equal to it.

A *template* (a statement built by an f-string or ``str.format``) carries :data:`HOLE` where the code splices
text in; :func:`template_pattern` turns it into a regular expression that matches the texts it can produce.
"""

from __future__ import annotations

import hashlib
import re
from typing import Final


HOLE: Final = '\x00'
"""Stands for text the code splices into a template; survives :func:`normalise` untouched."""

_BLOCK_COMMENT: Final = re.compile(r'/\*.*?\*/', re.DOTALL)
_LINE_COMMENT: Final = re.compile(r'--[^\n]*')
_STRING: Final = re.compile(r"'(?:[^']|'')*'")
_PLACEHOLDER: Final = re.compile(r'\$\d+|%\(\w+\)s|%s|(?<![:\w]):[A-Za-z_]\w*')
_NUMBER: Final = re.compile(r'(?<![\w.$"])\d+(?:\.\d+)?(?![\w"])')
_LIST: Final = re.compile(r'\?(?:\s*,\s*(?:\?|\.\.\.))+')
_SPACE: Final = re.compile(r'\s+')
_PUNCTUATION: Final = re.compile(r'(\()\s+|\s+(\))|\s*,\s*')


def normalise(text: str) -> str:
    """The comparison form of a statement text (see the module docstring)."""
    # strings first: a '--' or ':x' inside a literal is not a comment or a placeholder
    out = _STRING.sub('?', text)
    out = _BLOCK_COMMENT.sub(' ', out)
    out = _LINE_COMMENT.sub(' ', out)
    out = _PLACEHOLDER.sub('?', out)
    out = _NUMBER.sub('?', out)
    out = _LIST.sub('?', out)
    out = _SPACE.sub(' ', out).strip().rstrip(';').strip()
    return _PUNCTUATION.sub(lambda m: m.group(1) or m.group(2) or ',', out)


def key(text: str) -> str:
    """The inventory key: sha256 of the normalised text, 16 hex digits."""
    return hashlib.sha256(normalise(text).encode()).hexdigest()[:16]


def template_pattern(template: str) -> re.Pattern[str]:
    """The regex that a normalised text produced by ``template`` matches (``HOLE`` is any run of text)."""
    pieces = normalise(template).split(HOLE)
    return re.compile('.+?'.join(re.escape(p) for p in pieces), re.DOTALL)


def is_template(text: str) -> bool:
    return HOLE in text
