"""The mask for the lines of an error's text that carry data.

A database error prints more than its message: SQLAlchemy's ``[parameters: ...]`` line (an engine
with ``hide_parameters`` prints none; a library that builds its own engine may) and PostgreSQL's
``DETAIL:`` line, which names the key or the whole row (``Key (text)=(AB12) already exists``,
``Failing row contains (...)``). A reading of text on an object must reach neither a log line nor a
job's error message, so both the logging setup and the job runtime mask these lines here.
"""

from __future__ import annotations

import re


REDACTED = '[redacted]'

# What ends a masked field: the next field of the error (PostgreSQL's own, SQLAlchemy's) or the heading
# of a chained traceback. A reading with a line break prints on several lines, so the mask runs to
# one of these (or the end of the text), not to the end of the line.
_NEXT_FIELD = (
    r'(?:HINT|DETAIL|CONTEXT|STATEMENT|LOCATION|SCHEMA NAME|TABLE NAME|COLUMN NAME|'
    r'DATATYPE NAME|CONSTRAINT NAME):|\[SQL:|\[parameters:|\(Background on this error|'
    r'Traceback \(most recent call last\)|The above exception|During handling of the above exception'
)
_LEAKING_FIELDS = re.compile(
    rf'(\[parameters: |DETAIL:|CONTEXT:).*?(?=\n\s*(?:{_NEXT_FIELD})|\Z)', re.DOTALL
)


def scrub_leaking_lines(text: str) -> str:
    """The text with a statement's parameters, a database error's ``DETAIL`` and its ``CONTEXT``
    (which quotes data) replaced by the mask, each to the next field of the error or the end."""
    return _LEAKING_FIELDS.sub(lambda m: f'{m.group(1)}{REDACTED}', text)
