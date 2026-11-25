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

_LEAKING_LINES = re.compile(r'(\[parameters: |DETAIL:).*')


def scrub_leaking_lines(text: str) -> str:
    """The text with the rest of every line that carries a statement's parameters or a database
    error's DETAIL replaced by the mask."""
    return _LEAKING_LINES.sub(lambda m: f'{m.group(1)}{REDACTED}', text)
