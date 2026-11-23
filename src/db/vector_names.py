"""The one check a stored vector table name passes before it reaches a statement.

A table name cannot be a bound parameter, so ``embedding_spaces.vector_table`` is accepted only in the
form :func:`src.db.vector_ddl.qualified` builds. The statement builders (the index DDL, the search
queries, the filter family) all call :func:`checked_table`.
"""

from __future__ import annotations

import re

from src.db.vector_ddl import SCHEMA, TARGET_CODES, VectorDdlError


_CODES = ''.join(
    sorted(TARGET_CODES.values())
)  # every target's letter, the face space's 'x' included
TABLE_PATTERN = re.compile(rf'^{SCHEMA}\.(v(\d+)_[{_CODES}]_[a-z][a-z0-9_]{{2,47}})$')


def checked_table(qualified_name: str) -> str:
    """The qualified table name when it has the form ``vector_ddl.qualified`` builds, else refused."""
    if not TABLE_PATTERN.fullmatch(qualified_name):
        raise VectorDdlError(f'not a vector table name: {qualified_name!r}')
    return qualified_name


def lock_key_of(qualified_name: str) -> int:
    """The project ``lock_key`` a vector table name carries (``vec.v<lock_key>_<code>_<space_key>``)."""
    found = TABLE_PATTERN.fullmatch(qualified_name)
    if found is None:
        raise VectorDdlError(f'not a vector table name: {qualified_name!r}')
    return int(found.group(2))
