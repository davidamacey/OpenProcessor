"""The one check a stored vector table name passes before it reaches a statement.

A table name cannot be a bound parameter, so ``embedding_spaces.vector_table`` is accepted only in the
form :func:`src.db.vector_ddl.qualified` builds. The statement builders (the index DDL, the search
queries, the filter family) all call :func:`checked_table`.
"""

from __future__ import annotations

import re

from src.db.vector_ddl import SCHEMA, VectorDdlError


TABLE_PATTERN = re.compile(rf'^{SCHEMA}\.(v\d+_[ibft]_[a-z][a-z0-9_]{{2,47}})$')


def checked_table(qualified_name: str) -> str:
    """The qualified table name when it has the form ``vector_ddl.qualified`` builds, else refused."""
    if not TABLE_PATTERN.fullmatch(qualified_name):
        raise VectorDdlError(f'not a vector table name: {qualified_name!r}')
    return qualified_name
