"""The one check a stored vector table name passes before it reaches a statement.

A table name cannot be a bound parameter, so ``embedding_spaces.vector_table`` is accepted only in the
form :func:`src.db.vector_ddl.qualified` builds. The statement builders (the index DDL, the search
queries, the filter family) all call :func:`checked_table`.
"""

from __future__ import annotations

import hashlib
import re

from src.db.vector_ddl import MAX_TABLE_NAME, SCHEMA, TARGET_CODES, VectorDdlError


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


def index_name(qualified_name: str, *, staging: bool = False) -> str:
    """The bare name of a table's ``vchordrq`` index: ``rq_<table>`` cut to 63 bytes with a digest of
    the full name, so two tables never collide. ``staging`` names the index a rebuild makes beside the
    live one (``rs_``) before it is renamed into place."""
    found = TABLE_PATTERN.fullmatch(checked_table(qualified_name))
    assert found is not None
    table = found.group(1)
    digest = hashlib.sha256(table.encode()).hexdigest()[:6]
    return f'{"rs" if staging else "rq"}_{table[: MAX_TABLE_NAME - 4 - 7]}_{digest}'
