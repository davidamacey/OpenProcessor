"""The folders family: the photos whose stored key starts with a prefix (the folder filter).

A folder is a prefix of ``photos.storage_key``; there is no folder table. The database's collation is
linguistic (``en_US.utf8``: ``/`` is ignored at the first comparison level, so the keys of one folder are
not contiguous and a range can hold a sibling folder), so every comparison is ``storage_key COLLATE "C"``,
which orders by code point, equal to UTF-8 byte order
(https://www.postgresql.org/docs/18/collation.html, 23.2). The index ``ix_photos_storage_key_c
(project_id, storage_key COLLATE "C", photo_key)`` serves it: its column carries the ``C`` collation, and
a query uses an index on a collated column only with the same collation
(https://www.postgresql.org/docs/18/indexes-opclass.html, 11.10).

``folder`` is a byte prefix, so a caller that means one folder ends it with ``/`` (the paths of
``GET {L}/folders`` do): ``Trips/2019`` also holds ``Trips/2019-b/``, ``Trips/2019/`` does not. The term
is ``photo_key IN (SELECT ... WHERE <range>)`` over the project's own photos, with no outer reference, so
the planner may drive it from the key index for a small folder (a semi-join over the folder's few rows) or
from ``ix_photo_state_taken`` for a large one (a hashed or probed semi-join).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'folder'})
RULE_FIELDS = ()
_LAST_BELOW_SURROGATES = 0xD7FF
_LAST_CODE_POINT = 0x10FFFF


def prefix_end(prefix: str) -> str:
    """The smallest string above every string that starts with ``prefix``, in code point order: the
    prefix with its last character raised by one (a character at the top of a range is dropped and the
    one before it raised; the surrogates are not characters). Raises ``ValueError`` for a prefix that
    has no upper bound (empty, or all of the highest character)."""
    rest = prefix
    while rest:
        last = ord(rest[-1])
        if last == _LAST_CODE_POINT:
            rest = rest[:-1]
            continue
        raised = 0xE000 if last == _LAST_BELOW_SURROGATES else last + 1
        return rest[:-1] + chr(raised)
    msg = 'folder: give a folder'
    raise ValueError(msg)


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """The photos whose key starts with ``value``, as one half-open range in byte order."""
    if field != 'folder' or op != 'is' or not isinstance(value, str):
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    if scope.project_id is None:
        msg = 'folder: a folder list needs the bound project'
        raise ValueError(msg)
    project = b.bind(scope.project_id, cast='uuid')
    low, high = b.bind(value, cast='text'), b.bind(prefix_end(value), cast='text')
    return (
        's.photo_key IN (SELECT p.photo_key FROM photos p '  # nosec B608  constant fragments; values are bound
        f'WHERE p.project_id = {project} AND p.storage_key COLLATE "C" >= {low} '
        f'AND p.storage_key COLLATE "C" < {high})'
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The folder term of ``f``, when it is set."""
    return [] if f.folder is None else [condition('folder', 'is', f.folder, scope, b)]
