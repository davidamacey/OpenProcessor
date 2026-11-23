"""The media family: the serial a photo's camera has and the folder its file is under.

Terms of the metadata edits' ``MediaFilter`` (lane L-M2); no rule field and no facet. Both are
null-free tests that probe a table by its project and key:

- ``serial_suffix``: the photo's capture row has a serial whose last four characters are the given
  ones; read over the partial index ``ix_photo_capture_serial (project_id, camera_serial) WHERE
  camera_serial IS NOT NULL``, so only the project's photos that carry a serial are looked at.
- ``folder_prefix``: the photo's ``storage_key`` is in the half-open range of keys that start with
  the prefix, an index range of ``ix_photos_storage_key (project_id, storage_key, photo_key)``
  (https://www.postgresql.org/docs/18/indexes-types.html: a B-tree serves range comparisons).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'serial_suffix', 'folder_prefix'})
RULE_FIELDS = ()
SERIAL_SUFFIX_LEN = 4


def prefix_end(prefix: str) -> str:
    """The smallest string above every string that starts with ``prefix``: the prefix with its last
    character raised by one. Raises ``ValueError`` for an empty prefix."""
    if not prefix:
        msg = 'folder_prefix: give a folder'
        raise ValueError(msg)
    return prefix[:-1] + chr(ord(prefix[-1]) + 1)


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if op != 'is' or not isinstance(value, str):
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    if field == 'serial_suffix':
        if len(value) != SERIAL_SUFFIX_LEN:
            msg = f'serial_suffix: give the last {SERIAL_SUFFIX_LEN} characters'
            raise ValueError(msg)
        return (
            'EXISTS (SELECT 1 FROM photo_capture c WHERE c.project_id = s.project_id '  # nosec B608  constant fragments; values are bound
            f'AND c.photo_key = s.photo_key AND c.camera_serial IS NOT NULL '
            f'AND right(c.camera_serial, {SERIAL_SUFFIX_LEN}) = {b.bind(value, cast="text")})'
        )
    if field == 'folder_prefix':
        low, high = b.bind(value, cast='text'), b.bind(prefix_end(value), cast='text')
        return (
            'EXISTS (SELECT 1 FROM photos p WHERE p.project_id = s.project_id '  # nosec B608  constant fragments; values are bound
            f'AND p.photo_key = s.photo_key AND p.storage_key >= {low} AND p.storage_key < {high})'
        )
    del scope
    msg = f'{field}: not a media field'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The serial and folder terms of ``f``."""
    return [
        condition(field, 'is', value, scope, b)
        for field in ('serial_suffix', 'folder_prefix')
        if (value := getattr(f, field)) is not None
    ]
