"""The media family: the serial a photo's camera has.

A term of the metadata edits' ``MediaFilter`` (lane L-M2); no rule field and no facet. A null-free test
that probes a table by its project and key: ``serial_suffix``, the photo's capture row has a serial whose
last four characters are the given ones; read over the partial index ``ix_photo_capture_serial
(project_id, camera_serial) WHERE camera_serial IS NOT NULL``, so only the project's photos that carry a
serial are looked at. The folder a file is under is the ``folders`` family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'serial_suffix'})
RULE_FIELDS = ()
SERIAL_SUFFIX_LEN = 4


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
    del scope
    msg = f'{field}: not a media field'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The serial term of ``f``, when it is set."""
    return (
        []
        if f.serial_suffix is None
        else [condition('serial_suffix', 'is', f.serial_suffix, scope, b)]
    )
