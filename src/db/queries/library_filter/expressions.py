"""The expressions family: photos with or without a smiling main face.

It reads ``photo_face_traits`` (one row per photo the expressions stage ran on; the counts take the main faces
only, plan 17 section 3.4) by its primary key, TRUE or FALSE, never NULL. ``smiling=True`` keeps a photo with a
smiling face, ``False`` every other (a photo with no row is in the second). The test is a range of the partial
index ``ix_photo_face_traits_smiling``. No rule field: the filter is a way to show a list. There is no eyes
filter: its gate missed (plan 17 section 3.3).

With faces off, or the in-app faces action not ``show``, nothing is served: the scope is built without
``expressions_served`` and the request is refused with 409 ``faces_off`` before a statement is made
(``library_scope(expressions=True)``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'smiling'})
RULE_FIELDS = ()

_TRAITS = (
    'EXISTS (SELECT 1 FROM photo_face_traits t WHERE t.photo_key = s.photo_key '
    'AND t.project_id = s.project_id AND {test})'
)


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family. Raises ``ValueError`` for a scope that does not serve expressions (the
    caller did not build it with ``library_scope(expressions=True)``)."""
    del b
    if not (isinstance(scope, LibraryScope) and scope.expressions_served):
        msg = f'{field}: expressions were not resolved as served for this request'
        raise ValueError(msg)
    if op == 'is' and field == 'smiling' and isinstance(value, bool):
        has = _TRAITS.format(test='t.smiling_faces > 0')  # nosec B608  constant fragments
        return has if value else f'NOT {has}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``smiling`` of ``f``."""
    out = []
    if f.smiling is not None:
        out.append(condition('smiling', 'is', f.smiling, scope, b))
    return out
