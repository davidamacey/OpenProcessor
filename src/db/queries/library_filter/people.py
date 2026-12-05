"""The people family: the photos that hold a face of a person.

A photo holds a person when one of its faces is the person's (``face_state.person_state`` ``assigned``
or ``confirmed``; a ``suggested`` face is a question, not a fact). Asked as an ``EXISTS`` over the
photo's faces (``ix_faces_photo_key``, then the primary key of ``face_state``), so a test is TRUE or
FALSE, never NULL. ``face_state`` names the live end of every merge chain, so a person id is resolved
once per request to that end (:attr:`LibraryScope.person_keys`): a person merged into another matches the
photos of the person it was merged into at once, and an id no person holds (deleted, forgotten) matches
no photo. ``person`` keeps photos holding every person named (two merged persons count once),
``person_any`` photos holding any. The facet ``person`` counts the photos of each live, visible person
that holds a face: a person with no face never appears.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.fold_face import ASSIGNED, CONFIRMED
from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow
from src.domain.wire_ids import parse_dashed


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'person', 'person_any'})
RULE_FIELDS = (
    RuleFieldSpecRow(
        'person',
        'People',
        'string_list',
        ('contains_any', 'contains_all', 'contains_none'),
        facet=True,
    ),
)
_OWNING = f"('{ASSIGNED}', '{CONFIRMED}')"
# a photo's people, valued by the person's wire id; the label is the name (empty while unnamed)
FACETS = {
    'person': FacetSpec(
        'en.entity_id::text',
        "COALESCE(es.name, '')",
        'JOIN faces pf ON pf.photo_key = s.photo_key '
        f'JOIN face_state pfs ON pfs.face_key = pf.face_key AND pfs.person_state IN {_OWNING} '
        'JOIN entity_state es ON es.entity_key = pfs.person_entity_key '
        'JOIN entities en ON en.entity_key = es.entity_key',
        "es.kind = 'person' AND es.member_count > 0 AND NOT es.hidden AND es.merged_into IS NULL",
        distinct=True,
    )
}


def canonical_person_id(person_id: str) -> str:
    """The hyphenated wire form of a person id. Raises ``ValueError`` for anything else."""
    if parse_dashed(person_id) is None:
        msg = f'person: {person_id!r} is not a person id'
        raise ValueError(msg)
    return person_id


def _ends(value: Any, scope: FilterScope) -> list[int | None]:
    """The live person of each id named, one entry per distinct person (``None``: an id no person
    holds, once)."""
    if (
        not isinstance(value, list | tuple)
        or not value
        or not all(isinstance(v, str) for v in value)
    ):
        msg = 'person: give a list of person ids'
        raise ValueError(msg)
    resolved = scope.person_keys if isinstance(scope, LibraryScope) else {}
    out: list[int | None] = []
    for given in sorted({canonical_person_id(v) for v in value}):
        if given not in resolved:
            msg = f'person: {given!r} was not resolved for this request'
            raise ValueError(msg)
        if resolved[given] not in out:
            out.append(resolved[given])
    return out


def _holds(key: int, b: Binder) -> str:
    return (
        'EXISTS (SELECT 1 FROM faces pf JOIN face_state pfs ON pfs.face_key = pf.face_key '  # nosec B608  constant fragments; values are bound
        f'WHERE pf.photo_key = s.photo_key AND pfs.person_entity_key = {b.bind(key, cast="bigint")} '
        f'AND pfs.person_state IN {_OWNING})'
    )


def _all_of(ends: Iterable[int | None], b: Binder) -> str:
    keys = list(ends)
    if None in keys:
        return 'FALSE'
    return '(' + ' AND '.join(_holds(k, b) for k in keys if k is not None) + ')'


def _any_of(ends: Iterable[int | None], b: Binder) -> str:
    keys = [k for k in ends if k is not None]
    return '(' + ' OR '.join(_holds(k, b) for k in keys) + ')' if keys else 'FALSE'


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field == 'person':
        ends = _ends(value, scope)
        if op == 'contains_all':
            return _all_of(ends, b)
        if op == 'contains_any':
            return _any_of(ends, b)
        if op == 'contains_none':
            return f'NOT {_any_of(ends, b)}'
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``person`` (every person) and ``person_any`` (any of them) of ``f``."""
    out: list[str] = []
    if f.person:
        out.append(condition('person', 'contains_all', list(f.person), scope, b))
    if f.person_any:
        out.append(condition('person', 'contains_any', list(f.person_any), scope, b))
    return out
