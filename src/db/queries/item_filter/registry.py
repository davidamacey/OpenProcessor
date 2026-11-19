"""The item filter's families: which module answers which field.

A family is one module of this package with a ``FIELDS`` set and a ``clauses`` function. A field
whose family has not moved to the record yet is listed in ``PENDING``; setting it raises
:class:`FilterNotMovedError`, so a list never ignores a predicate. The lane that moves a family adds
its module to ``FAMILIES`` and deletes its ``PENDING`` entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from src.db.queries.item_filter import core
from src.db.queries.item_filter.scope import Binder, FilterScope
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from collections.abc import Sequence


class FilterNotMovedError(ValueError):
    """The filter sets a field whose family is not on the record yet (the route answers 400)."""

    def __init__(self, family: str, fields: tuple[str, ...]) -> None:
        self.family = family
        self.fields = fields
        names = ', '.join(fields)
        super().__init__(
            f'Filtering by {names} is not available yet: the {family} filter has not moved to the '
            'new store.'
        )


class _Clauses(Protocol):
    def __call__(self, f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]: ...


@dataclass(frozen=True)
class Family:
    fields: frozenset[str]
    clauses: _Clauses


FAMILIES: dict[str, Family] = {
    'core': Family(core.FIELDS, core.clauses),
}

# family -> fields it will answer; the lane named beside each moves it.
PENDING: dict[str, tuple[str, ...]] = {
    # photos (lane S1b-ii)
    'photos': (
        'source',
        'dataset_split',
        'on_negative_frame',
        'taken_from',
        'taken_to',
        'image_ids',
        'geo_bbox',
        'geo_polygon',
        'has_location',
    ),
    # review tabs (lane S2b)
    'review': ('review_tab',),
    # vectors (lane S3)
    'vectors': ('embedding_state',),
    # boxes and text (lane S4a)
    'boxes': ('item_text', 'region_text', 'region_text_match', 'region_gate_skipped'),
    # near-duplicate groups (lane S5)
    'near_dups': ('near_dup_group',),
    # clusters (lane S6a)
    'clusters': ('cluster_uids',),
    # embedding scatter (lane S8b)
    'projections': ('viz_box',),
    # open-vocabulary runs (lane S8d)
    'open_vocab': ('open_vocab_set', 'source_prompt'),
}


@dataclass(frozen=True)
class FilterSql:
    """``where`` is AND-ed conjuncts over the alias ``s`` (empty when the filter constrains
    nothing); ``params`` are its bound values."""

    where: str
    params: dict[str, object]


def known_fields() -> frozenset[str]:
    """Every filter field that has a form or a pending entry."""
    answered = [f.fields for f in FAMILIES.values()]
    pending = [frozenset(fields) for fields in PENDING.values()]
    return frozenset().union(*answered, *pending)


def _is_set(f: ItemFilter, name: str) -> bool:
    default = ItemFilter.model_fields[name].get_default(call_default_factory=True)
    return bool(getattr(f, name) != default)


def set_fields(f: ItemFilter) -> frozenset[str]:
    """The fields of ``f`` that differ from their default."""
    return frozenset(name for name in ItemFilter.model_fields if _is_set(f, name))


def refuse_pending(f: ItemFilter) -> None:
    """Raise :class:`FilterNotMovedError` when ``f`` sets a field of a family that has not moved;
    callers run it before they open a transaction."""
    for family, fields in PENDING.items():
        used = tuple(name for name in fields if _is_set(f, name))
        if used:
            raise FilterNotMovedError(family, used)


def item_filter_sql(
    f: ItemFilter,
    scope: FilterScope,
    *,
    extra: Sequence[str] = (),
) -> FilterSql:
    """The filter as SQL over ``item_state s``.

    ``extra`` are conjuncts that are not filter fields (the browse visibility,
    :func:`~src.db.queries.item_filter.core.visibility_clauses`); they bind nothing.

    Raises:
        FilterNotMovedError: a field of a family that has not moved is set.
        ValueError: a malformed band or id.
    """
    refuse_pending(f)
    binder = Binder()
    parts: list[str] = []
    for family in FAMILIES.values():
        parts.extend(family.clauses(f, scope, binder))
    parts.extend(extra)
    return FilterSql(' AND '.join(parts), binder.params)
