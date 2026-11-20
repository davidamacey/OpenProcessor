"""The filter fields the near-duplicate groups answer: ``near_dup_group`` (15a section 2.3, lane S5).

A group is read through the *current* run of its level (``uq_near_dup_runs_current``, one row per
project and level), never by scanning the member table:

* ``near_dup_group`` is a group's wire id (its lineage id). The members of the group come from
  ``ix_near_dup_groups_lineage`` and ``ix_near_dup_members_group``; the keys are then matched to
  the item (the item's own key at the item level, its photo's key at the image level), so the cost
  follows the size of the group, not of the project. The photo list asks the image level only
  (:func:`photo_clauses`); the item filter asks both (:func:`clauses`).
* a member is asked per row by the member table's primary key ``pk_near_dup_members``
  ``(run_id, purpose, member_id)`` behind the current run (:func:`view_clause`,
  :func:`hidden_clause`). Only ``dedup`` groups are duplicates; a ``leak`` group is a train/test
  leak and hides nothing.

A per-row member test names the caller's project (``r.project_id = <alias>.project_id``). The
group lookup is read once for the whole statement, so it names the project as a bound value
(``r.project_id = :flt<n>``, from ``FilterScope.project_id``), not a correlated column: that keeps
it one read, and no read relies on row-level security and global keys alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    import uuid

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.image_query import NearDupFilter
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'near_dup_group'})

IMAGE: Final = 'image'
ITEM: Final = 'item'
_VIEWS: Final = ('member', 'representative', 'none', 'collapsed')


def _member(level: str, key: str, project: str, *conditions: str) -> str:
    """``EXISTS`` a dedup member of the current run of ``level`` with member key ``key``.

    The current run is a scalar probe of ``uq_near_dup_runs_current`` for the caller's project and
    the member is then asked by ``pk_near_dup_members``: written as a join the planner may hash
    every non-representative member of every project once instead.
    """
    run = (
        'SELECT r.id FROM near_dup_runs r '  # nosec B608  constant fragments; no input text
        f"WHERE r.project_id = {project} AND r.level = '{level}' AND r.status = 'current'"
    )
    where = ' AND '.join(
        [
            f'm.run_id = ({run})',
            "m.purpose = 'dedup'",
            f'm.member_id = {key}',
            *conditions,
        ]
    )
    return f'EXISTS (SELECT 1 FROM near_dup_members m WHERE {where})'  # nosec B608  constant fragments; no input text


def _group_keys(level: str, group: str, project: str) -> str:
    """The member keys of the group whose lineage id is ``group``, in the current run of ``level``
    of the bound ``project``."""
    return (
        'SELECT m.member_id FROM near_dup_groups g '  # nosec B608  constant fragments; group and project are bound values
        'JOIN near_dup_runs r ON r.id = g.run_id '
        'JOIN near_dup_members m ON m.group_id = g.id '
        f"WHERE g.lineage_id = {group} AND r.project_id = {project} AND r.level = '{level}' "
        "AND r.status = 'current'"
    )


def _bound_project(project: uuid.UUID | None, b: Binder) -> str:
    """The bound project of the statement; a filter with no project refuses (fail closed)."""
    if project is None:
        msg = 'a near_dup_group filter needs the bound project (resolve_scope sets it)'
        raise ValueError(msg)
    return b.bind(project, cast='uuid')


def photo_clauses(f: ItemFilter, b: Binder, *, key: str, project: uuid.UUID | None) -> list[str]:
    """The group of ``f`` asked of the photo ``key`` names (the photo list and the map): the
    photo is a member of the group at the image level."""
    if f.near_dup_group is None:
        return []
    group = b.bind(f.near_dup_group, cast='uuid')
    bound = _bound_project(project, b)
    return [f'{key} = ANY(ARRAY({_group_keys(IMAGE, group, bound)}))']


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The group of the item filter: the item is a member itself (item level) or sits on a photo
    that is one (image level)."""
    if f.near_dup_group is None:
        return []
    group = b.bind(f.near_dup_group, cast='uuid')
    bound = _bound_project(scope.project_id, b)
    on_photo = f's.photo_key = ANY(ARRAY({_group_keys(IMAGE, group, bound)}))'
    on_item = f's.item_key = ANY(ARRAY({_group_keys(ITEM, group, bound)}))'
    return [f'({on_photo} OR {on_item})']


def split_group_fields(f: ItemFilter) -> tuple[ItemFilter, ItemFilter]:
    """``(group part, rest)``: ``f`` with only the fields of this module, and ``f`` without them
    (the photo list asks the first of its photos, as :func:`~src.db.queries.item_filter.photos.split_photo_fields`)."""
    blank = type(f)()
    group = blank.model_copy(update={name: getattr(f, name) for name in FIELDS})
    rest = f.model_copy(update={name: getattr(blank, name) for name in FIELDS})
    return group, rest


def hidden_clause() -> str:
    """One conjunct over ``item_state s``: the item is not a non-representative dedup member of the
    current item-level run. An item no run grouped stays."""
    return f'NOT {_member(ITEM, "s.item_key", "s.project_id", "NOT m.is_representative")}'


def view_clause(view: NearDupFilter, *, key: str, project: str) -> str:
    """The photo list's ``near_dup`` view over the photo ``key`` of the project column ``project``.

    ``member``: in a group and not its representative; ``representative``; ``none``: in no group;
    ``collapsed``: one photo per group (the representative) plus every photo in no group.

    Raises:
        ValueError: an unknown view.
    """
    if view not in _VIEWS:
        msg = f'near_dup must be one of {list(_VIEWS)}'
        raise ValueError(msg)
    follower = _member(IMAGE, key, project, 'NOT m.is_representative')
    if view == 'member':
        return follower
    if view == 'representative':
        return _member(IMAGE, key, project, 'm.is_representative')
    if view == 'none':
        return f'NOT {_member(IMAGE, key, project)}'
    return f'NOT {follower}'
