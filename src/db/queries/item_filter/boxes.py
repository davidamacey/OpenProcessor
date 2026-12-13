"""The box-text predicate on ``box_state b`` (15b section 8, the match table).

``exact``, ``fuzzy`` over a closed alphabet and the near form are one equality on the stored look-alike key
(``box_state.text_key``, a stored generated column, so the equality is an index condition of
``ix_box_state_text_key (project_id, text_key)`` under row-level security; a function of ``text_fold`` would not
be, being no leakproof). The trigram form after its keep step is one equality on the stored folds, served by X33
``ix_box_state_text (project_id, text_fold) WHERE text_fold IS NOT NULL``. A fragment is ``LIKE`` on the key of rows
the statement already bounds by item keys; its keys come from the fragment copy (X7), never from this predicate
alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    import uuid

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter
    from src.domain.region_text import BoxTextQuery

FIELDS: Final = frozenset({'region_text', 'region_text_match', 'region_gate_skipped'})


def box_text_predicate(q: BoxTextQuery, b: Binder, alias: str = 'b') -> str:
    """The conjunct of ``q`` over ``box_state`` aliased ``alias``.

    Raises:
        ValueError: ``q`` is the trigram or near form, whose candidates must be read first.
    """
    if q.keys is not None:
        return f'{alias}.text_key = ANY({b.bind(list(q.keys), cast="text[]")})'
    if q.folds is not None:
        return f'{alias}.text_fold = ANY({b.bind(list(q.folds), cast="text[]")})'
    if q.fragment is not None:
        # A key holds only letters and digits, so the fragment needs no LIKE escaping. The fragment is a look-alike
        # key; the rows it tests are bounded by item keys (the copy named them), so the LIKE is no scan.
        return f'{alias}.text_key LIKE {b.bind(f"%{q.fragment}%")}'
    msg = 'the trigram and near forms are read before they become a predicate'
    raise ValueError(msg)


def _item_has_text(scope: FilterScope, b: Binder) -> str:
    q = scope.box_text
    if q is None:
        msg = 'region_text needs its text resolved first (resolve_box_text) and the scope has none'
        raise ValueError(msg)
    if q.fragment is not None and scope.box_text_keys is None:
        # The fragment copy named more items than the list cap: the walk's rows take the per-item test.
        return f'txt.box_text_has(s.item_key, {b.bind(q.fragment)})'
    has = (
        'EXISTS (SELECT 1 FROM box_state b WHERE b.project_id = s.project_id '  # nosec B608  constant fragments; values are bound
        f'AND b.item_key = s.item_key AND {box_text_predicate(q, b)})'
    )
    if scope.box_text_keys is None:
        return has
    return f'(s.item_key = ANY({b.bind(list(scope.box_text_keys), cast="bigint[]")}) AND {has})'


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """``region_text`` (an item with a box whose text matches), ``region_gate_skipped`` (the region
    gate skipped the item: ``item_region_results.gate_skip`` is set)."""
    out: list[str] = []
    if f.region_text is not None:
        out.append(_item_has_text(scope, b))
    if f.region_gate_skipped is not None:
        skipped = (
            'EXISTS (SELECT 1 FROM item_region_results r WHERE r.item_key = s.item_key '
            'AND r.project_id = s.project_id AND r.gate_skip IS NOT NULL)'
        )
        out.append(skipped if f.region_gate_skipped else f'NOT {skipped}')
    return out


@dataclass(frozen=True)
class BoxPageFilter:
    """The per-box predicates of one box-row page; every one holds on the SAME box.

    ``states`` is a set of box states (empty: any state); a statement reads one branch per state,
    because only equality on every index column before ``item_key`` bounds an ordered range
    (X6, X26, X27; 15b section 9)."""

    states: tuple[str, ...] = ()
    detector: str | None = None
    min_score: float | None = None
    max_score: float | None = None
    below_score: float | None = None
    """Strictly below this score (``max_score`` is inclusive)."""
    text: BoxTextQuery | None = None
    text_keys: tuple[int, ...] | None = None
    cluster_uid: uuid.UUID | None = None
    """The box sits in this cluster of the serving region-box partition (``cluster_memberships`` by
    its primary key ``(partition_id, subject_key)``)."""
    min_sharpness: float | None = None
    """Hide a measured box blurrier than this (``region_boxes.sharpness``); an unmeasured box stays."""
    max_exposure: float | None = None
    """Hide a measured box whose larger dark or bright share is above this; an unmeasured box stays."""

    def has_box_filter(self) -> bool:
        return bool(
            self.states
            or self.cluster_uid is not None
            or self.detector is not None
            or self.min_score is not None
            or self.max_score is not None
            or self.below_score is not None
            or self.min_sharpness is not None
            or self.max_exposure is not None
            or self.text is not None
        )


def box_conjuncts(bf: BoxPageFilter, b: Binder, *, bounded: bool) -> list[str]:
    """The conjuncts over ``box_state b`` other than the state. ``bounded``: the statement already
    holds ``b.item_key = ANY(:keys)`` (the second statement), so a fragment is only its ``LIKE``."""
    out: list[str] = []
    if bf.cluster_uid is not None:
        out.append(
            'EXISTS (SELECT 1 FROM cluster_memberships m WHERE m.subject_key = b.box_key '  # nosec B608  constant fragments; values are bound
            'AND m.project_id = :flt_project '
            'AND m.partition_id IN (SELECT a.serving_partition_id FROM cluster_activations a '
            "WHERE a.project_id = :flt_project AND a.target = 'region_box') "
            f'AND m.cluster_uid = {b.bind(bf.cluster_uid)})'
        )
    if bf.detector is not None:
        out.append(f'b.detector = {b.bind(bf.detector)}')
    if bf.min_score is not None:
        out.append(f'b.score >= {b.bind(bf.min_score)}')
    if bf.max_score is not None:
        out.append(f'b.score <= {b.bind(bf.max_score)}')
    if bf.below_score is not None:
        out.append(f'b.score < {b.bind(bf.below_score)}')
    if bf.min_sharpness is not None:
        out.append(
            'NOT EXISTS (SELECT 1 FROM region_boxes q WHERE q.box_key = b.box_key '  # nosec B608  constant fragments; values are bound
            f'AND q.sharpness < {b.bind(bf.min_sharpness)})'
        )
    if bf.max_exposure is not None:
        out.append(
            'NOT EXISTS (SELECT 1 FROM region_boxes x WHERE x.box_key = b.box_key '  # nosec B608  constant fragments; values are bound
            f'AND greatest(x.exposure_dark, x.exposure_bright) > {b.bind(bf.max_exposure)})'
        )
    q = bf.text
    if q is None:
        return out
    if q.fragment is None or bounded:
        out.append(box_text_predicate(q, b))
    elif bf.text_keys is None:
        out.append(f'txt.box_text_has(b.item_key, {b.bind(q.fragment)})')
    else:
        keys = b.bind(list(bf.text_keys), cast='bigint[]')
        out.extend([f'b.item_key = ANY({keys})', box_text_predicate(q, b)])
    return out


def box_items_statement(
    bf: BoxPageFilter, item_where: str, b: Binder, *, after: int | None, limit: int
) -> str:
    """The page's items (15b section 9): distinct items with a matching box, newest first, each
    state branch an ordered range of its index, merged and cut to ``limit``. ``item_where`` is the
    item filter over ``item_state s`` (it may be empty). Binds ``:flt_project``."""
    item = (
        'EXISTS (SELECT 1 FROM item_state s WHERE s.item_key = b.item_key '  # nosec B608  constant fragments; values are bound
        f'AND s.project_id = :flt_project{" AND " + item_where if item_where else ""})'
    )
    cursor = f'b.item_key < {b.bind(after)}' if after is not None else ''
    lim = b.bind(limit)
    branches: list[str] = []
    for state in bf.states or (None,):
        parts = ['b.project_id = :flt_project']
        if state is not None:
            parts.append(f'b.state = {b.bind(state)}')
        parts += box_conjuncts(bf, b, bounded=False)
        if cursor:
            parts.append(cursor)
        parts.append(item)
        branches.append(
            f'(SELECT DISTINCT b.item_key FROM box_state b WHERE {" AND ".join(parts)} '  # nosec B608  constant fragments; values are bound
            f'ORDER BY b.item_key DESC LIMIT {lim})'
        )
    if len(branches) == 1:
        return branches[0]
    return f'SELECT u.item_key FROM ({" UNION ".join(branches)}) u ORDER BY u.item_key DESC LIMIT {lim}'  # nosec B608  constant fragments; values are bound


def box_rows_statement(bf: BoxPageFilter, b: Binder, *, keys: list[int]) -> str:
    """The page's matching boxes (15b section 9, second statement): only the boxes that match, on
    rows already bounded by the page's item keys. Binds ``:flt_project``."""
    parts = ['b.project_id = :flt_project', f'b.item_key = ANY({b.bind(keys, cast="bigint[]")})']
    if bf.states:
        parts.append(f'b.state = ANY({b.bind(list(bf.states), cast="text[]")})')
    parts += box_conjuncts(bf, b, bounded=True)
    return (
        f'SELECT b.item_key, b.box_id FROM box_state b WHERE {" AND ".join(parts)} '  # nosec B608  constant fragments; values are bound
        'ORDER BY b.item_key DESC, b.ordinal'
    )


def box_count_where(bf: BoxPageFilter, b: Binder) -> str:
    """One conjunct over ``item_state s``: the item has a box that matches (the total of items is a
    capped count of ``item_state``, P4)."""
    parts = ['b.project_id = s.project_id', 'b.item_key = s.item_key']
    if bf.states:
        parts.append(f'b.state = ANY({b.bind(list(bf.states), cast="text[]")})')
    parts += box_conjuncts(bf, b, bounded=False)
    return f'EXISTS (SELECT 1 FROM box_state b WHERE {" AND ".join(parts)})'  # nosec B608  constant fragments; values are bound


def box_rows_count_statement(bf: BoxPageFilter, item_where: str, b: Binder, *, cap: int) -> str:
    """``total_rows``: the boxes that match on items that pass the item filter, capped at ``cap``
    (counted to ``cap + 1``)."""
    parts = ['b.project_id = :flt_project']
    if bf.states:
        parts.append(f'b.state = ANY({b.bind(list(bf.states), cast="text[]")})')
    parts += box_conjuncts(bf, b, bounded=False)
    parts.append(
        'EXISTS (SELECT 1 FROM item_state s WHERE s.item_key = b.item_key '  # nosec B608  constant fragments; values are bound
        f'AND s.project_id = :flt_project{" AND " + item_where if item_where else ""})'
    )
    return (
        f'SELECT count(*) FROM (SELECT 1 FROM box_state b WHERE {" AND ".join(parts)} '  # nosec B608  constant fragments; values are bound
        f'LIMIT {b.bind(cap + 1)}) c'
    )


def items_only_statement(item_where: str, b: Binder, *, after: int | None, limit: int) -> str:
    """The page of an item-level request (no box filter): items newest first by ``item_key``.
    Binds ``:flt_project``."""
    parts = ['s.project_id = :flt_project']
    if item_where:
        parts.append(item_where)
    if after is not None:
        parts.append(f's.item_key < {b.bind(after)}')
    return (
        f'SELECT s.item_key FROM item_state s WHERE {" AND ".join(parts)} '  # nosec B608  constant fragments; values are bound
        f'ORDER BY s.item_key DESC LIMIT {b.bind(limit)}'
    )
