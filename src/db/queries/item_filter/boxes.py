"""The box-text predicate on ``box_state b`` (15b section 8, the match table).

``exact``, ``fuzzy`` over a closed alphabet and the trigram form after its keep step are one
equality on the stored folds, served by X33 ``ix_box_state_text (project_id, text_fold) WHERE
text_fold IS NOT NULL``. A fragment is ``LIKE`` on rows the statement already bounds by item keys;
its keys come from the fragment copy (X7), never from this predicate alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder
    from src.domain.region_text import BoxTextQuery


def box_text_predicate(q: BoxTextQuery, b: Binder, alias: str = 'b') -> str:
    """The conjunct of ``q`` over ``box_state`` aliased ``alias``.

    Raises:
        ValueError: ``q`` is the trigram form, whose candidates must be kept into ``folds`` first.
    """
    if q.folds is not None:
        return f'{alias}.text_fold = ANY({b.bind(list(q.folds), cast="text[]")})'
    if q.fragment is not None:
        # A fold holds only letters and digits, so the fragment needs no LIKE escaping.
        return f'{alias}.text_fold LIKE {b.bind(f"%{q.fragment}%")}'
    msg = 'the trigram form is read and kept into folds before it becomes a predicate'
    raise ValueError(msg)
