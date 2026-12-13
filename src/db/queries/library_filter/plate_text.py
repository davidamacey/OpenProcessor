"""The plate family: the photos whose plate reading matches a typed plate.

The text is resolved once per request into the folds that match (exact, or the tokens within two edits
by the deletion keys) or, for a fragment, the items its copy named
(:func:`src.services.library.plate_readings_filter.resolve`); this family only binds them. The test is
an uncorrelated ``IN`` over the photos of the matching boxes, read through ``ix_box_state_text`` (the
folds) or the named items' own boxes (a fragment), so a rare plate is a hash semi-join of a few rows
and not a probe per photo; a video is held by the look-alike keys of its plate readings
(``ix_video_still_boxes_key``). A rejected box is no reading. Plate text has no rule field: a smart album
does not name a plate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.plate_text import PLATE_DETECTOR_MODEL
from src.db.queries.item_filter.boxes import box_text_predicate
from src.db.queries.library_filter.objects import LibraryScope


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.domain.library_rules_schema import RuleFieldSpecRow
    from src.domain.region_text import BoxTextQuery

FIELDS = frozenset({'plate_text', 'plate_text_match', 'plate_text_to_check'})
RULE_FIELDS: tuple[RuleFieldSpecRow, ...] = ()


def holding(
    q: BoxTextQuery,
    keys: tuple[int, ...] | None,
    project: uuid.UUID,
    b: Binder,
    video_keys: Sequence[str] = (),
) -> str:
    """``s.photo_key IN (...)``: the photos holding a live box whose text matches ``q`` (``keys``: the
    items a fragment's copy named, which bound the fragment's ``LIKE``), and the videos whose plate readings
    hold one of ``video_keys`` (the look-alike keys, ``ix_video_still_boxes_key``)."""
    owner = b.bind(project, cast='uuid')
    named = '' if keys is None else f' AND i.item_key = ANY({b.bind(list(keys), cast="bigint[]")})'
    photos = (
        's.photo_key IN (SELECT i.photo_key FROM items i JOIN box_state bx ON bx.item_key = i.item_key '  # nosec B608  constant fragments; values are bound
        f"WHERE i.project_id = {owner} AND bx.project_id = {owner} AND bx.state <> 'rejected' "
        f'AND {box_text_predicate(q, b, "bx")}{named})'
    )
    if not video_keys:
        return photos
    videos = (
        's.photo_key IN (SELECT r.photo_key FROM video_still_boxes r '  # nosec B608  constant fragments; values are bound
        f'WHERE r.project_id = {owner} AND r.text_key = ANY({b.bind(list(video_keys), cast="text[]")}))'
    )
    return f'({photos} OR {videos})'


def to_check(project: uuid.UUID, b: Binder) -> str:
    """``s.photo_key IN (...)``: the photos holding a live plate box the two readers read differently.
    Read through ``ix_box_state_detector`` (the plate detector's boxes of the project), never per photo."""
    owner = b.bind(project, cast='uuid')
    detector = b.bind(PLATE_DETECTOR_MODEL)
    return (
        's.photo_key IN (SELECT i.photo_key FROM items i JOIN box_state bx ON bx.item_key = i.item_key '  # nosec B608  constant fragments; values are bound
        f'WHERE i.project_id = {owner} AND bx.project_id = {owner} AND bx.detector = {detector} '
        "AND bx.state <> 'rejected' AND bx.text_disagreement)"
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """``plate_text`` and ``plate_text_to_check`` of ``f``, resolved into ``scope`` before the
    statement is built.

    Raises:
        ValueError: the text was not resolved, or the plate reading mode was not checked, for this request
            (fail closed: a list never ignores either).
    """
    found: list[str] = []
    if f.plate_text_to_check:
        if (
            not (isinstance(scope, LibraryScope) and scope.reading_check)
            or scope.project_id is None
        ):
            msg = 'plate_text_to_check needs the plate reading mode checked first (library_scope(reading_check=True))'
            raise ValueError(msg)
        found.append(to_check(scope.project_id, b))
    if f.plate_text is None:
        return found
    if scope.box_text is None or scope.project_id is None:
        msg = 'plate_text needs its text resolved first (library_scope(typed_text=...))'
        raise ValueError(msg)
    keys = scope.box_text_keys if scope.box_text.fragment is not None else None
    if scope.box_text.fragment is not None and keys is None:
        msg = 'plate_text: a fragment that named more items than the list cap is refused earlier'
        raise ValueError(msg)
    return [*found, holding(scope.box_text, keys, scope.project_id, b, scope.box_text_video_keys)]


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """No rule field names a plate."""
    del op, value, scope, b
    msg = f'{field}: plate text is not a rule field'
    raise ValueError(msg)
