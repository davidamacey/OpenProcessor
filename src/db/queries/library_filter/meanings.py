"""The utility rule of created outputs over ``photo_state s`` (INTERFACE sections 7 and 12).

``utility_clause(on)`` is the one place that says a utility photo (a screenshot, a document, a receipt) is
kept out of a created output, by what the picture is or by what the file says. Always (meanings on or
off) a photo is kept out when its metadata marks it a capture or a scan (``METADATA_SQL``: the stored
``photo_state.utility_by_metadata``, set by the ``photo_state`` writer from the rules in
``src/domain/utility_metadata.py``, so the clause is a column test on a row the statement reads anyway). While
meanings are on, a photo is also kept out when it is a member of an active meaning of kind ``utility``
(probe of ``ix_membership_state_subject``, then ``meaning_details`` by its primary key), or when it has no
ledger row ``(photo_key, 'meanings')`` in state ``done`` (the ledger's primary key; ``analyser_id`` is
ignored): a photo the build has not seen is not eligible. A video is judged by no meaning build (it has no
ledger row, and 0 of 418 analysed videos of a real library were eligible), so the test is skipped for it:
only the utility meanings test below it applies. A photo is also kept out when an active meaning
holds it in ``meaning_keep_out`` (``KEEP_OUT_SQL``: a probe of that table's primary key): its score is at or
above the meaning's keep-out limit, fitted for recall, but below the photo threshold, fitted for
precision, so it is kept out without being listed. It is a created-output rule only; browsing never
calls it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder


UTILITY_MEMBER_SQL = (
    'EXISTS (SELECT 1 FROM membership_state um JOIN meaning_details ud '
    'ON ud.entity_key = um.entity_key WHERE um.project_id = s.project_id '
    "AND um.subject_kind = 'photo' AND um.subject_key = s.photo_key "
    "AND ud.meaning_kind = 'utility' AND ud.active)"
)
UTILITY_SQL = (
    f'NOT {UTILITY_MEMBER_SQL} '  # nosec B608  constant fragments; no value is interpolated
    "AND (s.media_kind = 'video' OR EXISTS (SELECT 1 FROM analysis_ledger ul "
    "WHERE ul.photo_key = s.photo_key AND ul.kind = 'meanings' AND ul.state = 'done'))"
)
KEEP_OUT_SQL = (
    'NOT EXISTS (SELECT 1 FROM meaning_keep_out uk JOIN meaning_details ukd '
    'ON ukd.entity_key = uk.entity_key WHERE uk.photo_key = s.photo_key '
    'AND uk.project_id = s.project_id AND ukd.active)'
)
METADATA_SQL = 'NOT s.utility_by_metadata'


def utility_clause(on: bool) -> list[str]:
    """The conjuncts that keep utility photos out of a created output: the metadata rule always, and
    while meanings are on the meanings rule, the keep-out band and the unseen photos."""
    return [METADATA_SQL, UTILITY_SQL, KEEP_OUT_SQL] if on else [METADATA_SQL]


def meaning_clause(meaning_key: int, b: Binder) -> str:
    """The photo is a stored match of the meaning entity ``meaning_key`` (the primary key of
    ``membership_state``, led by the entity). The list that adds it still applies the filter and the
    view clauses, so a hidden photo never comes back through a meaning."""
    return (
        'EXISTS (SELECT 1 FROM membership_state mm '  # nosec B608  the value is a bound parameter
        f'WHERE mm.entity_key = {b.bind(meaning_key, cast="bigint")} '
        "AND mm.subject_kind = 'photo' AND mm.subject_key = s.photo_key)"
    )


__all__ = [
    'KEEP_OUT_SQL',
    'METADATA_SQL',
    'UTILITY_MEMBER_SQL',
    'UTILITY_SQL',
    'meaning_clause',
    'utility_clause',
]
