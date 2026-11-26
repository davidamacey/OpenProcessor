"""The utility rule of created outputs over ``photo_state s`` (INTERFACE sections 7 and 12).

``utility_clause(on)`` is the one place that says a utility photo (a screenshot, a document, a receipt) is
kept out of a created output, by what the picture is or by what the file says. Always (meanings on or
off) a photo is kept out when its metadata marks it a capture or a scan (``METADATA_SQL``: primary-key
probes of ``photos`` and ``photo_capture``; the rules are ``src/domain/utility_metadata.py``). While
meanings are on, a photo is also kept out when it is a member of an active meaning of kind ``utility``
(probe of ``ix_membership_state_subject``, then ``meaning_details`` by its primary key), or when it has no
ledger row ``(photo_key, 'meanings')`` in state ``done`` (the ledger's primary key; ``analyser_id`` is
ignored): a photo the build has not seen is not eligible. It is a created-output rule only; browsing never
calls it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import utility_metadata as um


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder


UTILITY_SQL = (
    'NOT EXISTS (SELECT 1 FROM membership_state um JOIN meaning_details ud '
    'ON ud.entity_key = um.entity_key WHERE um.project_id = s.project_id '
    "AND um.subject_kind = 'photo' AND um.subject_key = s.photo_key "
    "AND ud.meaning_kind = 'utility' AND ud.active) "
    'AND EXISTS (SELECT 1 FROM analysis_ledger ul WHERE ul.photo_key = s.photo_key '
    "AND ul.kind = 'meanings' AND ul.state = 'done')"
)


_BASE = f"substring(mp.source_identifier from '{um.BASENAME_PATTERN}')"
_NO_CAMERA = "COALESCE(mc.camera_make, '') = '' AND COALESCE(mc.camera_model, '') = ''"
METADATA_SQL = (
    'NOT EXISTS (SELECT 1 FROM photos mp LEFT JOIN photo_capture mc ON mc.photo_key = mp.photo_key '  # nosec B608  the patterns are constants
    'WHERE mp.photo_key = s.photo_key AND mp.project_id = s.project_id AND ('
    f"mc.software ~* '{um.SOFTWARE_PATTERN}' "
    f"OR {_BASE} ~* '{um.NAME_PATTERN}' "
    f"OR ({_NO_CAMERA} AND ({_BASE} ~* '{um.EXTENSION_PATTERN}' "
    f'OR (mp.width, mp.height) IN ({um.screen_size_sql_pairs()})))))'
)


def utility_clause(on: bool) -> list[str]:
    """The conjuncts that keep utility photos out of a created output: the metadata rule always, and
    while meanings are on the meanings rule and the unseen photos."""
    return [METADATA_SQL, UTILITY_SQL] if on else [METADATA_SQL]


def meaning_clause(meaning_key: int, b: Binder) -> str:
    """The photo is a stored match of the meaning entity ``meaning_key`` (the primary key of
    ``membership_state``, led by the entity). The list that adds it still applies the filter and the
    view clauses, so a hidden photo never comes back through a meaning."""
    return (
        'EXISTS (SELECT 1 FROM membership_state mm '  # nosec B608  the value is a bound parameter
        f'WHERE mm.entity_key = {b.bind(meaning_key, cast="bigint")} '
        "AND mm.subject_kind = 'photo' AND mm.subject_key = s.photo_key)"
    )


__all__ = ['METADATA_SQL', 'UTILITY_SQL', 'meaning_clause', 'utility_clause']
