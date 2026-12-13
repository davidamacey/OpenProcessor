"""The frozen literals of revision 0093 (the revision file only calls :mod:`apply`).

``ck_outbound_copies_fallback`` of revision 0082 reads ``fallback IS NULL OR (method = 'full' AND fallback IN (...))``.
With ``method`` NULL the inner ``AND`` is NULL, so the whole check is NULL, and a CHECK constraint passes a NULL
(PostgreSQL 18, "Check Constraints": "the check constraint is satisfied if the check expression evaluates to true or
the null value"): a copy with a fallback and no method was accepted. ``IS NOT DISTINCT FROM`` answers true or false for a
missing method, so the fallback is allowed only with ``method = 'full'`` as the plan says. The list is written out here
and never imported from the live code.
"""

from __future__ import annotations

from typing import Final


LOCK_TIMEOUT: Final = '60s'

CONSTRAINT: Final = 'ck_outbound_copies_fallback'
BURN_FALLBACKS: Final = (
    'codec_not_h264',
    'profile_unsupported',
    'interlaced',
    'variable_frame_rate',
    'rotated',
    'edit_list',
    'parameter_change',
    'open_gop',
    'dirty_majority',
    'join_check_failed',
)
_LIST: Final = ', '.join(f"'{v}'" for v in BURN_FALLBACKS)
NEW_CHECK: Final = (
    f"fallback IS NULL OR (method IS NOT DISTINCT FROM 'full' AND fallback IN ({_LIST}))"
)
OLD_CHECK: Final = f"fallback IS NULL OR (method = 'full' AND fallback IN ({_LIST}))"
