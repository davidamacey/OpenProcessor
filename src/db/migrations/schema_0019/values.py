"""Values of ``src.db.models.library``, ``src.db.models.photos``, ``src.db.models.projects`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


PLAYABLE_FAILURES: Final = (
    'source_unreadable',
    'unsupported_input',
    'out_of_space',
    'timeout',
    'encoder_unavailable',
    'cancelled',
    'job_lost',
    'store_unavailable',
)

PLAYABLE_STATES: Final = ('preparing', 'ready', 'failed')

PROJECT_KINDS: Final = ('workspace', 'library')

SOURCE_STATES: Final = ('present', 'moved', 'missing')

TRACK_POLICIES: Final = ('store', 'store_coarse')

TRACK_SOURCE_KINDS: Final = ('video_embedded', 'gpx_file', 'gpx_upload')

VIDEO_ROTATIONS: Final = (0, 90, 180, 270)

VIDEO_TRANSFERS: Final = ('sdr', 'hlg', 'pq')
