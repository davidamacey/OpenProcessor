"""Values of ``src.db.models.jobs``, ``src.db.models.library_complete``, ``src.db.models.photos`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


HEALTH_KINDS: Final = (
    'unknown_file',
    'missing_original',
    'checksum_mismatch',
    'orphan_derived',
    'root_unmounted',
)

IMPORT_SUBJECT_KINDS: Final = ('photo', 'album', 'person')

PAUSE_REASONS: Final = (
    'user',
    'audit',
    'budget',
    'project_paused',
    'vlm_unavailable',
    'queue_paused',
)

PHOTO_PROJECTIONS: Final = ('equirectangular',)
