"""Values of ``src.db.models.backup`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


BACKUP_RUN_KINDS: Final = (
    'backup',
    'verify',
    'prune',
    'restore',
    'restore_undo',
    'restore_discard',
)

BACKUP_RUN_STATUSES: Final = ('running', 'succeeded', 'failed', 'partial')

BACKUP_TARGET_KINDS: Final = ('local', 's3', 'rest')

CREDENTIALS_IN_REPOSITORY: Final = '^(rest|s3):([a-z][a-z0-9+.-]*://)?[^/]*@'
