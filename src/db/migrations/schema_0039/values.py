"""Values of ``src.db.models.library_complete``, ``src.db.models.phone``, ``src.schemas.curation.phone`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


CHALLENGE_CHARS: Final = 43

CODE_HASH_BYTES: Final = 32

IMPORT_SOURCE_KINDS: Final = ('takeout', 'immich', 'apple_photos', 'phone')

MARK_ALBUM_MEMBER: Final = 3

MARK_KINDS: Final = (1, 2, 3)

MAX_DEVICE_NAME: Final = 80

MAX_LAST_ERROR: Final = 500

PLATFORMS: Final = ('ios', 'android')
