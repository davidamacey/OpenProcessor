"""Values of ``src.db.models.sharing``, ``src.schemas.curation.sharing`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


ACTIVITY_ROWS: Final = ('comment', 'like')

HASH_BYTES: Final = 32

LINK_TARGETS: Final = ('album', 'photos')

LINK_UPLOAD_BYTES_MAX: Final = 21474836480

LINK_UPLOAD_FILES_MAX: Final = 2000

MAX_COMMENT: Final = 2000

MAX_GROUP_MEMBERS: Final = 200

MAX_GROUP_NAME: Final = 80

MAX_GUEST_NAME: Final = 40

MAX_LINK_PHOTOS: Final = 2000

MAX_TITLE: Final = 200

OUTBOX_KINDS: Final = (
    'album_shared',
    'photos_added',
    'comment_added',
    'partner_added',
    'account_link',
)

PERSON_LINK_STATES: Final = ('proposed', 'accepted', 'refused')

PREFERENCE_KINDS: Final = ('album_shared', 'photos_added', 'comment_added', 'partner_added')

SESSION_STATES: Final = ('gate', 'open')

SHARE_DETAILS: Final = ('keep', 'coarse', 'drop', 'strip')

SHARE_ROLES: Final = ('viewer', 'contributor', 'editor')

SLUG_PATTERN: Final = '^[a-z0-9][a-z0-9-]{6,62}[a-z0-9]$'
