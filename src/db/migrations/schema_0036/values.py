"""Values of ``src.db.models.accounts`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


API_KEY_KINDS: Final = ('person', 'job', 'service')

FLOW_KINDS: Final = (
    'setup',
    'passkey_register',
    'passkey_sign_in',
    'passkey_reauth',
    'oidc_sign_in',
    'oidc_reauth',
)

MEMBER_ROLES: Final = ('owner',)

RETURN_TO_NOT: Final = '^//'

RETURN_TO_PATTERN: Final = "^/[A-Za-z0-9._~!$&''()*+,;=:@%/?-]*$"

SOURCE_ROOT_PATTERN: Final = '^[a-z0-9_-]{1,64}$'
