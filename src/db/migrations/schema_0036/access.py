"""The names of ``src.domain.access`` that the revisions of this package read, as v0.7.0 shipped them, frozen.

A released revision never reads a value from live application code (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"); a later release
may widen a list. The revisions use this module as they used the live one (``access.NAME``).
"""

from __future__ import annotations

from datetime import timedelta
from typing import Final


AUDIT_KINDS: Final = (
    'sign_in',
    'sign_in_failed',
    'sign_out',
    'session_revoked',
    'reauth',
    'setup_link_issued',
    'setup_completed',
    'password_changed',
    'passkey_added',
    'passkey_removed',
    'api_key_created',
    'api_key_revoked',
    'pin_set',
    'pin_failed',
    'locked_unlocked',
    'locked_moved_in',
    'locked_moved_out',
    'user_created',
    'user_changed',
    'user_disabled',
    'user_enabled',
    'user_delete_scheduled',
    'user_delete_cancelled',
    'user_deleted',
    'source_roots_changed',
    'oidc_claims_applied',
    'owner_setup',
    'rate_limited',
    'device_connected',
    'device_forgotten',
    'share_granted',
    'share_grant_changed',
    'share_revoked',
    'share_left',
    'share_link_created',
    'share_link_changed',
    'share_link_revoked',
    'share_link_opened',
    'share_link_password_failed',
    'partner_added',
    'partner_revoked',
    'person_link_accepted',
    'person_link_removed',
    'device_pairing_approved',
    'device_pairing_denied',
)

AUDIT_OUTCOMES: Final = ('ok', 'refused', 'failed')

AUDIT_RETENTION: Final = timedelta(days=400)

AUTH_METHODS: Final = ('password', 'passkey', 'oidc', 'setup')

PAIRING_AUDIT_KINDS: Final = ('device_pairing_approved', 'device_pairing_denied')

ROLES: Final = ('admin', 'user')

SCOPES: Final = (
    'library.read',
    'library.write',
    'upload',
    'curation.read',
    'curation.write',
    'inference',
    'admin',
    'events.publish',
)

SESSION_REVOKED_REASONS: Final = (
    'sign_out',
    'revoked',
    'password_changed',
    'user_disabled',
    'user_deleted',
    'restore',
    'expired',
)

SHARING_AUDIT_KINDS: Final = (
    'share_granted',
    'share_grant_changed',
    'share_revoked',
    'share_left',
    'share_link_created',
    'share_link_changed',
    'share_link_revoked',
    'share_link_opened',
    'share_link_password_failed',
    'partner_added',
    'partner_revoked',
    'person_link_accepted',
    'person_link_removed',
)

USER_STATES: Final = ('pending', 'active', 'disabled', 'deleting', 'deleted')
