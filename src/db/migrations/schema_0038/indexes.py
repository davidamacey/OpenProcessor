"""The indexes of revision 0038, each with the statement of chapter 15 INTERFACE section 4 that needs it.

Every table is new and empty, so each index is built in the revision's transaction (PostgreSQL 18 CREATE INDEX:
only an index on a table that already holds rows needs ``CONCURRENTLY``; the pattern of ``schema_0031/indexes.py``
and ``schema_0036/indexes.py``). The unique keys that are plain columns are constraints in ``tables.py``; the
ones over an expression or with a predicate are here. The foreign-key helper indexes are ``tables.py``'s.
"""

from __future__ import annotations


INDEXES: tuple[str, ...] = (
    # S19 (lane L-UG): one name per person's groups, whatever its case; the owner's list leads with the owner
    'CREATE UNIQUE INDEX uq_user_groups_name ON user_groups (owner_user_key, lower(name))',
    'CREATE INDEX ix_user_groups_owner ON user_groups (owner_user_key)',
    # S3 (lanes L-SG, L-AL), S19 (lane L-UG): the groups a person is in, then their grants
    'CREATE INDEX ix_user_group_members_user ON user_group_members (user_key)',
    (
        'CREATE INDEX ix_share_grants_user ON share_grants (grantee_user_key) '
        'WHERE grantee_user_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_share_grants_group ON share_grants (grantee_group_key) '
        'WHERE grantee_group_key IS NOT NULL'
    ),
    # S4 (lane L-AL), S21 (lane B15): the grants of one share
    'CREATE INDEX ix_share_grants_share ON share_grants (share_key)',
    # S11 (lane L-SL): a library's links, newest first
    'CREATE INDEX ix_share_links_recent ON share_links (project_id, link_key DESC)',
    # S12 (lane L-SL): the links of an album share
    'CREATE INDEX ix_share_links_share ON share_links (share_key) WHERE share_key IS NOT NULL',
    # S7 (lane L-SV): a page of a link's photos by position
    'CREATE INDEX ix_share_link_photos_position ON share_link_photos (link_key, position)',
    # S13 (lane L-SL sweep): expired sessions
    'CREATE INDEX ix_share_link_sessions_expires ON share_link_sessions (expires_at)',
    # one like per (share, photo, author); an album-level like has no photo (coalesce)
    (
        'CREATE UNIQUE INDEX uq_share_activity_like ON share_activity '
        "(share_key, coalesce(photo_key, 0), author_user_key) WHERE kind = 'like'"
    ),
    # S15 (lane L-AC): a share's activity, newest first; a photo's activity
    'CREATE INDEX ix_share_activity_share ON share_activity (share_key, activity_key DESC)',
    'CREATE INDEX ix_share_activity_photo ON share_activity (photo_key) WHERE photo_key IS NOT NULL',
    # S16 (lane L-GU): the photos one link's guests added
    (
        'CREATE INDEX ix_share_contributions_link ON share_contributions (link_key) '
        'WHERE link_key IS NOT NULL'
    ),
    # S14 (lane L-PA): the shares made with a person
    'CREATE INDEX ix_partner_shares_partner ON partner_shares (partner_user_key)',
    # S17 (lane L-SP): a person's links; the rows naming a person of another library
    'CREATE INDEX ix_person_links_person ON person_links (project_id, person_entity_key)',
    (
        'CREATE INDEX ix_person_links_other ON person_links '
        '(other_project_id, other_person_entity_id)'
    ),
    # S18 (lane L-EM): pending outbox rows due now
    (
        'CREATE INDEX ix_notification_outbox_due ON notification_outbox (send_after) '
        'WHERE sent_at IS NULL'
    ),
    # S19 (lane L-UG): the people search, ``lower(display_name) LIKE 'x%'`` over active people. PostgreSQL 18, "Operator
    # Classes and Operator Families": a prefix LIKE on a non-C collation can only use ``text_pattern_ops``.
    (
        'CREATE INDEX ix_users_active_name ON users (lower(display_name) text_pattern_ops) '
        "WHERE state = 'active'"
    ),
    # the cleanup of a person who left (``share_forget``, the ``users_share_forget`` trigger): most rows name nobody
    (
        'CREATE INDEX ix_share_contributions_contributor ON share_contributions (contributor_user_key) '
        'WHERE contributor_user_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_album_shares_created_by ON album_shares (created_by_user_key) '
        'WHERE created_by_user_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_share_grants_created_by ON share_grants (created_by_user_key) '
        'WHERE created_by_user_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_share_links_created_by ON share_links (created_by_user_key) '
        'WHERE created_by_user_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_share_activity_author ON share_activity (author_user_key) '
        'WHERE author_user_key IS NOT NULL'
    ),
)

DROP_USERS_INDEX = 'DROP INDEX ix_users_active_name'
"""The one index of this revision on an existing table; the others go with their tables."""
