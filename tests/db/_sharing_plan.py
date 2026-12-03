"""The objects of revision 0038_sharing (chapter 15, lane B15), written out by hand.

Written from the revision's design (``tests/storage/test_sharing_schema_offline.py`` holds the columns, keys and
indexes the interface names), not read from the models, so a model and a migration that drift together still
fail. ``test_schema_matches_plan.py`` merges these sets into the whole-schema comparisons and compares the
migrated database; ``tests/db/test_sharing_schema.py`` proves the checks, cascades and policies on rows.
"""

from __future__ import annotations


TABLES = {
    'user_groups', 'user_group_members', 'album_shares', 'share_grants', 'share_grant_exits',
    'share_links', 'share_link_photos', 'share_link_sessions', 'share_activity',
    'share_contributions', 'partner_shares', 'person_links', 'person_share_optouts',
    'notification_outbox', 'notification_prefs',
}  # fmt: skip

# the tables of a library carry the project policy; the four tables of a person have their own policies
USER_TABLES = {'user_groups', 'user_group_members', 'notification_outbox', 'notification_prefs'}
UNPROTECTED: set[str] = set()

UNIQUE_CONSTRAINTS = {
    'uq_user_groups_group_id', 'uq_album_shares_share_id', 'uq_album_shares_album',
    'uq_share_grants_grant_id', 'uq_share_grants_user', 'uq_share_grants_group',
    'uq_share_links_link_id', 'uq_share_links_key', 'uq_share_links_slug',
    'uq_share_link_sessions_token', 'uq_share_activity_activity_id', 'uq_partner_shares_library',
    'uq_partner_shares_partner_id', 'uq_notification_outbox_dedupe',
    'uq_notification_prefs_unsubscribe',
}  # fmt: skip

# indexes with a WHERE
PARTIAL_INDEXES = {
    'ix_share_grants_user', 'ix_share_grants_group', 'ix_share_links_share', 'uq_share_activity_like',
    'ix_share_activity_photo', 'ix_share_contributions_link', 'ix_notification_outbox_due',
}  # fmt: skip
PLAIN_INDEXES = {
    'uq_user_groups_name', 'ix_user_groups_owner', 'ix_user_group_members_user',
    'ix_share_grants_share', 'ix_share_links_recent', 'ix_share_link_photos_position',
    'ix_share_link_sessions_expires', 'ix_share_activity_share', 'ix_partner_shares_partner',
    'ix_person_links_person', 'ix_person_links_other',
}  # fmt: skip
NULLS_NOT_DISTINCT: set[str] = set()
NAMED_CHECKS: set[str] = set()

FUNCTIONS = {
    'op_library_owner_active', 'op_share_role', 'op_bind_scope', 'op_group_member_limit',
    'op_link_photo_limit', 'op_share_forget_user',
}  # fmt: skip
TRIGGERS = {
    ('user_group_members', 'user_group_members_limit'),
    ('share_link_photos', 'share_link_photos_limit'),
    ('users', 'users_share_forget'),
}  # fmt: skip

POLICIES = {(t, f'p_{t}_project') for t in TABLES - USER_TABLES} | {
    ('user_groups', 'p_user_groups_owner'),
    ('user_group_members', 'p_user_group_members_read'),
    ('user_group_members', 'p_user_group_members_insert'),
    ('user_group_members', 'p_user_group_members_delete'),
    ('notification_outbox', 'p_notification_outbox_read'),
    ('notification_outbox', 'p_notification_outbox_update'),
    ('notification_outbox', 'p_notification_outbox_delete'),
    ('notification_outbox', 'p_notification_outbox_insert'),
    ('notification_prefs', 'p_notification_prefs_user'),
}  # fmt: skip

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null. A person who
# leaves is a tombstone (no foreign-key action fires), so what a person created keeps its row with no author.
FOREIGN_KEYS = (
    {(t, 'project_id', 'projects', 'c') for t in TABLES - USER_TABLES - {'person_links'}}
    | {('person_links', 'project_id', 'projects', 'c')}
    | {
        ('user_groups', 'owner_user_key', 'users', 'c'),
        ('user_group_members', 'group_key', 'user_groups', 'c'),
        ('user_group_members', 'user_key', 'users', 'c'),
        ('album_shares', 'album_entity_key', 'entities', 'c'),
        ('album_shares', 'created_by_user_key', 'users', 'n'),
        ('share_grants', 'share_key', 'album_shares', 'c'),
        ('share_grants', 'grantee_user_key', 'users', 'c'),
        ('share_grants', 'grantee_group_key', 'user_groups', 'c'),
        ('share_grants', 'created_by_user_key', 'users', 'n'),
        ('share_grant_exits', 'share_key', 'album_shares', 'c'),
        ('share_grant_exits', 'user_key', 'users', 'c'),
        ('share_links', 'share_key', 'album_shares', 'c'),
        ('share_links', 'created_by_user_key', 'users', 'n'),
        ('share_link_photos', 'link_key', 'share_links', 'c'),
        ('share_link_photos', 'photo_key', 'photos', 'c'),
        ('share_link_sessions', 'link_key', 'share_links', 'c'),
        ('share_activity', 'share_key', 'album_shares', 'c'),
        ('share_activity', 'photo_key', 'photos', 'c'),
        ('share_activity', 'author_user_key', 'users', 'n'),
        ('share_contributions', 'share_key', 'album_shares', 'c'),
        ('share_contributions', 'photo_key', 'photos', 'c'),
        ('share_contributions', 'contributor_user_key', 'users', 'n'),
        ('share_contributions', 'link_key', 'share_links', 'n'),
        ('partner_shares', 'owner_user_key', 'users', 'c'),
        ('partner_shares', 'partner_user_key', 'users', 'c'),
        ('person_links', 'person_entity_key', 'entities', 'c'),
        ('person_share_optouts', 'person_entity_key', 'entities', 'c'),
        ('notification_outbox', 'user_key', 'users', 'c'),
        ('notification_prefs', 'user_key', 'users', 'c'),
    }
)
