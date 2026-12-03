"""The objects of revision 0038_sharing (chapter 15, lane B15), written by hand from INTERFACE section 4.

Written out from the interface file, not read from the models or the migration, so a model and a
migration that drift together still fail. ``test_schema_matches_plan.py`` and
``test_storage_schema_matches_plan.py`` merge these sets into the whole-schema comparisons and compare the
migrated database. Where the revision adds something the interface does not name (three limit and cleanup
triggers, a library-owner helper, bounds on lengths and counts), it is listed apart and says so.
"""

from __future__ import annotations


# eleven library tables (project_id, forced row security) and four user tables (no library)
LIBRARY_TABLES = {
    'album_shares', 'share_grants', 'share_grant_exits', 'share_links', 'share_link_photos',
    'share_link_sessions', 'share_activity', 'share_contributions', 'partner_shares', 'person_links',
    'person_share_optouts',
}  # fmt: skip
USER_TABLES = {'user_groups', 'user_group_members', 'notification_outbox', 'notification_prefs'}
TABLES = LIBRARY_TABLES | USER_TABLES

# every table is protected: the library tables by the project policy, the user tables by their own
UNPROTECTED: set[str] = set()

# the unique keys that are plain columns are constraints; one per (share, user) and per (share, group)
UNIQUE_CONSTRAINTS = {
    'uq_user_groups_group_id', 'uq_album_shares_share_id', 'uq_album_shares_album',
    'uq_share_grants_grant_id', 'uq_share_grants_user', 'uq_share_grants_group',
    'uq_share_links_link_id', 'uq_share_links_key', 'uq_share_links_slug',
    'uq_share_link_sessions_token', 'uq_share_activity_activity_id',
    'uq_partner_shares_library', 'uq_partner_shares_partner_id', 'uq_person_links_link_id',
    'uq_notification_outbox_dedupe', 'uq_notification_prefs_unsubscribe',
}  # fmt: skip
NULLS_NOT_DISTINCT: set[str] = set()

# indexes with a WHERE, each named for the statement (S3 to S18) it serves
PARTIAL_INDEXES = {
    'ix_share_grants_user', 'ix_share_grants_group',  # S3
    'ix_share_links_share',  # S12
    'ix_share_activity_photo',  # S15
    'ix_share_contributions_link',  # S16
    'ix_notification_outbox_due',  # S18
    # one like per (share, photo, author); an album-level like has no photo (the interface's "one like per ...")
    'uq_share_activity_like',
    # S19: the people search over the active rows of ``users`` (text_pattern_ops on the lower-cased name), and the
    # forget-a-person cleanup, where most rows name nobody
    'ix_users_active_name', 'ix_share_contributions_contributor', 'ix_album_shares_created_by',
    'ix_share_grants_created_by', 'ix_share_links_created_by', 'ix_share_activity_author',
}  # fmt: skip
PLAIN_INDEXES = {
    'uq_user_groups_name', 'ix_user_groups_owner',  # S19, a name is unique per owner whatever its case
    'ix_user_group_members_user',  # S3, S19, S21
    'ix_share_grants_share',  # S4, S21
    'ix_share_links_recent',  # S11
    'ix_share_link_photos_position',  # S7
    'ix_share_link_sessions_expires',  # S13
    'ix_share_activity_share',  # S15
    'ix_partner_shares_partner',  # S14
    'ix_person_links_person', 'ix_person_links_other',  # S17
    # foreign keys no key leads with: the cascade of a deleted project, album, person or photo
    'ix_album_shares_album_entity_key', 'ix_share_grants_project_id', 'ix_share_grant_exits_project_id',
    'ix_share_link_photos_photo_key', 'ix_share_link_photos_project_id',
    'ix_share_link_sessions_link_key', 'ix_share_link_sessions_project_id',
    'ix_share_activity_project_id', 'ix_share_contributions_photo_key',
    'ix_share_contributions_project_id', 'ix_person_links_person_entity_key',
    'ix_person_share_optouts_person_entity_key',
}  # fmt: skip

# the closed lists, bounds and shape rules the interface names (a check refuses its bad value)
NAMED_CHECKS = {
    'ck_user_groups_name_len', 'ck_album_shares_details', 'ck_share_grants_one_grantee',
    'ck_share_grants_role', 'ck_share_links_target', 'ck_share_links_album_has_share',
    'ck_share_links_upload_album_only', 'ck_share_links_key_or_slug', 'ck_share_links_slug_has_password',
    'ck_share_links_slug_pattern', 'ck_share_links_details', 'ck_share_link_sessions_state',
    'ck_share_activity_kind', 'ck_share_activity_body', 'ck_partner_shares_two_people',
    'ck_partner_shares_details', 'ck_person_links_state', 'ck_notification_outbox_kind',
    # bounds the revision adds beyond the interface's words (hash widths, name lengths, counts)
    'ck_share_links_key_hash_len', 'ck_share_links_title_len', 'ck_share_links_upload_limits',
    'ck_share_link_photos_position', 'ck_share_link_sessions_token_hash_len',
    'ck_share_link_sessions_guest_name_len', 'ck_share_contributions_guest_name_len',
    'ck_notification_outbox_attempts', 'ck_notification_prefs_kind',
    'ck_notification_prefs_unsubscribe_hash_len',
}  # fmt: skip

# op_bind_scope is replaced in place (its name is chapter 13's); op_share_role is the one role rule (B14)
FUNCTIONS = {
    'op_share_role',
    # not in the interface: the owner-active test the share branches share, the two limits a CHECK cannot
    # count (200 members, 2,000 link photos) and the cleanup that hangs on a tombstoned user (RN15 decision 2)
    'op_library_owner_active', 'op_group_member_limit', 'op_link_photo_limit', 'op_share_forget_user',
    # S19: the definer function that reads ``ix_users_active_name`` past the leaky LIKE under the users policy
    'op_people_by_name',
}  # fmt: skip
TRIGGERS = {
    ('user_group_members', 'user_group_members_limit'),
    ('share_link_photos', 'share_link_photos_limit'),
    ('users', 'users_share_forget'),
}

POLICIES = {(t, f'p_{t}_project') for t in LIBRARY_TABLES} | {
    ('user_groups', 'p_user_groups_owner'),
    ('user_group_members', 'p_user_group_members_read'),
    ('user_group_members', 'p_user_group_members_insert'),
    ('user_group_members', 'p_user_group_members_delete'),
    # SELECT, UPDATE, DELETE own or system; INSERT any bound scope (an event mails another person)
    ('notification_outbox', 'p_notification_outbox_read'),
    ('notification_outbox', 'p_notification_outbox_update'),
    ('notification_outbox', 'p_notification_outbox_delete'),
    ('notification_outbox', 'p_notification_outbox_insert'),
    ('notification_prefs', 'p_notification_prefs_user'),
}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null.
# A user is a tombstone (C13-1), so no key to users fires its action in practice.
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in LIBRARY_TABLES} | {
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
}  # fmt: skip
