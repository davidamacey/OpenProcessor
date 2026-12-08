"""The fifteen tables of revision 0038 (chapter 15 INTERFACE section 4), each listed after the tables it references.

Written in the form of ``schema_0010.ddl`` so every constraint gets the naming convention's name. Closed lists and
bounds are read from ``src/db/models/sharing.py`` and ``src/schemas/curation/sharing.py``, so a check and its model
cannot differ. Eleven tables have ``project_id`` and the forced policy of ``schema_0010``; the four user tables
have the own-row policies of ``security.py``. A reference to ``users`` carries no index: a person is never deleted.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.models.sharing import (
    ACTIVITY_ROWS,
    HASH_BYTES,
    LINK_TARGETS,
    OUTBOX_KINDS,
    PERSON_LINK_STATES,
    PREFERENCE_KINDS,
    SESSION_STATES,
    SHARE_DETAILS,
    SHARE_ROLES,
)
from src.schemas.curation.sharing import (
    LINK_UPLOAD_BYTES_MAX,
    LINK_UPLOAD_FILES_MAX,
    MAX_COMMENT,
    MAX_GROUP_NAME,
    MAX_GUEST_NAME,
    MAX_TITLE,
    SLUG_PATTERN,
)


_WIRE_ID = 'uuid NOT NULL DEFAULT uuidv7()'
_NOW = 'timestamptz NOT NULL DEFAULT now()'
_SHARE = 'share_key bigint NOT NULL -> album_shares(share_key) CASCADE'
_LINK = 'link_key bigint NOT NULL -> share_links(link_key) CASCADE'
_PHOTO = 'photo_key bigint NOT NULL -> photos(photo_key) CASCADE'
_PERSON = 'person_entity_key bigint NOT NULL -> entities(entity_key) CASCADE'
_DETAILS = ck('details', closed_set('details', SHARE_DETAILS))


def _user(column: str, action: str = 'CASCADE', *, null: bool = False) -> str:
    nullable = 'NULL' if null else 'NOT NULL'
    return f'{column} bigint {nullable} -> users(user_key) {action}'


USER_GROUPS = Table(
    'user_groups',
    (
        f'group_key bigint {IDENTITY}',
        f'group_id {_WIRE_ID}',
        _user('owner_user_key'),
        'name text NOT NULL',
        f'created_at {_NOW}',
    ),
    (
        pk('group_key'),
        uq('uq_user_groups_group_id', 'group_id'),
        ck('name_len', f'char_length(name) BETWEEN 1 AND {MAX_GROUP_NAME}'),
    ),
)

USER_GROUP_MEMBERS = Table(
    'user_group_members',
    (
        'group_key bigint NOT NULL -> user_groups(group_key) CASCADE',
        _user('user_key'),
    ),
    (pk('group_key', 'user_key'),),
)

ALBUM_SHARES = Table(
    'album_shares',
    (
        f'share_key bigint {IDENTITY}',
        PROJECT,
        f'share_id {_WIRE_ID}',
        'album_entity_key bigint NOT NULL -> entities(entity_key) CASCADE',
        'details text NOT NULL',
        'allow_download boolean NOT NULL DEFAULT true',
        'comments_enabled boolean NOT NULL DEFAULT true',
        _user('created_by_user_key', 'SET NULL', null=True),
        f'created_at {_NOW}',
    ),
    (
        pk('share_key'),
        uq('uq_album_shares_share_id', 'share_id'),
        uq('uq_album_shares_album', 'project_id', 'album_entity_key'),
        _DETAILS,
    ),
)

SHARE_GRANTS = Table(
    'share_grants',
    (
        f'grant_key bigint {IDENTITY}',
        PROJECT,
        f'grant_id {_WIRE_ID}',
        _SHARE,
        _user('grantee_user_key', null=True),
        'grantee_group_key bigint NULL -> user_groups(group_key) CASCADE',
        'role text NOT NULL',
        _user('created_by_user_key', 'SET NULL', null=True),
        f'created_at {_NOW}',
    ),
    (
        pk('grant_key'),
        uq('uq_share_grants_grant_id', 'grant_id'),
        uq('uq_share_grants_user', 'share_key', 'grantee_user_key'),
        uq('uq_share_grants_group', 'share_key', 'grantee_group_key'),
        ck('one_grantee', '(grantee_user_key IS NULL) <> (grantee_group_key IS NULL)'),
        ck('role', closed_set('role', SHARE_ROLES)),
    ),
)

SHARE_GRANT_EXITS = Table(
    'share_grant_exits',
    (_SHARE, _user('user_key'), PROJECT, f'created_at {_NOW}'),
    (pk('share_key', 'user_key'),),
)

SHARE_LINKS = Table(
    'share_links',
    (
        f'link_key bigint {IDENTITY}',
        PROJECT,
        f'link_id {_WIRE_ID}',
        'share_key bigint NULL -> album_shares(share_key) CASCADE',
        'target text NOT NULL',
        'key_hash bytea NULL',
        'slug text NULL',
        'title text NULL',
        'password_hash text NULL',
        'password_changed_at timestamptz NULL',
        'expires_at timestamptz NOT NULL',
        'details text NOT NULL',
        'allow_download boolean NOT NULL',
        'allow_upload boolean NOT NULL DEFAULT false',
        'upload_max_files integer NOT NULL DEFAULT 0',
        'upload_max_bytes bigint NOT NULL DEFAULT 0',
        'uploaded_files integer NOT NULL DEFAULT 0',
        'uploaded_bytes bigint NOT NULL DEFAULT 0',
        'revoked_at timestamptz NULL',
        _user('created_by_user_key', 'SET NULL', null=True),
        f'created_at {_NOW}',
        'last_opened_at timestamptz NULL',
    ),
    (
        pk('link_key'),
        uq('uq_share_links_link_id', 'link_id'),
        uq('uq_share_links_key', 'key_hash'),
        uq('uq_share_links_slug', 'slug'),
        ck('target', closed_set('target', LINK_TARGETS)),
        ck('album_has_share', "(target = 'album') = (share_key IS NOT NULL)"),
        ck('upload_album_only', "NOT allow_upload OR target = 'album'"),
        ck('key_or_slug', '(key_hash IS NULL) <> (slug IS NULL)'),
        ck('slug_has_password', 'slug IS NULL OR password_hash IS NOT NULL'),
        ck('slug_pattern', f"slug IS NULL OR slug ~ '{SLUG_PATTERN}'"),
        _DETAILS,
        ck('key_hash_len', f'key_hash IS NULL OR octet_length(key_hash) = {HASH_BYTES}'),
        ck('title_len', f'title IS NULL OR char_length(title) <= {MAX_TITLE}'),
        ck(
            'upload_limits',
            f'upload_max_files BETWEEN 0 AND {LINK_UPLOAD_FILES_MAX} '
            f'AND upload_max_bytes BETWEEN 0 AND {LINK_UPLOAD_BYTES_MAX} '
            'AND uploaded_files >= 0 AND uploaded_bytes >= 0',
        ),
    ),
)

SHARE_LINK_PHOTOS = Table(
    'share_link_photos',
    (_LINK, _PHOTO, PROJECT, 'position integer NOT NULL'),
    (pk('link_key', 'photo_key'), ck('position', 'position >= 0')),
)

SHARE_LINK_SESSIONS = Table(
    'share_link_sessions',
    (
        f'session_key bigint {IDENTITY}',
        PROJECT,
        _LINK,
        'token_hash bytea NOT NULL',
        'state text NOT NULL',
        'guest_name text NULL',
        f'created_at {_NOW}',
        'expires_at timestamptz NOT NULL',
    ),
    (
        pk('session_key'),
        uq('uq_share_link_sessions_token', 'token_hash'),
        ck('state', closed_set('state', SESSION_STATES)),
        ck('token_hash_len', f'octet_length(token_hash) = {HASH_BYTES}'),
        ck('guest_name_len', f'guest_name IS NULL OR char_length(guest_name) <= {MAX_GUEST_NAME}'),
    ),
)

SHARE_ACTIVITY = Table(
    'share_activity',
    (
        f'activity_key bigint {IDENTITY}',
        PROJECT,
        f'activity_id {_WIRE_ID}',
        _SHARE,
        'photo_key bigint NULL -> photos(photo_key) CASCADE',
        'kind text NOT NULL',
        _user('author_user_key', 'SET NULL', null=True),
        'body text NULL',
        f'created_at {_NOW}',
    ),
    (
        pk('activity_key'),
        uq('uq_share_activity_activity_id', 'activity_id'),
        ck('kind', closed_set('kind', ACTIVITY_ROWS)),
        ck(
            'body',
            f"(kind = 'comment' AND body IS NOT NULL AND char_length(body) BETWEEN 1 AND {MAX_COMMENT}) "
            "OR (kind = 'like' AND body IS NULL)",
        ),
    ),
)

SHARE_CONTRIBUTIONS = Table(
    'share_contributions',
    (
        _SHARE,
        _PHOTO,
        PROJECT,
        _user('contributor_user_key', 'SET NULL', null=True),
        'link_key bigint NULL -> share_links(link_key) SET NULL',
        'guest_name text NULL',
        f'created_at {_NOW}',
    ),
    (
        pk('share_key', 'photo_key'),
        ck('guest_name_len', f'guest_name IS NULL OR char_length(guest_name) <= {MAX_GUEST_NAME}'),
    ),
)

PARTNER_SHARES = Table(
    'partner_shares',
    (
        f'partner_key bigint {IDENTITY}',
        PROJECT,
        f'partner_id {_WIRE_ID}',
        _user('owner_user_key'),
        _user('partner_user_key'),
        'details text NOT NULL',
        'allow_download boolean NOT NULL',
        f'created_at {_NOW}',
    ),
    (
        pk('partner_key'),
        uq('uq_partner_shares_library', 'project_id', 'partner_user_key'),
        uq('uq_partner_shares_partner_id', 'partner_id'),
        ck('two_people', 'owner_user_key <> partner_user_key'),
        _DETAILS,
    ),
)

PERSON_LINKS = Table(
    'person_links',
    (
        f'link_key bigint {IDENTITY}',
        f'link_id {_WIRE_ID}',
        PROJECT,
        _PERSON,
        'other_project_id uuid NOT NULL',
        'other_person_entity_id uuid NOT NULL',
        'state text NOT NULL',
        f'created_at {_NOW}',
        'decided_at timestamptz NULL',
    ),
    (
        pk('link_key'),
        uq('uq_person_links_link_id', 'link_id'),
        ck('state', closed_set('state', PERSON_LINK_STATES)),
    ),
)

PERSON_SHARE_OPTOUTS = Table(
    'person_share_optouts',
    (PROJECT, _PERSON),
    (pk('project_id', 'person_entity_key'),),
)

NOTIFICATION_OUTBOX = Table(
    'notification_outbox',
    (
        f'outbox_key bigint {IDENTITY}',
        _user('user_key'),
        'kind text NOT NULL',
        "payload jsonb NOT NULL DEFAULT '{}'",
        'dedupe_key text NOT NULL',
        f'created_at {_NOW}',
        f'send_after {_NOW}',
        'sent_at timestamptz NULL',
        'attempts integer NOT NULL DEFAULT 0',
        'last_error_code text NULL',
    ),
    (
        pk('outbox_key'),
        uq('uq_notification_outbox_dedupe', 'dedupe_key'),
        ck('kind', closed_set('kind', OUTBOX_KINDS)),
        ck('attempts', 'attempts >= 0'),
    ),
)

NOTIFICATION_PREFS = Table(
    'notification_prefs',
    (
        _user('user_key'),
        'kind text NOT NULL',
        'email boolean NOT NULL DEFAULT true',
        'unsubscribe_hash bytea NOT NULL',
    ),
    (
        pk('user_key', 'kind'),
        uq('uq_notification_prefs_unsubscribe', 'unsubscribe_hash'),
        ck('kind', closed_set('kind', PREFERENCE_KINDS)),
        ck('unsubscribe_hash_len', f'octet_length(unsubscribe_hash) = {HASH_BYTES}'),
    ),
)

TABLES: tuple[Table, ...] = (
    USER_GROUPS,
    USER_GROUP_MEMBERS,
    ALBUM_SHARES,
    SHARE_GRANTS,
    SHARE_GRANT_EXITS,
    SHARE_LINKS,
    SHARE_LINK_PHOTOS,
    SHARE_LINK_SESSIONS,
    SHARE_ACTIVITY,
    SHARE_CONTRIBUTIONS,
    PARTNER_SHARES,
    PERSON_LINKS,
    PERSON_SHARE_OPTOUTS,
    NOTIFICATION_OUTBOX,
    NOTIFICATION_PREFS,
)

USER_POLICY_TABLES: tuple[str, ...] = (
    'user_groups',
    'user_group_members',
    'notification_outbox',
    'notification_prefs',
)
"""The tables with no ``project_id``: ``security.py`` gives them their own policies."""

# foreign keys that no key of ``indexes.py`` leads with (15a section 1, "Indexes"): the cascade of a deleted
# project, album, person or photo must not scan the child table. Written out: a reviewer sees each one.
FOREIGN_KEY_INDEXES: tuple[str, ...] = (
    'CREATE INDEX ix_album_shares_album_entity_key ON album_shares (album_entity_key)',
    'CREATE INDEX ix_share_grants_project_id ON share_grants (project_id)',
    'CREATE INDEX ix_share_grant_exits_project_id ON share_grant_exits (project_id)',
    'CREATE INDEX ix_share_link_photos_photo_key ON share_link_photos (photo_key)',
    'CREATE INDEX ix_share_link_photos_project_id ON share_link_photos (project_id)',
    'CREATE INDEX ix_share_link_sessions_link_key ON share_link_sessions (link_key)',
    'CREATE INDEX ix_share_link_sessions_project_id ON share_link_sessions (project_id)',
    'CREATE INDEX ix_share_activity_project_id ON share_activity (project_id)',
    'CREATE INDEX ix_share_contributions_photo_key ON share_contributions (photo_key)',
    'CREATE INDEX ix_share_contributions_project_id ON share_contributions (project_id)',
    'CREATE INDEX ix_person_links_person_entity_key ON person_links (person_entity_key)',
    'CREATE INDEX ix_person_share_optouts_person_entity_key ON person_share_optouts (person_entity_key)',
)
