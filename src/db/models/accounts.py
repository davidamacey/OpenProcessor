"""The tables of accounts (chapter 13): people, sessions, keys, passkeys, sign-in flows, membership, audit.

Created by ``0036_accounts``. Inside, a person is the integer ``user_key``; the wire id is the unique
``id`` (``uuidv7()``). A person is never deleted: ``state = 'deleted'`` is a tombstone with its credentials
cleared, so no foreign key needs an ``ON DELETE`` action. Row security (``schema_0036/security.py``): a person
sees only their own rows; the admin and credential services read the others as the system actor. The closed
lists are the ones of ``src/domain/access.py``, read here and by the migration.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    ForeignKey,
    Identity,
    Index,
    LargeBinary,
    PrimaryKeyConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, INET, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Text, Uuid

from src.db.base import Base
from src.db.models.storage_common import fk_index_on
from src.db.types import EMPTY_ARRAY, EMPTY_OBJECT, NOW, UUIDV7, check, in_list
from src.domain import access


API_KEY_KINDS = ('person', 'job', 'service')
FLOW_KINDS = (
    'setup',
    'passkey_register',
    'passkey_sign_in',
    'passkey_reauth',
    'oidc_sign_in',
    'oidc_reauth',
)
MEMBER_ROLES = ('owner',)
"""Chapter 15 widens this list (and the rights per role) in its own revision."""

RETURN_TO_PATTERN = r"^/[A-Za-z0-9._~!$&''()*+,;=:@%/?-]*$"
"""A relative path from a whitelist of characters (SQL form: the quote is doubled). ``/\\evil.test``,
``//evil.test`` and ``https://evil.test`` do not match it (the second is refused by ``RETURN_TO_NOT``)."""
RETURN_TO_NOT = r'^//'
SOURCE_ROOT_PATTERN = r'^[a-z0-9_-]{1,64}$'


def user_key_column() -> Mapped[int | None]:
    """An attribution column: the person ``op_bind_scope`` bound to the transaction (NULL under the system
    actor), filled by the database. A person is never deleted, so the key needs no ``ON DELETE`` action."""
    return mapped_column(
        BigInteger, ForeignKey('users.user_key'), server_default=text('op_scope_user()')
    )


def _bytes_hash_check(column: str) -> str:
    return f'length({column}) = 32'


def _scopes_check() -> str:
    quoted = ', '.join(f"'{s}'" for s in access.SCOPES)
    return f'scopes <@ ARRAY[{quoted}]::text[] AND cardinality(scopes) >= 1'


class User(Base):
    """One person. ``is_owner`` marks the install owner (one row); a ``deleted`` row is a tombstone."""

    __tablename__ = 'users'
    __table_args__ = (
        check('role', in_list('role', access.ROLES)),
        check('state', in_list('state', access.USER_STATES)),
        check('quota', 'quota_bytes >= 0'),
        check(
            'ui_preferences',
            "jsonb_typeof(ui_preferences) = 'object' AND pg_column_size(ui_preferences) <= 4096",
        ),
        check('owner_admin', "NOT is_owner OR (role = 'admin' AND state IN ('pending', 'active'))"),
        check('oidc_pair', '(oidc_issuer IS NULL) = (oidc_subject IS NULL)'),
        check(
            'deleted_clean',
            "state <> 'deleted' OR (email IS NULL AND password_hash IS NULL "
            'AND pin_hash IS NULL AND oidc_subject IS NULL)',
        ),
        Index(
            'uq_users_email',
            text('lower(email)'),
            unique=True,
            postgresql_where=text('email IS NOT NULL'),
        ),
        Index(
            'uq_users_oidc',
            'oidc_issuer',
            'oidc_subject',
            unique=True,
            postgresql_where=text('oidc_issuer IS NOT NULL'),
        ),
        Index('uq_users_owner', 'is_owner', unique=True, postgresql_where=text('is_owner')),
        # chapter 15 S19: the people search, ``lower(display_name) LIKE 'x%'`` over active people
        Index(
            'ix_users_active_name',
            text('lower(display_name) text_pattern_ops'),
            postgresql_where=text("state = 'active'"),
        ),
        # A10: the admin list of people, newest first, keyset
        Index('ix_users_created', text('created_at DESC'), text('user_key DESC')),
        # A10 with a state filter
        Index('ix_users_state_created', 'state', text('created_at DESC'), text('user_key DESC')),
        # A15: people due for deletion
        Index(
            'ix_users_delete_after',
            'delete_after',
            postgresql_where=text("state = 'deleting'"),
        ),
    )

    user_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, server_default=UUIDV7)
    email: Mapped[str | None]
    display_name: Mapped[str] = mapped_column(server_default='')
    role: Mapped[str]
    is_owner: Mapped[bool] = mapped_column(Boolean, server_default=text('false'))
    state: Mapped[str]
    password_hash: Mapped[str | None]
    password_changed_at: Mapped[dt.datetime | None]
    pin_hash: Mapped[str | None]
    oidc_issuer: Mapped[str | None]
    oidc_subject: Mapped[str | None]
    quota_bytes: Mapped[int | None] = mapped_column(BigInteger)
    require_passkey: Mapped[bool] = mapped_column(Boolean, server_default=text('false'))
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_sign_in_at: Mapped[dt.datetime | None]
    disabled_at: Mapped[dt.datetime | None]
    delete_after: Mapped[dt.datetime | None]
    deleted_at: Mapped[dt.datetime | None]
    created_by_user_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('users.user_key')
    )
    ui_preferences: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)
    """The person's interface preferences (``src/domain/ui_preferences.py``), one object, written by the person."""


class UserSession(Base):
    """A cookie session: the database holds the SHA-256 of the token, never the token (A1)."""

    __tablename__ = 'user_sessions'
    __table_args__ = (
        check('auth_method', in_list('auth_method', access.AUTH_METHODS)),
        check('token_len', _bytes_hash_check('token_sha256')),
        check('user_agent_len', 'octet_length(user_agent) <= 512'),
        check('revoked_reason', in_list('revoked_reason', access.SESSION_REVOKED_REASONS)),
        # A5: the person's live sessions, newest first, keyset
        Index(
            'ix_user_sessions_user_seen',
            'user_key',
            text('last_seen_at DESC'),
            text('session_key DESC'),
            postgresql_where=text('revoked_at IS NULL'),
        ),
        # A14: expired sessions to prune
        Index('ix_user_sessions_expires', 'expires_at'),
    )

    session_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, server_default=UUIDV7)
    user_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('users.user_key', ondelete='CASCADE')
    )
    token_sha256: Mapped[bytes] = mapped_column(LargeBinary, unique=True)
    auth_method: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_seen_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    idle_expires_at: Mapped[dt.datetime]
    expires_at: Mapped[dt.datetime]
    reauth_at: Mapped[dt.datetime | None]
    elevated_at: Mapped[dt.datetime | None]
    elevated_until: Mapped[dt.datetime | None]
    revoked_at: Mapped[dt.datetime | None]
    revoked_reason: Mapped[str | None]
    ip: Mapped[str | None] = mapped_column(INET)
    user_agent: Mapped[str] = mapped_column(server_default='')
    oidc_issuer: Mapped[str | None]


class ApiKey(Base):
    """A key a person made (``person``), a job's short-lived key (``job``) or a service's (``service``).
    The database holds the SHA-256 of the secret and the first eight characters (``prefix``)."""

    __tablename__ = 'api_keys'
    __table_args__ = (
        check('kind', in_list('kind', API_KEY_KINDS)),
        check('service_no_user', "(kind = 'service') = (user_key IS NULL)"),
        check('service_name', "(kind = 'service') = (service_name IS NOT NULL)"),
        check('job_id', "(kind = 'job') = (job_id IS NOT NULL)"),
        check('job_expires', "kind <> 'job' OR expires_at IS NOT NULL"),
        check('prefix_len', 'length(prefix) = 8'),
        check('scopes', _scopes_check()),
        check('secret_len', _bytes_hash_check('secret_sha256')),
        # A6: the person's keys, newest first, keyset
        Index(
            'ix_api_keys_user_created',
            'user_key',
            text('created_at DESC'),
            text('key_key DESC'),
            postgresql_where=text("kind = 'person' AND revoked_at IS NULL"),
        ),
        # ending every live key of a person, job keys included (0097)
        Index('ix_api_keys_user_live', 'user_key', postgresql_where=text('revoked_at IS NULL')),
        # A7: the live keys of a job
        Index(
            'ix_api_keys_job',
            'job_id',
            postgresql_where=text('job_id IS NOT NULL AND revoked_at IS NULL'),
        ),
        # A7b: minting a service key revokes that service's earlier live keys by name
        Index(
            'ix_api_keys_service_live',
            'service_name',
            postgresql_where=text("kind = 'service' AND revoked_at IS NULL"),
        ),
        # A14b: dead job keys to prune
        Index('ix_api_keys_job_expiry', 'expires_at', postgresql_where=text("kind = 'job'")),
    )

    key_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, server_default=UUIDV7)
    kind: Mapped[str]
    user_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('users.user_key', ondelete='CASCADE')
    )
    service_name: Mapped[str | None]
    job_id: Mapped[uuid.UUID | None]
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE')
    )
    name: Mapped[str]
    prefix: Mapped[str]
    secret_sha256: Mapped[bytes] = mapped_column(LargeBinary, unique=True)
    scopes: Mapped[list[str]] = mapped_column(ARRAY(Text()))
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_used_at: Mapped[dt.datetime | None]
    expires_at: Mapped[dt.datetime | None]
    revoked_at: Mapped[dt.datetime | None]


class Passkey(Base):
    """A WebAuthn credential. ``credential_id`` is unique across people (A8)."""

    __tablename__ = 'passkeys'
    __table_args__ = (
        check('sign_count', 'sign_count >= 0'),
        check('name_len', 'octet_length(name) BETWEEN 1 AND 100'),
        Index('ix_passkeys_user', 'user_key', 'created_at'),
    )

    passkey_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, server_default=UUIDV7)
    user_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('users.user_key', ondelete='CASCADE')
    )
    credential_id: Mapped[bytes] = mapped_column(LargeBinary, unique=True)
    public_key: Mapped[bytes] = mapped_column(LargeBinary)
    sign_count: Mapped[int] = mapped_column(BigInteger)
    transports: Mapped[list[str]] = mapped_column(ARRAY(Text()), server_default=EMPTY_ARRAY)
    aaguid: Mapped[uuid.UUID | None]
    backup_eligible: Mapped[bool]
    backed_up: Mapped[bool]
    name: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_used_at: Mapped[dt.datetime | None]


class AuthFlow(Base):
    """A short-lived sign-in step: a setup link, a passkey ceremony or a provider round trip. A provider
    flow is bound to the browser that started it (``browser_sha256``) and its state is stored as a hash."""

    __tablename__ = 'auth_flows'
    __table_args__ = (
        check('kind', in_list('kind', FLOW_KINDS)),
        check(
            'setup_link', "kind <> 'setup' OR (token_sha256 IS NOT NULL AND user_key IS NOT NULL)"
        ),
        check(
            'oidc_bound',
            "kind NOT LIKE 'oidc%' OR (token_sha256 IS NOT NULL AND browser_sha256 IS NOT NULL)",
        ),
        check(
            'return_to',
            f"return_to IS NULL OR (return_to ~ '{RETURN_TO_PATTERN}' AND return_to !~ '{RETURN_TO_NOT}')",
        ),
        # A14: expired flows to prune
        Index('ix_auth_flows_expires', 'expires_at'),
        # A9: a new setup link supersedes the person's earlier unused ones (chapter 13 finding F6)
        Index(
            'ix_auth_flows_setup_user',
            'user_key',
            postgresql_where=text("kind = 'setup' AND used_at IS NULL"),
        ),
    )

    flow_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, server_default=UUIDV7)
    kind: Mapped[str]
    token_sha256: Mapped[bytes | None] = mapped_column(LargeBinary, unique=True)
    user_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('users.user_key', ondelete='CASCADE')
    )
    session_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('user_sessions.session_key', ondelete='CASCADE')
    )
    challenge: Mapped[bytes | None] = mapped_column(LargeBinary)
    nonce: Mapped[str | None]
    code_verifier: Mapped[str | None]
    browser_sha256: Mapped[bytes | None] = mapped_column(LargeBinary)
    return_to: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    expires_at: Mapped[dt.datetime]
    used_at: Mapped[dt.datetime | None]


class ProjectMember(Base):
    """A person's right to a library or workspace. Only ``owner`` exists now; one owner per project."""

    __tablename__ = 'project_members'
    __table_args__ = (
        PrimaryKeyConstraint('project_id', 'user_key', name='pk_project_members'),
        check('role', in_list('role', MEMBER_ROLES)),
        Index(
            'uq_project_members_owner',
            'project_id',
            unique=True,
            postgresql_where=text("role = 'owner'"),
        ),
        # A4: the person's projects, newest first
        Index('ix_project_members_user', 'user_key', 'project_id'),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    user_key: Mapped[int] = mapped_column(BigInteger, ForeignKey('users.user_key'))
    role: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class UserSourceRoot(Base):
    """A source folder (by its configured name) a person may import from (A17)."""

    __tablename__ = 'user_source_roots'
    __table_args__ = (
        PrimaryKeyConstraint('user_key', 'root_name', name='pk_user_source_roots'),
        check('root_name', f"root_name ~ '{SOURCE_ROOT_PATTERN}'"),
    )

    user_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('users.user_key', ondelete='CASCADE')
    )
    root_name: Mapped[str]
    granted_by_user_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('users.user_key')
    )
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class AuditEvent(Base):
    """One security-relevant act. Append only (a trigger); pruned after 400 days through ``op_audit_prune``.
    ``project_id`` has no foreign key: a deleted project's events stay. ``detail`` holds codes, counts and
    public ids only."""

    __tablename__ = 'audit_events'
    __table_args__ = (
        check('kind', in_list('kind', access.AUDIT_KINDS)),
        check('outcome', in_list('outcome', access.AUDIT_OUTCOMES)),
        check('detail_len', 'octet_length(detail::text) <= 2048'),
        check('user_agent_len', 'octet_length(user_agent) <= 512'),
        # A12: the audit log, newest first, optionally by person or kind
        # the INCLUDE column is the one the read policy tests, so the index answers the policy alone (0096)
        Index(
            'ix_audit_events_at',
            text('at DESC'),
            text('event_key DESC'),
            postgresql_include=['subject_user_key'],
        ),
        Index(
            'ix_audit_events_subject',
            'subject_user_key',
            text('at DESC'),
            text('event_key DESC'),
        ),
        Index('ix_audit_events_kind', 'kind', text('at DESC'), text('event_key DESC')),
    )

    event_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, server_default=UUIDV7)
    at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    kind: Mapped[str]
    outcome: Mapped[str]
    actor_user_key: Mapped[int | None] = mapped_column(BigInteger, ForeignKey('users.user_key'))
    subject_user_key: Mapped[int | None] = mapped_column(BigInteger, ForeignKey('users.user_key'))
    session_id: Mapped[uuid.UUID | None] = mapped_column(Uuid())
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(Uuid())
    project_id: Mapped[uuid.UUID | None] = mapped_column(Uuid())
    ip: Mapped[str | None] = mapped_column(INET)
    user_agent: Mapped[str] = mapped_column(server_default='')
    detail: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)


# revision 0055: the foreign keys a delete of the referenced row (a job, a project, a partition) looks
# up, each by its own index instead of a scan of this table
fk_index_on(ApiKey.project_id, partial=True)
fk_index_on(AuthFlow.session_key, partial=True)
