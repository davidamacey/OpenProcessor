"""The tables of sharing (chapter 15): album shares and grants, links, visitor sessions, activity, partners, groups.

Created by ``0038_sharing`` (``share_upload_reservations`` by ``0115_share_upload_reservations``). Twelve library
tables carry ``project_id`` and the forced row-level-security policy of ``schema_0010``; four user tables (groups, their members, the outbox, the preferences) belong to a
person and carry the own-row policies of ``schema_0038/security.py``. Integer keys inside, a public UUIDv7
beside each (``share_id``, ``grant_id``, ``link_id``, ``activity_id``, ``partner_id``, ``group_id``).

A person is never deleted (chapter 13: a tombstone), so no foreign key to ``users`` ever fires its action and
none needs an index; the trigger on the tombstone (``schema_0038/triggers.py``) removes what a person who left
held. The statement ids (S1 to S21) are those of chapter 15 ``INTERFACE.md`` section 4.
"""

import datetime as dt
import uuid
from typing import Any, Final, get_args

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    Identity,
    Index,
    Integer,
    LargeBinary,
    PrimaryKeyConstraint,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import fk_index, project_column
from src.db.types import EMPTY_OBJECT, NOW, UUIDV7, check, in_list
from src.schemas.curation.sharing import (
    LINK_UPLOAD_BYTES_MAX,
    LINK_UPLOAD_FILES_MAX,
    MAX_COMMENT,
    MAX_GROUP_NAME,
    MAX_GUEST_NAME,
    MAX_TITLE,
    SLUG_PATTERN,
    LinkTarget,
    NotificationKind,
    PersonLinkState,
    ShareDetails,
    ShareRole,
)


SHARE_ROLES: Final[tuple[str, ...]] = get_args(ShareRole)
SHARE_DETAILS: Final[tuple[str, ...]] = get_args(ShareDetails)
LINK_TARGETS: Final[tuple[str, ...]] = get_args(LinkTarget)
PERSON_LINK_STATES: Final[tuple[str, ...]] = get_args(PersonLinkState)
PREFERENCE_KINDS: Final[tuple[str, ...]] = get_args(NotificationKind)
OUTBOX_KINDS: Final[tuple[str, ...]] = (*PREFERENCE_KINDS, 'account_link')
"""``account_link`` is a mail of chapter 13's setup or reset link: it is sent, never a preference."""
SESSION_STATES: Final = ('gate', 'open')
ACTIVITY_ROWS: Final = ('comment', 'like')
HASH_BYTES: Final = 32
"""A link key, a visitor token and an unsubscribe token are kept only as their SHA-256."""

_USER = 'users.user_key'


def _user(*, nullable: bool = False, delete: str | None = None) -> Mapped[Any]:
    return mapped_column(BigInteger, ForeignKey(_USER, ondelete=delete), nullable=nullable)


def _entity(delete: str = 'CASCADE') -> Mapped[int]:
    return mapped_column(BigInteger, ForeignKey('entities.entity_key', ondelete=delete))


def _photo(*, nullable: bool = False) -> Mapped[Any]:
    return mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), nullable=nullable
    )


class AlbumShare(Base):
    """One album shared with people: its settings. A person's right to it is a row of ``share_grants``.
    S4 reads it by ``uq_album_shares_share_id``, S5 by ``uq_album_shares_album``."""

    __tablename__ = 'album_shares'
    __table_args__ = (
        UniqueConstraint('share_id', name='uq_album_shares_share_id'),
        UniqueConstraint('project_id', 'album_entity_key', name='uq_album_shares_album'),
        check('details', in_list('details', SHARE_DETAILS)),
        fk_index('album_shares', 'album_entity_key'),
        # forgetting a person: the shares they made
        Index(
            'ix_album_shares_created_by',
            'created_by_user_key',
            postgresql_where=text('created_by_user_key IS NOT NULL'),
        ),
    )

    share_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    share_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    album_entity_key: Mapped[int] = _entity()
    details: Mapped[str]
    allow_download: Mapped[bool] = mapped_column(server_default=text('true'))
    comments_enabled: Mapped[bool] = mapped_column(server_default=text('true'))
    created_by_user_key: Mapped[int | None] = _user(nullable=True, delete='SET NULL')
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    include_plate_text: Mapped[bool] = mapped_column(server_default=text('false'))


class ShareGrant(Base):
    """A person's or a group's right to an album share. One grant per (share, person) and per (share, group)."""

    __tablename__ = 'share_grants'
    __table_args__ = (
        UniqueConstraint('grant_id', name='uq_share_grants_grant_id'),
        UniqueConstraint('share_key', 'grantee_user_key', name='uq_share_grants_user'),
        UniqueConstraint('share_key', 'grantee_group_key', name='uq_share_grants_group'),
        check('one_grantee', '(grantee_user_key IS NULL) <> (grantee_group_key IS NULL)'),
        check('role', in_list('role', SHARE_ROLES)),
        # S3 (lane L-SG, L-AL): a person's shares, direct and by group
        Index(
            'ix_share_grants_user',
            'grantee_user_key',
            postgresql_where=text('grantee_user_key IS NOT NULL'),
        ),
        Index(
            'ix_share_grants_group',
            'grantee_group_key',
            postgresql_where=text('grantee_group_key IS NOT NULL'),
        ),
        # S4 (lane L-AL): the grants of one share
        Index('ix_share_grants_share', 'share_key'),
        Index(
            'ix_share_grants_created_by',
            'created_by_user_key',
            postgresql_where=text('created_by_user_key IS NOT NULL'),
        ),
        fk_index('share_grants', 'project_id'),
    )

    grant_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    grant_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    share_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('album_shares.share_key', ondelete='CASCADE')
    )
    grantee_user_key: Mapped[int | None] = _user(nullable=True, delete='CASCADE')
    grantee_group_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('user_groups.group_key', ondelete='CASCADE')
    )
    role: Mapped[str]
    created_by_user_key: Mapped[int | None] = _user(nullable=True, delete='SET NULL')
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class ShareGrantExit(Base):
    """A member who left an album shared with a group: the group grant no longer reaches them."""

    __tablename__ = 'share_grant_exits'
    __table_args__ = (
        PrimaryKeyConstraint('share_key', 'user_key', name='pk_share_grant_exits'),
        fk_index('share_grant_exits', 'project_id'),
    )

    share_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('album_shares.share_key', ondelete='CASCADE')
    )
    user_key: Mapped[int] = _user(delete='CASCADE')
    project_id: Mapped[uuid.UUID] = project_column()
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class ShareLink(Base):
    """A link: an album's (``target = 'album'``) or a chosen set of photos' (``'photos'``). The key is kept as
    its SHA-256 (``key_hash``) or the link has a ``slug`` and a password. S1 reads it by ``uq_share_links_key``
    or ``uq_share_links_slug``, S11 and S12 list a library's and an album share's links."""

    __tablename__ = 'share_links'
    __table_args__ = (
        UniqueConstraint('link_id', name='uq_share_links_link_id'),
        UniqueConstraint('key_hash', name='uq_share_links_key'),
        UniqueConstraint('slug', name='uq_share_links_slug'),
        check('target', in_list('target', LINK_TARGETS)),
        check('album_has_share', "(target = 'album') = (share_key IS NOT NULL)"),
        check('upload_album_only', "NOT allow_upload OR target = 'album'"),
        check('key_or_slug', '(key_hash IS NULL) <> (slug IS NULL)'),
        check('slug_has_password', 'slug IS NULL OR password_hash IS NOT NULL'),
        check('slug_pattern', f"slug IS NULL OR slug ~ '{SLUG_PATTERN}'"),
        check('details', in_list('details', SHARE_DETAILS)),
        check('key_hash_len', f'key_hash IS NULL OR octet_length(key_hash) = {HASH_BYTES}'),
        check('title_len', f'title IS NULL OR char_length(title) <= {MAX_TITLE}'),
        check(
            'upload_limits',
            f'upload_max_files BETWEEN 0 AND {LINK_UPLOAD_FILES_MAX} '
            f'AND upload_max_bytes BETWEEN 0 AND {LINK_UPLOAD_BYTES_MAX} '
            'AND uploaded_files >= 0 AND uploaded_bytes >= 0',
        ),
        # S11 (lane L-SL): a library's links, newest first
        Index('ix_share_links_recent', 'project_id', text('link_key DESC')),
        # S12 (lane L-SL): the links of an album share
        Index('ix_share_links_share', 'share_key', postgresql_where=text('share_key IS NOT NULL')),
        Index(
            'ix_share_links_created_by',
            'created_by_user_key',
            postgresql_where=text('created_by_user_key IS NOT NULL'),
        ),
    )

    link_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    link_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    share_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('album_shares.share_key', ondelete='CASCADE')
    )
    target: Mapped[str]
    key_hash: Mapped[bytes | None] = mapped_column(LargeBinary)
    slug: Mapped[str | None]
    title: Mapped[str | None]
    password_hash: Mapped[str | None]
    password_changed_at: Mapped[dt.datetime | None]
    expires_at: Mapped[dt.datetime]
    details: Mapped[str]
    allow_download: Mapped[bool]
    allow_upload: Mapped[bool] = mapped_column(server_default=text('false'))
    upload_max_files: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    upload_max_bytes: Mapped[int] = mapped_column(BigInteger, server_default=text('0'))
    uploaded_files: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    uploaded_bytes: Mapped[int] = mapped_column(BigInteger, server_default=text('0'))
    revoked_at: Mapped[dt.datetime | None]
    created_by_user_key: Mapped[int | None] = _user(nullable=True, delete='SET NULL')
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_opened_at: Mapped[dt.datetime | None]
    include_plate_text: Mapped[bool] = mapped_column(server_default=text('false'))


class ShareUploadReservation(Base):
    """The files and bytes one upload in progress holds on a link while its photos are stored. A row counts only
    while it is young (``share_uploads.RESERVATION_MAX_S``), so a server that dies frees its places by itself;
    ``share_links.uploaded_files`` and ``uploaded_bytes`` hold finished uploads only."""

    __tablename__ = 'share_upload_reservations'
    __table_args__ = (
        check('files', 'files > 0'),
        check('bytes', 'bytes >= 0'),
        # the sum of a link's live rows; also the cascade of a deleted link
        Index('ix_share_upload_reservations_link', 'link_key', 'created_at'),
        # the sweep's stale rows, oldest first
        Index('ix_share_upload_reservations_created_at', 'created_at'),
        fk_index('share_upload_reservations', 'project_id'),
    )

    reservation_key: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    link_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('share_links.link_key', ondelete='CASCADE')
    )
    files: Mapped[int] = mapped_column(Integer)
    bytes: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class ShareLinkPhoto(Base):
    """A photo of a ``photos`` link, in its order (at most ``MAX_LINK_PHOTOS``: a trigger). S7 reads
    ``ix_share_link_photos_position``."""

    __tablename__ = 'share_link_photos'
    __table_args__ = (
        PrimaryKeyConstraint('link_key', 'photo_key', name='pk_share_link_photos'),
        check('position', 'position >= 0'),
        # S7 (lane L-SV): a page of a link's photos by position
        Index('ix_share_link_photos_position', 'link_key', 'position'),
        fk_index('share_link_photos', 'photo_key'),
        fk_index('share_link_photos', 'project_id'),
    )

    link_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('share_links.link_key', ondelete='CASCADE')
    )
    photo_key: Mapped[int] = _photo()
    project_id: Mapped[uuid.UUID] = project_column()
    position: Mapped[int] = mapped_column(Integer)


class ShareLinkSession(Base):
    """A visitor of a link: ``gate`` (the password is not yet accepted) or ``open``. S2 reads it by
    ``uq_share_link_sessions_token``, S13 deletes the expired ones."""

    __tablename__ = 'share_link_sessions'
    __table_args__ = (
        UniqueConstraint('token_hash', name='uq_share_link_sessions_token'),
        check('state', in_list('state', SESSION_STATES)),
        check('token_hash_len', f'octet_length(token_hash) = {HASH_BYTES}'),
        check(
            'guest_name_len', f'guest_name IS NULL OR char_length(guest_name) <= {MAX_GUEST_NAME}'
        ),
        # S13 (lane L-SL sweep): expired sessions
        Index('ix_share_link_sessions_expires', 'expires_at'),
        fk_index('share_link_sessions', 'link_key'),
        fk_index('share_link_sessions', 'project_id'),
    )

    session_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    link_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('share_links.link_key', ondelete='CASCADE')
    )
    token_hash: Mapped[bytes] = mapped_column(LargeBinary)
    state: Mapped[str]
    guest_name: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    expires_at: Mapped[dt.datetime]


class ShareActivity(Base):
    """A comment or a like on a shared album or one of its photos. A person who left is NULL (served as
    "a person who left"). S15 reads a share's and a photo's activity."""

    __tablename__ = 'share_activity'
    __table_args__ = (
        UniqueConstraint('activity_id', name='uq_share_activity_activity_id'),
        check('kind', in_list('kind', ACTIVITY_ROWS)),
        check(
            'body',
            f"(kind = 'comment' AND body IS NOT NULL AND char_length(body) BETWEEN 1 AND {MAX_COMMENT}) "
            "OR (kind = 'like' AND body IS NULL)",
        ),
        # one like per (share, photo, author); an album-level like has no photo
        Index(
            'uq_share_activity_like',
            'share_key',
            text('coalesce(photo_key, 0)'),
            'author_user_key',
            unique=True,
            postgresql_where=text("kind = 'like'"),
        ),
        # S15: a share's activity, newest first
        Index('ix_share_activity_share', 'share_key', text('activity_key DESC')),
        # S15: a photo's activity
        Index(
            'ix_share_activity_photo', 'photo_key', postgresql_where=text('photo_key IS NOT NULL')
        ),
        fk_index('share_activity', 'project_id'),
        Index(
            'ix_share_activity_author',
            'author_user_key',
            postgresql_where=text('author_user_key IS NOT NULL'),
        ),
    )

    activity_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    activity_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    share_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('album_shares.share_key', ondelete='CASCADE')
    )
    photo_key: Mapped[int | None] = _photo(nullable=True)
    kind: Mapped[str]
    author_user_key: Mapped[int | None] = _user(nullable=True, delete='SET NULL')
    body: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class ShareContribution(Base):
    """Who added a photo to a shared album: a person or a link's guest. S16 reads one link's."""

    __tablename__ = 'share_contributions'
    __table_args__ = (
        PrimaryKeyConstraint('share_key', 'photo_key', name='pk_share_contributions'),
        check(
            'guest_name_len', f'guest_name IS NULL OR char_length(guest_name) <= {MAX_GUEST_NAME}'
        ),
        # S16 (lane L-GU): the photos one link's guests added
        Index(
            'ix_share_contributions_link', 'link_key', postgresql_where=text('link_key IS NOT NULL')
        ),
        fk_index('share_contributions', 'photo_key'),
        fk_index('share_contributions', 'project_id'),
        Index(
            'ix_share_contributions_contributor',
            'contributor_user_key',
            postgresql_where=text('contributor_user_key IS NOT NULL'),
        ),
    )

    share_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('album_shares.share_key', ondelete='CASCADE')
    )
    photo_key: Mapped[int] = _photo()
    project_id: Mapped[uuid.UUID] = project_column()
    contributor_user_key: Mapped[int | None] = _user(nullable=True, delete='SET NULL')
    link_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('share_links.link_key', ondelete='SET NULL')
    )
    guest_name: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class PartnerShare(Base):
    """A library shared whole with one person (a partner): one per (library, partner). S14 reads a partner's
    shares and a library's partners."""

    __tablename__ = 'partner_shares'
    __table_args__ = (
        UniqueConstraint('project_id', 'partner_user_key', name='uq_partner_shares_library'),
        UniqueConstraint('partner_id', name='uq_partner_shares_partner_id'),
        check('two_people', 'owner_user_key <> partner_user_key'),
        check('details', in_list('details', SHARE_DETAILS)),
        Index('ix_partner_shares_partner', 'partner_user_key'),
    )

    partner_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    partner_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    owner_user_key: Mapped[int] = _user(delete='CASCADE')
    partner_user_key: Mapped[int] = _user(delete='CASCADE')
    details: Mapped[str]
    allow_download: Mapped[bool]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    include_plate_text: Mapped[bool] = mapped_column(server_default=text('false'))


class PersonLink(Base):
    """A recipient's link from their own person to a person of the owner's library. Only the recipient's
    library has a row. No score is stored or served. S17 reads a person's links and the rows naming a person
    of another library."""

    __tablename__ = 'person_links'
    __table_args__ = (
        UniqueConstraint('link_id', name='uq_person_links_link_id'),
        check('state', in_list('state', PERSON_LINK_STATES)),
        Index('ix_person_links_person', 'project_id', 'person_entity_key'),
        Index('ix_person_links_other', 'other_project_id', 'other_person_entity_id'),
        fk_index('person_links', 'person_entity_key'),
    )

    link_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    link_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = project_column()
    person_entity_key: Mapped[int] = _entity()
    other_project_id: Mapped[uuid.UUID]
    other_person_entity_id: Mapped[uuid.UUID]
    state: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    decided_at: Mapped[dt.datetime | None]


class PersonShareOptout(Base):
    """A person never proposed and never named in a share."""

    __tablename__ = 'person_share_optouts'
    __table_args__ = (
        PrimaryKeyConstraint('project_id', 'person_entity_key', name='pk_person_share_optouts'),
        fk_index('person_share_optouts', 'person_entity_key'),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    person_entity_key: Mapped[int] = _entity()


class UserGroup(Base):
    """A person's named group of people, for sharing with many at once. Not a library table: its policy is
    the own-row policy of the owner."""

    __tablename__ = 'user_groups'
    __table_args__ = (
        UniqueConstraint('group_id', name='uq_user_groups_group_id'),
        check('name_len', f'char_length(name) BETWEEN 1 AND {MAX_GROUP_NAME}'),
        Index('uq_user_groups_name', 'owner_user_key', text('lower(name)'), unique=True),
        # S19 (lane L-UG): a person's groups
        Index('ix_user_groups_owner', 'owner_user_key'),
    )

    group_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    group_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    owner_user_key: Mapped[int] = _user(delete='CASCADE')
    name: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class UserGroupMember(Base):
    """A person in a group (at most ``MAX_GROUP_MEMBERS``: a trigger). S3 and S19 read ``ix_user_group_members_user``."""

    __tablename__ = 'user_group_members'
    __table_args__ = (
        PrimaryKeyConstraint('group_key', 'user_key', name='pk_user_group_members'),
        Index('ix_user_group_members_user', 'user_key'),
    )

    group_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('user_groups.group_key', ondelete='CASCADE')
    )
    user_key: Mapped[int] = _user(delete='CASCADE')


class NotificationOutbox(Base):
    """A mail to send to one person, written in the transaction of the event that causes it. ``payload`` holds
    wire ids and counts only, except an ``account_link`` row, which holds chapter 13's link until it is sent
    and is emptied in the transaction that marks it sent. S18 reads the rows due."""

    __tablename__ = 'notification_outbox'
    __table_args__ = (
        UniqueConstraint('dedupe_key', name='uq_notification_outbox_dedupe'),
        check('kind', in_list('kind', OUTBOX_KINDS)),
        check('attempts', 'attempts >= 0'),
        # S18 (lane L-EM): pending rows due now
        Index('ix_notification_outbox_due', 'send_after', postgresql_where=text('sent_at IS NULL')),
    )

    outbox_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    user_key: Mapped[int] = _user(delete='CASCADE')
    kind: Mapped[str]
    payload: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)
    dedupe_key: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    send_after: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    sent_at: Mapped[dt.datetime | None]
    attempts: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    last_error_code: Mapped[str | None]


class NotificationPref(Base):
    """One person's choice to be mailed about one kind of event, and the hash of the token that unsubscribes
    them without signing in. S20 reads it by ``uq_notification_prefs_unsubscribe``."""

    __tablename__ = 'notification_prefs'
    __table_args__ = (
        PrimaryKeyConstraint('user_key', 'kind', name='pk_notification_prefs'),
        UniqueConstraint('unsubscribe_hash', name='uq_notification_prefs_unsubscribe'),
        check('kind', in_list('kind', PREFERENCE_KINDS)),
        check('unsubscribe_hash_len', f'octet_length(unsubscribe_hash) = {HASH_BYTES}'),
    )

    user_key: Mapped[int] = _user(delete='CASCADE')
    kind: Mapped[str]
    email: Mapped[bool] = mapped_column(server_default=text('true'))
    unsubscribe_hash: Mapped[bytes] = mapped_column(LargeBinary)
