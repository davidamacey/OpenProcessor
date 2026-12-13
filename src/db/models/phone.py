"""The tables of the phone app (chapter 16): devices, their checkpoints, the sync marks, connect codes, floors.

Created by ``0039_phone_sync``. Every table carries ``project_id`` and the forced row-level-security policy
of ``schema_0010``. ``phone_sync_marks`` is kept by the statement-level triggers of ``src/db/phone_marks.py``
(every later lane reads marks; only the triggers, the rule-change job and the prune write them) and has no
foreign key to its subject: a deleted photo's or album's mark outlives it as a tombstone that holds only
wire ids. A mark's kind and keys: photo ``key1 = photo_key``, ``wire1 = image_id``; album
``key1 = entity_key``, ``wire1 = entity_id``; album member ``key1 = entity_key``, ``key2 = photo_key``,
``wire1 = entity_id``, ``wire2 = image_id``.

Assumed until chapter 13 joins this line: ``phone_connect_codes.user_key`` gains its foreign key to
``users.user_key`` and the table its own-row policy (chapter 13's user tables); until then the column is a
plain key and the table has the project policy every table of this revision has.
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
    SmallInteger,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import fk_index, project_column
from src.db.types import EMPTY_OBJECT, NOW, Xid8, check, in_list
from src.domain.client_names import MAX_NAME_BYTES
from src.domain.phone_processing import MAX_CRASHES, MAX_ERROR_MESSAGE, UPLOAD_ROLES, UPLOAD_STATES
from src.domain.phone_words import PASS_STATES, HintKind
from src.schemas.curation.library_create import TitleDraftState
from src.schemas.curation.phone import MAX_DEVICE_NAME, MAX_LAST_ERROR, Platform
from src.schemas.curation.phone_hints import MAX_HINT_PAYLOAD_BYTES
from src.schemas.curation.phone_titles import MAX_TITLE_DRAFT


PLATFORMS: Final[tuple[str, ...]] = get_args(Platform)
MARK_PHOTO: Final = 1
MARK_ALBUM: Final = 2
MARK_ALBUM_MEMBER: Final = 3
MARK_KINDS: Final = (MARK_PHOTO, MARK_ALBUM, MARK_ALBUM_MEMBER)
"""The kinds of a mark (``kind smallint``): 1 photo, 2 album, 3 album member."""
CHECKPOINT_SHARED_ALBUM: Final = 4
CHECKPOINT_SHARED_ALBUM_MEMBER: Final = 5
CHECKPOINT_KINDS: Final = (*MARK_KINDS, CHECKPOINT_SHARED_ALBUM, CHECKPOINT_SHARED_ALBUM_MEMBER)
"""The kinds of a checkpoint: a mark's kind, and the two feeds of albums other people share (chapter 17). A
shared album's marks are the album and member marks of its own library (kinds 2 and 3, read by
``op_phone_shared_marks``), so a mark never has kind 4 or 5, only a device's position in those feeds."""
HINT_KINDS: Final[tuple[str, ...]] = get_args(HintKind)
DRAFT_STATES: Final[tuple[str, ...]] = get_args(TitleDraftState)
HINT_PAYLOAD_TEXT_BYTES: Final = 2 * MAX_HINT_PAYLOAD_BYTES
"""The bound on the stored payload's text form. The request is held to ``MAX_HINT_PAYLOAD_BYTES`` of compact
JSON; ``jsonb`` prints a space after each ``:`` and ``,``, so the table's check leaves room for that and
still refuses a payload that did not come through the request's check."""
CODE_HASH_BYTES: Final = 32
"""A connect code is kept only as its SHA-256."""
CHALLENGE_CHARS: Final = 43
"""A PKCE S256 challenge: base64url of 32 bytes without padding (RFC 7636 section 4.2)."""
_PAIRING_DEVICE: Final = ('device_name', 'platform', 'challenge')
PAIRING_KIND_CHECK: Final = (
    '(pairing_id IS NULL AND device_name IS NOT NULL AND platform IS NOT NULL AND challenge IS NOT NULL '
    'AND state IS NOT NULL AND claimed_at IS NULL AND approved_at IS NULL AND denied_at IS NULL '
    'AND polled_at IS NULL) OR (pairing_id IS NOT NULL AND state IS NULL AND '
    + ' AND '.join(f'(claimed_at IS NULL) = ({c} IS NULL)' for c in _PAIRING_DEVICE)
    + ')'
)
"""A browser-path code is whole from the start; a pairing's device columns arrive together with its claim."""
PAIRING_VERDICT_CHECK: Final = (
    '(approved_at IS NULL OR denied_at IS NULL) '
    'AND (claimed_at IS NOT NULL OR (approved_at IS NULL AND denied_at IS NULL))'
)
"""At most one verdict, and only on a claimed pairing."""

_KINDS_SQL = f'kind IN ({", ".join(str(k) for k in MARK_KINDS)})'
_CHECKPOINT_KINDS_SQL = f'kind IN ({", ".join(str(k) for k in CHECKPOINT_KINDS)})'


class PhoneDevice(Base):
    """One phone connected to a library. S6 (the Phones list, keyset on ``(last_seen_at, device_key)``)
    reads ``ix_phone_devices_seen``; a device is found by its wire id through ``uq_phone_devices_device_id``,
    which leads with ``project_id`` and so also serves the project's foreign key."""

    __tablename__ = 'phone_devices'
    __table_args__ = (
        UniqueConstraint('project_id', 'device_id', name='uq_phone_devices_device_id'),
        # S6 (lane L-DV): the Phones list, keyset on (last_seen_at, device_key), newest first
        Index(
            'ix_phone_devices_seen',
            'project_id',
            text('last_seen_at DESC'),
            text('device_key DESC'),
        ),
        check('platform', in_list('platform', PLATFORMS)),
        check('last_error', f'last_error IS NULL OR char_length(last_error) <= {MAX_LAST_ERROR}'),
        check('pass_state', in_list('pass_state', PASS_STATES)),
        check('pass_counts', 'in_flight >= 0 AND in_flight <= pass_total'),
    )

    device_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    device_id: Mapped[uuid.UUID]
    credential_ref: Mapped[uuid.UUID]
    """The ``api_keys.id`` of the device's key (chapter 13)."""
    name: Mapped[str]
    platform: Mapped[str]
    os_version: Mapped[str]
    app_version: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_seen_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    last_backup_at: Mapped[dt.datetime | None]
    backed_up: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    waiting: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    failed: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    last_error: Mapped[str | None]
    settings: Mapped[Any] = mapped_column(JSONB, server_default=EMPTY_OBJECT)
    """The switches the app reports."""
    in_flight: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    """Uploads of the running pass not finished yet, as the app last reported them (revision 0083)."""
    pass_total: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    """The resources the running pass was asked to send."""
    pass_state: Mapped[str] = mapped_column(server_default=text("'idle'"))
    """``running``, ``deferred`` or ``idle`` (:data:`src.domain.phone_words.PASS_STATES`)."""
    pass_started_at: Mapped[dt.datetime | None]


class PhoneSyncCheckpoint(Base):
    """Where a device's feed of one kind stands: ``(ack_xid, ack_key1, ack_key2)``. S5 reads and upserts
    it by the primary key; it goes with its device."""

    __tablename__ = 'phone_sync_checkpoints'
    __table_args__ = (
        fk_index('phone_sync_checkpoints', 'project_id'),
        check('kind', _CHECKPOINT_KINDS_SQL),
    )

    device_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('phone_devices.device_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    kind: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    ack_xid: Mapped[int] = mapped_column(Xid8())
    ack_key1: Mapped[int] = mapped_column(BigInteger)
    ack_key2: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    chain_floor: Mapped[int] = mapped_column(Xid8(), server_default=text("'0'::xid8"))
    """The library's floor (``phone_sync_floors``) when this chain of acks began; see ``S5_UPSERT``."""


class PhoneSyncMark(Base):
    """One subject a phone must hear of, at the transaction that last changed it (``sync_xid``). Written
    only by the triggers of ``src/db/phone_marks.py``, the rule-change job and the prune."""

    __tablename__ = 'phone_sync_marks'
    __table_args__ = (
        # S1 (lane L-SF): one feed page of one kind, after the ack and below the horizon
        Index('ix_phone_sync_marks_feed', 'project_id', 'kind', 'sync_xid', 'key1', 'key2'),
        # S8 (lane L-SF): the prune walks a library's tombstones from the oldest transaction
        Index(
            'ix_phone_sync_marks_pruned',
            'project_id',
            'sync_xid',
            postgresql_where=text('deleted'),
        ),
        # the triggers: the album member marks of the photos a statement marked
        Index(
            'ix_phone_sync_marks_member_photo',
            'project_id',
            'key2',
            postgresql_where=text(f'kind = {MARK_ALBUM_MEMBER}'),
        ),
        check('kind', _KINDS_SQL),
        check('member', f'(kind = {MARK_ALBUM_MEMBER}) = (wire2 IS NOT NULL)'),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    kind: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    key1: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    key2: Mapped[int] = mapped_column(BigInteger, primary_key=True, server_default=text('0'))
    wire1: Mapped[uuid.UUID]
    wire2: Mapped[uuid.UUID | None]
    deleted: Mapped[bool]
    sync_xid: Mapped[int] = mapped_column(Xid8(), server_default=text('pg_current_xact_id()'))


class PhoneConnectCode(Base):
    """A one-time device connect code (RFC 8252 with PKCE, RFC 7636), kept as its SHA-256; found by the
    primary key, single use (``used_at``), short-lived (``expires_at``).

    Two kinds (``0064_phone_pairing``): a code of the browser path holds the device, the challenge and the app's
    ``state`` from the start; a pairing (``pairing_id`` set; RFC 8628 shape) is made by the signed-in computer
    empty, gets the device and challenge when the phone claims it, then one verdict from the computer."""

    __tablename__ = 'phone_connect_codes'
    __table_args__ = (
        fk_index('phone_connect_codes', 'project_id'),
        check('code_sha256', f'octet_length(code_sha256) = {CODE_HASH_BYTES}'),
        check('device_name', f'char_length(device_name) BETWEEN 1 AND {MAX_DEVICE_NAME}'),
        check('platform', in_list('platform', PLATFORMS)),
        check('challenge', f'char_length(challenge) = {CHALLENGE_CHARS}'),
        check('kind', PAIRING_KIND_CHECK),
        check('verdict', PAIRING_VERDICT_CHECK),
    )

    code_sha256: Mapped[bytes] = mapped_column(LargeBinary, primary_key=True)
    user_key: Mapped[int] = mapped_column(BigInteger)
    """The person who asked for the code (``users.user_key`` once chapter 13 joins)."""
    project_id: Mapped[uuid.UUID] = project_column()
    device_name: Mapped[str | None]
    platform: Mapped[str | None]
    challenge: Mapped[str | None]
    state: Mapped[str | None]
    """The app's own opaque value, returned with the code (browser path only)."""
    expires_at: Mapped[dt.datetime]
    used_at: Mapped[dt.datetime | None]
    pairing_id: Mapped[uuid.UUID | None] = mapped_column(unique=True)
    """The public id the computer polls a pairing by; ``NULL`` on a browser-path code."""
    claimed_at: Mapped[dt.datetime | None]
    approved_at: Mapped[dt.datetime | None]
    denied_at: Mapped[dt.datetime | None]
    polled_at: Mapped[dt.datetime | None]
    """When the phone last polled the pairing's token route (RFC 8628 section 3.5 ``slow_down``)."""


class PhoneSyncFloor(Base):
    """Below which transaction a library's tombstones were pruned (S8) or a restore settled every ``xid8``:
    a checkpoint under it is reset. One row per library."""

    __tablename__ = 'phone_sync_floors'

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    pruned_below: Mapped[int] = mapped_column(Xid8())


class PhoneHint(Base):
    """What a phone read in one photo (chapter 17): a second opinion beside the server's own values, kept
    one row per photo and kind and replaced by the next reading. H1 (the hints of a page of photos) and H2
    (the upsert of a batch) use the primary key, which leads with the photo. It goes with its photo, and
    stays, device unnamed, when its phone is forgotten."""

    __tablename__ = 'phone_hints'
    __table_args__ = (
        fk_index('phone_hints', 'project_id'),
        fk_index('phone_hints', 'device_key', partial=True),
        check('kind', in_list('kind', HINT_KINDS)),
        check('payload', "jsonb_typeof(payload) = 'object'"),
        check('payload_size', f'octet_length(payload::text) <= {HINT_PAYLOAD_TEXT_BYTES}'),
    )

    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    kind: Mapped[str] = mapped_column(primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    device_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('phone_devices.device_key', ondelete='SET NULL')
    )
    model: Mapped[str]
    """The framework and OS version that made it."""
    payload: Mapped[Any] = mapped_column(JSONB)
    at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class MemoryTitleDraft(Base):
    """A title a phone drafted for a memory: one live draft per memory (the primary key), a suggestion until
    the person uses it. H3 (the memories that want a draft) and H4 (the draft of a memory) read it by the
    primary key. It goes with its memory, and stays, device unnamed, when its phone is forgotten."""

    __tablename__ = 'memory_title_drafts'
    __table_args__ = (
        fk_index('memory_title_drafts', 'project_id'),
        fk_index('memory_title_drafts', 'device_key', partial=True),
        check('draft', f'char_length(draft) BETWEEN 1 AND {MAX_TITLE_DRAFT}'),
        check('state', in_list('state', DRAFT_STATES)),
    )

    memory_entity_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    device_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('phone_devices.device_key', ondelete='SET NULL')
    )
    draft: Mapped[str]
    facts_revision: Mapped[int] = mapped_column(BigInteger)
    """The revision of the memory's facts the phone read; a draft of an older one is refused (H3)."""
    state: Mapped[str]
    at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class PhoneUpload(Base):
    """One upload the server has kept and not finished (revision ``0091_phone_uploads``; plan
    ``docs/design/phone_async_ingest_plan.md`` section 5). The hook that ends a phone's upload keeps the bytes and
    writes this row; a ``phone_upload_process`` job claims it, ingests the photo and deletes it, so a row that exists
    is work not done (``queued``, ``waiting``, ``processing``) or a refusal to show (``failed``).

    The content key ``(project, SHA-256, role)`` makes a repeated hook, a second device and a redelivered job one row.
    ``image_id`` is the id the hook answered for an original; ``of_image_id`` names the original of a member. Neither
    is a foreign key: the photo does not exist yet. ``job_id`` has no foreign key either, because the reaper deletes
    old finished jobs. The statements and their indexes are in :mod:`src.db.repos.phone_uploads` (Q1 to Q8)."""

    __tablename__ = 'phone_uploads'
    __table_args__ = (
        # Q1 insert and lookup by content, Q7 verify by SHA (the prefix project, SHA); also serves the project's key
        UniqueConstraint('project_id', 'content_sha256', 'role', name='uq_phone_uploads_content'),
        # Q2 a live original by its answered id: member admission, the presence check, the id of a new upload
        Index(
            'uq_phone_uploads_original_id',
            'project_id',
            'image_id',
            unique=True,
            postgresql_where=text("role = 'original'"),
        ),
        # Q3 the drain's claim and the tick's "has due rows"
        Index(
            'ix_phone_uploads_due',
            'project_id',
            'due_at',
            'upload_key',
            postgresql_where=text("state = 'queued'"),
        ),
        # Q4 release or fail the members of an original
        Index(
            'ix_phone_uploads_waiting',
            'project_id',
            'of_image_id',
            postgresql_where=text("state = 'waiting'"),
        ),
        # Q5 the counts and notes of a page of devices, Q6 the library's live count
        Index(
            'ix_phone_uploads_device',
            'project_id',
            'device_key',
            'state',
            text('updated_at DESC'),
        ),
        # Q8 the rows of a drain that died
        Index(
            'ix_phone_uploads_processing',
            'project_id',
            'job_id',
            postgresql_where=text("state = 'processing'"),
        ),
        # the SET NULL of a forgotten phone
        fk_index('phone_uploads', 'device_key', partial=True),
        check('role', in_list('role', UPLOAD_ROLES)),
        check('content_sha256', 'octet_length(content_sha256) = 32'),
        check('imohash', "imohash ~ '^[0-9a-f]{32}$'"),
        check('size_bytes', 'size_bytes > 0'),
        check('state', in_list('state', UPLOAD_STATES)),
        check('original_id', "(role = 'original') = (image_id IS NOT NULL)"),
        check('member_of', "(role <> 'original') = (of_image_id IS NOT NULL)"),
        check('waiting_member', "state <> 'waiting' OR role <> 'original'"),
        check('failed_code', "state <> 'failed' OR last_error_code IS NOT NULL"),
        check('crashes', f'crashes >= 0 AND crashes <= {MAX_CRASHES}'),
        check(
            'client_name', f'client_name IS NULL OR octet_length(client_name) <= {MAX_NAME_BYTES}'
        ),
        check(
            'last_error_message',
            f'last_error_message IS NULL OR char_length(last_error_message) <= {MAX_ERROR_MESSAGE}',
        ),
    )

    upload_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    device_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('phone_devices.device_key', ondelete='SET NULL')
    )
    """The phone that uploaded it; a forgotten phone's live rows still finish (the key becomes ``NULL``)."""
    role: Mapped[str]
    content_sha256: Mapped[bytes] = mapped_column(LargeBinary)
    imohash: Mapped[str]
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    kept_key: Mapped[str]
    """The kept object's key in the store (``KeptFile.key``)."""
    extension: Mapped[str] = mapped_column(server_default=text("''"))
    """The video extension of the kept file, ``''`` for a photo."""
    image_id: Mapped[uuid.UUID | None]
    of_image_id: Mapped[uuid.UUID | None]
    local_ref: Mapped[str | None]
    client_name: Mapped[str | None]
    state: Mapped[str]
    due_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    job_id: Mapped[uuid.UUID | None]
    crashes: Mapped[int] = mapped_column(SmallInteger, server_default=text('0'))
    """Claims that ended with no outcome; at :data:`~src.domain.phone_processing.MAX_CRASHES` the row fails."""
    last_error_code: Mapped[str | None]
    last_error_message: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
