"""The tables of "is a vehicle following me" (plan 15 section 4.8; created by ``0082_privacy_and_video_reads``).

An alert is a person's question answered by the sweep: a vehicle seen again and again over a span of time and distance
driven. It stores no plate text (the text shown is read from its members' readings, so purge, retention and erasure of
readings take it away) and no key outside: ``alert_id`` is the wire id. A track belongs to one alert
(``uq_following_alert_sightings_track``), so a flagged group finds its alert through one shared member; an alert with
no member is deleted by ``src/db/repos/following_alerts.py``. A known vehicle never alerts. Every table carries
``project_id`` and the forced row-level security of ``schema_0010``.
"""

import datetime as dt
import uuid

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    PrimaryKeyConstraint,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.accounts import user_key_column
from src.db.models.storage_common import fk_index, project_column
from src.db.types import NOW, UUIDV7, check, in_list


IDENTITY_KINDS = ('text', 'look')
"""How a vehicle was recognised: by its plate text, or by how it looks."""
ALERT_STATES = ('open', 'dismissed')


class FollowingAlert(Base):
    """One vehicle that was seen again and again. ``cover_still_box_key`` is the box shown with it and is nulled when
    that box goes; a person's ``state`` is never overwritten by a sweep."""

    __tablename__ = 'following_alerts'
    __table_args__ = (
        UniqueConstraint('alert_id', name='uq_following_alerts_alert_id'),
        # Q7: the alerts list, newest first, and its open-only form
        Index(
            'ix_following_alerts_recent',
            'project_id',
            text('last_utc DESC'),
            text('alert_key DESC'),
        ),
        Index(
            'ix_following_alerts_open',
            'project_id',
            text('last_utc DESC'),
            text('alert_key DESC'),
            postgresql_where=text("state = 'open'"),
        ),
        # Q9: retention of the text alerts by age
        Index(
            'ix_following_alerts_text',
            'project_id',
            'updated_at',
            postgresql_where=text("identity_kind = 'text'"),
        ),
        fk_index('following_alerts', 'cover_still_box_key', partial=True),
        check('identity_kind', in_list('identity_kind', IDENTITY_KINDS)),
        check('state', in_list('state', ALERT_STATES)),
        check('span', 'last_utc >= first_utc AND span_s >= 0 AND path_m >= 0'),
        check('counts', 'n_sightings >= 0 AND n_episodes >= 0 AND n_places >= 0 AND n_turns >= 0'),
    )

    alert_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    alert_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), server_default=UUIDV7)
    project_id: Mapped[uuid.UUID] = project_column()
    identity_kind: Mapped[str]
    cover_still_box_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('video_still_boxes.still_box_key', ondelete='SET NULL')
    )
    first_utc: Mapped[dt.datetime]
    last_utc: Mapped[dt.datetime]
    span_s: Mapped[float] = mapped_column(REAL)
    path_m: Mapped[float] = mapped_column(REAL)
    n_sightings: Mapped[int] = mapped_column(Integer)
    n_episodes: Mapped[int] = mapped_column(Integer)
    n_places: Mapped[int] = mapped_column(Integer)
    n_turns: Mapped[int] = mapped_column(Integer)
    rule_digest: Mapped[str]
    """The digest of the rule settings the alert was found under."""
    state: Mapped[str] = mapped_column(server_default='open')
    reviewed_at: Mapped[dt.datetime | None]
    reviewed_by_user_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('users.user_key')
    )
    detected_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class FollowingAlertSighting(Base):
    """One video track of an alert. The key ``(photo_key, track_no)`` is the track's own: a re-analysed or erased video
    takes its sightings with it."""

    __tablename__ = 'following_alert_sightings'
    __table_args__ = (
        PrimaryKeyConstraint(
            'alert_key', 'photo_key', 'track_no', name='pk_following_alert_sightings'
        ),
        # one alert per track: a flagged group finds its alert through one shared member
        UniqueConstraint(
            'project_id', 'photo_key', 'track_no', name='uq_following_alert_sightings_track'
        ),
        # the cascade of a re-analysed or erased video's track: no key of the table leads with the photo
        Index('ix_following_alert_sightings_track', 'photo_key', 'track_no'),
        ForeignKeyConstraint(
            ['photo_key', 'track_no'],
            ['video_object_tracks.photo_key', 'video_object_tracks.track_no'],
            ondelete='CASCADE',
        ),
    )

    alert_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('following_alerts.alert_key', ondelete='CASCADE')
    )
    photo_key: Mapped[int] = mapped_column(BigInteger)
    track_no: Mapped[int] = mapped_column(Integer)
    project_id: Mapped[uuid.UUID] = project_column()


class FollowingKnown(Base):
    """A vehicle the person marked as their own: it never alerts. Matched by look-alike key, so it holds the strict
    fold the person chose; it is plate text and goes with the plate-text purge and erasure."""

    __tablename__ = 'following_known'
    __table_args__ = (PrimaryKeyConstraint('project_id', 'text_fold', name='pk_following_known'),)

    project_id: Mapped[uuid.UUID] = project_column()
    text_fold: Mapped[str]
    added_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    added_by_user_key: Mapped[int | None] = user_key_column()
