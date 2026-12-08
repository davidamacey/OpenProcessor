"""The tables of the memories and calendar chapter (chapter 8): birthdays, surfacing, views, overrides.

Created by ``0026_memories_calendar``. Inside, rows join by their integer key. Every table carries
``project_id`` and the forced row-level-security policy of ``schema_0010``. The docstring of each class
names the statement its indexes serve; a foreign key that no key leads with has its own index named
``ix_<table>_<column>``.
"""

import datetime as dt
import uuid

from sqlalchemy import BigInteger, ForeignKey, Index, Integer, SmallInteger, text
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import fk_index, project_column
from src.db.types import NOW, check, in_list
from src.domain.claim_payloads import BIRTH_YEAR_MAX, BIRTH_YEAR_MIN


SURFACE_REASONS = ('new', 'anniversary', 'occasion', 'rediscover', 'tradition', 'year_in_review')
OVERRIDE_DECISIONS = ('added', 'removed', 'pinned')


class PersonDetail(Base):
    """A person's birth date, the fold output of ``person_birth_date_set``. ``ix_person_details_birthday``
    serves P1, the birthdays of a day (project, month, day)."""

    __tablename__ = 'person_details'
    __table_args__ = (
        Index(
            'ix_person_details_birthday',
            'project_id',
            'birth_month',
            'birth_day',
            postgresql_where=text('birth_month IS NOT NULL'),
        ),
        fk_index('person_details', 'project_id'),
        # PP1 (chapter 9, lane L-PP): the pinned people, listed first
        Index(
            'ix_person_details_pinned',
            'project_id',
            'pinned_at',
            postgresql_where=text('pinned_at IS NOT NULL'),
        ),
        check('birth_month', 'birth_month IS NULL OR birth_month BETWEEN 1 AND 12'),
        check('birth_day', 'birth_day IS NULL OR birth_day BETWEEN 1 AND 31'),
        check('birth_month_day', '(birth_month IS NULL) = (birth_day IS NULL)'),
        check(
            'birth_year',
            f'birth_year IS NULL OR birth_year BETWEEN {BIRTH_YEAR_MIN} AND {BIRTH_YEAR_MAX}',
        ),
    )

    entity_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    birth_month: Mapped[int | None] = mapped_column(SmallInteger)
    birth_day: Mapped[int | None] = mapped_column(SmallInteger)
    birth_year: Mapped[int | None] = mapped_column(SmallInteger)
    pinned_at: Mapped[dt.datetime | None]
    """The fold output of ``person_pinned_set``: the time of the newest live ``true`` claim; ``NULL`` otherwise."""


class MemorySurfaced(Base):
    """A memory shown on a day. The primary key serves T1 (the picks of a day) and T2 (the picks of the last
    ``shown_days``); ``ix_memory_surfaced_entity`` serves T3 (when a memory was last surfaced) and the key."""

    __tablename__ = 'memory_surfaced'
    __table_args__ = (
        Index('ix_memory_surfaced_entity', 'entity_key', text('surfaced_on DESC')),
        check('reason', in_list('reason', SURFACE_REASONS)),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    surfaced_on: Mapped[dt.date] = mapped_column(primary_key=True)
    entity_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('entities.entity_key', ondelete='CASCADE'), primary_key=True
    )
    slot: Mapped[int] = mapped_column(SmallInteger)
    reason: Mapped[str]
    years: Mapped[int | None] = mapped_column(SmallInteger)
    opened_at: Mapped[dt.datetime | None]


class PhotoExposure(Base):
    """When a photo was last shown and opened. X1 upserts by the primary key; X2 (the rediscover
    candidates) probes this key from ``ix_photo_state_taken``."""

    __tablename__ = 'photo_exposure'
    __table_args__ = (fk_index('photo_exposure', 'project_id'),)

    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    last_shown_at: Mapped[dt.datetime | None]
    shown_count: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    last_opened_at: Mapped[dt.datetime | None]
    opened_count: Mapped[int] = mapped_column(Integer, server_default=text('0'))


class SmartAlbumOverride(Base):
    """A person's add or removal on a calendar album's list (K3, read by the primary key from the album's
    list statement); ``ix_smart_album_overrides_photo`` serves erasure of a photo."""

    __tablename__ = 'smart_album_overrides'
    __table_args__ = (
        Index('ix_smart_album_overrides_photo', 'photo_key'),
        fk_index('smart_album_overrides', 'project_id'),
        check('decision', in_list('decision', OVERRIDE_DECISIONS)),
    )

    smart_album_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('smart_albums.smart_album_key', ondelete='CASCADE'), primary_key=True
    )
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    decision: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
