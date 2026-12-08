"""The tables of the memories knowledge graph (``docs/design/photo_library/knowledge_graph_plan.md`` section 6).

Created by ``0051_knowledge_graph``. The graph is derived data: every row is machine output with the analyser
(one per build stage, versioned) that wrote it, and a human fact is never written here. Inside, rows join by
their integer key; every table carries ``project_id`` and the forced row-level-security policy of
``schema_0010``. The docstring of each class names the query its indexes serve.
"""

import datetime as dt
import uuid

from sqlalchemy import (
    CHAR,
    BigInteger,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.storage_common import project_column
from src.db.types import check, in_list
from src.domain.graph_model import BASES, PLACE_KINDS, RELATIONS


PLACE_SOURCES = ('gazetteer', 'inferred', 'setting')
EMPTY_ARRAY = text("'{}'")


def _entity_fk() -> ForeignKey:
    return ForeignKey('entities.entity_key', ondelete='CASCADE')


def _analyser_fk() -> ForeignKey:
    return ForeignKey('analysers.analyser_id')


class EntityRelation(Base):
    """One typed edge between two entities (``graph_model.RELATIONS``), written only by the graph build and, for
    ``about``, by the memories build. A symmetric relation is stored in both directions.

    The primary key (source, relation, target) serves the cascade from a deleted source and the write diff.
    ``ix_entity_relations_src`` serves the stage's read of one relation by source key, a source's top relations
    and the reunion read; ``ix_entity_relations_dst`` serves reverse reads (the groups of a person, the events at
    a place, the memories about an entity) and the cascade from a deleted target;
    ``ix_entity_relations_support`` (GIN) serves the relations a changed or deleted event supported, read through
    ``op_relations_touching`` because array overlap is not leakproof under row-level security."""

    __tablename__ = 'entity_relations'
    __table_args__ = (
        check('relation', in_list('relation', RELATIONS)),
        check('basis', 'basis IS NULL OR ' + in_list('basis', BASES)),
        check('not_self', 'src_key <> dst_key'),
        check('counts', 'n_events >= 0 AND n_days >= 0 AND n_photos >= 0'),
        check('weight', 'weight >= 0'),
        Index(
            'ix_entity_relations_src',
            'project_id',
            'relation',
            'src_key',
            text('last_at DESC'),
        ),
        Index('ix_entity_relations_dst', 'dst_key', 'relation', text('last_at DESC')),
        Index(
            'ix_entity_relations_support',
            'project_id',
            'relation',
            'support',
            postgresql_using='gin',
        ),
    )

    project_id: Mapped[uuid.UUID] = project_column()
    src_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    relation: Mapped[str] = mapped_column(primary_key=True)
    dst_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    weight: Mapped[float] = mapped_column(REAL)
    basis: Mapped[str | None]
    n_events: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    n_days: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    n_photos: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    first_at: Mapped[dt.datetime | None] = mapped_column(DateTime())
    last_at: Mapped[dt.datetime | None] = mapped_column(DateTime())
    support: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), server_default=EMPTY_ARRAY)
    analyser_id: Mapped[int] = mapped_column(_analyser_fk())
    built_on: Mapped[dt.date] = mapped_column(Date())


class PlaceDetail(Base):
    """What a place or frequent-place entity adds to its row (kinds ``place`` and ``frequent_place``).

    ``uq_place_details_key`` resolves a gazetteer place by its key within the project;
    ``ix_place_details_kind`` lists a project's places of one kind (the residences, the frequent places)."""

    __tablename__ = 'place_details'
    __table_args__ = (
        check('place_kind', in_list('place_kind', PLACE_KINDS)),
        check('source', in_list('source', PLACE_SOURCES)),
        Index(
            'uq_place_details_key',
            'project_id',
            'place_key',
            unique=True,
            postgresql_where=text('place_key IS NOT NULL'),
        ),
        Index('ix_place_details_kind', 'project_id', 'place_kind', 'entity_key'),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(_analyser_fk())
    place_kind: Mapped[str]
    place_key: Mapped[str | None]
    centre_lat: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    centre_lon: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    radius_m: Mapped[float | None] = mapped_column(REAL)
    first_seen: Mapped[dt.date | None] = mapped_column(Date())
    last_seen: Mapped[dt.date | None] = mapped_column(Date())
    visit_days: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    active_from: Mapped[dt.date | None] = mapped_column(Date())
    active_to: Mapped[dt.date | None] = mapped_column(Date())
    source: Mapped[str]


class GroupDetail(Base):
    """What a social-group entity adds to its row. ``ix_group_details_list`` serves the groups list (most days
    first, keyset)."""

    __tablename__ = 'group_details'
    __table_args__ = (
        Index('ix_group_details_list', 'project_id', text('n_days DESC'), text('entity_key DESC')),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(_analyser_fk())
    member_count: Mapped[int] = mapped_column(SmallInteger)
    n_gatherings: Mapped[int] = mapped_column(Integer)
    n_days: Mapped[int] = mapped_column(Integer)
    first_at: Mapped[dt.date | None] = mapped_column(Date())
    last_at: Mapped[dt.date | None] = mapped_column(Date())
    level: Mapped[int] = mapped_column(SmallInteger)
    """The level of the Leiden hierarchy the group was cut at."""


class HolidayDetail(Base):
    """What a holiday entity adds to its row. ``uq_holiday_details_key`` resolves a holiday by its key."""

    __tablename__ = 'holiday_details'
    __table_args__ = (Index('uq_holiday_details_key', 'project_id', 'holiday_key', unique=True),)

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    analyser_id: Mapped[int] = mapped_column(_analyser_fk())
    holiday_key: Mapped[str]
    country_code: Mapped[str] = mapped_column(CHAR(2))
    subdivision: Mapped[str | None]
