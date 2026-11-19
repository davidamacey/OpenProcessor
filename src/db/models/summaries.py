"""Summary tables, the delta log and the per-photo counts (15b section 6.1).

Base rows are written only by the compactor (``src/db/repos/sum_compact.py``); every writer inserts
signed rows into ``sum_deltas`` and readers sum base rows and pending deltas through the ``_now``
views. The views are not modelled: they are not tables. Key columns are ``NOT NULL`` with a sentinel
for "none" (``class_id`` -1, text ''), so ``ON CONFLICT`` always finds its arbiter. The cluster
family is revision 0016's.
"""

import datetime as dt
import uuid

from sqlalchemy import BigInteger, ForeignKey, Identity, Index, Integer, SmallInteger
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import project_column


def _project_key() -> Mapped[uuid.UUID]:
    return mapped_column(ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True)


class SumItems(Base):
    """Item totals, class counts and statistics, by origin, class, source and flags."""

    __tablename__ = 'sum_items'
    __table_args__ = {'postgresql_with': {'fillfactor': 50}}

    project_id: Mapped[uuid.UUID] = _project_key()
    source: Mapped[str] = mapped_column(primary_key=True)
    class_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    class_source: Mapped[str] = mapped_column(primary_key=True)
    label_source: Mapped[str] = mapped_column(primary_key=True)
    class_validated: Mapped[bool] = mapped_column(primary_key=True)
    excluded: Mapped[bool] = mapped_column(primary_key=True)
    holdout: Mapped[bool] = mapped_column(primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)


class SumReview(Base):
    """The items of each counted review tab, by class and holdout."""

    __tablename__ = 'sum_review'
    __table_args__ = {'postgresql_with': {'fillfactor': 50}}

    project_id: Mapped[uuid.UUID] = _project_key()
    tab: Mapped[str] = mapped_column(primary_key=True)
    class_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    holdout: Mapped[bool] = mapped_column(primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)


class SumRegion(Base):
    """Region drain and statistics."""

    __tablename__ = 'sum_region'
    __table_args__ = {'postgresql_with': {'fillfactor': 50}}

    project_id: Mapped[uuid.UUID] = _project_key()
    class_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    region_status: Mapped[str] = mapped_column(primary_key=True)
    region_validated: Mapped[bool] = mapped_column(primary_key=True)
    region_verifier: Mapped[str] = mapped_column(primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)


class SumBox(Base):
    """Box-row totals and the requeue preview."""

    __tablename__ = 'sum_box'
    __table_args__ = {'postgresql_with': {'fillfactor': 50}}

    project_id: Mapped[uuid.UUID] = _project_key()
    detector: Mapped[str] = mapped_column(primary_key=True)
    state: Mapped[str] = mapped_column(primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)


class SumPhotos(Base):
    """Photo totals by origin and whether a position is known."""

    __tablename__ = 'sum_photos'
    __table_args__ = {'postgresql_with': {'fillfactor': 50}}

    project_id: Mapped[uuid.UUID] = _project_key()
    source: Mapped[str] = mapped_column(primary_key=True)
    located: Mapped[bool] = mapped_column(primary_key=True)
    n: Mapped[int] = mapped_column(BigInteger)


class PhotoCounts(Base):
    """The numbers an image card shows (``count_fields.COUNT_KEYS``): live, unheld-out items."""

    __tablename__ = 'photo_counts'
    __table_args__ = {'postgresql_with': {'fillfactor': 90}}

    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    items: Mapped[int] = mapped_column(Integer)
    labeled: Mapped[int] = mapped_column(Integer)
    validated: Mapped[int] = mapped_column(Integer)
    unlabeled: Mapped[int] = mapped_column(Integer)
    in_holdout: Mapped[int] = mapped_column(Integer)


Index(
    'ix_photo_counts_unlabeled',
    PhotoCounts.project_id,
    PhotoCounts.unlabeled.desc(),
    PhotoCounts.photo_key.desc(),
)


class SumDelta(Base):
    """Insert-only: every change of a counted fact, until the compactor folds it into a base row."""

    __tablename__ = 'sum_deltas'
    __table_args__ = {
        'postgresql_with': {
            'fillfactor': 100,
            'autovacuum_vacuum_scale_factor': 0,
            'autovacuum_vacuum_threshold': 10000,
        }
    }

    project_id: Mapped[uuid.UUID] = _project_key()
    kind: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    delta_id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    source: Mapped[str | None]
    class_id: Mapped[int | None] = mapped_column(Integer)
    class_source: Mapped[str | None]
    label_source: Mapped[str | None]
    class_validated: Mapped[bool | None]
    excluded: Mapped[bool | None]
    holdout: Mapped[bool | None]
    tab: Mapped[str | None]
    region_status: Mapped[str | None]
    region_validated: Mapped[bool | None]
    region_verifier: Mapped[str | None]
    detector: Mapped[str | None]
    state: Mapped[str | None]
    located: Mapped[bool | None]
    photo_key: Mapped[int | None] = mapped_column(BigInteger)
    partition_id: Mapped[uuid.UUID | None]
    run_id: Mapped[uuid.UUID | None]
    cluster_uid: Mapped[uuid.UUID | None]
    detector_class_name: Mapped[str | None]
    group_id: Mapped[uuid.UUID | None]
    n: Mapped[int] = mapped_column(BigInteger)
    m: Mapped[list[int] | None] = mapped_column(ARRAY(Integer))
    conf_sum: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    max_updated: Mapped[dt.datetime | None]
