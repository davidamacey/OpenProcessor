"""``camera_clocks``: the seconds a camera body's clock is off (revision 0087, plan 17 section 8).

One row per segment of a body: all of its photos (no start and no end) or the photos whose raw capture time lies in
``[raw_from, raw_to)``. The unique index leads with the project and the body, so the segments of one body and the
foreign key of the project need no second index.
"""

import datetime as dt
import uuid

from sqlalchemy import BigInteger, DateTime, Identity, Index
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import project_column
from src.db.types import NOW, check


MAX_OFFSET_SECONDS = 366 * 24 * 60 * 60


class CameraClock(Base):
    """A segment of a body's clock; the key of the body is made only by ``src.domain.camera_clock``."""

    __tablename__ = 'camera_clocks'
    __table_args__ = (
        Index(
            'uq_camera_clocks_segment',
            'project_id',
            'camera_key',
            'raw_from',
            unique=True,
            postgresql_nulls_not_distinct=True,
        ),
        check(
            'offset',
            f'offset_seconds <> 0 AND offset_seconds BETWEEN -{MAX_OFFSET_SECONDS} AND {MAX_OFFSET_SECONDS}',
        ),
        check('range', 'raw_from IS NULL OR raw_to IS NULL OR raw_from < raw_to'),
    )

    camera_clock_key: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    camera_key: Mapped[str]
    raw_from: Mapped[dt.datetime | None] = mapped_column(DateTime())
    raw_to: Mapped[dt.datetime | None] = mapped_column(DateTime())
    offset_seconds: Mapped[int]
    created_by: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
