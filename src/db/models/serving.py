"""Which model each Triton server reports as ready, and what each detector suppresses with (deployment data,
no row-level security)."""

import datetime as dt

from sqlalchemy import REAL, Identity, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.types import NOW, check, in_list
from src.domain.suppression import MAX_DET


SERVING_STATES = ('ready', 'unavailable', 'loading', 'unloading')


class ServingReport(Base):
    __tablename__ = 'serving_reports'
    __table_args__ = (check('state', in_list('state', SERVING_STATES)),)

    server: Mapped[str] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    state: Mapped[str]
    instances: Mapped[int | None] = mapped_column(Integer)
    device_mib: Mapped[int | None] = mapped_column(Integer)
    seen_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class ModelSuppressionSetting(Base):
    """What the user changed of a detector's suppression; a null column is the model file's own value
    (``0070_model_suppression_settings``)."""

    __tablename__ = 'model_suppression_settings'
    __table_args__ = (
        UniqueConstraint('model_name', name='uq_model_suppression_settings_model_name'),
        check('conf', 'conf IS NULL OR (conf >= 0 AND conf <= 1)'),
        check('iou', 'iou IS NULL OR (iou >= 0 AND iou <= 1)'),
        check('max_det', f'max_det IS NULL OR (max_det >= 1 AND max_det <= {MAX_DET})'),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(always=True), primary_key=True)
    model_name: Mapped[str]
    conf: Mapped[float | None] = mapped_column(REAL)
    iou: Mapped[float | None] = mapped_column(REAL)
    agnostic: Mapped[bool | None]
    max_det: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
