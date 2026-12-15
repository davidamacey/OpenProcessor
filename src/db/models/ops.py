"""The counts-only record of privacy purges."""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import Index
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.types import NOW, UUIDV7, check, in_list


PURGE_KINDS = ('faces', 'ocr', 'photos', 'person', 'project', 'plate_text')
# Every count is a number or a flag, so a record cannot carry an id, a name or text.
COUNTS_ONLY = (
    "jsonb_typeof(counts) = 'object' AND NOT jsonb_path_exists("
    'counts, \'$.* ? (@.type() != "number" && @.type() != "boolean")\')'
)


class PrivacyPurge(Base):
    """One counts-only record per face or text purge (replaces ``data/audit/*.jsonl``)."""

    __tablename__ = 'privacy_purges'
    __table_args__ = (
        check('kind', in_list('kind', PURGE_KINDS)),
        check('counts_only', COUNTS_ONLY),
        Index('uq_privacy_purges_kind_at', 'kind', 'at', unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUIDV7)
    kind: Mapped[str]
    at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    counts: Mapped[Any] = mapped_column(JSONB)
    actor: Mapped[str]
    host: Mapped[str]
