"""The burned copies of everything that leaves the account (plan 15 section 4.10; ``0082_privacy_and_video_reads``).

A copy is a server-made file with the blur or cover baked in: a share's pictures and video, a share download, a zip, a
print export. Its key is the item, the privacy-setting revision, the styles, the box revision (``box_digest``) and the
recipe, so a change of the setting or of a box makes a new key and an old copy is never served again; a sweep deletes
the old ones. The row holds no plate text, no names and no metadata. It carries ``project_id`` and the forced
row-level security of ``schema_0010`` and goes with its photo (``ON DELETE CASCADE``); its files are removed by the
erasure entry ``outbound:<image id>``.
"""

import datetime as dt
import uuid

from sqlalchemy import BigInteger, ForeignKey, Identity, Index, SmallInteger, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base
from src.db.models.storage_common import project_column
from src.db.types import NOW, UUIDV7, check, in_list


COPY_PARTS = ('pictures', 'video')
"""A video has both: its burned poster pictures and its burned file."""
COPY_STATES = ('pending', 'ready', 'failed')
COPY_METHODS = ('picture', 'copy', 'segments', 'full')
BURN_FALLBACKS = (
    'codec_not_h264',
    'profile_unsupported',
    'interlaced',
    'variable_frame_rate',
    'rotated',
    'edit_list',
    'parameter_change',
    'open_gop',
    'dirty_majority',
    'join_check_failed',
)
"""Why a video copy took the full re-encode instead of the segment path (plan 15 section 4.11); only with method
``full``."""
COPY_STYLES = tuple(
    f'face={face};plate={plate}'
    for face in ('show', 'blur', 'hide')
    for plate in ('show', 'blur', 'hide')
)
"""The nine canonical texts of a send's styles: ``face=<style>;plate=<style>``."""


class OutboundCopy(Base):
    """One burned copy of a photo or a video for one send."""

    __tablename__ = 'outbound_copies'
    __table_args__ = (
        UniqueConstraint('copy_id', name='uq_outbound_copies_copy_id'),
        # Q14, Q17: one copy by its key, and the page of a share's items (the key leads with project and photo)
        UniqueConstraint(
            'project_id',
            'photo_key',
            'part',
            'privacy_revision',
            'styles',
            'box_digest',
            'recipe',
            name='uq_outbound_copies_key',
        ),
        # Q15: the copies of an older privacy revision; Q16: the copies not served for a while, and the failed ones
        Index('ix_outbound_copies_revision', 'project_id', 'privacy_revision', 'copy_key'),
        Index('ix_outbound_copies_used', 'project_id', 'used_at', 'copy_key'),
        # the cascade of a deleted photo
        Index('ix_outbound_copies_photo_key', 'photo_key'),
        check('part', in_list('part', COPY_PARTS)),
        check('state', in_list('state', COPY_STATES)),
        check('method', 'method IS NULL OR ' + in_list('method', COPY_METHODS)),
        check(
            'fallback',
            "fallback IS NULL OR (method IS NOT DISTINCT FROM 'full' AND "
            + in_list('fallback', BURN_FALLBACKS)
            + ')',
        ),
        check('styles', in_list('styles', COPY_STYLES)),
        check('box_digest', "box_digest ~ '^[0-9a-f]{64}$'"),
        check('ledger_stamp', "(part = 'video') = (ledger_stamp IS NOT NULL)"),
        check('reason', "(state = 'failed') = (reason IS NOT NULL)"),
    )

    copy_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    copy_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), server_default=UUIDV7)
    """The wire id of a share video's file."""
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE')
    )
    part: Mapped[str]
    privacy_revision: Mapped[int] = mapped_column(BigInteger)
    """``privacy_policies.revision`` when the copy was asked for."""
    styles: Mapped[str]
    box_digest: Mapped[str]
    """SHA-256 (lower-case hex) of the item's content identity, the styles, the recipe and the boxes they cover."""
    recipe: Mapped[int] = mapped_column(SmallInteger)
    """``REDACTION_VERSION`` for pictures, ``BURN_RECIPE`` for video: raised with any change of what a copy holds."""
    ledger_stamp: Mapped[str | None]
    """A video copy's digest of the video's analysis ledger rows when it was made."""
    state: Mapped[str] = mapped_column(server_default='pending')
    reason: Mapped[str | None]
    method: Mapped[str | None]
    fallback: Mapped[str | None]
    bytes: Mapped[int | None] = mapped_column(BigInteger)
    job_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    made_at: Mapped[dt.datetime | None]
    used_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
