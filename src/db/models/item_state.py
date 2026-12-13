"""The current state of an item and of its boxes: the fold's output (15a section 2.4).

Both tables are derived (R7): :func:`src.db.repos.state.store_states` writes only rows that
differ, and a rebuild refolds them in chunks. ``items`` is never emptied.
"""

import datetime as dt
import uuid

from sqlalchemy import (
    BigInteger,
    Computed,
    ForeignKey,
    Identity,
    Index,
    Integer,
    SmallInteger,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.boxes import TEXT_TIERS
from src.db.models.storage_common import RealArray, fk_index, project_column
from src.db.types import check, in_list


GEOMETRY_SOURCES = ('detector', 'human', 'import')
AUTOVACUUM = {
    'fillfactor': 90,  # 15a 2.6: room on the page so a machine-only change can stay HOT
    'autovacuum_vacuum_scale_factor': 0.01,
    'autovacuum_vacuum_threshold': 1000,
    'autovacuum_vacuum_cost_limit': 2000,
}


class ItemStateRow(Base):
    """One narrow row per item; the class name is joined from the registry, never copied."""

    __tablename__ = 'item_state'
    __table_args__ = (
        Index(
            'ix_item_state_class_op',
            'class_op_id',
            postgresql_where=text('class_op_id IS NOT NULL'),
        ),
        check('geometry_source', in_list('geometry_source', GEOMETRY_SOURCES)),
        {'postgresql_with': AUTOVACUUM},
    )

    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(BigInteger)
    crop_id: Mapped[uuid.UUID]
    bbox: Mapped[list[float]] = mapped_column(RealArray)
    area: Mapped[float] = mapped_column(REAL)
    rank: Mapped[int] = mapped_column(SmallInteger)
    geometry_source: Mapped[str]
    geometry_revision: Mapped[int] = mapped_column(Integer)
    class_id: Mapped[int | None] = mapped_column(Integer)
    class_source: Mapped[str | None]
    label_source: Mapped[str | None]
    class_validated: Mapped[bool] = mapped_column(server_default=text('false'))
    class_unresolved: Mapped[bool] = mapped_column(server_default=text('false'))
    class_labeled_at: Mapped[dt.datetime | None]
    class_confidence: Mapped[float | None] = mapped_column(REAL)
    class_claim_id: Mapped[int | None] = mapped_column(BigInteger)
    class_op_id: Mapped[uuid.UUID | None]
    class_opinion_source: Mapped[str | None]
    vlm_suggestion_dismissed: Mapped[bool] = mapped_column(server_default=text('false'))
    needs_new_class: Mapped[bool] = mapped_column(server_default=text('false'))
    probe_dismissed_class: Mapped[str | None]
    excluded: Mapped[bool] = mapped_column(server_default=text('false'))
    excluded_reason: Mapped[str | None]
    excluded_at: Mapped[dt.datetime | None]
    holdout: Mapped[bool] = mapped_column(server_default=text('false'))
    review_dismissed_at: Mapped[dt.datetime | None]
    audit_sample: Mapped[bool] = mapped_column(server_default=text('false'))
    audit_outcome: Mapped[str | None]
    combine_conflict: Mapped[bool] = mapped_column(server_default=text('false'))
    import_ids: Mapped[list[uuid.UUID] | None] = mapped_column(ARRAY(Uuid()))
    region_status: Mapped[str | None]
    region_validated: Mapped[bool] = mapped_column(server_default=text('false'))
    region_verifier: Mapped[str | None]
    region_label_source: Mapped[str | None]
    region_count: Mapped[int] = mapped_column(SmallInteger, server_default='0')
    region_rejected_count: Mapped[int] = mapped_column(SmallInteger, server_default='0')
    region_max_score: Mapped[float | None] = mapped_column(REAL)
    region_revision: Mapped[int] = mapped_column(Integer)
    region_set_complete: Mapped[bool | None]
    region_seen_seq: Mapped[int] = mapped_column(Integer, server_default='0')
    geometry_pinned: Mapped[bool] = mapped_column(server_default=text('false'))
    moved_partition_id: Mapped[uuid.UUID | None]
    moved_cluster_uid: Mapped[uuid.UUID | None]
    created_at: Mapped[dt.datetime]
    updated_at: Mapped[dt.datetime]
    # fold outputs that summary keys and review tabs count (15a 2.4)
    detector_class_name: Mapped[str | None]
    detector_confidence: Mapped[float | None] = mapped_column(REAL)
    vlm_confidence: Mapped[str | None]
    vlm_class_empty: Mapped[bool] = mapped_column(server_default=text('false'))
    # the analyser of the detection that gives the object's box while the box is a detector's
    detector_analyser_id: Mapped[int | None] = mapped_column(ForeignKey('analysers.analyser_id'))


# 15a 2.6, X1 to X4 and the detector index; X1 and X2 lead with project_id, so they also serve the
# lookup of a project delete's cascade, and the plain foreign-key index of 0010 is gone
Index(
    'ix_item_state_updated',
    ItemStateRow.project_id,
    ItemStateRow.updated_at.desc(),
    ItemStateRow.crop_id.desc(),
)
Index(
    'ix_item_state_class_updated',
    ItemStateRow.project_id,
    ItemStateRow.class_id,
    ItemStateRow.class_validated,
    ItemStateRow.updated_at.desc(),
    ItemStateRow.crop_id.desc(),
)
# revision 0055: a project's items in key order (the VLM work list's keyset, every ``ORDER BY item_key`` of
# one project): the primary key walks every project's keys, and a project's rows are a fraction of them
Index('ix_item_state_project_key', ItemStateRow.project_id, ItemStateRow.item_key)
Index('ix_item_state_photo_rank', ItemStateRow.photo_key, ItemStateRow.rank, ItemStateRow.crop_id)
Index(
    'ix_item_state_review_confidence',
    ItemStateRow.project_id,
    ItemStateRow.class_confidence,
    ItemStateRow.crop_id,
    postgresql_where=text('NOT class_validated AND NOT excluded AND review_dismissed_at IS NULL'),
)
Index(
    'ix_item_state_detector_confidence',
    ItemStateRow.project_id,
    ItemStateRow.detector_confidence.desc(),
    ItemStateRow.item_key,
)
Index(
    'ix_item_state_audit_report',
    ItemStateRow.project_id,
    ItemStateRow.item_key,
    postgresql_where=text(
        'audit_sample AND class_validated AND audit_outcome IS NOT NULL '
        'AND detector_class_name IS NOT NULL'
    ),
)
Index(
    'ix_item_state_detector',
    ItemStateRow.project_id,
    ItemStateRow.detector_analyser_id,
    postgresql_where=text('detector_analyser_id IS NOT NULL'),
)
Index(
    'ix_item_state_excluded_reason',
    ItemStateRow.project_id,
    ItemStateRow.excluded_reason,
    ItemStateRow.updated_at.desc(),
    ItemStateRow.crop_id.desc(),
    postgresql_where=text('excluded'),
)
Index(
    'ix_item_state_held_back',
    ItemStateRow.project_id,
    ItemStateRow.class_source,
    ItemStateRow.class_confidence,
    postgresql_include=[
        'class_id',
        'excluded',
        'review_dismissed_at',
        'holdout',
        'audit_sample',
        'class_validated',
    ],
    postgresql_where=text(
        'excluded OR review_dismissed_at IS NOT NULL OR holdout OR audit_sample OR class_validated'
    ),
)

Index(
    'ix_item_state_adoptable',
    ItemStateRow.project_id,
    ItemStateRow.detector_class_name,
    postgresql_where=text(
        'detector_class_name IS NOT NULL AND class_id IS NULL AND NOT class_validated '
        'AND NOT excluded AND NOT holdout'
    ),
)

Index(
    'ix_item_state_region_rejected',
    ItemStateRow.project_id,
    ItemStateRow.item_key,
    postgresql_where=text('region_rejected_count >= 1 AND NOT excluded AND NOT region_validated'),
)

# 0019i: the list's confidence, detector class and detector confidence walks; each nullable sort reads the
# rows with a value and the rows without one as two segments, so each key has an index for each
Index(
    'ix_item_state_class_confidence',
    ItemStateRow.project_id,
    ItemStateRow.class_confidence,
    ItemStateRow.crop_id,
    postgresql_where=text('class_confidence IS NOT NULL'),
)
Index(
    'ix_item_state_class_confidence_missing',
    ItemStateRow.project_id,
    ItemStateRow.crop_id,
    postgresql_where=text('class_confidence IS NULL'),
)
Index(
    'ix_item_state_detector_class',
    ItemStateRow.project_id,
    ItemStateRow.detector_class_name,
    ItemStateRow.crop_id,
    postgresql_where=text('detector_class_name IS NOT NULL'),
)
Index(
    'ix_item_state_detector_class_missing',
    ItemStateRow.project_id,
    ItemStateRow.crop_id,
    postgresql_where=text('detector_class_name IS NULL'),
)
Index(
    'ix_item_state_detector_confidence_missing',
    ItemStateRow.project_id,
    ItemStateRow.item_key,
    postgresql_where=text('detector_confidence IS NULL'),
)


class BoxStateRow(Base):
    """One row per live box: the machine box folded with its box claims."""

    __tablename__ = 'box_state'
    __table_args__ = (
        UniqueConstraint('item_key', 'box_id', name='uq_box_state_item_box'),
        fk_index('box_state', 'project_id'),
        fk_index('box_state', 'box_key', partial=True),
        check('text_tier', 'text_tier IS NULL OR ' + in_list('text_tier', TEXT_TIERS)),
        {'postgresql_with': AUTOVACUUM},
    )

    box_row_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    item_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('items.item_key', ondelete='CASCADE')
    )
    box_id: Mapped[str]
    box_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('region_boxes.box_key', ondelete='SET NULL')
    )
    bbox: Mapped[list[float]] = mapped_column(RealArray)
    state: Mapped[str]
    score: Mapped[float | None] = mapped_column(REAL)
    detector: Mapped[str | None]
    detector_version: Mapped[str | None]
    source: Mapped[str | None]
    bbox_correct: Mapped[bool | None]
    confidence: Mapped[str | None]
    rejection_reason: Mapped[str | None]
    text: Mapped[str | None]
    text_source: Mapped[str | None]
    text_choice: Mapped[str | None]
    text_disagreement: Mapped[bool | None]
    text_fold: Mapped[str | None]
    ordinal: Mapped[int] = mapped_column(SmallInteger)
    detected_at: Mapped[dt.datetime | None]
    text_frame: Mapped[str | None]
    text_tier: Mapped[str | None]
    text_reader: Mapped[str | None]
    text_reader_version: Mapped[str | None]
    text_conf_char_min: Mapped[float | None] = mapped_column(REAL)
    text_frames: Mapped[int | None] = mapped_column(SmallInteger)
    text_frames_agree: Mapped[int | None] = mapped_column(SmallInteger)
    text_vote_id: Mapped[uuid.UUID | None]
    text_key: Mapped[str | None] = mapped_column(
        Computed('txt.lookalike_key(text_fold)', persisted=True)
    )
    """The look-alike search key of ``text_fold``, written by the database: a plain column, because a qual on
    ``txt.lookalike_key`` is not leakproof and so cannot be an index condition under row-level security."""


# X6, X26, X27, X33
Index(
    'ix_box_state_detector_state',
    BoxStateRow.project_id,
    BoxStateRow.state,
    BoxStateRow.detector,
    BoxStateRow.item_key.desc(),
)
Index('ix_box_state_state', BoxStateRow.project_id, BoxStateRow.state, BoxStateRow.item_key.desc())
Index(
    'ix_box_state_detector',
    BoxStateRow.project_id,
    BoxStateRow.detector,
    BoxStateRow.item_key.desc(),
)
Index(
    'ix_box_state_text',
    BoxStateRow.project_id,
    BoxStateRow.text_fold,
    postgresql_where=text('text_fold IS NOT NULL'),
)
# the look-alike key of a stored fold (plan 15 section 4.6): a search by key, never an entry
Index(
    'ix_box_state_text_key',
    BoxStateRow.project_id,
    BoxStateRow.text_key,
    postgresql_where=text('text_key IS NOT NULL'),
)
