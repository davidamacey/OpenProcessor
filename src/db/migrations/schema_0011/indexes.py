"""Indexes, columns, statistics and storage settings that revision 0011 adds (15a section 2.6).

Each index names the read it serves (shape numbers of the storage inventory, 15b section 3) and
the table it sits on is empty when this runs (the data is wiped and re-ingested at the cut-over),
so the indexes are built in the migration's transaction. An index added later on a filled table
uses ``CREATE INDEX CONCURRENTLY`` in an autocommit block (CREATE INDEX page).

Not here, by design: ``item_state``'s X5 (``0010`` has it), the cluster indexes X22 and X23 (``0016``),
and the two trigram indexes X7 and X25 on the text search copies (they need the ``txt`` schema and
the role that owns it, which the bootstrap does not create yet).
"""

from __future__ import annotations


# One statement per index; the names are what ``tests/db/_storage_plan.py`` lists.
INDEXES: tuple[str, ...] = (
    # X1: default sort "recently updated", locate, keyset walks (shapes 1, 3-5, 37, 50)
    ('CREATE INDEX ix_item_state_updated ON item_state (project_id, updated_at DESC, crop_id DESC)'),
    # X2: one range per class and validated value (shapes 1, 3-5, 53, 66)
    ('CREATE INDEX ix_item_state_class_updated ON item_state (project_id, class_id, class_validated, updated_at DESC, crop_id DESC)'),
    # X3: a photo's items by rank (shapes 25, 29, 80)
    ('CREATE INDEX ix_item_state_photo_rank ON item_state (photo_key, rank, crop_id)'),
    # X4: every review queue's capped count and its confidence sort (shapes 1, 2)
    ('CREATE INDEX ix_item_state_review_confidence ON item_state (project_id, class_confidence, crop_id) WHERE NOT class_validated AND NOT excluded AND review_dismissed_at IS NULL'),
    # the detector of an object (owner, 17 November): "objects of detector X in my project"
    ('CREATE INDEX ix_item_state_detector ON item_state (project_id, detector_analyser_id) WHERE detector_analyser_id IS NOT NULL'),
    # X6: box rows by state and detector (shapes 6, 52)
    ('CREATE INDEX ix_box_state_detector_state ON box_state (project_id, state, detector, item_key DESC)'),
    # X26, X27: box rows with a state and no detector, with a detector and no state (shape 6)
    ('CREATE INDEX ix_box_state_state ON box_state (project_id, state, item_key DESC)'),
    ('CREATE INDEX ix_box_state_detector ON box_state (project_id, detector, item_key DESC)'),
    # X33: exact, fuzzy (the variant list) and same-text predicates (15b section 8)
    ('CREATE INDEX ix_box_state_text ON box_state (project_id, text_fold) WHERE text_fold IS NOT NULL'),
    # X8: the detector_confidence sort and the to_label default (15b section 7)
    ('CREATE INDEX ix_detections_confidence ON detections (project_id, analyser_id, confidence DESC NULLS LAST, item_key DESC)'),
    # X31, X32: the blur sort; the detector_class_name sort, filter and capped count
    ('CREATE INDEX ix_detections_blur ON detections (project_id, analyser_id, blur_lap_ratio, item_key)'),
    ('CREATE INDEX ix_detections_class_name ON detections (project_id, analyser_id, class_name, item_key)'),
    # X9: indexed_at sorts as insert order, every photo walk (shapes 24, 51, 55, 58)
    ('CREATE INDEX ix_photos_project_photo ON photos (project_id, photo_key)'),
    # X10: ingest status (14 days), new photos since (shapes 31d, 79); insert-ordered time
    ('CREATE INDEX ix_photos_created_brin ON photos USING brin (created_at)'),
    # X11: shape 31a
    ('CREATE INDEX ix_photos_source_identifier ON photos (project_id, source_identifier) WHERE source_identifier IS NOT NULL'),
    # X12: shapes 31b, 31c and the file_name sort of 24
    ('CREATE INDEX ix_photos_storage_key ON photos (project_id, storage_key, photo_key)'),
    # X13: taken_at sorts (shape 24)
    ('CREATE INDEX ix_photo_capture_taken ON photo_capture (project_id, taken_local DESC NULLS LAST, photo_key DESC)'),
    # X14: the map and the geo filter (shapes 30, 24)
    ('CREATE INDEX ix_photo_capture_location ON photo_capture USING gist (point(lon, lat)) WHERE lat IS NOT NULL'),
    # X15: the region worker's poll (shape 49)
    ("CREATE INDEX ix_item_region_results_pending ON item_region_results (project_id, item_key) WHERE status IN ('pending_detection', 'pending_verification')"),
    # X16: failed and pending re-runs (shapes 55, 79)
    ("CREATE INDEX ix_analysis_ledger_open ON analysis_ledger (project_id, kind, photo_key) WHERE state <> 'done'"),
    # X17: undo of an adoption or a propagation
    ('CREATE INDEX ix_class_opinions_op ON class_opinions (op_id) WHERE op_id IS NOT NULL'),
    # X18: shape 18
    ('CREATE INDEX ix_class_opinions_raw_label ON class_opinions (project_id, raw_label) WHERE raw_label IS NOT NULL'),
    # X19: shapes 17, 19
    ("CREATE INDEX ix_class_opinions_proposed ON class_opinions (project_id, proposed_class) WHERE outcome = 'new_class_pending'"),
    # X20: the mistakenness and uniqueness sorts
    ('CREATE INDEX ix_item_scores_score ON item_scores (project_id, kind, score DESC, item_key DESC)'),
    # X21: the disagreements default sort (shapes 2, 56)
    ('CREATE INDEX ix_probe_predictions_entropy ON probe_predictions (project_id, entropy, item_key)'),
    # X24: the unlabeled_count sorts and the label_state filter (shape 24)
    ('CREATE INDEX ix_photo_counts_unlabeled ON photo_counts (project_id, unlabeled DESC, photo_key DESC)'),
    # X28 to X30: created_at, crop_area_norm and crop_rank_in_image sorts
    ('CREATE INDEX ix_items_created ON items (project_id, created_at DESC, crop_id DESC)'),
    ('CREATE INDEX ix_items_sort_area ON items (project_id, sort_area, crop_id)'),
    ('CREATE INDEX ix_items_sort_rank ON items (project_id, sort_rank, crop_id)'),
)  # fmt: skip


def index_name(statement: str) -> str:
    """The name a ``CREATE INDEX`` statement gives."""
    return statement.split()[2]


# X1 and X2 lead with project_id and are not partial, so they serve the lookup a project delete's
# cascade needs; the plain foreign-key index of 0010 is redundant (15a section 2.6)
DROPPED_INDEXES = ('ix_item_state_project_id',)

COLUMN_STATEMENTS: tuple[str, ...] = (
    # copies of item_state.area and rank, written by store_states only when they change, so the sort
    # indexes X29 and X30 sit where a label writes nothing (15a section 2.3); the default 0 lets an
    # item be inserted before its first fold, which writes both
    (
        'ALTER TABLE items ADD COLUMN sort_area real NOT NULL DEFAULT 0, '
        'ADD COLUMN sort_rank smallint NOT NULL DEFAULT 0'
    ),
    # fold outputs that summary keys and review tabs count (15a section 2.4)
    (
        'ALTER TABLE item_state ADD COLUMN detector_class_name text NULL, '
        'ADD COLUMN detector_confidence real NULL, ADD COLUMN vlm_confidence text NULL, '
        'ADD COLUMN vlm_class_empty boolean NOT NULL DEFAULT false'
    ),
    # the analyser of the detection that gives the object's box (chapter 2 interface, section 10.9);
    # analysers rows are never deleted (trigger analysers_immutable), so the key needs no index
    (
        'ALTER TABLE item_state ADD COLUMN detector_analyser_id integer NULL '
        'CONSTRAINT fk_item_state_detector_analyser_id_analysers REFERENCES analysers(analyser_id)'
    ),
)

STATISTICS_STATEMENTS: tuple[str, ...] = (
    (
        'CREATE STATISTICS st_item_state_class (dependencies, mcv) '
        'ON class_id, class_source, class_validated, excluded, holdout FROM item_state'
    ),
    # a registry of up to 1,000 classes in the most-common-values list
    'ALTER TABLE item_state ALTER COLUMN class_id SET STATISTICS 1000',
)

# 15a section 2.6, "fillfactor" table: room on the page so a machine-only change can stay HOT
FILLFACTOR_TABLES = (
    'item_state', 'box_state', 'items', 'class_opinions', 'item_region_results',
    'probe_predictions', 'item_scores', 'item_projections', 'assist_answers', 'analysis_ledger',
)  # fmt: skip
FILLFACTOR = 90
