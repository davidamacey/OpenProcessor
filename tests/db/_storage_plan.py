"""The objects of docs/design/v070_rebuild/15a_storage_schema.md sections 2 and 8, written by hand.

Written out from the plan, not read from the models or the migration, so a model and a migration
that drift together still fail. The offline tests compare the models and the rendered migration
with these sets; the database tests compare the migrated database.
"""

from __future__ import annotations

import _accounts_plan as accounts
import _backup_plan as backup
import _camera_clock_plan as camera_clock
import _captions_plan as captions
import _class_former_names_plan as former_names
import _colour_plan as colour
import _culling_plan as culling
import _db_audit_plan as db_audit
import _erasure_redrive_plan as erasure_redrive
import _graph_schema_plan as graph
import _library9_plan as library9
import _library_advanced_plan as advanced
import _library_plan as library
import _memories8_plan as memories8
import _memory_event_plan as memory_event
import _motion_plan as motion
import _phone2_plan as phone2
import _phone_chain_floor_plan as phone_chain_floor
import _phone_pairing_plan as phone_pairing
import _phone_pass_plan as phone_pass
import _phone_plan as phone
import _phone_uploads_plan as phone_uploads
import _photo_source_version_plan as photo_source_version
import _place_parents_plan as place_parents
import _playable_attempts_plan as playable_attempts
import _prints_plan as prints
import _privacy_reads_plan as privacy_reads
import _share_reservation_plan as reservations
import _unused_schema_plan as unused
import _video_plan as video14
import _video_processing_plan as video_processing
import _video_start_offset_plan as video_start_offset
import _video_still_boxes_plan as still_boxes
import _video_track_vectors_plan as track_vectors


def _columns(text: str) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for line in text.strip().splitlines():
        table, _, names = line.partition(':')
        out[table.strip()] = tuple(names.split())
    return out


# table: columns in plan order (15a sections 2.1 to 2.5 and 8)
COLUMNS = _columns(
    """
analysers: analyser_id kind name version config_sha256 config_ref created_at
claim_kinds: kind subject_kind layer pins_geometry asserts_object
photos: photo_key project_id image_id imohash content_sha256 storage_key size_bytes width height frame source_state decode_route source source_identifier ingest_run_tag ingest_job_id ingest_request_id client_metadata created_at
photo_provenance: provenance_key photo_key project_id kind import_id combine_job_id dataset_split source_stem stratum hard_negative label_state negative_for origin_project_slug origin_image_id created_at
items: item_key project_id photo_key crop_id box_seq geometry_seq region_seq created_at
entities: entity_key project_id entity_id kind analyser_id cluster_uid geonames_id created_at
claims: claim_id project_id at actor_kind actor actor_user_id op_id kind subject_kind photo_key subject_crop_id subject_box_id subject_face_id subject_pair_id subject_video_key subject_entity_key subject_bbox subject_machine_bbox subject_frame subject_key_hint withdraws_claim_id payload
analysis_ledger: photo_key project_id kind analyser_id state reason updated_at
photo_capture: photo_key project_id analyser_id taken_local taken_utc offset_minutes time_source offset_source time_precision camera_make camera_model lens_model focal_length_mm focal_length_35mm orientation exif_status has_location lat lon altitude_m location_accuracy_m heading_deg location_precision burst_id
detections: detection_key project_id photo_key item_key analyser_id bbox class_name class_id confidence proposal_name blur_lap_var blur_lap_ratio blur_full_var prompt mask_polygon import_id created_at
class_opinions: item_key project_id source analyser_id class_name class_id_hint outcome confidence confidence_cat raw_label raw_label_conf raw_class proposed_class empty_reason via op_id import_id created_at
raw_label_clusters: project_id raw_label analyser_id label_cluster_id cluster_name distance
item_region_results: item_key project_id analyser_id status reason verified verified_at verifier verifier_version auto_confirmed visible skip_verify gate_skip detector_chain set_complete detected_at
region_boxes: box_key project_id item_key box_id analyser_id region_seq bbox state score detector detector_version source confidence rejection_reason detected_at import_id
box_texts: box_key project_id reader analyser_id text text_raw text_frame invalid confidence conf_char_min jurisdiction jurisdiction_conf
text_lines: line_key project_id photo_key item_key analyser_id seq text text_raw box_norm polygon det_score rec_score rel_height language
probe_predictions: item_key project_id analyser_id class_name class_id_hint entropy confidence margin scored_at
item_scores: item_key project_id kind analyser_id score scored_at
item_projections: item_key project_id analyser_id x y
assist_answers: item_key project_id analyser_id run_id run_created_at class_name class_confidence attributes box_attributes
item_notes: note_key project_id item_key kind analyser_id import_id body created_at
faces: face_key project_id photo_key face_id analyser_id person_item_key bbox landmarks det_score quality yaw_deg eyes_open side_px
vector_gaps: space_id project_id subject_key reason
item_state: item_key project_id photo_key crop_id bbox area rank geometry_source geometry_revision class_id class_source label_source class_validated class_unresolved class_labeled_at class_confidence class_claim_id class_op_id class_opinion_source vlm_suggestion_dismissed needs_new_class probe_dismissed_class excluded excluded_reason excluded_at holdout review_dismissed_at audit_sample audit_outcome combine_conflict import_ids region_status region_validated region_verifier region_label_source region_count region_rejected_count region_max_score region_revision region_set_complete region_seen_seq geometry_pinned moved_partition_id moved_cluster_uid created_at updated_at
box_state: box_row_key project_id item_key box_id box_key bbox state score detector detector_version source bbox_correct confidence rejection_reason text text_source text_choice text_disagreement text_fold ordinal detected_at
entity_edges: entity_key project_id subject_kind subject_key analyser_id weight
entity_state: entity_key project_id kind name name_key parent_key path description cover_photo_key sort hidden merged_into state member_count revision updated_at
membership_state: entity_key project_id subject_kind subject_key source position weight
face_state: face_key project_id person_entity_key person_state assign_score assign_source
photo_state: photo_key project_id taken_local taken_utc time_source lat lon location_source favourite pick hidden archived trashed_at title caption stack_pick_group revision updated_at
photo_files: photo_key project_id role storage_key size_bytes content_sha256 source_state
photo_derivatives: photo_key project_id analyser_id thumbhash aspect grid_key at
photo_signals: photo_key project_id analyser_id sharpness exposure aesthetic utility_class
photo_places: photo_key project_id analyser_id geonames_id country_code admin1 admin2 locality
erasure_jobs: id project_id subject_kind photo_keys entity_key state counts job_id created_at finished_at
"""
)  # fmt: skip

TABLES = set(COLUMNS)

# Deployment catalogs: no project column, no row-level security.
UNPROTECTED = {'analysers', 'claim_kinds'}

# The gallery tables of 15a section 2.5: created now, filled in phase 5.
GALLERY_TABLES = {
    'entities', 'entity_edges', 'entity_state', 'membership_state', 'face_state', 'photo_state',
    'photo_files', 'photo_derivatives', 'photo_signals', 'photo_places',
}  # fmt: skip

POLICIES = {(t, f'p_{t}_project') for t in TABLES - UNPROTECTED}

FUNCTIONS = {'claims_append_only', 'analysers_immutable', 'op_erasure_allows'}

TRIGGERS = {('claims', 'claims_append_only'), ('analysers', 'analysers_immutable')}

# Named unique constraints (not indexes).
UNIQUE_CONSTRAINTS = {
    'uq_analysers_identity', 'uq_claim_kinds_kind_subject_kind', 'uq_photos_image_id',
    'uq_items_crop_id', 'uq_entities_entity_id', 'uq_detections_item_analyser',
    'uq_region_boxes_item_box', 'uq_faces_face_id', 'uq_box_state_item_box',
}  # fmt: skip

# Unique and partial indexes the plan names (15a sections 2.1 to 2.4).
PARTIAL_INDEXES = {
    'uq_photos_sha256', 'ix_claims_photo', 'ix_claims_entity', 'uq_claims_withdraws',
    'uq_claims_op_subject', 'ix_item_state_class_op', 'uq_entity_state_keyword',
}  # fmt: skip

NULLS_NOT_DISTINCT = {
    'uq_photo_provenance_source',
    'uq_claims_op_subject',
    'uq_entity_state_keyword',
}

PLAIN_INDEXES = {'uq_photo_provenance_source'}

# Every foreign key whose referenced row can be deleted gets an index on its referencing column
# (15a section 1, "Indexes"), unless a key already leads with it. analyser_id and the claim-kind
# keys reference rows that are never deleted. (table, column, partial)
FOREIGN_KEY_INDEXES = (
    {(t, 'project_id', False) for t in (
        'photo_provenance', 'claims', 'analysis_ledger', 'photo_capture', 'detections',
        'class_opinions', 'item_region_results', 'region_boxes', 'box_texts', 'text_lines',
        'probe_predictions', 'item_scores', 'item_projections', 'assist_answers', 'item_notes',
        'vector_gaps', 'item_state', 'box_state', 'entity_edges', 'entity_state',
        'membership_state', 'face_state', 'photo_state', 'photo_files', 'photo_derivatives',
        'photo_signals', 'photo_places', 'erasure_jobs',
    )}
    | {
        ('photos', 'ingest_job_id', True), ('photo_provenance', 'import_id', True),
        ('photo_provenance', 'combine_job_id', True), ('items', 'photo_key', False),
        ('entities', 'cluster_uid', True), ('detections', 'photo_key', False),
        ('detections', 'import_id', True), ('class_opinions', 'import_id', True),
        ('region_boxes', 'import_id', True), ('text_lines', 'photo_key', False),
        ('text_lines', 'item_key', True), ('item_notes', 'item_key', False),
        ('item_notes', 'import_id', True), ('faces', 'photo_key', False),
        ('faces', 'person_item_key', True), ('box_state', 'box_key', True),
        ('entity_state', 'parent_key', True), ('entity_state', 'cover_photo_key', True),
        ('face_state', 'person_entity_key', True), ('erasure_jobs', 'job_id', True),
    }
)  # fmt: skip

# 0019 drops four of them (a project-leading index replaces each); 0010 still made them; 0055 drops one more
FOREIGN_KEY_INDEX_NAMES = (
    {f'ix_{t}_{c}' for t, c, _ in FOREIGN_KEY_INDEXES}
    - library.DROPPED_INDEXES
    - db_audit.DROPPED_INDEXES
)

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null,
# a no action.
FOREIGN_KEYS = (
    {(t, 'project_id', 'projects', 'c') for t in TABLES - UNPROTECTED}
    | {(t, 'analyser_id', 'analysers', 'a') for t in (
        'entities', 'analysis_ledger', 'photo_capture', 'detections', 'class_opinions',
        'raw_label_clusters', 'item_region_results', 'region_boxes', 'box_texts', 'text_lines',
        'probe_predictions', 'item_scores', 'item_projections', 'assist_answers', 'item_notes',
        'faces', 'entity_edges', 'photo_derivatives', 'photo_signals', 'photo_places',
    )}
    | {
        ('photos', 'ingest_job_id', 'jobs', 'n'),
        ('photo_provenance', 'photo_key', 'photos', 'c'),
        ('photo_provenance', 'import_id', 'dataset_imports', 'c'),
        ('photo_provenance', 'combine_job_id', 'combine_runs', 'n'),
        ('items', 'photo_key', 'photos', 'c'),
        ('entities', 'cluster_uid', 'cluster_identities', 'n'),
        ('claims', 'photo_key', 'photos', 'c'),
        ('claims', 'subject_entity_key', 'entities', 'c'),
        ('claims', 'withdraws_claim_id', 'claims', 'c'),
        ('claims', 'kind', 'claim_kinds', 'a'),
        ('analysis_ledger', 'photo_key', 'photos', 'c'),
        ('photo_capture', 'photo_key', 'photos', 'c'),
        ('detections', 'photo_key', 'photos', 'c'),
        ('detections', 'item_key', 'items', 'c'),
        ('detections', 'import_id', 'dataset_imports', 'c'),
        ('class_opinions', 'item_key', 'items', 'c'),
        ('class_opinions', 'import_id', 'dataset_imports', 'c'),
        ('item_region_results', 'item_key', 'items', 'c'),
        ('region_boxes', 'item_key', 'items', 'c'),
        ('region_boxes', 'import_id', 'dataset_imports', 'c'),
        ('box_texts', 'box_key', 'region_boxes', 'c'),
        ('text_lines', 'photo_key', 'photos', 'c'),
        ('text_lines', 'item_key', 'items', 'c'),
        ('probe_predictions', 'item_key', 'items', 'c'),
        ('item_scores', 'item_key', 'items', 'c'),
        ('item_projections', 'item_key', 'items', 'c'),
        ('assist_answers', 'item_key', 'items', 'c'),
        ('item_notes', 'item_key', 'items', 'c'),
        ('item_notes', 'import_id', 'dataset_imports', 'c'),
        ('faces', 'photo_key', 'photos', 'c'),
        ('faces', 'person_item_key', 'items', 'n'),
        ('vector_gaps', 'space_id', 'embedding_spaces', 'c'),
        ('item_state', 'item_key', 'items', 'c'),
        ('box_state', 'item_key', 'items', 'c'),
        ('box_state', 'box_key', 'region_boxes', 'n'),
        ('entity_edges', 'entity_key', 'entities', 'c'),
        ('entity_state', 'entity_key', 'entities', 'c'),
        ('entity_state', 'parent_key', 'entities', 'c'),
        ('entity_state', 'cover_photo_key', 'photos', 'n'),
        ('membership_state', 'entity_key', 'entities', 'c'),
        ('face_state', 'face_key', 'faces', 'c'),
        ('face_state', 'person_entity_key', 'entities', 'n'),
        ('photo_state', 'photo_key', 'photos', 'c'),
        ('photo_files', 'photo_key', 'photos', 'c'),
        ('photo_derivatives', 'photo_key', 'photos', 'c'),
        ('photo_signals', 'photo_key', 'photos', 'c'),
        ('photo_places', 'photo_key', 'photos', 'c'),
        ('erasure_jobs', 'job_id', 'jobs', 'n'),
    }
)  # fmt: skip

# Tables whose primary key is a bigint identity column ALWAYS (15a section 1, "Keys inside").
IDENTITY_KEYS = {
    'photos': 'photo_key', 'photo_provenance': 'provenance_key', 'items': 'item_key',
    'entities': 'entity_key', 'claims': 'claim_id', 'detections': 'detection_key',
    'region_boxes': 'box_key', 'text_lines': 'line_key', 'item_notes': 'note_key',
    'faces': 'face_key', 'box_state': 'box_row_key',
}  # fmt: skip

# Tables a subject key lives in: a row of each must be reachable by erasure (15a section 8).
# (table, key column) pairs the catalogue handles by cascade from the photo or by explicit delete.
SUBJECT_KEY_COLUMNS = {
    'photo_key', 'item_key', 'box_key', 'face_key', 'entity_key', 'subject_key', 'image_id',
    'crop_id', 'face_id', 'member_id', 'subject_crop_id', 'subject_pair_id', 'subject_face_id',
    'subject_entity_key', 'person_item_key', 'person_entity_key', 'cover_photo_key',
}  # fmt: skip

CLAIM_KIND_COLUMNS = ('kind', 'subject_kind', 'layer', 'pins_geometry', 'asserts_object')

# Additive changes to tables that exist (15a section 2.1 and 2.2); the other changes to existing
# tables wait for the lane that rewrites their writers.
ADDED_COLUMNS = {
    'dataset_imports': 'dataset_name',
    'label_operations': 'dataset_import_id',
}
ADDED_FOREIGN_KEYS = {
    ('label_operations', 'dataset_import_id', 'dataset_imports', 'n'),
}
ADDED_FOREIGN_KEY_INDEXES = {
    ('label_operations', 'dataset_import_id', True),
}

# revision 0017 (S7a): the import ledger names its photo by key; image_id and item_ids are gone
ADDED_COLUMNS_0017 = {'dataset_import_images': 'photo_key'}
FOREIGN_KEYS_0017 = {('dataset_import_images', 'photo_key', 'photos', 'n')}
FK_INDEXES_0017 = {('dataset_import_images', 'photo_key', True)}

# What ``test_schema_matches_plan.py`` merges: every index the migration creates, by whether it is
# partial, and the foreign keys the catalog test reads (a composite key by its first column).
_ALL_FK_INDEXES = FOREIGN_KEY_INDEXES | ADDED_FOREIGN_KEY_INDEXES | FK_INDEXES_0017


# --- revision 0011_storage_indexes (15a section 2.6, 15b section 6.1), written by hand ---------------
# The 0010 sets above stay what ``0010`` made (the offline tests render that revision); the sets below
# are what ``0011`` adds, and ``ALL_*`` and ``COLUMNS_NOW`` are the head.

TABLES_0011 = {
    'sum_items', 'sum_review', 'sum_region', 'sum_box', 'sum_photos', 'photo_counts', 'sum_deltas',
}  # fmt: skip
COLUMNS_0011 = _columns(
    """
sum_items: project_id source class_id class_source label_source class_validated excluded holdout n
sum_review: project_id tab class_id holdout n
sum_region: project_id class_id region_status region_validated region_verifier n
sum_box: project_id detector state n
sum_photos: project_id source located n
photo_counts: photo_key project_id items labeled validated unlabeled in_holdout
sum_deltas: project_id kind delta_id source class_id class_source label_source class_validated excluded holdout tab region_status region_validated region_verifier detector state located photo_key partition_id run_id cluster_uid detector_class_name group_id n m conf_sum max_updated
"""
)  # fmt: skip
VIEWS_0011 = {
    'sum_items_now', 'sum_review_now', 'sum_region_now', 'sum_box_now', 'sum_photos_now',
    'photo_counts_now',
}  # fmt: skip

# columns the revision appends to tables that exist, in the order it adds them
ADDED_COLUMNS_0011 = {
    'items': ('sort_area', 'sort_rank'),
    'item_state': (
        'detector_class_name', 'detector_confidence', 'vlm_confidence', 'vlm_class_empty',
        'detector_analyser_id',
    ),
}  # fmt: skip
# --- revision 0016b_cluster_runs (15a section 2.3, 15b section 6.1 revisions 2 and 3), written by hand ---
TABLES_0016B = {
    'sum_cluster', 'sum_cluster_class', 'sum_cluster_review', 'sum_cluster_dup', 'sum_cluster_card',
}  # fmt: skip
COLUMNS_0016B = _columns(
    """
sum_cluster: partition_id project_id cluster_uid detector_class_name n_all n_live labelled_live validated_live max_updated_live conf_sum_live conf_n_live
sum_cluster_class: partition_id project_id cluster_uid detector_class_name class_id n
sum_cluster_review: partition_id project_id cluster_uid detector_class_name tab n
sum_cluster_dup: partition_id project_id cluster_uid detector_class_name run_id group_id n
sum_cluster_card: partition_id project_id cluster_uid n_all n_live labelled_live validated_live max_updated_live conf_sum_live conf_n_live needs_review review_n top_class_ids top_class_n top_det dup_groups
"""
)  # fmt: skip
VIEWS_0016B = {
    'sum_cluster_now', 'sum_cluster_class_now', 'sum_cluster_review_now', 'sum_cluster_dup_now',
}  # fmt: skip
VIEWS_NOW = VIEWS_0011 | VIEWS_0016B | library.VIEWS
# X22 keeps the name of the 02d index it replaces (``ix_cluster_memberships_cluster``); X23 and the
# detector form of P7 are plain; the two sum_deltas indexes are partial (a cluster kind's rows only)
PLAIN_INDEXES_0016B = {'ix_cluster_memberships_score', 'ix_sum_cluster_det'}
PARTIAL_INDEXES_0016B = {'ix_sum_deltas_cluster', 'ix_sum_deltas_run_id'}
# the project foreign key of each new table, and the cascade of sum_deltas.run_id (partial index above)
FK_INDEXES_0016B = {(t, 'project_id', False) for t in TABLES_0016B} | {
    ('sum_cluster_dup', 'run_id', False)
}
POLICIES_0016B = {(t, f'p_{t}_project') for t in TABLES_0016B}
FOREIGN_KEYS_0016B = (
    {(t, 'project_id', 'projects', 'c') for t in TABLES_0016B}
    | {(t, 'partition_id', 'cluster_partitions', 'c') for t in TABLES_0016B}
    | {
        ('sum_cluster_dup', 'run_id', 'near_dup_runs', 'c'),
        ('sum_deltas', 'partition_id', 'cluster_partitions', 'c'),
        ('sum_deltas', 'run_id', 'near_dup_runs', 'c'),
    }
)

# revision 0017a (S7b-i): the photos of one export, and the two partial indexes of the protection read
TABLES_0017A = {'dataset_export_photos'}
COLUMNS_0017A = _columns('dataset_export_photos: export_id project_id photo_key')
PLAIN_INDEXES_0017A = {'ix_dataset_export_photos_project_id', 'ix_dataset_export_photos_photo_key'}
PARTIAL_INDEXES_0017A = {'ix_training_runs_dataset_export_id', 'ix_models_training_run_id'}
POLICIES_0017A = {(t, f'p_{t}_project') for t in TABLES_0017A}
FOREIGN_KEYS_0017A = {
    ('dataset_export_photos', 'export_id', 'dataset_exports', 'c'),
    ('dataset_export_photos', 'project_id', 'projects', 'c'),
    ('dataset_export_photos', 'photo_key', 'photos', 'c'),
}

# revision 0017c (S7a-3): who decided a claim a combine carried in from its source project (15a 3.5)
ADDED_COLUMNS_0017C = {'claims': ('carried_actor_kind',)}
NAMED_CHECKS_0017C = {'ck_claims_carried_actor_kind'}
# revision 0019 (chapter 4, G0a): the columns it appends; written out in _library_plan.py
ADDED_COLUMNS_0019 = library.ADDED_COLUMNS
ADDED_COLUMNS_0019A = {'entities': ('machine_name',)}
# revision 0020 (chapter 5, B0a): the columns it appends and drops; written out in _library_advanced_plan.py
ADDED_COLUMNS_0020 = advanced.ADDED_COLUMNS
# revision 0020a: the stored verdict of the metadata utility rule
ADDED_COLUMNS_0020A = {'photo_state': ('utility_by_metadata',)}
DROPPED_COLUMNS_0020 = advanced.DROPPED_COLUMNS
# revision 0026 (chapter 8, B8): the columns it appends to existing tables; written out in _memories8_plan.py
ADDED_COLUMNS_0024 = memories8.ADDED_COLUMNS
# revision 0029 (lane FX4): the event reference of a memory; written out in _memory_event_plan.py
ADDED_COLUMNS_0027 = memory_event.ADDED_COLUMNS
# revision 0031 (chapter 9, lane B9): the columns it appends; written out in _library9_plan.py
ADDED_COLUMNS_0031 = library9.ADDED_COLUMNS
# revision 0037 (chapter 14, lane B14): the columns it appends; written out in _video_plan.py
ADDED_COLUMNS_0037 = video14.ADDED_COLUMNS
# revision 0031 also drops NOT NULL on these columns (a drawn or imported face has no detection)
NULLABLE_SINCE_0031 = {'faces': ('landmarks', 'det_score')}

_COLUMNS_BEFORE_0024 = {
    **{
        t: (
            *(x for x in c if x not in DROPPED_COLUMNS_0020.get(t, ())),
            *ADDED_COLUMNS_0011.get(t, ()),
            *ADDED_COLUMNS_0017C.get(t, ()),
            *ADDED_COLUMNS_0019.get(t, ()),
            *ADDED_COLUMNS_0019A.get(t, ()),
            *ADDED_COLUMNS_0020.get(t, ()),
            *ADDED_COLUMNS_0020A.get(t, ()),
        )
        for t, c in COLUMNS.items()
    },
    **{t: (*c, *ADDED_COLUMNS_0019.get(t, ())) for t, c in COLUMNS_0011.items()},
    **COLUMNS_0016B,
    **COLUMNS_0017A,
    **{t: (*c, *library.later_columns(t)) for t, c in library.COLUMNS.items()},
    **library.COLUMNS_ERASED_ORIGINALS,
    **advanced.COLUMNS,
}
_COLUMNS_THROUGH_0035 = {
    **{
        t: (
            *c,
            *ADDED_COLUMNS_0024.get(t, ()),
            *ADDED_COLUMNS_0027.get(t, ()),
            *ADDED_COLUMNS_0031.get(t, ()),
        )
        for t, c in _COLUMNS_BEFORE_0024.items()
    },
    **{t: (*c, *ADDED_COLUMNS_0031.get(t, ())) for t, c in memories8.COLUMNS.items()},
    **library9.COLUMNS,
    **prints.COLUMNS,
    **backup.COLUMNS,
}
# revision 0036 (chapter 13, B13): the seven uuid attribution columns become person keys at the end of their table
ADDED_COLUMNS_0036 = {
    **{t: (new,) for t, (_, new) in accounts.SEAM_COLUMNS.items()},
    **accounts.ADDED_COLUMNS,
}
FOREIGN_KEYS_0036 = {(t, new, 'users', 'a') for t, (_, new) in accounts.SEAM_COLUMNS.items()}

# revision 0045: the version of the file a photo's content came from
ADDED_COLUMNS_0045 = photo_source_version.ADDED_COLUMNS
# revision 0047: the flag that a photo's colours were counted (the colours are rows of their own table)
ADDED_COLUMNS_0047 = colour.ADDED_COLUMNS
# revision 0048: the HDR kind of a capture
ADDED_COLUMNS_0048 = phone2.ADDED_COLUMNS
# revision 0051: why an event or trip counts as away
ADDED_COLUMNS_0051 = graph.ADDED_COLUMNS
# revision 0056: a prepared copy's attempt count and the digest of the facts it started at
ADDED_COLUMNS_0056 = playable_attempts.ADDED_COLUMNS
# revision 0061: where a video's presentation starts on its container's timeline
ADDED_COLUMNS_0061 = video_start_offset.ADDED_COLUMNS
# revision 0077: a video's own choice and what its stored frames were made with
ADDED_COLUMNS_0077 = video_processing.ADDED_COLUMNS
# revision 0078: the key points of a pose item
ADDED_COLUMNS_0078 = {'detections': ('keypoints',)}
# revision 0079: a kept still's hash, a still box's track and a copied still's time
ADDED_COLUMNS_0079 = still_boxes.ADDED_COLUMNS
# revision 0080: the integer key of an object track
ADDED_COLUMNS_0080 = track_vectors.ADDED_COLUMNS
# revision 0082: the six display actions of the privacy row (and the plate readings and places of a video's tables)
ADDED_COLUMNS_0082 = privacy_reads.ADDED_COLUMNS
# revision 0085: the two face scores that replace eyes_open (the 0010 plan above keeps the column 0010 made)
ADDED_COLUMNS_0085 = culling.ADDED_COLUMNS
# revision 0087: a box's exposure shares (and a region box's sharpness)
ADDED_COLUMNS_0087 = {
    'detections': ('exposure_dark', 'exposure_bright'),
    'region_boxes': ('sharpness', 'exposure_dark', 'exposure_bright'),
}
# revision 0088: the stored digest of a capture's camera body
ADDED_COLUMNS_0088 = camera_clock.ADDED_COLUMNS
# revision 0092: the stored look-alike key of a photo's plate reading
ADDED_COLUMNS_0092 = {'box_state': ('text_key',)}
# revision 0108: how far an erasure reached and who asked (its foreign key is compared with 0036's)
ADDED_COLUMNS_0108 = erasure_redrive.ADDED_COLUMNS
FOREIGN_KEYS_0108 = erasure_redrive.FOREIGN_KEYS
# revision 0111: the person a regroup gave a person's faces to, with its foreign key and partial index
ADDED_COLUMNS_0111 = {'entities': ('successor_key',)}
FOREIGN_KEYS_0111 = {('entities', 'successor_key', 'entities', 'n')}
FOREIGN_KEY_INDEXES_0111 = {'ix_entities_successor_key'}
# revision 0114: the corners of a rotated box
ADDED_COLUMNS_0114 = {'detections': ('obb',)}
# stored generated columns: the database writes them, no writer puts them in an insert
GENERATED_COLUMNS = {'box_state': ('text_key',)}


def _after_0041(table: str, columns: tuple[str, ...]) -> tuple[str, ...]:
    """``columns`` after revision 0037 appends its columns (0037b drops two again, 0041 re-keys the prepared
    copies): the revisions run in the order 0036 (accounts), 0037, 0037b, 0041, so a column 0036 appends comes
    before 0037's."""
    added = (
        *accounts.seamed(table, columns),
        *ADDED_COLUMNS_0037.get(table, ()),
        *motion.ADDED_COLUMNS.get(table, ()),
        *place_parents.ADDED_COLUMNS.get(table, ()),  # 0043
        *ADDED_COLUMNS_0045.get(table, ()),  # 0045
        *ADDED_COLUMNS_0047.get(table, ()),  # 0047
        *ADDED_COLUMNS_0048.get(table, ()),  # 0048
        *ADDED_COLUMNS_0051.get(table, ()),  # 0051
        *ADDED_COLUMNS_0056.get(table, ()),  # 0056
        *ADDED_COLUMNS_0061.get(table, ()),  # 0061
        *ADDED_COLUMNS_0077.get(table, ()),  # 0077
        *ADDED_COLUMNS_0078.get(table, ()),  # 0078
        *ADDED_COLUMNS_0079.get(table, ()),  # 0079
        *ADDED_COLUMNS_0080.get(table, ()),  # 0080
        *ADDED_COLUMNS_0082.get(table, ()),  # 0082
        *ADDED_COLUMNS_0085.get(table, ()),  # 0085
        *ADDED_COLUMNS_0087.get(table, ()),  # 0087
        *ADDED_COLUMNS_0088.get(table, ()),  # 0088
        *ADDED_COLUMNS_0092.get(table, ()),  # 0092
        *ADDED_COLUMNS_0108.get(table, ()),  # 0108
        *ADDED_COLUMNS_0111.get(table, ()),  # 0111
        *ADDED_COLUMNS_0114.get(table, ()),  # 0114
    )
    dropped = (
        *video14.DROPPED_COLUMNS_0037B.get(table, ()),
        *motion.DROPPED_COLUMNS.get(table, ()),
        *colour.DROPPED_COLUMNS.get(table, ()),  # 0047 moves the colours to their own table
        *culling.DROPPED_COLUMNS.get(table, ()),  # 0085 replaces eyes_open with two scores
        *unused.DROPPED_COLUMNS.get(table, ()),  # 0098 drops what no code reads or writes
    )
    renamed_table, old, new = privacy_reads.RENAMED_COLUMN  # 0082 renames a column in place
    return tuple(
        new if (table, c) == (renamed_table, old) else c for c in added if c not in dropped
    )


COLUMNS_NOW = {
    **{t: _after_0041(t, c) for t, c in _COLUMNS_THROUGH_0035.items()},
    **video14.COLUMNS,
    'video_frames': (*video14.COLUMNS['video_frames'], *ADDED_COLUMNS_0079['video_frames']),
    # revision 0080 appends the track key to the object tracks, then 0082 the places of a track
    'video_object_tracks': (
        *video14.COLUMNS['video_object_tracks'],
        *ADDED_COLUMNS_0080['video_object_tracks'],
        *ADDED_COLUMNS_0082['video_object_tracks'],
    ),
    **still_boxes.COLUMNS,
    # revision 0082 appends to the boxes of a kept still
    'video_still_boxes': (
        *still_boxes.COLUMNS['video_still_boxes'],
        *ADDED_COLUMNS_0082['video_still_boxes'],
    ),
    **privacy_reads.COLUMNS,
    **phone_uploads.COLUMNS,  # 0091
    **culling.COLUMNS,
    **captions.COLUMNS,  # 0102
    **former_names.COLUMNS,  # 0112
    **reservations.COLUMNS,  # 0115
    **camera_clock.COLUMNS,
    **motion.COLUMNS,
    **{
        t: (
            *c,
            *phone_chain_floor.ADDED_COLUMNS.get(t, ()),  # 0063
            *phone_pairing.ADDED_COLUMNS.get(t, ()),  # 0064
            *phone_pass.ADDED_COLUMNS.get(t, ()),  # 0083
        )
        for t, c in phone.COLUMNS.items()
    },  # 0039
    **colour.COLUMNS,  # 0047
    **phone2.COLUMNS,  # 0048
    **graph.COLUMNS,  # 0051
}
# revision 0109 appends when a music track's analysis was last tried
COLUMNS_NOW['music_tracks'] = (*COLUMNS_NOW['music_tracks'], 'analysis_attempted_at')
TABLES_NOW = (
    TABLES
    | TABLES_0011
    | TABLES_0016B
    | TABLES_0017A
    | library.TABLES
    | library.TABLES_0019F
    | advanced.TABLES
    | memories8.TABLES
    | library9.TABLES
    | prints.TABLES
    | video14.TABLES
    | still_boxes.TABLES
    | privacy_reads.TABLES
    | phone_uploads.TABLES
    | culling.TABLES
    | captions.TABLES  # 0102
    | former_names.TABLES  # 0112
    | reservations.TABLES  # 0115
    | camera_clock.TABLES
    | motion.TABLES
    | backup.TABLES
    | phone.TABLES
    | colour.TABLES
    | phone2.TABLES
    | graph.TABLES
)

# the index each read needs (15a section 2.6, X-numbers in the migration); partial or plain
PARTIAL_INDEXES_0011 = {
    'ix_item_state_review_confidence', 'ix_item_state_detector', 'ix_box_state_text',
    'ix_photos_source_identifier', 'ix_photo_capture_location', 'ix_item_region_results_pending',
    'ix_analysis_ledger_open', 'ix_class_opinions_op', 'ix_class_opinions_raw_label',
    'ix_class_opinions_proposed',
}  # fmt: skip
PARTIAL_INDEXES_0012 = {'ix_photos_run_tag'}  # the photos of one upload run (ingest status)
# revision 0014: the audit report's verdict scan (S2b): sampled, validated, judged items only
PARTIAL_INDEXES_0014 = {'ix_item_state_audit_report'}
# revision 0014: the to_label queue's default sort (S2b, detector_confidence DESC); plain, because that
# queue's predicate is built by the reader, not fixed by the index
PLAIN_INDEXES_0014 = {'ix_item_state_detector_confidence'}
# revision 0015: the live duplicate verdicts of a project and their page, newest first (S5 ruling 3)
PARTIAL_INDEXES_0015 = {'ix_claims_dup_verdict'}
# revision 0016: the region stage's gate-skipped count, only the skipped results (S4a ruling 14)
PARTIAL_INDEXES_0016 = {'ix_item_region_results_gate_skip'}
# revision 0017: undo's keyset walk over an import's photos (S7a), (import_id, provenance_key)
PARTIAL_INDEXES_0017 = {'ix_photo_provenance_import_walk'}
# revision 0017e (S7c): "Left out by you" and its capped count read the excluded rows of one reason
PARTIAL_INDEXES_0017E = {'ix_item_state_excluded_reason'}
# revision 0017f (FX-HB): the held-back count, the items a protection clause keeps from an accept
PARTIAL_INDEXES_0017F = {'ix_item_state_held_back'}
# revision 0018b (FX-P1M2): the adopt census, unclassed items by the detector's label
PARTIAL_INDEXES_0018B = {'ix_item_state_adoptable'}
# revision 0018c: the rejected statuses of the regions queue, items with a rejected box still open
PARTIAL_INDEXES_0018C = {'ix_item_state_region_rejected'}
# revision 0019i (FX-IX2): the nullable sorts of the item list, rows with a value and rows without one
PARTIAL_INDEXES_0019I = {
    'ix_item_state_class_confidence', 'ix_item_state_class_confidence_missing',
    'ix_item_state_detector_class', 'ix_item_state_detector_class_missing',
    'ix_item_state_detector_confidence_missing',
}  # fmt: skip
# revision 0019b (ER-a): the erasure runner's delete of a chunk's source files by image_id
PLAIN_INDEXES_0019B = {'ix_ingest_source_files_image'}
PLAIN_INDEXES_0011 = {
    'ix_item_state_updated', 'ix_item_state_class_updated', 'ix_item_state_photo_rank',
    'ix_box_state_detector_state', 'ix_box_state_state', 'ix_box_state_detector',
    'ix_detections_confidence', 'ix_detections_blur', 'ix_detections_class_name',
    'ix_photos_project_photo', 'ix_photos_created_brin', 'ix_photos_storage_key',
    'ix_photo_capture_taken', 'ix_item_scores_score', 'ix_probe_predictions_entropy',
    'ix_photo_counts_unlabeled', 'ix_items_created', 'ix_items_sort_area', 'ix_items_sort_rank',
}  # fmt: skip
# X1 and X2 lead with project_id and are not partial: the plain foreign-key index is redundant
DROPPED_INDEXES_0011 = {'ix_item_state_project_id'}

POLICIES_0011 = {(t, f'p_{t}_project') for t in TABLES_0011}
FOREIGN_KEYS_0011 = {(t, 'project_id', 'projects', 'c') for t in TABLES_0011} | {
    ('photo_counts', 'photo_key', 'photos', 'c'),
    ('item_state', 'detector_analyser_id', 'analysers', 'a'),
}
IDENTITY_KEYS_0011 = {'sum_deltas': 'delta_id'}

# The owner-read search copies in schema txt (15a X7 and X25, 15b section 8, revision 3.1): one row per
# item, deleted with the item and with the project (15a section 8 erasure table); not part of TABLES
# because the schema comparisons read schema public.
TXT_COPIES = ('item_box_text', 'item_line_text')
POLICIES_TXT = {(t, f'p_{t}_project') for t in TXT_COPIES}
FOREIGN_KEYS_TXT = {
    (f'txt.{t}', column, ref, 'c')
    for t in TXT_COPIES
    for column, ref in (('item_key', 'items'), ('project_id', 'projects'))
}

ALL_PARTIAL_INDEXES = (
    PARTIAL_INDEXES
    | {f'ix_{t}_{c}' for t, c, partial in _ALL_FK_INDEXES if partial}
    | PARTIAL_INDEXES_0011
    | PARTIAL_INDEXES_0012
    | PARTIAL_INDEXES_0014
    | PARTIAL_INDEXES_0015
    | PARTIAL_INDEXES_0016
    | PARTIAL_INDEXES_0016B
    | PARTIAL_INDEXES_0017
    | PARTIAL_INDEXES_0017A
    | PARTIAL_INDEXES_0017E
    | PARTIAL_INDEXES_0017F
    | PARTIAL_INDEXES_0018B
    | PARTIAL_INDEXES_0018C
    | PARTIAL_INDEXES_0019I
)
ALL_PLAIN_INDEXES = (
    (
        PLAIN_INDEXES
        | {f'ix_{t}_{c}' for t, c, partial in _ALL_FK_INDEXES if not partial}
        | PLAIN_INDEXES_0011
        | PLAIN_INDEXES_0014
        | PLAIN_INDEXES_0016B
        | {f'ix_{t}_{c}' for t, c, _ in FK_INDEXES_0016B}
        | PLAIN_INDEXES_0017A
        | PLAIN_INDEXES_0019B
    )
    - DROPPED_INDEXES_0011
    - library.DROPPED_INDEXES
    - db_audit.DROPPED_INDEXES
)
ALL_FOREIGN_KEYS = (
    FOREIGN_KEYS
    | ADDED_FOREIGN_KEYS
    | FOREIGN_KEYS_0011
    | FOREIGN_KEYS_TXT
    | FOREIGN_KEYS_0016B
    | FOREIGN_KEYS_0017
    | FOREIGN_KEYS_0017A
)

# --- revision 0012_ingest_cutover (15c S1a-ii; chapter 2 interface section 10.10), written by hand ---
# The closed set of analysers.kind gains 'renditions' (the CHECK is dropped and made again); the
# fence it put on image_contents went with the table (0019h_drop_core_globals).
ANALYSER_KINDS_0012 = (
    'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
    'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
    'raw_label_clustering', 'import', 'renditions',
)  # fmt: skip
NAMED_CHECKS_0012 = {'ck_analysers_kind'}
