-- alembic upgrade 0009_ingest_retry_at:0010_storage_record --sql (offline, postgresql)
BEGIN;

DO $$
DECLARE
  hint constant text := 'run the db-migrate step (python -m scripts.db.migrate upgrade), whose bootstrap (src/db/roles.py prepare_database) runs as the superuser';
  owner_name text;
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm') THEN
    RAISE EXCEPTION 'extension pg_trgm is not installed in database %: needed for the trigram indexes of text search (15a section 2.6); %', current_database(), hint
      USING ERRCODE = 'undefined_object';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
    RAISE EXCEPTION 'extension vector is not installed in database %: needed for the per-space vector tables (15a section 6); the pinned pgvector/pgvector image ships it; %', current_database(), hint
      USING ERRCODE = 'undefined_object';
  END IF;
  SELECT nspowner::regrole::text INTO owner_name FROM pg_namespace WHERE nspname = 'vec';
  IF owner_name IS NULL THEN
    RAISE EXCEPTION 'schema vec does not exist in database %: the owner role has no CREATE on the database, so it cannot make it; %', current_database(), hint
      USING ERRCODE = 'undefined_schema';
  ELSIF owner_name <> current_user THEN
    RAISE EXCEPTION 'schema vec is owned by %, not by the migration role %: it could not grant on it; %', owner_name, current_user, hint
      USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'op_vector') THEN
    RAISE EXCEPTION 'role op_vector does not exist: it makes the per-space vector tables (15a section 6.1) and only a superuser can create it; %', hint
      USING ERRCODE = 'undefined_object';
  END IF;
END $$;

CREATE TABLE analysers (
  analyser_id integer GENERATED ALWAYS AS IDENTITY,
  kind text NOT NULL,
  name text NOT NULL,
  version text NOT NULL,
  config_sha256 text NOT NULL,
  config_ref jsonb NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_analysers PRIMARY KEY (analyser_id),
  CONSTRAINT uq_analysers_identity UNIQUE (kind, name, version, config_sha256),
  CONSTRAINT ck_analysers_kind CHECK (kind IN ('detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe', 'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist', 'raw_label_clustering', 'import'))
);

CREATE TABLE claim_kinds (
  kind text NOT NULL,
  subject_kind text NOT NULL,
  layer text NOT NULL,
  pins_geometry boolean NOT NULL,
  asserts_object boolean NOT NULL,
  CONSTRAINT pk_claim_kinds PRIMARY KEY (kind),
  CONSTRAINT uq_claim_kinds_kind_subject_kind UNIQUE (kind, subject_kind),
  CONSTRAINT ck_claim_kinds_subject_kind CHECK (subject_kind IN ('photo', 'media', 'item', 'box', 'pair', 'face', 'entity', 'claim'))
);

CREATE TABLE photos (
  photo_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  image_id uuid NOT NULL,
  imohash bytea NOT NULL,
  content_sha256 bytea NULL,
  storage_key text NOT NULL,
  size_bytes bigint NOT NULL,
  width integer NOT NULL,
  height integer NOT NULL,
  frame smallint NOT NULL,
  source_state text NOT NULL DEFAULT 'present',
  decode_route text NOT NULL,
  source text NOT NULL,
  source_identifier text NULL,
  ingest_run_tag text NULL,
  ingest_job_id uuid NULL,
  ingest_request_id text NULL,
  client_metadata jsonb NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_photos PRIMARY KEY (photo_key),
  CONSTRAINT uq_photos_image_id UNIQUE (project_id, image_id),
  CONSTRAINT ck_photos_imohash CHECK (length(imohash) = 16),
  CONSTRAINT ck_photos_content_sha256 CHECK (content_sha256 IS NULL OR length(content_sha256) = 32),
  CONSTRAINT ck_photos_size CHECK (size_bytes >= 0),
  CONSTRAINT ck_photos_width CHECK (width > 0),
  CONSTRAINT ck_photos_height CHECK (height > 0),
  CONSTRAINT ck_photos_frame CHECK (frame BETWEEN 1 AND 8),
  CONSTRAINT ck_photos_source_state CHECK (source_state IN ('present', 'moved', 'missing')),
  CONSTRAINT fk_photos_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_photos_ingest_job_id_jobs FOREIGN KEY (ingest_job_id) REFERENCES jobs(id) ON DELETE SET NULL
);

CREATE TABLE photo_provenance (
  provenance_key bigint GENERATED ALWAYS AS IDENTITY,
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  kind text NOT NULL,
  import_id uuid NULL,
  combine_job_id uuid NULL,
  dataset_split text NULL,
  source_stem text NULL,
  stratum text NULL,
  hard_negative boolean NOT NULL DEFAULT false,
  label_state text NULL,
  negative_for text[] NOT NULL DEFAULT '{}',
  origin_project_slug text NULL,
  origin_image_id uuid NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_photo_provenance PRIMARY KEY (provenance_key),
  CONSTRAINT ck_photo_provenance_kind CHECK (kind IN ('import', 'combine')),
  CONSTRAINT ck_photo_provenance_label_state CHECK (label_state IS NULL OR label_state IN ('labeled', 'negative', 'unlabeled')),
  CONSTRAINT ck_photo_provenance_import_kind CHECK ((kind = 'import') = (import_id IS NOT NULL)),
  CONSTRAINT fk_photo_provenance_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_provenance_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_photo_provenance_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES dataset_imports(id) ON DELETE CASCADE,
  CONSTRAINT fk_photo_provenance_combine_job_id_combine_runs FOREIGN KEY (combine_job_id) REFERENCES combine_runs(job_id) ON DELETE SET NULL
);

CREATE TABLE items (
  item_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  photo_key bigint NOT NULL,
  crop_id uuid NOT NULL,
  box_seq integer NOT NULL DEFAULT 0,
  geometry_seq integer NOT NULL DEFAULT 0,
  region_seq integer NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_items PRIMARY KEY (item_key),
  CONSTRAINT uq_items_crop_id UNIQUE (project_id, crop_id),
  CONSTRAINT fk_items_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_items_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE
);

CREATE TABLE entities (
  entity_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  entity_id uuid NOT NULL DEFAULT uuidv7(),
  kind text NOT NULL,
  analyser_id integer NULL,
  cluster_uid uuid NULL,
  geonames_id integer NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_entities PRIMARY KEY (entity_key),
  CONSTRAINT uq_entities_entity_id UNIQUE (project_id, entity_id),
  CONSTRAINT ck_entities_kind CHECK (kind IN ('person', 'place', 'event', 'trip', 'album', 'keyword', 'memory')),
  CONSTRAINT fk_entities_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_entities_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id),
  CONSTRAINT fk_entities_cluster_uid_cluster_identities FOREIGN KEY (cluster_uid) REFERENCES cluster_identities(cluster_uid) ON DELETE SET NULL
);

CREATE TABLE claims (
  claim_id bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  at timestamptz NOT NULL DEFAULT now(),
  actor_kind text NOT NULL,
  actor text NOT NULL,
  actor_user_id uuid NULL,
  op_id uuid NULL,
  kind text NOT NULL,
  subject_kind text NOT NULL,
  photo_key bigint NULL,
  subject_crop_id uuid NULL,
  subject_box_id text NULL,
  subject_face_id uuid NULL,
  subject_pair_id uuid NULL,
  subject_video_key bigint NULL,
  subject_entity_key bigint NULL,
  subject_bbox real[] NULL,
  subject_machine_bbox real[] NULL,
  subject_frame smallint NULL,
  subject_key_hint bigint NULL,
  withdraws_claim_id bigint NULL,
  payload jsonb NOT NULL DEFAULT '{}',
  CONSTRAINT pk_claims PRIMARY KEY (claim_id),
  CONSTRAINT fk_claims_kind_claim_kinds FOREIGN KEY (kind, subject_kind) REFERENCES claim_kinds (kind, subject_kind),
  CONSTRAINT ck_claims_actor_kind CHECK (actor_kind IN ('human', 'import', 'combine')),
  CONSTRAINT ck_claims_subject_bbox CHECK (subject_bbox IS NULL OR cardinality(subject_bbox) = 4),
  CONSTRAINT ck_claims_subject_machine_bbox CHECK (subject_machine_bbox IS NULL OR cardinality(subject_machine_bbox) = 4),
  CONSTRAINT ck_claims_withdraw_target CHECK ((kind = 'withdraw') = (withdraws_claim_id IS NOT NULL)),
  CONSTRAINT ck_claims_item_subject CHECK (subject_kind NOT IN ('item', 'box') OR (photo_key IS NOT NULL AND subject_crop_id IS NOT NULL AND subject_bbox IS NOT NULL AND subject_frame IS NOT NULL)),
  CONSTRAINT ck_claims_box_subject CHECK (subject_kind <> 'box' OR subject_box_id IS NOT NULL),
  CONSTRAINT ck_claims_media_subject CHECK (subject_kind <> 'media' OR (photo_key IS NULL) <> (subject_video_key IS NULL)),
  CONSTRAINT fk_claims_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_claims_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_claims_subject_entity_key_entities FOREIGN KEY (subject_entity_key) REFERENCES entities(entity_key) ON DELETE CASCADE,
  CONSTRAINT fk_claims_withdraws_claim_id_claims FOREIGN KEY (withdraws_claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE
);

CREATE TABLE analysis_ledger (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  kind text NOT NULL,
  analyser_id integer NOT NULL,
  state text NOT NULL,
  reason text NULL,
  updated_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_analysis_ledger PRIMARY KEY (photo_key, kind),
  CONSTRAINT ck_analysis_ledger_state CHECK (state IN ('pending', 'done', 'failed', 'skipped')),
  CONSTRAINT fk_analysis_ledger_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_analysis_ledger_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_analysis_ledger_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE photo_capture (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  taken_local timestamp NULL,
  taken_utc timestamp NULL,
  offset_minutes smallint NULL,
  time_source text NULL,
  offset_source text NULL,
  time_precision text NULL,
  camera_make text NULL,
  camera_model text NULL,
  lens_model text NULL,
  focal_length_mm real NULL,
  focal_length_35mm real NULL,
  orientation smallint NULL,
  exif_status text NOT NULL,
  has_location boolean NOT NULL DEFAULT false,
  lat double precision NULL,
  lon double precision NULL,
  altitude_m real NULL,
  location_accuracy_m real NULL,
  heading_deg real NULL,
  location_precision text NULL,
  burst_id text NULL,
  CONSTRAINT pk_photo_capture PRIMARY KEY (photo_key),
  CONSTRAINT ck_photo_capture_position_pair CHECK ((lat IS NULL) = (lon IS NULL)),
  CONSTRAINT fk_photo_capture_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_capture_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_photo_capture_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE detections (
  detection_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  photo_key bigint NOT NULL,
  item_key bigint NOT NULL,
  analyser_id integer NOT NULL,
  bbox real[] NOT NULL,
  class_name text NULL,
  class_id integer NULL,
  confidence real NULL,
  proposal_name text NULL,
  blur_lap_var real NULL,
  blur_lap_ratio real NULL,
  blur_full_var real NULL,
  prompt text NULL,
  mask_polygon real[] NULL,
  import_id uuid NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_detections PRIMARY KEY (detection_key),
  CONSTRAINT uq_detections_item_analyser UNIQUE (item_key, analyser_id),
  CONSTRAINT ck_detections_bbox CHECK (cardinality(bbox) = 4),
  CONSTRAINT fk_detections_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_detections_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_detections_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_detections_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id),
  CONSTRAINT fk_detections_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES dataset_imports(id) ON DELETE CASCADE
);

CREATE TABLE class_opinions (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  source text NOT NULL,
  analyser_id integer NOT NULL,
  class_name text NULL,
  class_id_hint integer NULL,
  outcome text NOT NULL,
  confidence real NULL,
  confidence_cat text NULL,
  raw_label text NULL,
  raw_label_conf real NULL,
  raw_class text NULL,
  proposed_class text NULL,
  empty_reason text NULL,
  via text NULL,
  op_id uuid NULL,
  import_id uuid NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_class_opinions PRIMARY KEY (item_key, source),
  CONSTRAINT ck_class_opinions_source CHECK (source IN ('classifier', 'vlm', 'assist_propagated', 'import_suggestion', 'adopted_detector', 'open_vocab_target')),
  CONSTRAINT ck_class_opinions_outcome CHECK (outcome IN ('matched', 'unmatched', 'new_class_pending', 'reclassified', 'empty', 'low_conf', 'model')),
  CONSTRAINT ck_class_opinions_import_source CHECK ((source = 'import_suggestion') = (import_id IS NOT NULL)),
  CONSTRAINT ck_class_opinions_operation_source CHECK (source NOT IN ('assist_propagated', 'adopted_detector') OR op_id IS NOT NULL),
  CONSTRAINT fk_class_opinions_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_class_opinions_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_class_opinions_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id),
  CONSTRAINT fk_class_opinions_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES dataset_imports(id) ON DELETE CASCADE
);

CREATE TABLE raw_label_clusters (
  project_id uuid NOT NULL,
  raw_label text NOT NULL,
  analyser_id integer NOT NULL,
  cluster_id integer NOT NULL,
  cluster_name text NOT NULL,
  distance real NULL,
  CONSTRAINT pk_raw_label_clusters PRIMARY KEY (project_id, raw_label),
  CONSTRAINT fk_raw_label_clusters_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_raw_label_clusters_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE item_region_results (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  status text NOT NULL,
  reason text NULL,
  verified boolean NULL,
  verified_at timestamptz NULL,
  verifier text NULL,
  verifier_version text NULL,
  auto_confirmed boolean NULL,
  visible boolean NULL,
  skip_verify boolean NULL,
  gate_skip text NULL,
  detector_chain text[] NOT NULL DEFAULT '{}',
  set_complete boolean NULL,
  detected_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_item_region_results PRIMARY KEY (item_key),
  CONSTRAINT fk_item_region_results_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_item_region_results_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_item_region_results_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE region_boxes (
  box_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  item_key bigint NOT NULL,
  box_id text NOT NULL,
  analyser_id integer NOT NULL,
  region_seq integer NOT NULL,
  bbox real[] NOT NULL,
  state text NOT NULL,
  score real NULL,
  detector text NULL,
  detector_version text NULL,
  source text NULL,
  confidence text NULL,
  rejection_reason text NULL,
  detected_at timestamptz NOT NULL DEFAULT now(),
  import_id uuid NULL,
  CONSTRAINT pk_region_boxes PRIMARY KEY (box_key),
  CONSTRAINT uq_region_boxes_item_box UNIQUE (item_key, box_id),
  CONSTRAINT ck_region_boxes_bbox CHECK (cardinality(bbox) = 4),
  CONSTRAINT ck_region_boxes_state CHECK (state IN ('proposed', 'accepted', 'rejected', 'false_positive')),
  CONSTRAINT fk_region_boxes_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_region_boxes_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_region_boxes_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id),
  CONSTRAINT fk_region_boxes_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES dataset_imports(id) ON DELETE CASCADE
);

CREATE TABLE box_texts (
  box_key bigint NOT NULL,
  project_id uuid NOT NULL,
  reader text NOT NULL,
  analyser_id integer NOT NULL,
  text text NULL,
  text_raw text NULL,
  text_frame text NULL,
  invalid text NULL,
  confidence real NULL,
  conf_char_min real NULL,
  jurisdiction text NULL,
  jurisdiction_conf real NULL,
  CONSTRAINT pk_box_texts PRIMARY KEY (box_key, reader),
  CONSTRAINT ck_box_texts_reader CHECK (reader IN ('ocr', 'vlm')),
  CONSTRAINT fk_box_texts_box_key_region_boxes FOREIGN KEY (box_key) REFERENCES region_boxes(box_key) ON DELETE CASCADE,
  CONSTRAINT fk_box_texts_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_box_texts_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE text_lines (
  line_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  photo_key bigint NOT NULL,
  item_key bigint NULL,
  analyser_id integer NOT NULL,
  seq smallint NOT NULL,
  text text NOT NULL,
  text_raw text NULL,
  box_norm real[] NOT NULL,
  polygon real[] NULL,
  det_score real NULL,
  rec_score real NULL,
  rel_height real NULL,
  language text NULL,
  CONSTRAINT pk_text_lines PRIMARY KEY (line_key),
  CONSTRAINT fk_text_lines_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_text_lines_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_text_lines_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_text_lines_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE probe_predictions (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  class_name text NULL,
  class_id_hint integer NULL,
  entropy real NULL,
  confidence real NULL,
  margin real NULL,
  scored_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_probe_predictions PRIMARY KEY (item_key),
  CONSTRAINT fk_probe_predictions_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_probe_predictions_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_probe_predictions_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE item_scores (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  kind text NOT NULL,
  analyser_id integer NOT NULL,
  score real NOT NULL,
  scored_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_item_scores PRIMARY KEY (item_key, kind),
  CONSTRAINT ck_item_scores_kind CHECK (kind IN ('uniqueness', 'mistakenness')),
  CONSTRAINT fk_item_scores_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_item_scores_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_item_scores_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE item_projections (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  x real NOT NULL,
  y real NOT NULL,
  CONSTRAINT pk_item_projections PRIMARY KEY (item_key),
  CONSTRAINT fk_item_projections_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_item_projections_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_item_projections_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE assist_answers (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  run_id uuid NOT NULL,
  run_created_at timestamptz NOT NULL,
  class_name text NULL,
  class_confidence text NULL,
  attributes jsonb NOT NULL DEFAULT '[]',
  box_attributes jsonb NOT NULL DEFAULT '[]',
  CONSTRAINT pk_assist_answers PRIMARY KEY (item_key),
  CONSTRAINT fk_assist_answers_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_assist_answers_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_assist_answers_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE item_notes (
  note_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  item_key bigint NOT NULL,
  kind text NOT NULL,
  analyser_id integer NOT NULL,
  import_id uuid NULL,
  body jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_item_notes PRIMARY KEY (note_key),
  CONSTRAINT ck_item_notes_kind CHECK (kind IN ('proposal', 'class_mismatch', 'missed_label', 'unmatched_detection')),
  CONSTRAINT fk_item_notes_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_item_notes_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_item_notes_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id),
  CONSTRAINT fk_item_notes_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES dataset_imports(id) ON DELETE CASCADE
);

CREATE TABLE faces (
  face_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  photo_key bigint NOT NULL,
  face_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  person_item_key bigint NULL,
  bbox real[] NOT NULL,
  landmarks real[] NOT NULL,
  det_score real NOT NULL,
  quality real NULL,
  yaw_deg real NULL,
  eyes_open boolean NULL,
  side_px integer NULL,
  CONSTRAINT pk_faces PRIMARY KEY (face_key),
  CONSTRAINT uq_faces_face_id UNIQUE (project_id, face_id),
  CONSTRAINT ck_faces_landmarks CHECK (cardinality(landmarks) = 10),
  CONSTRAINT fk_faces_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_faces_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_faces_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id),
  CONSTRAINT fk_faces_person_item_key_items FOREIGN KEY (person_item_key) REFERENCES items(item_key) ON DELETE SET NULL
);

CREATE TABLE item_state (
  item_key bigint NOT NULL,
  project_id uuid NOT NULL,
  photo_key bigint NOT NULL,
  crop_id uuid NOT NULL,
  bbox real[] NOT NULL,
  area real NOT NULL,
  rank smallint NOT NULL,
  geometry_source text NOT NULL,
  geometry_revision integer NOT NULL,
  class_id integer NULL,
  class_source text NULL,
  label_source text NULL,
  class_validated boolean NOT NULL DEFAULT false,
  class_unresolved boolean NOT NULL DEFAULT false,
  class_labeled_at timestamptz NULL,
  class_confidence real NULL,
  class_claim_id bigint NULL,
  class_op_id uuid NULL,
  class_opinion_source text NULL,
  vlm_suggestion_dismissed boolean NOT NULL DEFAULT false,
  needs_new_class boolean NOT NULL DEFAULT false,
  probe_dismissed_class text NULL,
  excluded boolean NOT NULL DEFAULT false,
  excluded_reason text NULL,
  excluded_at timestamptz NULL,
  holdout boolean NOT NULL DEFAULT false,
  review_dismissed_at timestamptz NULL,
  audit_sample boolean NOT NULL DEFAULT false,
  audit_outcome text NULL,
  combine_conflict boolean NOT NULL DEFAULT false,
  import_ids uuid[] NULL,
  region_status text NULL,
  region_validated boolean NOT NULL DEFAULT false,
  region_verifier text NULL,
  region_label_source text NULL,
  region_count smallint NOT NULL DEFAULT 0,
  region_rejected_count smallint NOT NULL DEFAULT 0,
  region_max_score real NULL,
  region_revision integer NOT NULL,
  region_set_complete boolean NULL,
  region_seen_seq integer NOT NULL DEFAULT 0,
  geometry_pinned boolean NOT NULL DEFAULT false,
  moved_partition_id uuid NULL,
  moved_cluster_uid uuid NULL,
  created_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL,
  CONSTRAINT pk_item_state PRIMARY KEY (item_key),
  CONSTRAINT ck_item_state_geometry_source CHECK (geometry_source IN ('detector', 'human', 'import')),
  CONSTRAINT fk_item_state_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_item_state_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE box_state (
  box_row_key bigint GENERATED ALWAYS AS IDENTITY,
  project_id uuid NOT NULL,
  item_key bigint NOT NULL,
  box_id text NOT NULL,
  box_key bigint NULL,
  bbox real[] NOT NULL,
  state text NOT NULL,
  score real NULL,
  detector text NULL,
  detector_version text NULL,
  source text NULL,
  bbox_correct boolean NULL,
  confidence text NULL,
  rejection_reason text NULL,
  text text NULL,
  text_source text NULL,
  text_choice text NULL,
  text_disagreement boolean NULL,
  text_fold text NULL,
  ordinal smallint NOT NULL,
  detected_at timestamptz NULL,
  CONSTRAINT pk_box_state PRIMARY KEY (box_row_key),
  CONSTRAINT uq_box_state_item_box UNIQUE (item_key, box_id),
  CONSTRAINT fk_box_state_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_box_state_item_key_items FOREIGN KEY (item_key) REFERENCES items(item_key) ON DELETE CASCADE,
  CONSTRAINT fk_box_state_box_key_region_boxes FOREIGN KEY (box_key) REFERENCES region_boxes(box_key) ON DELETE SET NULL
);

CREATE TABLE entity_edges (
  entity_key bigint NOT NULL,
  project_id uuid NOT NULL,
  subject_kind text NOT NULL,
  subject_key bigint NOT NULL,
  analyser_id integer NOT NULL,
  weight real NULL,
  CONSTRAINT pk_entity_edges PRIMARY KEY (entity_key, subject_kind, subject_key),
  CONSTRAINT ck_entity_edges_subject_kind CHECK (subject_kind IN ('photo', 'face', 'item')),
  CONSTRAINT fk_entity_edges_entity_key_entities FOREIGN KEY (entity_key) REFERENCES entities(entity_key) ON DELETE CASCADE,
  CONSTRAINT fk_entity_edges_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_entity_edges_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE entity_state (
  entity_key bigint NOT NULL,
  project_id uuid NOT NULL,
  kind text NOT NULL,
  name text NULL,
  name_key text NULL,
  parent_key bigint NULL,
  path text NULL,
  description text NULL,
  cover_photo_key bigint NULL,
  sort text NULL,
  hidden boolean NOT NULL DEFAULT false,
  merged_into bigint NULL,
  state text NOT NULL,
  member_count integer NOT NULL DEFAULT 0,
  revision bigint NOT NULL,
  updated_at timestamptz NOT NULL,
  CONSTRAINT pk_entity_state PRIMARY KEY (entity_key),
  CONSTRAINT ck_entity_state_sort CHECK (sort IS NULL OR sort IN ('position', 'taken_asc', 'taken_desc')),
  CONSTRAINT fk_entity_state_entity_key_entities FOREIGN KEY (entity_key) REFERENCES entities(entity_key) ON DELETE CASCADE,
  CONSTRAINT fk_entity_state_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_entity_state_parent_key_entities FOREIGN KEY (parent_key) REFERENCES entities(entity_key) ON DELETE CASCADE,
  CONSTRAINT fk_entity_state_cover_photo_key_photos FOREIGN KEY (cover_photo_key) REFERENCES photos(photo_key) ON DELETE SET NULL
);

CREATE TABLE membership_state (
  entity_key bigint NOT NULL,
  project_id uuid NOT NULL,
  subject_kind text NOT NULL,
  subject_key bigint NOT NULL,
  source text NOT NULL,
  position numeric NULL,
  weight real NULL,
  CONSTRAINT pk_membership_state PRIMARY KEY (entity_key, subject_kind, subject_key),
  CONSTRAINT ck_membership_state_source CHECK (source IN ('machine', 'human')),
  CONSTRAINT fk_membership_state_entity_key_entities FOREIGN KEY (entity_key) REFERENCES entities(entity_key) ON DELETE CASCADE,
  CONSTRAINT fk_membership_state_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE face_state (
  face_key bigint NOT NULL,
  project_id uuid NOT NULL,
  person_entity_key bigint NULL,
  person_state text NOT NULL,
  assign_score real NULL,
  assign_source text NULL,
  CONSTRAINT pk_face_state PRIMARY KEY (face_key),
  CONSTRAINT ck_face_state_person_state CHECK (person_state IN ('unassigned', 'suggested', 'assigned', 'confirmed')),
  CONSTRAINT fk_face_state_face_key_faces FOREIGN KEY (face_key) REFERENCES faces(face_key) ON DELETE CASCADE,
  CONSTRAINT fk_face_state_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_face_state_person_entity_key_entities FOREIGN KEY (person_entity_key) REFERENCES entities(entity_key) ON DELETE SET NULL
);

CREATE TABLE photo_state (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  taken_local timestamp NULL,
  taken_utc timestamp NULL,
  time_source text NULL,
  lat double precision NULL,
  lon double precision NULL,
  location_source text NULL,
  favourite boolean NOT NULL DEFAULT false,
  pick text NOT NULL DEFAULT 'none',
  hidden boolean NOT NULL DEFAULT false,
  archived boolean NOT NULL DEFAULT false,
  trashed_at timestamptz NULL,
  title text NULL,
  caption text NULL,
  stack_pick_group uuid NULL,
  revision bigint NOT NULL,
  updated_at timestamptz NOT NULL,
  CONSTRAINT pk_photo_state PRIMARY KEY (photo_key),
  CONSTRAINT fk_photo_state_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_state_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE photo_files (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  role text NOT NULL,
  storage_key text NOT NULL,
  size_bytes bigint NOT NULL,
  content_sha256 bytea NULL,
  source_state text NOT NULL DEFAULT 'present',
  CONSTRAINT pk_photo_files PRIMARY KEY (photo_key, role, storage_key),
  CONSTRAINT ck_photo_files_role CHECK (role IN ('motion', 'edited', 'recipe', 'raw', 'sidecar')),
  CONSTRAINT ck_photo_files_source_state CHECK (source_state IN ('present', 'moved', 'missing')),
  CONSTRAINT fk_photo_files_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_files_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE photo_derivatives (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  thumbhash bytea NULL,
  aspect real NOT NULL,
  grid_key text NULL,
  at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT pk_photo_derivatives PRIMARY KEY (photo_key),
  CONSTRAINT fk_photo_derivatives_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_derivatives_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_photo_derivatives_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE photo_signals (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  sharpness real NULL,
  exposure real NULL,
  aesthetic real NULL,
  utility_class text NULL,
  CONSTRAINT pk_photo_signals PRIMARY KEY (photo_key),
  CONSTRAINT fk_photo_signals_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_signals_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_photo_signals_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE photo_places (
  photo_key bigint NOT NULL,
  project_id uuid NOT NULL,
  analyser_id integer NOT NULL,
  geonames_id integer NULL,
  country_code text NULL,
  admin1 text NULL,
  admin2 text NULL,
  locality text NULL,
  CONSTRAINT pk_photo_places PRIMARY KEY (photo_key),
  CONSTRAINT fk_photo_places_photo_key_photos FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE,
  CONSTRAINT fk_photo_places_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_photo_places_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES analysers(analyser_id)
);

CREATE TABLE vector_gaps (
  space_id uuid NOT NULL,
  project_id uuid NOT NULL,
  subject_key bigint NOT NULL,
  reason text NOT NULL,
  CONSTRAINT pk_vector_gaps PRIMARY KEY (space_id, subject_key),
  CONSTRAINT ck_vector_gaps_reason CHECK (reason IN ('not_selected', 'failed')),
  CONSTRAINT fk_vector_gaps_space_id_embedding_spaces FOREIGN KEY (space_id) REFERENCES embedding_spaces(id) ON DELETE CASCADE,
  CONSTRAINT fk_vector_gaps_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE erasure_jobs (
  id uuid NOT NULL DEFAULT uuidv7(),
  project_id uuid NOT NULL,
  subject_kind text NOT NULL,
  photo_keys bigint[] NULL,
  entity_key bigint NULL,
  state text NOT NULL,
  counts jsonb NOT NULL DEFAULT '{}',
  job_id uuid NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz NULL,
  CONSTRAINT pk_erasure_jobs PRIMARY KEY (id),
  CONSTRAINT ck_erasure_jobs_subject_kind CHECK (subject_kind IN ('photo', 'person', 'project')),
  CONSTRAINT ck_erasure_jobs_state CHECK (state IN ('running', 'done', 'failed')),
  CONSTRAINT fk_erasure_jobs_project_id_projects FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
  CONSTRAINT fk_erasure_jobs_job_id_jobs FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE SET NULL
);

CREATE UNIQUE INDEX uq_photos_sha256 ON photos (project_id, content_sha256) WHERE content_sha256 IS NOT NULL;

CREATE UNIQUE INDEX uq_photo_provenance_source ON photo_provenance (photo_key, kind, import_id, origin_project_slug, origin_image_id) NULLS NOT DISTINCT;

CREATE INDEX ix_claims_photo ON claims (photo_key, claim_id) WHERE photo_key IS NOT NULL;

CREATE INDEX ix_claims_entity ON claims (subject_entity_key, claim_id) WHERE subject_entity_key IS NOT NULL;

CREATE UNIQUE INDEX uq_claims_withdraws ON claims (withdraws_claim_id) WHERE withdraws_claim_id IS NOT NULL;

CREATE UNIQUE INDEX uq_claims_op_subject ON claims (op_id, kind, photo_key, subject_crop_id, subject_box_id, subject_face_id, subject_pair_id, subject_video_key, subject_entity_key) NULLS NOT DISTINCT WHERE op_id IS NOT NULL AND kind <> 'withdraw';

CREATE INDEX ix_item_state_class_op ON item_state (class_op_id) WHERE class_op_id IS NOT NULL;

CREATE UNIQUE INDEX uq_entity_state_keyword ON entity_state (project_id, parent_key, name_key) NULLS NOT DISTINCT WHERE kind = 'keyword';

CREATE INDEX ix_photo_provenance_project_id ON photo_provenance (project_id);

CREATE INDEX ix_claims_project_id ON claims (project_id);

CREATE INDEX ix_analysis_ledger_project_id ON analysis_ledger (project_id);

CREATE INDEX ix_photo_capture_project_id ON photo_capture (project_id);

CREATE INDEX ix_detections_project_id ON detections (project_id);

CREATE INDEX ix_class_opinions_project_id ON class_opinions (project_id);

CREATE INDEX ix_item_region_results_project_id ON item_region_results (project_id);

CREATE INDEX ix_region_boxes_project_id ON region_boxes (project_id);

CREATE INDEX ix_box_texts_project_id ON box_texts (project_id);

CREATE INDEX ix_text_lines_project_id ON text_lines (project_id);

CREATE INDEX ix_probe_predictions_project_id ON probe_predictions (project_id);

CREATE INDEX ix_item_scores_project_id ON item_scores (project_id);

CREATE INDEX ix_item_projections_project_id ON item_projections (project_id);

CREATE INDEX ix_assist_answers_project_id ON assist_answers (project_id);

CREATE INDEX ix_item_notes_project_id ON item_notes (project_id);

CREATE INDEX ix_vector_gaps_project_id ON vector_gaps (project_id);

CREATE INDEX ix_item_state_project_id ON item_state (project_id);

CREATE INDEX ix_box_state_project_id ON box_state (project_id);

CREATE INDEX ix_entity_edges_project_id ON entity_edges (project_id);

CREATE INDEX ix_entity_state_project_id ON entity_state (project_id);

CREATE INDEX ix_membership_state_project_id ON membership_state (project_id);

CREATE INDEX ix_face_state_project_id ON face_state (project_id);

CREATE INDEX ix_photo_state_project_id ON photo_state (project_id);

CREATE INDEX ix_photo_files_project_id ON photo_files (project_id);

CREATE INDEX ix_photo_derivatives_project_id ON photo_derivatives (project_id);

CREATE INDEX ix_photo_signals_project_id ON photo_signals (project_id);

CREATE INDEX ix_photo_places_project_id ON photo_places (project_id);

CREATE INDEX ix_erasure_jobs_project_id ON erasure_jobs (project_id);

CREATE INDEX ix_photos_ingest_job_id ON photos (ingest_job_id) WHERE ingest_job_id IS NOT NULL;

CREATE INDEX ix_photo_provenance_import_id ON photo_provenance (import_id) WHERE import_id IS NOT NULL;

CREATE INDEX ix_photo_provenance_combine_job_id ON photo_provenance (combine_job_id) WHERE combine_job_id IS NOT NULL;

CREATE INDEX ix_items_photo_key ON items (photo_key);

CREATE INDEX ix_entities_cluster_uid ON entities (cluster_uid) WHERE cluster_uid IS NOT NULL;

CREATE INDEX ix_detections_photo_key ON detections (photo_key);

CREATE INDEX ix_detections_import_id ON detections (import_id) WHERE import_id IS NOT NULL;

CREATE INDEX ix_class_opinions_import_id ON class_opinions (import_id) WHERE import_id IS NOT NULL;

CREATE INDEX ix_region_boxes_import_id ON region_boxes (import_id) WHERE import_id IS NOT NULL;

CREATE INDEX ix_text_lines_photo_key ON text_lines (photo_key);

CREATE INDEX ix_text_lines_item_key ON text_lines (item_key) WHERE item_key IS NOT NULL;

CREATE INDEX ix_item_notes_item_key ON item_notes (item_key);

CREATE INDEX ix_item_notes_import_id ON item_notes (import_id) WHERE import_id IS NOT NULL;

CREATE INDEX ix_faces_photo_key ON faces (photo_key);

CREATE INDEX ix_faces_person_item_key ON faces (person_item_key) WHERE person_item_key IS NOT NULL;

CREATE INDEX ix_box_state_box_key ON box_state (box_key) WHERE box_key IS NOT NULL;

CREATE INDEX ix_entity_state_parent_key ON entity_state (parent_key) WHERE parent_key IS NOT NULL;

CREATE INDEX ix_entity_state_cover_photo_key ON entity_state (cover_photo_key) WHERE cover_photo_key IS NOT NULL;

CREATE INDEX ix_face_state_person_entity_key ON face_state (person_entity_key) WHERE person_entity_key IS NOT NULL;

CREATE INDEX ix_erasure_jobs_job_id ON erasure_jobs (job_id) WHERE job_id IS NOT NULL;

ALTER TABLE item_state SET (autovacuum_vacuum_scale_factor = 0.01, autovacuum_vacuum_threshold = 1000, autovacuum_vacuum_cost_limit = 2000);

ALTER TABLE box_state SET (autovacuum_vacuum_scale_factor = 0.01, autovacuum_vacuum_threshold = 1000, autovacuum_vacuum_cost_limit = 2000);

ALTER TABLE claims SET (autovacuum_vacuum_insert_scale_factor = 0.01);

ALTER TABLE photos ENABLE ROW LEVEL SECURITY;

ALTER TABLE photos FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photos_project ON photos FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_provenance ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_provenance FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_provenance_project ON photo_provenance FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE items ENABLE ROW LEVEL SECURITY;

ALTER TABLE items FORCE ROW LEVEL SECURITY;

CREATE POLICY p_items_project ON items FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE entities ENABLE ROW LEVEL SECURITY;

ALTER TABLE entities FORCE ROW LEVEL SECURITY;

CREATE POLICY p_entities_project ON entities FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE claims ENABLE ROW LEVEL SECURITY;

ALTER TABLE claims FORCE ROW LEVEL SECURITY;

CREATE POLICY p_claims_project ON claims FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE analysis_ledger ENABLE ROW LEVEL SECURITY;

ALTER TABLE analysis_ledger FORCE ROW LEVEL SECURITY;

CREATE POLICY p_analysis_ledger_project ON analysis_ledger FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_capture ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_capture FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_capture_project ON photo_capture FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE detections ENABLE ROW LEVEL SECURITY;

ALTER TABLE detections FORCE ROW LEVEL SECURITY;

CREATE POLICY p_detections_project ON detections FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE class_opinions ENABLE ROW LEVEL SECURITY;

ALTER TABLE class_opinions FORCE ROW LEVEL SECURITY;

CREATE POLICY p_class_opinions_project ON class_opinions FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE raw_label_clusters ENABLE ROW LEVEL SECURITY;

ALTER TABLE raw_label_clusters FORCE ROW LEVEL SECURITY;

CREATE POLICY p_raw_label_clusters_project ON raw_label_clusters FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE item_region_results ENABLE ROW LEVEL SECURITY;

ALTER TABLE item_region_results FORCE ROW LEVEL SECURITY;

CREATE POLICY p_item_region_results_project ON item_region_results FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE region_boxes ENABLE ROW LEVEL SECURITY;

ALTER TABLE region_boxes FORCE ROW LEVEL SECURITY;

CREATE POLICY p_region_boxes_project ON region_boxes FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE box_texts ENABLE ROW LEVEL SECURITY;

ALTER TABLE box_texts FORCE ROW LEVEL SECURITY;

CREATE POLICY p_box_texts_project ON box_texts FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE text_lines ENABLE ROW LEVEL SECURITY;

ALTER TABLE text_lines FORCE ROW LEVEL SECURITY;

CREATE POLICY p_text_lines_project ON text_lines FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE probe_predictions ENABLE ROW LEVEL SECURITY;

ALTER TABLE probe_predictions FORCE ROW LEVEL SECURITY;

CREATE POLICY p_probe_predictions_project ON probe_predictions FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE item_scores ENABLE ROW LEVEL SECURITY;

ALTER TABLE item_scores FORCE ROW LEVEL SECURITY;

CREATE POLICY p_item_scores_project ON item_scores FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE item_projections ENABLE ROW LEVEL SECURITY;

ALTER TABLE item_projections FORCE ROW LEVEL SECURITY;

CREATE POLICY p_item_projections_project ON item_projections FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE assist_answers ENABLE ROW LEVEL SECURITY;

ALTER TABLE assist_answers FORCE ROW LEVEL SECURITY;

CREATE POLICY p_assist_answers_project ON assist_answers FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE item_notes ENABLE ROW LEVEL SECURITY;

ALTER TABLE item_notes FORCE ROW LEVEL SECURITY;

CREATE POLICY p_item_notes_project ON item_notes FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE faces ENABLE ROW LEVEL SECURITY;

ALTER TABLE faces FORCE ROW LEVEL SECURITY;

CREATE POLICY p_faces_project ON faces FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE item_state ENABLE ROW LEVEL SECURITY;

ALTER TABLE item_state FORCE ROW LEVEL SECURITY;

CREATE POLICY p_item_state_project ON item_state FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE box_state ENABLE ROW LEVEL SECURITY;

ALTER TABLE box_state FORCE ROW LEVEL SECURITY;

CREATE POLICY p_box_state_project ON box_state FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE entity_edges ENABLE ROW LEVEL SECURITY;

ALTER TABLE entity_edges FORCE ROW LEVEL SECURITY;

CREATE POLICY p_entity_edges_project ON entity_edges FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE entity_state ENABLE ROW LEVEL SECURITY;

ALTER TABLE entity_state FORCE ROW LEVEL SECURITY;

CREATE POLICY p_entity_state_project ON entity_state FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE membership_state ENABLE ROW LEVEL SECURITY;

ALTER TABLE membership_state FORCE ROW LEVEL SECURITY;

CREATE POLICY p_membership_state_project ON membership_state FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE face_state ENABLE ROW LEVEL SECURITY;

ALTER TABLE face_state FORCE ROW LEVEL SECURITY;

CREATE POLICY p_face_state_project ON face_state FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_state ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_state FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_state_project ON photo_state FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_files ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_files FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_files_project ON photo_files FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_derivatives ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_derivatives FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_derivatives_project ON photo_derivatives FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_signals ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_signals FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_signals_project ON photo_signals FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE photo_places ENABLE ROW LEVEL SECURITY;

ALTER TABLE photo_places FORCE ROW LEVEL SECURITY;

CREATE POLICY p_photo_places_project ON photo_places FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE vector_gaps ENABLE ROW LEVEL SECURITY;

ALTER TABLE vector_gaps FORCE ROW LEVEL SECURITY;

CREATE POLICY p_vector_gaps_project ON vector_gaps FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

ALTER TABLE erasure_jobs ENABLE ROW LEVEL SECURITY;

ALTER TABLE erasure_jobs FORCE ROW LEVEL SECURITY;

CREATE POLICY p_erasure_jobs_project ON erasure_jobs FOR ALL USING ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())) WITH CHECK ((SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project()));

CREATE FUNCTION op_erasure_allows(pid uuid) RETURNS boolean
      LANGUAGE sql STABLE AS $$
      SELECT pid IS NOT NULL
        AND coalesce(current_setting('op.erasure_job', true), '') <> ''
        AND EXISTS (SELECT 1 FROM erasure_jobs e
                    WHERE e.id::text = current_setting('op.erasure_job', true)
                      AND e.project_id = pid AND e.state = 'running') $$;

CREATE FUNCTION claims_append_only() RETURNS trigger
      LANGUAGE plpgsql AS $$
      BEGIN
        -- the three cases 02a 1.2 (RN-1) and 15a section 8 allow: the project's delete job, a running
        -- erasure job of the project, and the cascade of a project row that is already gone
        IF TG_OP = 'DELETE' AND (op_project_delete_allows(OLD.project_id)
                                 OR op_erasure_allows(OLD.project_id)
                                 OR NOT EXISTS (SELECT 1 FROM projects p WHERE p.id = OLD.project_id)) THEN
          RETURN OLD;
        END IF;
        RAISE EXCEPTION 'claims_append_only: a claim is never changed or deleted (%)', TG_OP
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;

CREATE TRIGGER claims_append_only BEFORE UPDATE OR DELETE ON claims FOR EACH ROW EXECUTE FUNCTION claims_append_only();

CREATE FUNCTION analysers_immutable() RETURNS trigger
      LANGUAGE plpgsql AS $$
      BEGIN
        RAISE EXCEPTION 'analyser_immutable: a new model build or configuration is a new row (%)', TG_OP
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;

CREATE TRIGGER analysers_immutable BEFORE UPDATE OR DELETE ON analysers FOR EACH ROW EXECUTE FUNCTION analysers_immutable();

INSERT INTO claim_kinds (kind, subject_kind, layer, pins_geometry, asserts_object) VALUES
  ('audit_sampled', 'item', 'flag', false, false),
  ('box_created', 'box', 'box', true, true),
  ('box_deleted', 'box', 'box', true, false),
  ('box_moved', 'box', 'box', true, true),
  ('box_state_set', 'box', 'box', true, true),
  ('box_text_set', 'box', 'box', true, true),
  ('class_cleared', 'item', 'class', false, false),
  ('class_moved', 'item', 'class', false, false),
  ('class_set', 'item', 'class', true, true),
  ('combine_conflict', 'item', 'flag', false, false),
  ('duplicate_verdict', 'pair', 'pair', false, false),
  ('excluded', 'item', 'flag', true, false),
  ('geometry_set', 'item', 'geometry', true, true),
  ('holdout_frozen', 'item', 'class', true, true),
  ('item_drawn', 'item', 'geometry', true, true),
  ('needs_new_class', 'item', 'flag', false, false),
  ('probe_dismissed', 'item', 'flag', false, false),
  ('region_status_set', 'item', 'region', true, false),
  ('restored', 'item', 'flag', false, false),
  ('review_dismissed', 'item', 'flag', false, false),
  ('review_restored', 'item', 'flag', false, false),
  ('vlm_dismissed', 'item', 'flag', false, false),
  ('withdraw', 'claim', 'withdraw', false, false)
ON CONFLICT (kind) DO NOTHING;

ALTER TABLE dataset_imports ADD COLUMN dataset_name text NULL;

ALTER TABLE label_operations ADD COLUMN dataset_import_id uuid NULL;

ALTER TABLE label_operations ADD CONSTRAINT fk_label_operations_dataset_import_id_dataset_imports FOREIGN KEY (dataset_import_id) REFERENCES dataset_imports(id) ON DELETE SET NULL;

CREATE INDEX ix_label_operations_dataset_import_id ON label_operations (dataset_import_id) WHERE dataset_import_id IS NOT NULL;

COMMIT;
