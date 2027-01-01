"""Shared structured-error and validation models for the config-store /
projects surface: the error-code and validation-code Literals, the
validation-report shapes and ``ActiveRef``/``ActiveConfigResponse``.

Every project or config route raises through ``api_error`` (the router
helper) or a service rejection, never a bare string ``detail`` -- gives
Cropwright one stable shape (``{"detail": ConfigErrorDetail}``) to parse
everywhere. :func:`error_body` builds that shape.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from src.domain.display_names import pack_display_name
from src.domain.model_sets import ModelSet
from src.schemas.curation.dataset_issue import DatasetIssueWire
from src.utils.issue_ids import stamp_issue_ids


# Project-related codes, then the codes the low-level config-store primitives
# (``src.services.config_store``) and the ``PUT /settings`` bridge raise,
# then the pack/profile, region and VLM routes' codes.
ErrorCode = Literal[
    'project_not_found',
    'project_archived',
    'project_read_only',
    'project_building',
    'project_deleting',
    'project_failed',
    # a library route called on a workspace project
    'project_not_library',
    # a workspace route called on a library project
    'project_is_library',
    'project_busy',
    'slug_taken',
    # the slug's project is still being deleted; it is retired once the delete finishes
    'slug_deleting',
    'slug_retired',
    # a repeated create whose project was deleted since: the key is spent, send a new one
    'idempotency_key_spent',
    'last_active_project',
    'project_protected',
    'project_reserved',
    'target_not_empty',
    'preview_stale',
    'in_use',
    # a call that names a model the server settings turned off
    'model_disabled',
    # a processing choice (preset or stage set) the server cannot run exactly as written
    'processing_invalid',
    # an upload that names more different task sets for its files than one request may carry
    'too_many_stage_sets',
    # a model the server offers has a manifest that cannot be read, so what it can run is not known
    'model_manifest_unreadable',
    # a face drawn where the photo already holds one
    'face_exists',
    # A trained model of the project was trained on these photos: delete the model first.
    'protected_by_model',
    'detector_in_use',
    # A delete of a model the frame engine loads at start (OP_MODEL_PRELOAD): it would not start without it.
    'model_in_start_list',
    'slug_invalid',
    # A workspace was asked for on an install without the project tiers (curation, vlm, trainer).
    'project_tiers_off',
    # A feature this deployment's footprint or tiers leave off (GET /system/capabilities names it).
    'feature_off',
    'confirm_mismatch',
    'combine_invalid',
    'clone_source_not_ready',
    'model_name_reserved',
    'internal_isolation_error',
    'revision_conflict',
    # the stored server settings do not validate; a change to the broken section repairs them
    'server_settings_unreadable',
    # the project's stored features do not validate; a change that sets the broken fields repairs them
    'project_features_unreadable',
    # a stored ingest profile an older release wrote that this one cannot read
    'ingest_profile_invalid',
    # the library's metadata edits
    'keyword_exists',
    'keyword_has_children',
    'location_forbidden',
    'not_found',
    # a prepared video version (remux, HLS part) that is not there yet or is gone
    'playable_not_ready',
    'sidecars_beside_disabled',
    # GET /search/similar: the source crop exists but has no stored vector.
    'crop_not_embedded',
    'box_not_found',
    'box_not_embedded',
    'image_unreadable',
    'bad_box',
    'image_encoder_unavailable',
    'unknown_revision',
    'active_conflict',
    # A cluster profile activated on the axis of another target than its own.
    'axis_target_mismatch',
    'no_previous',
    # m-b fix: rollback's `previous` target was
    # deleted since it was activated -- distinct from `no_previous`
    # (there was never a target at all).
    'previous_deleted',
    'no_active_profile',
    'unknown_pack',
    'unknown_profile',
    'validation_failed',
    'config_store_unavailable',
    'read_only',
    'name_conflict',
    'invalid_transition',
    'cursor_invalid',
    'invalid_status',
    'unknown_column',
    'export_not_found',
    'empty_val_split',
    'export_class_map_missing',
    'export_name_taken',
    'model_not_found',
    'project_owned_model',
    'class_hotkey_conflict',
    'hotkey_reserved',
    'invalid_class_name',
    'hotkey_taken',
    # P3F m1: a delete-path directory guard refused because the persisted
    # record's own path pointed outside its expected root -- distinct
    # from internal_isolation_error (a project-isolation refusal).
    'path_escape',
    # A bulk label or move recorded as an operation that is unknown, malformed or pruned.
    'label_op_not_found',
    'already_undone',
    'label_op_busy',
    'label_op_in_progress',
    # dataset import and reprocess.
    'dataset_not_found',
    'import_not_found',
    'upload_not_found',
    'image_not_found',
    'grid_absent',
    'import_busy',
    'bulk_ingest_not_found',
    'bulk_ingest_busy',
    'bulk_ingest_invalid_source',
    # Object-store ingest and ingest sources.
    's3_not_configured',
    's3_not_allowed',
    # the store's own bucket named as a source (never read so, whatever OP_S3_ALLOWED lists)
    'store_bucket_refused',
    # POST /uploads/direct while OP_UPLOAD_DIRECT is off or the store is not a bucket
    'direct_upload_off',
    'invalid_s3_event',
    'ingest_source_not_found',
    'ingest_source_exists',
    'ingest_source_invalid',
    'webhook_disabled',
    'import_resumable',
    'dataset_changed',
    'import_not_resumable',
    'import_not_undoable',
    'upload_too_large',
    'dataset_path_not_allowed',
    'format_undetected',
    'import_blocked',
    'class_mapping_incomplete',
    'class_mapping_invalid',
    'archive_invalid',
    'reprocess_targets_invalid',
    'region_profile_required',
    # Ingest detector: seed and the policy override.
    'detector_unavailable',
    'unknown_detector_names',
    'detector_not_servable',
    # P4: combine projects.
    'combine_not_found',
    'combine_not_resumable',
    # a send of library photos into a labelling project
    'target_is_library',
    'send_too_large',
    'photo_unhashed',
    # VLM endpoint registry / selection
    'unknown_vlm',
    'vlm_external_not_acknowledged',
    'vlm_not_configured',
    'vlm_endpoint_unavailable',
    'no_local_vlm',
    'unknown_catalog_id',
    'vlm_catalog_does_not_fit',
    'probe_busy',
    # the test-on-crop routes
    'crop_not_found',
    # annotation writes (draw a box, move it, undo)
    'unknown_class',
    'box_out_of_image',
    'box_too_small',
    'degenerate_box',
    'geometry_conflict',
    'regions_outside_item',
    'regions_changed',
    'request_id_reused',
    'nothing_to_undo',
    'test_busy',
    'image_engine_busy',
    'image_engine_unavailable',
    'engine_credentials_refused',
    # a model a call needs does not fit on the card
    'model_memory_full',
    'test_timeout',
    'vlm_transport_error',
    'vlm_unreachable',
    'no_box_to_verify',
    'no_class_names',
    'pack_declares_no_attributes',
    # assist runs
    'invalid_request',
    'assist_too_large',
    'assist_loop_busy',
    'assist_loop_running',
    'assist_loop_not_resumable',
    'budget_below_spent',
    'budget_not_editable',
    'no_roots',
    'clustering_running',
    'scope_changed',
    'class_not_in_registry',
    'run_has_no_scope',
    'region_stage_paused',
    'no_segmenter_leg',
    'verify_endpoint_mismatch',
    'too_many_crops',
    'too_few_items',
    'too_many_crop_ids',
    'pack_invalid',
    'profile_invalid',
    'segmenter_error',
    'detector_error',
    # Accuracy audit.
    'audit_no_candidates',
    'audit_required',
    'audit_precision_low',
    # A review path that names no queue.
    'not_a_queue',
    # The record store: a project made before it.
    'project_predates_record',
    'embedded_track',
    # the library's calendar connection: sign-in, secrets and the stored grant
    'google_client_missing',
    'calendar_secrets_unavailable',
    'calendar_state_unavailable',
    'oauth_state_invalid',
    'oauth_scope_missing',
    'oauth_cancelled',
    'oauth_exchange_failed',
    'oauth_account_mismatch',
    'calendar_needs_reauth',
    'holiday_place_unsupported',
    'calendar_url_denied',
    'calendar_account_limit',
    'ics_invalid',
    'ics_too_large',
    'ics_unreachable',
    'caldav_auth_failed',
    'caldav_unreachable',
    'caldav_refused',
    # the library's exclusion rules
    'person_has_exclusion_rules',
    'place_rules_enabled',
    'location_policy_drop',
    'text_rule_invalid',
    # the library's stacks
    'stack_too_large',
    # the library's memories
    'memories_disabled',
    # the library's things (meanings)
    'meanings_off',
    # the library's music and slideshow renders
    'music_too_large',
    'music_library_full',
    'starter_track',
    'render_not_ready',
    'render_stale',
    'rules_unreadable',
    'storage_unavailable',
    # the library's face switch
    'faces_off',
    'faces_on',
    # the library's zip export
    'zip_too_large',
    'zip_empty',
    'zip_location_not_allowed',
    'zip_expired',
    # printed books, calendars, prints, collages and contact sheets
    'print_source_empty',
    'print_source_too_large',
    'print_too_few_photos',
    'print_too_many_photos',
    'print_page_count_unreachable',
    'print_kind_not_in_profile',
    'print_choice_unknown',
    'print_laying_out',
    'print_revision_conflict',
    'print_photo_not_allowed',
    'print_cut_face',
    'print_crop_aspect',
    'print_text_too_long',
    'print_page_range',
    'print_stale_slots',
    'print_too_large',
    'print_output_swept',
    'print_output_stale',
    # chapter 15: sharing (share_this_device_only is a served warning, not a refusal)
    'share_not_found',
    'share_expired',
    'share_password_locked',
    'share_password_wrong',
    'share_public_url_missing',
    'share_needs_https',
    'share_this_device_only',
    'share_slug_taken',
    'share_slug_needs_password',
    'share_details_refused',
    'share_self',
    'share_unknown_user',
    'share_zip_stale',
    'share_zip_too_big',
    'share_zip_limit',
    'share_picture_busy',
    # a picture that leaves the account with a face or plate covered (plan 15 section 4.10)
    'redaction_pending',
    'redaction_failed',
    'zip_redaction_pending',
    'share_upload_limit',
    'share_comment_refused',
    'share_role_missing',
    # the phone app (`upload_too_large` above is also its code; `quota_exceeded` is chapter 13's, reused)
    'device_not_found',
    'sync_type_unknown',
    'photo_withheld',
    'digest_mismatch',
    'photo_too_large',
    'upload_role_invalid',
    'upload_original_unknown',
    'upload_original_not_stored',
    'processing_backlog',
    'processing_failed',
    'library_not_writable',
    'credential_refused',
    'device_code_invalid',
    'authorization_pending',
    'slow_down',
    'access_denied',
    'expired_token',
    'pairing_not_found',
    'pairing_not_waiting',
    'hints_off',
    'title_drafts_off',
    'title_facts_changed',
    # accounts and sign-in (src/domain/account_words.py holds the sentences)
    'not_signed_in',
    'setup_required',
    'session_expired',
    'login_failed',
    'two_credentials',
    'scope_missing',
    'admin_required',
    'reauth_required',
    'csrf_origin_mismatch',
    'too_many_attempts',
    'rate_limiter_unavailable',
    'password_too_short',
    'password_too_long',
    'password_common',
    'setup_link_invalid',
    'email_taken',
    'email_required',
    'owner_protected',
    'last_sign_in_method',
    'passkey_unavailable',
    'passkey_failed',
    'oidc_not_configured',
    'oidc_failed',
    'oidc_account_not_linked',
    'pin_not_set',
    'pin_wrong',
    'locked_folder_locked',
    'quota_exceeded',
    'user_not_active',
    'delete_grace_over',
    'passkey_required',
    'https_required',
    'sign_in_busy',
    'photo_locked',
    'user_not_found',
    'model_share_other_owner',
    # ``POST /models/upload``: an empty or too long ``purpose``
    'purpose_invalid',
]

# Pack/profile, region and VLM validation codes, plus the keymap_* codes.
ValidationCode = Literal[
    'name_conflict',
    'keymap_unknown_action',
    'keymap_action_locked',
    'keymap_combo_invalid',
    'keymap_too_many_combos',
    'keymap_key_locked',
    'keymap_browser_reserved',
    'keymap_context_collision',
    'keymap_overlay_unbound',
    'keymap_class_hotkey_conflict',
    'keymap_class_hotkey_shadowed',
    'keymap_focus_key',
    'keymap_context_no_confirm',
    # prompt-pack validation (any_domain_plan.md §3.3/§7.1)
    'pack_name_invalid',
    'pack_name_reserved',
    'pack_field_missing',
    'pack_field_empty',
    'pack_field_too_long',
    'pack_field_out_of_range',
    'pack_placeholder_missing',
    'pack_placeholder_unknown',
    'pack_template_format_error',
    'pack_placeholder_in_verbatim_field',
    'pack_reply_key_missing',
    'pack_asks_text_profile_text_free',
    'pack_no_text_profile_reads_text',
    'pack_synonym_target_unknown',
    'pack_description_class_unknown',
    'pack_example_values',
    'pack_multi_region_keys_missing',
    'pack_attribute_invalid',
    'pack_attribute_duplicate',
    # region-profile validation (any_domain_plan.md §4.3/§7.1)
    'profile_name_invalid',
    'profile_name_reserved',
    'profile_field_unknown',
    'profile_field_type',
    'profile_field_range',
    'region_class_name_invalid',
    'text_reader_invalid',
    'text_regex_invalid',
    'text_confusables_invalid',
    'detector_model_not_found',
    'detector_model_not_ready',
    'detector_model_unusable',
    'detector_model_not_shared',
    'detector_model_other_project',
    'detector_model_classes_unmapped',
    'frame_engine_unreachable',
    'no_candidate_source',
    'segmenter_prompt_empty',
    'segmenter_prompt_too_long',
    'segmenter_prompt_too_many_phrases',
    'segmenter_prompt_multiline',
    'segmenter_not_configured',
    'segmenter_unreachable',
    'ocr_model_not_found',
    'ocr_model_not_ready',
    'ocr_model_unusable',
    'reader_missing',
    'vlm_not_configured',
    'text_fields_ignored',
    'display_name_missing',
    'parent_class_unknown',
    # Open-vocabulary prompt sets
    'open_vocab_name_invalid',
    'open_vocab_name_reserved',
    'open_vocab_field_invalid',
    'open_vocab_field_range',
    'open_vocab_no_enabled_targets',
    'open_vocab_too_many_targets',
    'open_vocab_duplicate_target',
    'open_vocab_class_name_invalid',
    'open_vocab_detector_class',
    'open_vocab_class_new',
    'open_vocab_vlm_not_configured',
    # Ingest detector profiles
    'ingest_profile_name_invalid',
    'ingest_profile_name_reserved',
    'ingest_profile_field_invalid',
    # P4: combine-projects preview / start validation.
    'unmapped_class',
    'mapping_target_invalid',
    'source_not_found',
    'source_busy',
    'source_not_ready',
    'source_is_library',
    'slug_taken',
    'slug_retired',
    'slug_invalid',
    'too_many_sources',
    'duplicate_source',
    'target_is_source',
    'label_conflicts',
    'holdout_recompute_contamination',
    'embedding_model_mismatch',
    'region_profiles_differ',
    'class_mapping_invalid',
    # VLM endpoint validation
    'vlm_name_invalid',
    'vlm_name_reserved',
    'vlm_field_range',
    'vlm_url_invalid',
    'vlm_url_denied_internal_service',
    'vlm_url_denied_address',
    'vlm_api_key_ref_invalid',
    'vlm_api_key_unresolved',
    'vlm_api_key_ref_dropped',
    'vlm_external_not_acknowledged',
    'vlm_external_denied',
    'vlm_catalog_id_unknown',
    'vlm_unreachable',
    'vlm_timeout',
    'vlm_auth_failed',
    'vlm_http_error',
    'vlm_models_endpoint_missing',
    'vlm_model_not_listed',
    'vlm_no_vision',
    'vlm_vision_answer_wrong',
    'vlm_json_mode_unsupported',
    'vlm_max_images_exceeds_server',
    'vlm_reply_unparseable',
    'vlm_not_probed',
    'vlm_probe_failed',
    'vlm_context_too_small',
    'vlm_multi_box_unverified',
    'vlm_reads_text_unverified',
    'vlm_json_mode_off',
    'vlm_open_images_clamped',
    'vlm_sheet_unsupported',
]


class JobRefWire(BaseModel):
    """One running job blocking a lifecycle action (Cropwright rev-3
    delta 11): typed, not a raw id string, so a caller can render
    "cars has 2 running jobs: Training run run-7, Bake-off run-42"
    without a second lookup."""

    kind: str
    kind_label: str
    id: str
    label: str
    # P3F m5: a real timestamp when the job source has one, else null --
    # never the empty-string filler this used to always carry.
    started_at: str | None = None


class ModelSharingUser(BaseModel):
    """One other project whose active detection profile uses a shared model."""

    project: str
    profile: str | None = None


class AuditGateClass(BaseModel):
    name: str
    audited: int = Field(description='Human-labeled audited crops of this detector class.')
    precision: float | None = Field(description='Audited detector precision; null with none.')


class ResidentModel(BaseModel):
    """One model the engine holds loaded, on a ``model_memory_full`` refusal."""

    name: str
    mib: int | None = Field(
        description='MiB the engine reports for the model on the card; null when it does not say.'
    )
    model_set: ModelSet
    evictable: bool = Field(
        description='Whether the refused call could have taken it off the card.'
    )
    held_by: Literal['in_callers_list', 'in_use'] | None = Field(
        description=(
            'Why it could not: a model of the refused call itself, or one used (or loaded) moments ago.'
        )
    )


class ConfigErrorDetail(BaseModel):
    """The ``detail`` body of every project/config-store route's 4xx/5xx.

    Optional fields are code-specific and ``None``/absent otherwise; kept
    typed so OpenAPI documents them rather than leaving ``detail`` as an
    opaque blob.
    """

    error: ErrorCode
    message: str
    project: str | None = None
    # 409 project_owned_model: the project whose route deletes the model.
    owner_project: str | None = None
    # delta 11: 409 project_busy carries typed JobRef objects, not raw ids.
    jobs: list[JobRefWire] | None = None
    projects: list[str] | None = None
    current_revision: int | None = None
    # Activation OCC / validation reports
    report: ValidationReport | None = None
    current: ActiveRef | None = None
    axis: str | None = None
    valid_ids: list[str] | None = None
    # invalid_transition: the status the project is in, and the action refused.
    project_status: str | None = None
    action: str | None = None
    # 409 class_hotkey_conflict / the unbind-and-save response, and
    # 422 hotkey_reserved / 409 hotkey_taken on PUT /classes/{id}.
    class_conflicts: list[dict[str, Any]] | None = None
    unbound_class_hotkeys: list[dict[str, Any]] | None = None
    actions: list[dict[str, Any]] | None = None
    class_id: int | None = None
    class_name: str | None = None
    # 422 import_blocked / dataset_path_not_allowed carry the issues,
    # 422 class_mapping_incomplete the unmapped dataset classes, a 409 or a
    # 413 the import id / byte limit it concerns.
    issues: list[DatasetIssueWire] | None = None
    unmapped: list[str] | None = None
    import_id: str | None = None
    # bulk ingest: the run a 404/409 names.
    run_id: str | None = None
    # auto-label loop: the loop a 404/409 names.
    loop_id: str | None = None
    # 409 budget_below_spent: the limit that was edited and the least it may be set to.
    pool: str | None = None
    unit: str | None = None
    floor: int | None = None
    # 409 resume_blocked: why the loop cannot be resumed yet; 409/422 processing_invalid: the reason code.
    reason: str | None = None
    # 409/422 processing_invalid: the stage at fault (null when no one stage is).
    stage: str | None = None
    # 409 model_manifest_unreadable: the model whose manifest cannot be read.
    # 409 in_use (PATCH of the server settings): the model that cannot be turned off.
    model: str | None = None
    limit: int | None = None
    # 422 too_few_items: the smallest pool the clustering route accepts.
    min_items: int | None = None
    # 409 scope_changed: the assist run's scope now against the members it resolved.
    scope_now: dict[str, Any] | None = None
    # unknown_vlm carries `requested`; a refused external endpoint names
    # itself and where its acknowledgement is given.
    requested: str | None = None
    endpoint: str | None = None
    activate_via: str | None = None
    # 422 unknown_detector_names: the requested names the detector lacks.
    unknown_names: list[str] | None = None
    # 422 print_stale_slots: the pages (1-based) that hold a photo that can no longer be printed.
    pages: list[int] | None = None
    # 422 detector_not_servable: every problem found with the override.
    reasons: list[str] | None = None
    # 404 crop_not_found names every crop id the project does not have.
    crop_ids: list[str] | None = None
    # 422 box_too_small: the shortest side a box may have, as a fraction of the image.
    min_side: float | None = None
    # 422 regions_outside_item: the region boxes the new item box would strand.
    box_ids: list[str] | None = None
    # 409 geometry_conflict: the stored revision and the stored item (the wire item).
    current_geometry_revision: int | None = None
    item: dict[str, Any] | None = None
    # 409 in_use on PUT /models/{name}/sharing: who still runs the model.
    used_by: list[ModelSharingUser] | None = None
    # 409 audit_required / audit_precision_low on POST /clusters/auto_promote: the
    # classes the accuracy audit does not clear, and the precision they needed.
    classes: list[AuditGateClass] | None = None
    promote_min_precision: float | None = None
    # 503 model_memory_full: the MiB the refused load asked for and the MiB left for it (each absent when
    # the engine does not say), and each model the engine holds loaded (absent when it cannot be asked).
    needed_mib: int | None = None
    free_mib: int | None = None
    resident: list[ResidentModel] | None = None


class ApiErrorResponse(BaseModel):
    """The body of every error :func:`api_error` raises."""

    detail: ConfigErrorDetail


def error_body(code: ErrorCode, message: str, **fields: Any) -> dict[str, Any]:
    """The ``detail`` of every structured error: a :class:`ConfigErrorDetail` with only
    the top-level fields the code carries."""
    detail = ConfigErrorDetail(error=code, message=message, **fields)
    # Only the fields this code carries: a null top-level field is dropped, but a
    # nested object keeps its own (nullable) keys.
    return {k: v for k, v in detail.model_dump(exclude_none=False).items() if v is not None}


class ValidationIssue(BaseModel):
    """One error/warning/info from a config validator (§3.3/§4.3)."""

    id: str = Field(
        default='',
        description=(
            'Unique within the response (`code[:field]`, `#2` on a repeat): key rows on it, '
            'not on `code`, which two issues can share.'
        ),
    )
    code: ValidationCode
    severity: Literal['error', 'warning', 'info']
    field: str | None = Field(
        default=None,
        description=(
            'Dotted path from the body root, a list index in brackets: '
            '`targets[2].prompt`, `gating.tier3_hit_rate.window`, `image_max_side`. '
            'A whole-element issue names the element (`targets[2]`); null when the '
            'issue is not about one field.'
        ),
    )
    message: str
    detail: dict[str, Any] = {}
    bypassable: bool = False


class ValidationReport(BaseModel):
    """The result of running a config validator (``/validate``, create,
    clone, PUT, activate). ``force_allowed`` is true only when every
    error present is individually bypassable -- the GUI's "activate
    anyway" affordance."""

    ok: bool
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    force_allowed: bool = False

    @model_validator(mode='after')
    def _stamp_ids(self) -> Self:
        stamp_issue_ids([*self.errors, *self.warnings], lambda i: i.field)
        return self


class ActiveRef(BaseModel):
    """``{name, revision}`` for the currently-active config on one axis.
    ``name=None`` means the axis is off/unconfigured."""

    name: str | None = None
    revision: int | None = None
    display_name: str | None = Field(
        default=None,
        description='The name to show; `name` is the id. Null when `name` is null. A caller that '
        'knows a better name (a VLM endpoint) sets it, any other id is spelt out.',
    )

    @model_validator(mode='after')
    def _spell_out_the_name(self) -> Self:
        if self.name is not None and self.display_name is None:
            self.display_name = pack_display_name(self.name)
        return self


class AppliedRuntime(BaseModel):
    """One worker process's "what did I actually apply" record,
    served under ``ActiveConfigResponse.applied[]`` from the
    ``config_runtime_reports`` rows each worker writes.
    ``lagging`` is ``true`` when ``applied_config_revision`` is
    behind the axis's current ``config_revision`` for longer than the
    drain-plus-poll grace period (§4.5) -- a stuck/slow worker, not a
    momentary swap in progress."""

    process: str
    host: str
    applied_config_revision: int
    profile: ActiveRef
    pack: ActiveRef
    # the VLM endpoint this worker's runtime was built from. ``null``
    # = the worker never reported a VLM axis (older worker); an ActiveRef
    # with ``name=None`` = it reported "no VLM configured".
    vlm: ActiveRef | None
    applied_at: str | None = None
    lagging: bool = False


class ActiveConfigResponse(BaseModel):
    """``GET /prompt_packs/active`` / ``GET /region_profiles/active``;
    also the activation-mutation response shape used by the settings
    bridge and by ``store.activate``'s callers.

    ``source``: where ``active`` came from --
    ``'stored'`` (an activation doc names a saved pack/profile),
    ``'env'`` (never activated through the store; the env/file default
    applies, and ``active.name`` names it), or ``'off'`` (explicitly
    deactivated -- ``active.name`` is ``None``). Never guessed from
    ``active`` alone: ``'env'`` is also nameless when no env default is
    configured, but only an explicit deactivation is ``'off'``.
    ``activated_at`` is the activation's own timestamp -- ``None``
    for ``'env'`` (there was no activation write). ``applied`` is every
    live worker report for this axis -- empty when no worker
    has ever applied anything, e.g. an API-only deployment.
    """

    axis: Literal['prompt_pack', 'detection_profile', 'vlm', 'open_vocab', 'ingest_profile']
    active: ActiveRef
    source: Literal['stored', 'env', 'off']
    activated_at: str | None = None
    previous: ActiveRef | None = None
    config_revision: int
    stale: bool = False
    applied: list[AppliedRuntime] = []


class ActivateResponse(ActiveConfigResponse):
    """``POST /{prompt_packs,region_profiles}/{name}/activate``: the new
    active state plus the activation gate's validation report."""

    validation: ValidationReport


ConfigErrorDetail.model_rebuild()
