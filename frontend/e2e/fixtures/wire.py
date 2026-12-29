"""Wire-payload fixture builder for the stubbed e2e suite.

Fills every key from the vendored OpenProcessor contract snapshot
(``contracts/json/item_wire.json``) instead of a hand-copied
shape, so a backend field rename/removal makes ``make_item`` itself go
stale in an obvious way (missing key in ``item_wire.json`` -> KeyError at
import time, since ``DEFAULTS`` is built from ``ITEM_KEYS``).

Mirrors ``src/lib/test/makeItem.ts``'s intent (P0-3) for the Python side.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_CONTRACT_PATH = Path(__file__).resolve().parents[3] / 'contracts' / 'json' / 'item_wire.json'
_CONTRACT: dict[str, Any] = json.loads(_CONTRACT_PATH.read_text())

ITEM_KEYS: list[str] = list(_CONTRACT['item_keys'])
REGION_KEYS: list[str] = list(_CONTRACT['region_keys'])

# Region status values a stub may need (contracts/ts/regionStatus.ts).
REGION_STATUS_VALUES = [
    'pending_detection',
    'pending_verification',
    'detected',
    'verify_rejected',
    'no_region_box',
    'no_region_visible',
    'detection_failed',
    'false_positive',
]

_BBOX = [0.1, 0.2, 0.6, 0.8]

# The served region profile (`{API_PREFIX}/health` `region_profile`,
# OpenProcessor naming-w2) of the neutral fixture domain: widgets carrying
# a tag region.
# harness/stub.py serves it by default; a test that needs a deployment with no
# region profile overrides `/health` with `region_profile: None`.
REGION_PROFILE: dict[str, Any] = {
    'name': 'widget_tag',
    'display_name': 'Widget tags',
    'display_name_singular': 'Widget tag',
    'region_class_name': 'widget_tag',
    'text_reader': 'ocr',
    'reads_text': True,
    'text_hint_enabled': False,
    'limits': {'max_boxes_per_write': 500},
}
# What the app derives from it: the bound class, the region tab's `?tab=`
# id (the backend's own `regions` tab id) and its label (the served
# display name; the harness stub's default `/review/tabs` serves the same label).
REGION_CLASS = REGION_PROFILE['region_class_name']
REGION_TAB_URL_ID = 'regions'
REGION_TAB_LABEL = REGION_PROFILE['display_name']
REGION_SINGULAR_LABEL = REGION_PROFILE['display_name_singular']

# P1 projects cutover (docs/design/
# any-domain-rev3-and-projects-contract-review-2026-09-26.md): the
# GLOBAL `GET {api_prefix}/projects` response every test's root-layout
# bootstrap reads before anything scoped fires. Every scoped call in the
# app is then built from this project's own served `prefix` — never
# assembled client-side — so a stubbed test never has to know the
# `/projects/{slug}` shape itself beyond this fixture.
DEFAULT_PROJECT_SLUG = 'default'


def project(api_prefix: str, slug: str, **over: Any) -> dict[str, Any]:
    """One served `ProjectSummary`, `prefix` built the way the server builds
    it. Every non-slug value is overridable (status, writable, selectable,
    deletable, revision, ...)."""
    out: dict[str, Any] = {
        'slug': slug,
        'display_name': slug.capitalize(),
        'description': '',
        'prefix': f'{api_prefix}/projects/{slug}',
        'status': 'active',
        'kind': 'workspace',
        'writable': True,
        'selectable': True,
        'is_default': False,
        'deletable': True,
        # The server's own rule (ARCHIVABLE/UNARCHIVABLE_STATUSES); a test
        # overrides either via **over.
        'archivable': over.get('status', 'active') == 'active',
        'unarchivable': over.get('status') == 'archived',
        'revision': 1,
        'paused': False,
        'created_at': '2026-01-01T00:00:00Z',
        'updated_at': '2026-01-01T00:00:00Z',
        'counts': {'images': 0, 'items': 0, 'validated': 0},
        'origin': None,
    }
    out.update(over)
    return out


def default_project(api_prefix: str) -> dict[str, Any]:
    return project(api_prefix, DEFAULT_PROJECT_SLUG, is_default=True, deletable=False)


PROJECT_STATUS_LABELS = {
    'active': 'Active',
    'archived': 'Archived',
    'building': 'Building',
    'failed': 'Failed',
    'deleting': 'Deleting',
    'deleted': 'Deleted',
}


def projects_response(
    api_prefix: str,
    projects: list[dict[str, Any]] | None = None,
    default_slug: str = DEFAULT_PROJECT_SLUG,
) -> dict[str, Any]:
    return {
        'default_slug': default_slug,
        'projects': projects if projects is not None else [default_project(api_prefix)],
        'limits': {
            'slug_pattern': '^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$',
            'slug_min': 2,
            'slug_max': 32,
            'reserved_slugs': [
                'all',
                'combine',
                'global',
                'health',
                'new',
                'none',
                'projects',
                'settings',
                'vlm',
            ],
            'retired_slugs': [],
            'cloneable_axes': ['settings_defaults', 'classes'],
        },
        'labels': {'status': PROJECT_STATUS_LABELS},
        'include_archived': False,
        'total': len(projects) if projects is not None else 1,
        'next_cursor': None,
        'default_limit': 50,
        'max_limit': 200,
        'sort_cap': None,
        'status_options': [
            {'id': 'active', 'label': 'Active'},
            {'id': 'archived', 'label': 'Archived'},
            {'id': 'building', 'label': 'Building'},
            {'id': 'failed', 'label': 'Failed'},
            {'id': 'deleting', 'label': 'Deleting'},
        ],
        'sort': 'name:asc',
        'sort_options': [
            {'id': 'name:asc', 'label': 'Name'},
            {'id': 'updated_at:desc', 'label': 'Recently updated'},
            {'id': 'items:desc', 'label': 'Most items'},
        ],
    }


# Every non-default value below is distinct on purpose (same rationale as
# makeItem.ts): a mapping bug that drops a field to a hardcoded default is
# visible via a plain equality check on the field, not just "the UI looked
# fine".
_EXPLICIT: dict[str, Any] = {
    'id': 'crop-fixture-001',
    'crop_id': 'crop-fixture-001',
    'image_id': 'image-fixture-777',
    'bbox_norm': _BBOX,
    'class_id': 42,
    'class_name': 'sedan',
    'class_source': 'human',
    'confidence': 0.73,
    'label_source': 'human_review',
    'label_validated': True,
    'class_validated': True,
    'class_unresolved': False,
    'class_detector': 'model',
    'class_detector_version': '6.2.1',
    'class_labeled_at': '2026-01-02T03:04:05Z',
    'class_labeler': 'labeler@example.com',
    'vlm_confidence': 'high',
    # When did the VLM last
    # attempt a class answer, and why it came back empty if it did.
    'vlm_class_attempted_at': '2026-01-02T03:03:00Z',
    'vlm_class_empty_reason': 'no_visible_vehicle',
    # A class confidence that matches
    # class_source (DQ-M8's served-side half) and the VLM's raw,
    # pre-registry-match class string. Not adopted by any UI in this
    # batch (per instructions, a separate pass wires these up) -- just
    # present so make_item()'s fail-closed contract-key check passes.
    'class_confidence': 0.73,
    'class_confidence_source': 'model',
    'vlm_raw_class': 'pickup truck',
    'vlm_proposed_class_id': 99,
    'vlm_proposed_class_name': 'pickup_truck',
    'proposed_class_id': 101,
    'proposed_class_name': 'suv',
    'display_name': 'sedan',
    'display_name_kind': 'class',
    'needs_new_class': False,
    'needs_new_class_note': None,
    'cluster': {
        'partition_id': 'part-fixture-1',
        'uid': 'cl-fixture-0017',
        'score': 0.81,
        'margin': 0.12,
    },
    'class_excluded': False,
    'excluded_reason': None,
    'excluded_at': None,
    'review_dismissed_at': None,
    'source': 'tag_holdout_sample',
    'test_holdout': False,
    'crop_rank_in_image': 2,
    'crop_area_norm': 0.19,
    'blur_lap_ratio': 4.5,
    'clarity_label': 'sharp',
    'rank_label': '2nd',
    'proposal_name': 'car',
    'detector_class_name': 'sedan',
    'detector_class_id': 8,
    'detector_confidence': 0.72,
    # What a crop classifier answered; null when none ran on the item.
    'classifier_class_name': None,
    'classifier_confidence': None,
    'probe_pred_class': 'sedan',
    'probe_pred_class_id': 42,
    'probe_pred_entropy': 0.12,
    'probe_disagreement': True,
    'probe_in_scope': True,
    'probe_actionable': True,
    'probe_model_version': 'probe-v1',
    'mistakenness_score': 0.27,
    'mistakenness_method': 'entropy',
    'mistakenness_version': 'v3',
    'mistakenness_scored_at': '2026-02-03T04:05:06Z',
    'uniqueness_score': 0.55,
    'near_dup_group_id': None,
    'near_dup_group_size': None,
    'near_dup_is_representative': None,
    'updated_at': '2026-03-04T05:06:07Z',
    'thumbnail_url': '/curation/crops/crop-fixture-001/thumbnail',
    'preview_url': '/curation/crops/crop-fixture-001/preview',
    'region_status': 'detected',
    'region_reason': 'uncertainty',
    'region_rejection_reason': None,
    'region_validated': True,
    'region_verified': True,
    'region_verified_at': '2026-04-05T06:07:08Z',
    'region_verifier': 'tag_verifier',
    'region_verifier_version': '1.0.0',
    'region_visible': True,
    'region_detector_chain': [
        'tag_detector_v1:miss',
        'tag_segmenter:hit',
        'tag_segmenter:vlm_verify_ok',
    ],
    'region_detected_at': '2026-05-06T07:08:09Z',
    'region_class_id': 42,
    'region_label_source': 'human',
    'region_pairing': 'paired',
    'region_skip_verify': False,
    'item_text_lines': [],
    # Multi-box, import, prompt-pack and region-profile item keys. `region_boxes` is the real
    # per-box list; a test passes its own boxes via make_item(region_boxes=...).
    'vlm_prompt_pack': 'tag_pack',
    'vlm_endpoint': 'vlm-main',
    'vlm_model': 'tag-vlm-1',
    'region_profile': 'widget_tag',
    'region_profile_revision': 2,
    'region_boxes': [],
    'region_count': 0,
    'region_rejected_count': 0,
    'region_max_score': None,
    'region_set_complete': None,
    'region_revision': 0,
    'label_locked': False,
    'import_ids': [],
    'dataset_split': None,
    'imported_at': None,
    'proposed_by_import': None,
    'on_negative_frame': False,
    'import_standalone_region': False,
    'proposal_chain': [],
    'origin_project': None,
    'origin_item_id': None,
    'origin_image_id': None,
    'origin_split': None,
    # The four corners of a rotated box; null on an upright one.
    'obb_corners': None,
    # A pose item's key points, and the second of a copied still in its video; null on a plain item.
    'keypoints': None,
    'origin_t_s': None,
    'combine_conflict': False,
    'combine_conflict_origins': [],
    'combine_merged_origins': [],
    # Open-vocabulary item keys: an ordinary embedded item that no
    # open-vocabulary pass found and no region gate skipped.
    'embedding_states': {'pe_core': 'embedded'},
    'source_prompt': None,
    'open_vocab_set': None,
    'open_vocab_revision': None,
    'mask_polygon': None,
    'region_gate_skip': None,
    'assist': None,
    'geometry_revision': 0,
    'geometry_source': 'detector',
    'geometry_locked': False,
    'lock_label': None,
    # Capture time/place of the photo; null when the file carried none.
    'capture': None,
    # The served word for how the exposure reads (too dark, too bright); null when not judged.
    'exposure_label': None,
    # Audit draw state the audit queue shows (#166); all null off the audit queue.
    'audit_sample': None,
    'audit_batch_id': None,
    'audit_sampled_at': None,
    'audit_label_name': None,
    'audit_label_source': None,
    'audit_outcome': None,
    'audit_human_name': None,
    # Adopted on the frontend by
    # readSlot (SlotData.text.choice/invalidReason,
    # SlotData.subBox.candidate, SlotData.lifecycle.validated/
    # autoConfirmed) and /review's candidate-box confirm flow. See
    # test_region_verify_rejected_confirm.py / test_region_gallery_status_filter.py.
    'region_auto_confirmed': True,
}

# Fail loudly at import time (not silently at test time) if the contract
# snapshot grew or lost a key this fixture doesn't know about yet.
_missing = [k for k in ITEM_KEYS if k not in _EXPLICIT]
if _missing:
    raise RuntimeError(
        f"e2e/fixtures/wire.py's make_item() is missing defaults for contract "
        f'keys: {_missing}. Add them (see contracts/json/item_wire.json).'
    )

DEFAULT_ITEM: dict[str, Any] = {k: _EXPLICIT[k] for k in ITEM_KEYS}


def make_item(**overrides: Any) -> dict[str, Any]:
    """Return a full item-wire payload (every key in ``item_wire.json``), with overrides applied.

    Raises on an unknown override key, the same "unknown key is an error"
    guarantee ``makeItem.ts`` gives on the TS side.
    """
    unknown = set(overrides) - set(DEFAULT_ITEM)
    if unknown:
        raise KeyError(f'make_item() got unknown key(s) not in the item wire contract: {unknown}')
    item = dict(DEFAULT_ITEM)
    item.update(overrides)
    return item


# `GET {API_PREFIX}/review/tabs` (ReviewTabsResponse). Every filter-bar
# param /review knows; a stubbed tab honours all of them unless a test
# narrows `filters`.
REVIEW_FILTER_PARAMS = [
    'class_name',
    'exclude_class_name',
    'min_area',
    'max_area',
    'origin',
    'embedding_state',
    'review_status',
    'source',
    'conf_min',
    'conf_max',
    'text',
    'max_rank',
    'min_blur_ratio',
]
REVIEW_EMPTY_STATE = {'has_probe_predictions': True, 'has_item_scores': True}


def review_tab(tab_id: str, label: str, **over: Any) -> dict[str, Any]:
    """One served `ReviewTab`, every required field present."""
    return {
        'id': tab_id,
        'label': label,
        'description': '',
        'filters': list(REVIEW_FILTER_PARAMS),
        'filter_defaults': {},
        'filter_specs': [],
        'count': 0,
        'count_capped': False,
        'count_unknown': False,
        'available': True,
        'unavailable_reason': None,
        **over,
    }


_UNSET: Any = object()


def review_tabs(
    *tabs: dict[str, Any],
    empty_state: dict[str, bool] | None = None,
    default_tab: Any = _UNSET,
) -> dict[str, Any]:
    """A full `ReviewTabsResponse` body. `default_tab` is the served first queue with work (the
    first tab, in order, with a count above zero) unless a test names it."""
    if default_tab is _UNSET:
        default_tab = next((t['id'] for t in tabs if t['count'] > 0), None)
    return {
        'tabs': list(tabs),
        'empty_state': empty_state or dict(REVIEW_EMPTY_STATE),
        'default_tab': default_tab,
    }


def make_box(box_id: str = 'b1', **over: Any) -> dict[str, Any]:
    """One served `region_boxes[]` element (the vendored `RegionTestCandidate`
    keys). Every value is overridable; `thumbnail_url` follows the served
    per-box thumbnail route."""
    box: dict[str, Any] = {
        'box_id': box_id,
        'display_name': f'Region {box_id.removeprefix("b")}',
        'state': 'proposed',
        'bbox_norm': [0.1, 0.1, 0.3, 0.3],
        'bbox_in_parent': [0.1, 0.1, 0.3, 0.3],
        'score': 0.91,
        'detector': 'tag_detector_v1',
        'detector_version': '1',
        'source': 'detector',
        'bbox_correct': None,
        'confidence': None,
        'rejection_reason': None,
        'text': None,
        'text_raw': None,
        'text_confidence': None,
        'text_source': None,
        'text_frame': None,
        'text_conf_char_min': None,
        'text_reader': None,
        'text_reader_version': None,
        'text_vlm': None,
        'text_ocr': None,
        'text_disagreement': None,
        'text_choice': None,
        'text_vlm_invalid': None,
        'text_tier': None,
        'text_frames': None,
        'text_frames_agree': None,
        'text_vote_id': None,
        'cluster_partition_id': None,
        'cluster_uid': None,
        'cluster_score': None,
        'cluster_margin': None,
        'cluster_assigned_by': None,
        'detected_at': '2026-05-06T07:08:09Z',
        'thumbnail_url': f'/curation/crops/crop-fixture-001/region_thumbnail?box_id={box_id}',
    }
    box.update(over)
    return box


def labeled_stats(**counts: int) -> dict[str, Any]:
    """A served `labeled` block: provenance counts, the total and one row per provenance."""
    keys = (
        ('by_human', 'Human'),
        ('by_import', 'Imported'),
        ('by_vlm', 'VLM suggestions'),
        ('by_classifier', 'Classifier'),
        ('other', 'Other'),
    )
    full = {k: counts.get(k, 0) for k, _ in keys}
    total = sum(full.values())
    return {
        **full,
        'total': total,
        'rows': [
            {'key': k, 'label': label, 'count': full[k], 'share': full[k] / total if total else 0}
            for k, label in keys
        ],
    }


# ---------------------------------------------------------------- plate text (lane PT-F)

_LIBRARY_SCHEMAS: dict[str, Any] = json.loads(
    (
        Path(__file__).resolve().parents[3] / 'contracts' / 'openapi' / 'library_models.json'
    ).read_text()
)['components']['schemas']


def library_model(name: str, /, **over: Any) -> dict[str, Any]:
    """The first example of a library wire model with ``over`` applied; an unknown key raises."""
    schema = _LIBRARY_SCHEMAS[name]
    unknown = set(over) - set(schema['properties'])
    if unknown:
        raise KeyError(f'{name} has no field(s) {sorted(unknown)} in the contract')
    return {**json.loads(json.dumps(schema['examples'][0])), **over}


def privacy_settings(**over: Any) -> dict[str, Any]:
    """``GET {P}/privacy``: plate mode raw, ceiling raw, 90 days, revision 3."""
    return library_model('PrivacySettings', **over)


def plate_text_off(**over: Any) -> dict[str, Any]:
    """The privacy settings of a project whose effective plate mode is off (the ceiling is off)."""
    return library_model(
        'PrivacySettings',
        **{
            'plate_mode': 'off',
            'ceiling': 'off',
            'effective_mode': 'off',
            'raw_retention_days': None,
            'revision': 1,
            **over,
        },
    )


def plate_text_words(**over: Any) -> dict[str, Any]:
    """``GET {P}/plate_text/words``: the label and help of every mode, match kind and tier."""

    def word(label: str, help_line: str) -> dict[str, str]:
        return {'label': label, 'help': help_line}

    return library_model(
        'PlateTextWords',
        **{
            'modes': {
                'off': word(
                    'Do not keep text', 'No text is read, stored, shown, searched or exported.'
                ),
                'raw': word(
                    'Keep the text',
                    'Text is read and stored as written. It can be shown, searched and grouped.',
                ),
            },
            'matches': {
                'exact': word('Exact', 'The whole text is the same.'),
                'fuzzy': word('Close', 'The text is nearly the same, one or two characters off.'),
                'fragment': word('Part of the text', 'The text contains what you typed.'),
            },
            'tiers': {
                'confident': word('Confident', 'Every character was read with high certainty.'),
                'partial': word(
                    'Partial', 'The text was read, but not every character is certain.'
                ),
                'none': word('None', 'No text could be read.'),
            },
            'clearnesses': {
                'typed': word('Corrected by you', 'A later reading never replaces it.'),
                'both_readers': word(
                    'Both readers agree', 'Two readers read the same text from the same cut.'
                ),
                'confident': word('Confident', 'Every character was read with high certainty.'),
                'partial': word(
                    'Partial', 'The text was read, but not every character is certain.'
                ),
            },
            'states': {
                'pending': word(
                    'The plates in this {kind} are not read yet',
                    'They are read in the background. Check back in a little while.',
                ),
                'none_found': word(
                    'No plate found in this {kind}',
                    'If a plate is there, draw a box round it to add it.',
                ),
            },
            'unavailable': {
                'model_not_built': word(
                    'The plate detector is not installed on this server',
                    'Ask whoever runs this server to install it.',
                ),
                'ceiling_off': word(
                    'Plate reading is turned off for the whole server',
                    'Only whoever runs the server can turn it back on.',
                ),
            },
            'controls': {
                'switch': word(
                    'Plate text',
                    'The plates of vehicles in your photos are read and kept as text.',
                ),
                'corrected': word('Corrected by you', 'A later reading never replaces it.'),
                'use_reading': word('Use this reading', "Take this reader's text for the plate."),
                'not_a_plate': word(
                    'Not a plate',
                    'The reading is removed, and no later pass reads this box again.',
                ),
                'add_plate': word(
                    'Add a plate',
                    'Draw a box round a plate that was not found, then type what it says.',
                ),
                'to_check': word(
                    'To check', 'Photos where the two readers read a plate differently.'
                ),
                'turn_off': word(
                    'Turn off and remove',
                    'Plates are no longer read, and the plate text already stored for your '
                    'photos is removed. Your photos stay.',
                ),
                'remove_all': word(
                    'Remove all plate text',
                    'Removes every plate reading stored for your photos. Your photos stay.',
                ),
            },
            'off_sentence': 'Plate text is not stored',
            'no_photos_sentence': 'No photo has this text.',
            **over,
        },
    )


def plate_text_group(text: str | None, n_items: int, crop_id: str, **over: Any) -> dict[str, Any]:
    """One group of the groups page; its box is ``b2`` of ``crop_id``."""
    rep = library_model(
        'RepresentativeBox',
        crop_id=crop_id,
        box_id='b2',
        thumbnail_url=f'/curation/crops/{crop_id}/region_thumbnail?box_id=b2',
        same_text_as=f'{crop_id}:b2',
    )
    return library_model('PlateTextGroup', text=text, n_items=n_items, representative=rep, **over)


def plate_text_groups(groups: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    """``GET {P}/plate_text/groups``: one page of ``groups``."""
    return library_model(
        'PlateTextGroups',
        **{'groups': groups, 'total': len(groups), 'next_cursor': None, **over},
    )


# -- accounts (`src/schemas/curation/accounts.py`) -----------------
# Built through the contract like `library_model`: a renamed or missing field fails here first.

USER_ID = '0197a000-0000-7000-8000-0000000000a1'
SESSION_ID = '0197a000-0000-7000-8000-000000000001'


def auth_method_offer(method: str, label: str, **over: Any) -> dict[str, Any]:
    """One served way to sign in; the failure words are those a browser step shows."""
    return library_model(
        'AuthMethodOffer',
        **{
            'method': method,
            'label': label,
            'offered': True,
            'reason_code': None,
            'reason': None,
            'button_text': None,
            'failure_message': 'That did not work. Try again, or use another way to sign in.',
            **over,
        },
    )


def auth_methods(**offers: dict[str, Any]) -> list[dict[str, Any]]:
    """The three ways, password and passkey on, a provider off, each overridable by name."""
    base = {
        'password': auth_method_offer('password', 'Sign in', failure_message=None),
        'passkey': auth_method_offer('passkey', 'Sign in with a passkey'),
        'oidc': auth_method_offer(
            'oidc',
            'Sign in with the household provider',
            offered=False,
            reason_code='oidc_not_configured',
            reason='A sign-in provider has not been set up on this server.',
        ),
    }
    return [{**base[k], **offers.get(k, {})} for k in ('password', 'passkey', 'oidc')]


def auth_status(**over: Any) -> dict[str, Any]:
    """``GET /auth/status``: set up, password and passkey offered."""
    return library_model(
        'AuthStatus',
        **{
            'setup_required': False,
            'setup_message': None,
            'methods': auth_methods(),
            'messages': {},
            'account_help': 'No account yet? Ask the person who runs this server to invite you.',
            **over,
        },
    )


def session_view(**over: Any) -> dict[str, Any]:
    return library_model(
        'SessionView',
        **{
            'session_id': SESSION_ID,
            'device': 'Firefox on Linux',
            'address': '192.168.1.20',
            'current': True,
            **over,
        },
    )


def user_self(**over: Any) -> dict[str, Any]:
    return library_model(
        'UserSelf',
        **{
            'user_id': USER_ID,
            'display_name': 'Sam Owner',
            'email': 'sam@example.test',
            'role_label': 'Owner',
            'is_owner': True,
            **over,
        },
    )


def session_info(**over: Any) -> dict[str, Any]:
    """``GET /auth/session``: the install owner, signed in with a password."""
    return library_model(
        'SessionInfo',
        **{'user': user_self(), 'session_id': SESSION_ID, 'reauth_methods': auth_methods(), **over},
    )


# -- the administrator's people, the audit log, the locked folder and usage --


def admin_user(**over: Any) -> dict[str, Any]:
    """One person as an administrator sees them (an active member with a quota)."""
    return library_model('AdminUserView', **over)


def admin_owner(**over: Any) -> dict[str, Any]:
    """The install owner: the served row marks every protected act as absent."""
    return admin_user(
        **{
            'user_id': USER_ID,
            'email': 'sam@example.test',
            'display_name': 'Sam Owner',
            'role': 'admin',
            'role_label': 'Administrator',
            'is_owner': True,
            'owner_protected': True,
            'setup_link_allowed': False,
            'quota_bytes': None,
            'source_roots': [],
            **over,
        }
    )


def admin_users_page(users: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    return library_model('AdminUserPage', **{'users': users, 'next_cursor': None, **over})


def audit_event(event_id: str, **over: Any) -> dict[str, Any]:
    return library_model('AuditEventView', **{'event_id': event_id, **over})


def audit_page(events: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    return library_model('AuditPage', **{'events': events, 'next_cursor': None, **over})


def elevation(**over: Any) -> dict[str, Any]:
    """``POST /account/locked/unlock``: open for 15 minutes."""
    return library_model('ElevationView', **{'seconds_left': 900, **over})


def usage_view(**over: Any) -> dict[str, Any]:
    return library_model('UsageView', **over)


# -- backup and maintenance (`src/schemas/curation/backup.py`) --


def backup_target(**over: Any) -> dict[str, Any]:
    """One ``BackupTarget`` of ``GET /backup``; an override key the contract lacks raises."""
    return library_model('BackupTarget', **over)


def restore_point(**over: Any) -> dict[str, Any]:
    """One ``RestorePoint`` of ``GET /backup/targets/{id}/restore_points``."""
    return library_model('RestorePoint', **over)


def backup_run(**over: Any) -> dict[str, Any]:
    """One ``BackupRun`` of ``GET /backup/targets/{id}/runs``."""
    return library_model('BackupRun', **over)


def maintenance_state(level: str = 'off', **over: Any) -> dict[str, Any]:
    """The served ``MaintenanceState``: open (``off``) with empty words, or at ``level``."""
    if level == 'off':
        quiet = {
            'reason': None,
            'run_id': None,
            'step': 0,
            'steps_total': 0,
            'label': '',
            'message': '',
            'since': None,
        }
        return library_model('MaintenanceState', **{'level': 'off', **quiet, **over})
    return library_model('MaintenanceState', **{'level': level, **over})


def kept_database(**over: Any) -> dict[str, Any]:
    """The ``KeptDatabase`` of ``GET /backup`` after a restore."""
    return library_model('KeptDatabase', **over)


def maintenance_refusal(state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """What every refused request answers while the server is in maintenance: a 503 whose body
    carries the served state (the pattern of ``src/core/maintenance.py``)."""
    return 503, {'detail': state['message'], 'error': 'maintenance', 'maintenance': state}


def video_analysis(**over: Any) -> dict[str, Any]:
    """The `analysis` field of a video: analysing, 2 of 5 windows done."""
    return library_model('VideoAnalysis', **over)
