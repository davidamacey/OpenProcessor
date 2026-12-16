"""Route parameter values and request bodies for the isolation sweep."""

from __future__ import annotations

import uuid
from typing import Any

from curation.cross_project_leak._constants import (
    CLASS_NAMES,
    PROPOSAL_ITEM,
    cluster_uid,
    crop_wire_id,
    image_id,
)
from curation.cross_project_leak._seeded_files import _source_root
from curation.cross_project_leak._seeders import (
    _VLM_ACTIVE,
    _ingest_profile_body,
    _open_vocab_body,
    _prompt_pack_body,
    _region_profile_body,
)
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


def _dataset_zip(slug: str) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr(f'{slug}/data.yaml', f'train: images/train\nnames: [{slug}]\n')
    return buf.getvalue()


def route_params(slug: str) -> dict[str, str]:
    """Every path parameter a scoped route may carry, filled with ``slug``'s
    ids. A route with a parameter missing here fails ("unmapped route")."""
    return {
        'crop_id': f'{slug}-item-0001',
        'image_id': image_id(slug),
        'photo_id': image_id(slug),
        'class_id': '2',
        'cluster_id': '1',
        'cluster_uid': cluster_uid(slug),
        'job_id': f'{slug}-job-0001',
        'promote_id': f'{slug}-no-such-promote',
        'campaign_id': f'{slug}-campaign-0001',
        'name': f'{slug}-model',
        # A promoted model's triton_name is model_prefix + name (plan §5.3).
        'model_name': f'{slug}__model',
        'tab': 'to_label',
        'alias': f'{slug}-source',
        'artifact': 'results.csv',
        'box_id': 'b1',
        'revision': '1',
        'import_id': 'imp_20260101T000000_0123abcd',
        'run_id': 'bulk_20260101T000000_0123abcd',
        'loop_id': 'alp_20260101T000000000000_0123ab',
        'node_path': 'r10000',
        'source_id': 'src_unknown00',
        'op_id': 'lop_20260101T000000000000_abcdef',
        # a direct upload's id is 32 lowercase hex digits (UPLOAD_ID_PATTERN)
        'upload_id': uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-upload').hex,
        # a library file role ({L} routes; the library world maps its own rows, _library_world.py)
        'role': 'edited',
        # chapter 9's library routes, which a workspace is refused (409) whatever the value:
        # an import's source (ImportSource), a queue, a stage and a health finding
        'kind': 'takeout',
        'queue': 'library',
        'stage': 'places',
        'finding_id': f'{slug}-no-such-finding',
        # a vehicle's id is its plate text folded to letters and digits (VehicleIdP): well formed, no plate reads it
        'vehicle_id': ''.join(c for c in f'{slug}NOPLATE'.upper() if c.isalnum()),
        # a holiday country is a code of the shipped list (regions of its own), not a row of any project
        'country': 'US',
        # one of the eleven colours `GET {L}/colours` serves (any other value is a 422 before the project is read)
        'colour': 'red',
        # Postgres-backed ids are uuids: a well-formed one that no project owns (a 404, not a 422)
        **{
            name: str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-{name}'))
            for name in (
                'partition_id',
                'group_id',
                'decision_id',
                'cluster_uid',
                'smart_album_id',
                'keyword_id',
                'memory_id',
                'event_id',
                'track_id',
                'render_id',
                'print_id',
                'rule_id',
                'export_id',
                'device_id',
                'partner_id',
                'link_id',
                'share_id',
                'camera_id',
            )
        },
    }


def route_bodies(slug: str) -> dict[tuple[str, str], dict[str, Any]]:
    """A minimal valid request for every mutating route, as ``slug``.
    ``{'json': ...}`` / ``{'files': ..., 'data': ...}`` / ``{'params': ...}``
    are passed straight to ``TestClient.request``. A mutating route missing
    here that answers 422 fails with "unmapped body"."""
    item = f'{slug}-item-0001'
    proposal = f'{slug}-item-0002'

    def wire(n: int) -> str:
        return crop_wire_id(slug, n)

    # Ingest takes a server path under the source root.
    source = f'{_source_root()}/{slug}'
    img = f'{source}/{slug}-new-0001.jpg'
    force = {'force': 'true'}
    return {
        ('POST', '/bakeoff/run'): {'json': {'job_id': f'{slug}-job-0001'}},
        ('POST', '/clusters/runs'): {'json': {'target': 'item'}},
        ('PUT', '/clusters/activation'): {
            'json': {
                'target': 'item',
                'partition_id': route_params(slug)['partition_id'],
            }
        },
        ('PATCH', '/assist/loops/{loop_id}/budget'): {
            'json': {'limits': [{'pool': 'vlm', 'unit': 'crops', 'limit_value': 5}]}
        },
        ('POST', '/near_duplicates/runs'): {'json': {'level': 'item'}},
        ('POST', '/near_duplicates/decisions'): {
            'json': {'level': 'item', 'a_id': wire(1), 'b_id': wire(3), 'decision': 'same'}
        },
        ('PUT', '/crops/{crop_id}/label'): {'json': {'class_id': 1}},
        ('PUT', '/crops/batch_label'): {'json': {'crop_ids': [proposal], 'class_id': 1}},
        ('POST', '/crops/move'): {
            'json': {'crop_ids': [proposal], 'cluster_uid': route_params(slug)['cluster_uid']}
        },
        ('POST', '/label_ops/{op_id}/undo'): {'json': {'dry_run': False}},
        ('POST', '/label_ops/adopt_detector'): {'json': {'dry_run': False}},
        ('POST', '/label_ops/accept_machine'): {'json': {'dry_run': False, 'min_confidence': 0.9}},
        ('POST', '/crops/flag_new_class'): {'json': {'crop_ids': [wire(2)], 'note': 'n'}},
        ('POST', '/selection/summary'): {'json': {'crop_ids': [proposal]}},
        ('POST', '/crops/batch_exclude'): {'json': {'crop_ids': [wire(2)], 'reason': 'ignore'}},
        ('POST', '/crops/batch_unexclude'): {'json': {'crop_ids': [wire(2)]}},
        ('POST', '/classes'): {'json': {'name': f'{slug}_newclass'}},
        ('POST', '/classes/seed_from_detector'): {
            'json': {'names': ['seed probe'], 'dry_run': False}
        },
        ('PUT', '/classes/{class_id}'): {'json': {'group': f'{slug}_group'}},
        ('POST', '/classes/merge'): {'json': {'source_id': 2, 'target_id': 1}},
        ('POST', '/crops/label/undo_batch'): {'json': {'crop_ids': [wire(3)]}},
        ('POST', '/crops/{crop_id}/discard'): {'json': {}},
        ('POST', '/crops/discard_batch'): {'json': {'crop_ids': [wire(3)]}},
        ('POST', '/crops/region/undo_batch'): {'json': {'crop_ids': [wire(3)]}},
        ('POST', '/events/publish'): {
            'json': {'type': 'crop.classified', 'crop_id': item, 'class_id': 1}
        },
        ('POST', '/export/yolo'): {'json': {'version_tag': f'{slug}-v1'}},
        ('POST', '/export/single_class'): {'json': {'version_tag': f'{slug}-v1', 'class_ids': [1]}},
        ('POST', '/vlm/endpoints/{name}/activate'): {
            'json': {'expected_active': _VLM_ACTIVE, 'force': True}
        },
        ('POST', '/vlm/endpoints/active/rollback'): {'json': {'expected_active': _VLM_ACTIVE}},
        ('POST', '/vlm/endpoints/deactivate'): {'json': {'expected_active': _VLM_ACTIVE}},
        ('POST', '/vlm/label_batch'): {'json': {'crop_ids': [item]}},
        ('POST', '/ingest/image'): {'json': {'path': img}},
        ('POST', '/ingest/batch'): {'json': {'items': [{'path': f'{source}/{slug}-new-0002.jpg'}]}},
        ('POST', '/ingest/path_lookup'): {'json': {'image_paths': [img]}},
        ('PUT', '/ingest/policy'): {
            'json': {
                'expected_revision': 0,
                'embedding': {'mode': 'selected', 'classes': [f'{slug}_policy_class']},
            }
        },
        ('POST', '/ingest/policy/preview'): {
            'json': {'embedding': {'mode': 'selected', 'classes': ['car']}}
        },
        # revision 0 is "no row yet". PUT /ingest/policy is declared earlier and creates the row, so
        # this write is a 409 and the settings revision the later bodies name does not move
        # (see NO_WRITE)
        ('PUT', '/processing'): {'json': {'preset': 'detect_and_label', 'expected_revision': 0}},
        ('POST', '/processing/preview'): {'json': {'preset': 'detect_and_label'}},
        # The sweep checks where the write lands, not the audit gate (its own tests do).
        ('PUT', '/vlm/policy'): {
            'json': {'expected_revision': 0, 'scope': 'uncertain', 'max_crops_per_day': 7}
        },
        ('POST', '/probe/run'): {'json': {'job_id': route_params(slug)['partition_id']}},
        ('POST', '/datasets/preview'): {'json': {'source': {'path': source}}},
        ('POST', '/datasets/imports'): {'json': {'source': {'path': source}}},
        ('POST', '/datasets/imports/{import_id}/cancel'): {},
        ('POST', '/ingest/bulk'): {'json': {'folder': f'{source}/no-such-folder'}},
        ('POST', '/ingest/bulk/{run_id}/cancel'): {},
        ('POST', '/ingest/sources'): {
            'json': {'name': 'sweep', 'backend': 'folder', 'folder': f'{source}/no-such-folder'}
        },
        ('PATCH', '/ingest/sources/{source_id}'): {'json': {'name': 'sweep'}},
        ('DELETE', '/ingest/sources/{source_id}'): {},
        ('POST', '/ingest/sources/{source_id}/run'): {},
        ('POST', '/ingest/sources/{source_id}/retry-dead'): {},
        ('POST', '/ingest/sources/{source_id}/events'): {'json': {'Records': []}},
        ('POST', '/ingest/objects'): {'json': {'items': [{'bucket': 'sweep', 'key': 'k.jpg'}]}},
        ('POST', '/ingest/objects/presign'): {
            'json': {'source_identifier': 's3://sweep/k.jpg#etag=e'}
        },
        ('POST', '/datasets/imports/{import_id}/resume'): {},
        ('POST', '/datasets/imports/{import_id}/undo'): {'json': {'dry_run': True}},
        ('POST', '/datasets/uploads'): {
            'files': [('file', ('d.zip', _dataset_zip(slug), 'application/zip'))]
        },
        ('PUT', '/models/{model_name}/sharing'): {'json': {'shared': True, 'expected_revision': 1}},
        ('PATCH', '/crops/{crop_id}/region_meta'): {
            'json': {'region_rejection_reason': f'{slug}-note'}
        },
        ('POST', '/regions/batch_status'): {
            'json': {'crop_ids': [wire(3)], 'region_status': 'false_positive'}
        },
        ('PUT', '/crops/{crop_id}/regions'): {
            'json': {'boxes': [{'box_id': None, 'bbox_norm': [0.1, 0.1, 0.4, 0.4]}]}
        },
        ('PUT', '/crops/batch_regions'): {
            'json': {
                'crop_ids': [wire(3)],
                'boxes': [{'box_id': None, 'bbox_norm': [0.2, 0.2, 0.5, 0.5]}],
            }
        },
        ('PATCH', '/crops/{crop_id}/regions/{box_id}'): {'json': {'state': 'accepted'}},
        ('POST', '/regions/batch_box_state'): {
            'json': {'targets': [{'crop_id': wire(4), 'box_id': 'b1'}], 'state': 'accepted'}
        },
        # unified reprocess. The batch form names one item; the
        # single forms take their target from the path.
        ('POST', '/reprocess'): {
            'json': {
                'targets': {'crop_ids': [wire(PROPOSAL_ITEM)]},
                'scopes': ['region'],
                'dry_run': False,
            }
        },
        ('PATCH', '/crops/{crop_id}/geometry'): {
            'json': {'bbox_norm': [0.1, 0.1, 0.5, 0.5], 'expected_geometry_revision': 0}
        },
        # The PATCH row above moves the same item first (revision 1), so there is an edit to undo.
        ('POST', '/crops/{crop_id}/geometry/undo'): {'json': {'expected_geometry_revision': 1}},
        ('POST', '/images/{image_id}/items'): {
            'json': {
                'bbox_norm': [0.2, 0.2, 0.6, 0.6],
                'class_name': CLASS_NAMES.get(slug, slug),
                'request_id': str(uuid.uuid4()),
            }
        },
        ('POST', '/images/{image_id}/reprocess'): {'json': {'scopes': ['region']}},
        ('POST', '/crops/{crop_id}/reprocess'): {'json': {'scopes': ['region']}},
        ('POST', '/reprocess/jobs/{job_id}/cancel'): {'json': {}},
        # runs after PUT /ingest/policy and PUT /vlm/policy, which moved the settings revision to 2
        ('PUT', '/training_set/detectors'): {
            'json': {'excluded_detectors': [], 'expected_revision': 2}
        },
        # assist runs: a dry run on the seeded item (the sweep binds
        # no VLM, so the plan stops at the VLM gate); cancel names no live run.
        ('POST', '/assist/runs'): {
            'json': {
                'target': {'kind': 'crops', 'crop_ids': [item]},
                'actions': ['classify'],
                'dry_run': True,
            }
        },
        # auto-label loops: a dry-run plan (the sweep binds no VLM, so it stops at the VLM
        # gate); the signals name no live loop.
        ('POST', '/assist/loops'): {'json': {'scope': {'min_root_size': 1}, 'dry_run': True}},
        ('POST', '/assist/loops/{loop_id}/cancel'): {'json': {}},
        ('POST', '/assist/loops/{loop_id}/resume'): {'json': {}},
        ('POST', '/assist/loops/{loop_id}/rollback'): {'json': {'dry_run': False}},
        ('POST', '/assist/loops/{loop_id}/review'): {
            'json': {
                'decisions': [
                    {
                        'item_id': wire(1),
                        'queue': 'verify',
                        'decision': 'skip',
                        'served_at': '2026-01-01T00:00:00+00:00',
                    }
                ]
            }
        },
        ('POST', '/assist/runs/{run_id}/cancel'): {'json': {}},
        ('POST', '/assist/runs/{run_id}/apply'): {'json': {'class_name': 'x', 'dry_run': False}},
        ('POST', '/test_holdout/freeze'): {'json': {'percent': 10}},
        ('POST', '/review/new_class_proposals/resolve'): {
            'json': {'label': f'{slug}-proposal', 'class_id': 1}
        },
        ('POST', '/scores/compute'): {'json': {}},
        ('POST', '/select/diverse'): {'json': {'k': 1}},
        # minor 7: a config-store axis in the body, not just
        # an empty `defaults`, so the sweep actually exercises the
        # config-store write path (`activate` + `bump_config_revision`'s
        # painless script) instead of only the generic settings-doc merge.
        # PUT /ingest/policy sorts first and moves the settings revision to 1; PATCH /settings/features
        # (registered after it, before PUT /settings) moves it to 2.
        ('PATCH', '/settings/features'): {'json': {'scores': 'shadow', 'expected_revision': 1}},
        ('PUT', '/settings'): {
            'json': {'expected_revision': 2, 'defaults': {'prompt_pack': GENERIC_ITEM_PACK.name}}
        },
        # a created project already holds its default keymap row, at revision 1
        ('PUT', '/keymap'): {
            'json': {'expected_revision': 1, 'overrides': {'cluster.ignore': ['k']}}
        },
        ('POST', '/keymap/validate'): {'json': {'overrides': {'cluster.ignore': ['k']}}},
        # Runs after PUT /keymap in route-declaration order, which already
        # bumped the doc to revision 2.
        ('POST', '/keymap/reset'): {
            'json': {'expected_revision': 2, 'action_ids': ['cluster.ignore']}
        },
        # a created project has no privacy row: revision 0 creates it
        ('PUT', '/privacy'): {
            'json': {
                'plate_mode': 'off',
                'faces': {'in_app': 'show', 'shares': 'show', 'exports': 'show'},
                'plates': {'in_app': 'show', 'shares': 'show', 'exports': 'show'},
                'expected_revision': 0,
            }
        },
        ('POST', '/train/preflight'): {'json': {}},
        # force: the preflight's class-balance/disk gates are not what
        # this test is about; the job files written are.
        ('POST', '/train/start'): {'params': force, 'json': {}},
        ('POST', '/train/start_campaign'): {
            'params': force,
            'json': {
                'campaign_id': f'{slug}-campaign-0001',
                'dataset_export': {'export_name': f'{slug}-export'},
                'runs': [{'profile': 'probe', 'model_size': 'n'}],
            },
        },
        ('POST', '/train/promote/{job_id}'): {
            'json': {'triton_name': f'{slug}_model', 'force': True}
        },
        # P3 lifecycle mutations (global_router, not part of the scoped
        # double-mount, but textually under SCOPED -- see
        # tests/projects/test_route_scoping.py). ``DELETE`` uses
        # ``dry_run`` so the sweep never actually removes the project
        # (which would break every later call for this slug in the same
        # pass); the others act for real -- see NO_WRITE for why none of
        # the five register a write here.
        ('DELETE', ''): {'params': {'dry_run': 'true'}},
        ('PATCH', ''): {'json': {'display_name': f'{slug}-renamed', 'expected_revision': 1}},
        ('POST', '/archive'): {'json': {'expected_revision': 1}},
        ('POST', '/unarchive'): {'json': {'expected_revision': 1}},
        ('POST', '/clone_settings'): {'json': {'from': slug, 'expected_revision': 1}},
        # prompt-pack CRUD. '{name}' (route_params) is a stored pack
        # PREPARE resets to revision 1 immediately before each of these
        # (see the _prompt_pack_* PREPARE hooks) -- independent of
        # whatever an earlier route in the same pass left behind.
        ('POST', '/prompt_packs'): {
            'json': {'name': f'{slug}-newpack', 'body': _prompt_pack_body()}
        },
        ('POST', '/prompt_packs/validate'): {'json': {'name': None, 'body': _prompt_pack_body()}},
        ('POST', '/prompt_packs/test'): {'json': {'call': 'region_visible', 'crop_ids': [item]}},
        ('POST', '/prompt_packs/active/rollback'): {'json': {'expected_active': None}},
        ('POST', '/prompt_packs/{name}/clone'): {
            'json': {'new_name': f'{slug}-clone', 'source': 'stored'}
        },
        ('PUT', '/prompt_packs/{name}'): {
            'json': {'expected_revision': 1, 'body': _prompt_pack_body()}
        },
        ('DELETE', '/prompt_packs/{name}'): {'params': {'expected_revision': '1'}},
        ('POST', '/prompt_packs/{name}/activate'): {
            'json': {'revision': None, 'expected_active': None, 'force': False}
        },
        # region-profile CRUD. Same PREPARE-resets-to-a-known-revision
        # pattern as the pack routes above.
        ('POST', '/region_profiles'): {
            'json': {'name': f'{slug}-newprofile', 'body': _region_profile_body()}
        },
        ('POST', '/region_profiles/validate'): {
            'json': {'name': None, 'body': _region_profile_body()}
        },
        ('POST', '/region_profiles/validate_segmenter_prompt'): {
            'json': {'text_prompt': 'test region', 'sole_leg': True}
        },
        ('POST', '/region_profiles/test'): {
            'json': {'crop_id': item, 'draft': _region_profile_body()}
        },
        ('POST', '/region_profiles/active/rollback'): {'json': {'expected_active': None}},
        ('POST', '/region_profiles/deactivate'): {'json': {'expected_active': None}},
        ('POST', '/region_profiles/{name}/clone'): {
            'json': {'new_name': f'{slug}-profileclone', 'source': 'stored'}
        },
        ('PUT', '/region_profiles/{name}'): {
            'json': {'expected_revision': 1, 'body': _region_profile_body()}
        },
        ('DELETE', '/region_profiles/{name}'): {'params': {'expected_revision': '1'}},
        ('POST', '/region_profiles/{name}/activate'): {
            'json': {'revision': None, 'expected_active': None, 'force': True}
        },
        # Ingest detector profiles: same shape as the open-vocabulary routes.
        ('POST', '/ingest_profiles'): {
            'json': {'name': f'{slug}-newprofile', 'body': _ingest_profile_body()}
        },
        ('POST', '/ingest_profiles/validate'): {
            'json': {'name': None, 'body': _ingest_profile_body()}
        },
        ('POST', '/ingest_profiles/active/rollback'): {'json': {'expected_active': None}},
        ('POST', '/ingest_profiles/deactivate'): {'json': {'expected_active': None}},
        ('POST', '/ingest_profiles/{name}/clone'): {
            'json': {'new_name': f'{slug}-profileclone', 'source': 'stored'}
        },
        ('PUT', '/ingest_profiles/{name}'): {
            'json': {'expected_revision': 1, 'body': _ingest_profile_body()}
        },
        ('DELETE', '/ingest_profiles/{name}'): {'params': {'expected_revision': '1'}},
        ('POST', '/ingest_profiles/{name}/activate'): {
            'json': {'revision': None, 'expected_active': None, 'force': True}
        },
        # Open-vocabulary prompt sets: same shape as the region-profile routes.
        ('POST', '/open_vocab'): {'json': {'name': f'{slug}-newset', 'body': _open_vocab_body()}},
        ('POST', '/open_vocab/validate'): {'json': {'name': None, 'body': _open_vocab_body()}},
        ('POST', '/search/image'): {'data': {'image_id': image_id(slug)}},
        ('POST', '/open_vocab/test'): {
            'json': {'image_id': image_id(slug), 'target': _open_vocab_body()['targets'][0]}
        },
        ('POST', '/open_vocab/active/rollback'): {'json': {'expected_active': None}},
        ('POST', '/open_vocab/deactivate'): {'json': {'expected_active': None}},
        ('POST', '/open_vocab/{name}/clone'): {
            'json': {'new_name': f'{slug}-setclone', 'source': 'stored'}
        },
        ('PUT', '/open_vocab/{name}'): {
            'json': {'expected_revision': 1, 'body': _open_vocab_body()}
        },
        ('DELETE', '/open_vocab/{name}'): {'params': {'expected_revision': '1'}},
        ('POST', '/open_vocab/{name}/activate'): {
            'json': {'revision': None, 'expected_active': None, 'force': True}
        },
    }
