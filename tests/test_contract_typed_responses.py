"""Every curation route that returns JSON declares its body in the OpenAPI contract.

A response whose schema is empty or a bare ``object`` carries no contract: a
field added to it reaches clients unannounced. The allowlist below is the
complete list of routes still in that state, each under a justification; a
route that gets a model must leave the list (a stale entry fails), and a new
untyped route fails until it is typed or listed with a reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CONTRACT = Path(__file__).resolve().parents[1] / 'contracts' / 'openapi' / 'curation.json'
PROJECT_PREFIX = '/curation/projects/{project}'

STREAM_OR_FILE = frozenset(
    {
        'GET /curation/about/license',
        'GET /curation/about/notices',
        'GET /curation/events',
        'GET /crops/{crop_id}/preview',
        'GET /crops/{crop_id}/region_thumbnail',
        'GET /crops/{crop_id}/thumbnail',
        'GET /events',
        'GET /export/registry/{artifact}',
        'GET /images/{image_id}/file',
        'GET /images/{image_id}/thumbnail',
        'GET /library/exports/{export_id}/file',
        'GET /library/faces/{face_id}/thumbnail',
        'GET /library/photos/{image_id}/files/{role}',
        'GET /library/photos/{image_id}/preview',
        'GET /library/prints/{print_id}/output/file',
        'POST /library/phone/sync/stream',
        'GET /library/phone/photos/{image_id}/thumbnail',
        'GET /library/phone/photos/{image_id}/preview',
        'GET /library/phone/photos/{image_id}/original',
        'GET /library/phone/photos/{image_id}/members/{role}',
        'GET /library/renders/{render_id}/file',
        'GET /library/videos/{image_id}/file',
        'GET /library/videos/{image_id}/clip/file',
        'GET /library/music/{track_id}/audio',
        'GET /library/phone/shared/{share_id}/photos/{image_id}/download',
        'GET /library/phone/shared/{share_id}/photos/{image_id}/preview',
        'GET /library/phone/shared/{share_id}/photos/{image_id}/thumbnail',
        'GET /pipeline/events',
        'GET /train/artifacts/{job_id}/{name}',
        'GET /library/videos/{image_id}/remux',
        'GET /library/videos/{image_id}/hls/index.m3u8',
        'GET /library/videos/{image_id}/hls/{name}',
        'GET /library/videos/{image_id}/captions/{caption_id}.vtt',
        'GET /library/videos/{image_id}/preview',
        'GET /library/videos/{image_id}/storyboard.vtt',
        'GET /library/videos/{image_id}/storyboard/{sheet}',
        'GET /library/videos/{image_id}/still',
        # RFC 8058 one-click unsubscribe: 200 with no body at all
        'POST /curation/notifications/unsubscribe/{token}',
        # the pictures and the zip of a share, outside a project
        'GET /curation/s/{link_id}/photos/{image_id}/download',
        'GET /curation/s/{link_id}/photos/{image_id}/full',
        'GET /curation/s/{link_id}/photos/{image_id}/preview',
        'GET /curation/s/{link_id}/photos/{image_id}/thumbnail',
        'GET /curation/shared/albums/{share_id}/photos/{image_id}/download',
        'GET /curation/shared/albums/{share_id}/photos/{image_id}/full',
        'GET /curation/shared/albums/{share_id}/photos/{image_id}/preview',
        'GET /curation/shared/albums/{share_id}/photos/{image_id}/thumbnail',
        'GET /curation/shared/partners/{partner_id}/photos/{image_id}/download',
        'GET /curation/shared/partners/{partner_id}/photos/{image_id}/full',
        'GET /curation/shared/partners/{partner_id}/photos/{image_id}/preview',
        'GET /curation/shared/partners/{partner_id}/photos/{image_id}/thumbnail',
        'GET /curation/s/{link_id}/zip/{export_id}/file',
        # the file and the download of a shared video: the burned copy or the video itself, with byte ranges
        'GET /curation/s/{link_id}/videos/{image_id}/download',
        'GET /curation/s/{link_id}/videos/{image_id}/file',
        'GET /curation/shared/albums/{share_id}/videos/{image_id}/download',
        'GET /curation/shared/albums/{share_id}/videos/{image_id}/file',
        'GET /curation/shared/partners/{partner_id}/videos/{image_id}/download',
        'GET /curation/shared/partners/{partner_id}/videos/{image_id}/file',
    }
)

LEGACY_DICT = frozenset(
    {
        'POST /crops/discard_batch',
        'POST /crops/flag_new_class',
        'POST /crops/{crop_id}/discard',
        'GET /crops/{crop_id}/history',
        'DELETE /crops/{crop_id}/label',
        'POST /crops/{crop_id}/label/undo',
        'POST /crops/{crop_id}/region/undo',
        'POST /crops/{crop_id}/review_dismiss',
        'POST /crops/{crop_id}/review_undismiss',
        'POST /crops/{crop_id}/vlm_dismiss',
        'POST /crops/{crop_id}/vlm_dismiss/undo',
        'POST /crops/{crop_id}/probe_dismiss',
        'POST /crops/{crop_id}/probe_dismiss/undo',
        'GET /review/raw_label_clusters',
        'GET /review/unmatched_terms',
        'POST /select/cancel',
        'GET /select/status',
    }
)


JUSTIFICATIONS = {
    'STREAM_OR_FILE': 'a server-sent event stream, a file/image download or an answer with no body: not a JSON body',
    'LEGACY_DICT': (
        'a free-form dict payload from before 0.4.0 that gained no field in 0.4.0; '
        'typed route by route (this list only shrinks)'
    ),
}
ALLOWED = STREAM_OR_FILE | LEGACY_DICT


def _is_untyped(schema: dict[str, Any] | None) -> bool:
    if not schema:
        return True
    return (
        schema.get('type') == 'object'
        and not schema.get('properties')
        and 'additionalProperties' in schema
    )


def _untyped_routes() -> set[str]:
    paths = json.loads(CONTRACT.read_text())['paths']
    found = set()
    for path, operations in paths.items():
        for method, operation in operations.items():
            for status, response in operation['responses'].items():
                if not status.startswith('2') or status == '204':
                    continue
                schema = response.get('content', {}).get('application/json', {}).get('schema')
                if _is_untyped(schema):
                    found.add(f'{method.upper()} {path.removeprefix(PROJECT_PREFIX)}')
    return found


def test_every_json_response_is_typed_or_justified() -> None:
    untyped = _untyped_routes() - ALLOWED
    assert not untyped, (
        'these routes return an untyped body; give them a response model '
        f'(response_model= or responses={{200: {{"model": ...}}}}): {sorted(untyped)}'
    )


def test_allowlist_has_no_stale_entries() -> None:
    stale = ALLOWED - _untyped_routes()
    assert not stale, f'typed (or gone) since: remove from the allowlist: {sorted(stale)}'


def test_allowlist_groups_do_not_overlap() -> None:
    assert not STREAM_OR_FILE & LEGACY_DICT
    assert set(JUSTIFICATIONS) == {'STREAM_OR_FILE', 'LEGACY_DICT'}


def test_the_routes_that_gained_fields_are_typed() -> None:
    # The 0.4.0 additions the frontend reads: they must never fall back to the allowlist.
    must_be_typed = {
        'GET /search/text',
        'GET /stats/dataset',
        'GET /review/{tab}',
        'GET /crops/locate',
        'GET /review/{tab}/locate',
        'PUT /crops/batch_label',
        'POST /crops/move',
        'POST /crops/batch_exclude',
        'POST /crops/batch_unexclude',
        'PATCH /crops/{crop_id}/region_meta',
        'PUT /crops/{crop_id}/regions',
        'PUT /crops/batch_regions',
        'PATCH /crops/{crop_id}/regions/{box_id}',
        'POST /regions/batch_status',
        'POST /regions/batch_box_state',
        'GET /pipeline/auto_label/status',
        'GET /pipeline/auto_label/status/{job_id}',
        'POST /pipeline/auto_label/start',
        'POST /open_vocab/validate',
    }
    assert not must_be_typed & ALLOWED
