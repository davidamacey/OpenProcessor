"""Every route that starts a job takes an ``Idempotency-Key`` header (decision D-58).

The walk reads ``app.routes`` the way ``tests/auth/test_route_access.py`` does. A route starts a job
when it answers 202 (accepted, work follows) or when its answer names the job it queued; a cancel
is not a start. A route added without the header fails here.
"""

from __future__ import annotations

from _full_app import full_openapi
from fastapi.routing import iter_route_contexts

from src.main import app


HEADER = 'Idempotency-Key'
JOB_FIELDS = {'job_id', 'job', 'job_ids', 'sweep_job_id', 'purge_job_id'}

# Routes the walk finds that need no header, each with its reason.
EXEMPT = {
    # S3 delivers the bucket event; the object key and etag already dedupe the work.
    ('POST', '/curation/projects/{project}/ingest/sources/{source_id}/events'): 'caller is S3',
    # A repeat of the DELETE is idempotent on the project row (``deleting`` answers 202 again).
    ('DELETE', '/curation/projects/{project}'): 'idempotent on the project row',
    # These share the project envelope, whose ``job_id`` is set only by the DELETE.
    ('PATCH', '/curation/projects/{project}'): 'envelope field only',
    ('POST', '/curation/projects/{project}/archive'): 'envelope field only',
    ('POST', '/curation/projects/{project}/unarchive'): 'envelope field only',
    ('POST', '/curation/projects/{project}/clone_settings'): 'envelope field only',
}


def _headers(dependant: object) -> set[str]:
    names = {p.alias or p.name for p in getattr(dependant, 'header_params', [])}
    for sub in getattr(dependant, 'dependencies', []):
        names |= _headers(sub)
    return names


def _starts_a_job(ctx: object) -> bool:
    methods = getattr(ctx, 'methods', None) or {'GET'}
    path = str(getattr(ctx, 'path', ''))
    if methods == {'GET'} or path.rstrip('/').rsplit('/', 2)[-2:][0] == 'cancel':
        return False
    if path.endswith('/cancel') or '/cancel/' in path:
        return False
    if getattr(ctx, 'status_code', None) == 202 or 202 in (getattr(ctx, 'responses', None) or {}):
        return True
    fields = set(getattr(getattr(ctx, 'response_model', None), 'model_fields', None) or ())
    return bool(fields & JOB_FIELDS)


def _job_start_routes() -> list[tuple[str, str, object]]:
    return [
        (method, ctx.path, ctx.dependant)
        for ctx in iter_route_contexts(app.routes)
        if ctx.path and getattr(ctx, 'endpoint', None) is not None and _starts_a_job(ctx)
        for method in sorted(ctx.methods or ())
        if method != 'HEAD'
    ]


def test_the_walk_finds_the_job_start_routes() -> None:
    found = {(m, p) for m, p, _d in _job_start_routes()}
    assert ('POST', '/curation/projects/{project}/library/encoder/re_embed') in found
    assert ('POST', '/curation/projects/{project}/train/start') in found
    assert ('POST', '/curation/projects/{project}/scores/cancel') not in found


def test_every_job_start_route_takes_the_idempotency_key() -> None:
    missing = [
        f'{m} {p}'
        for m, p, dep in _job_start_routes()
        if HEADER not in _headers(dep) and (m, p) not in EXEMPT
    ]
    assert missing == []


def test_the_exemptions_name_real_routes() -> None:
    existing = {(m, p) for m, p, _d in _job_start_routes()}
    assert set(EXEMPT) <= existing


def test_the_shared_header_is_bounded() -> None:
    op = full_openapi()['paths']['/curation/projects/{project}/library/encoder/re_embed']['post']
    header = next(p for p in op['parameters'] if p['name'] == HEADER)
    assert (
        header['schema']['anyOf'][0]['minLength'],
        header['schema']['anyOf'][0]['maxLength'],
    ) == (8, 190)


# Kinds with no one-active-per-scope rule, each with why a second start is meant to be allowed.
# Every other kind answers a second start of the same scope with 409 `job_busy` and the running
# job's id (``src/services/jobs/service.py``), a repeat of one key with the first job.
NOT_EXCLUSIVE = {
    'noop': 'test kind',
    'sleep_noop': 'test kind',
    'library_album_members': 'an edit of a chosen set of photos; two edits are two sets',
    'library_bulk_op': 'an edit of a chosen set of photos; two edits are two sets',
    'library_gpx_geotag': 'one track per run; two tracks are two runs',
    'library_metadata_edit': 'an edit of a chosen set of photos; two edits are two sets',
    'library_send': 'a send of a chosen set of photos; two sends are two sets',
    'library_memory_from_prompt': 'each prompt makes its own memory',
    'library_search_ask': 'an interactive question; each is its own',
    'phone_marks_rule': 'started by the phone upload, not by a button',
    'privacy_redact': 'one burned copy per key; a repeat of the key is one job, two keys are two copies',
}


def test_every_kind_is_exclusive_per_scope_or_listed() -> None:
    from src.config.job_kinds import KINDS

    open_kinds = {name for name, kind in KINDS.items() if kind.exclusive_group is None}
    assert open_kinds == set(NOT_EXCLUSIVE)
