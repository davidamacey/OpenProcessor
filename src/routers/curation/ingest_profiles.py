"""``/ingest_profiles*``: named, revisioned ingest detector profiles (config axis
``ingest_profile``). The active profile is the project's ingest detector; with
none active the deployment's ``OP_INGEST_*`` profile applies.

Route-order note: ``schema``, ``validate``, ``active`` (+ its children) and
``deactivate`` are declared before ``/{name}`` and its children.
``POST /ingest_profiles/{name}/clone`` lives in ``_ingest_profile_clone.py``
(imported at the bottom for its registration side effect).
"""

from __future__ import annotations

from typing import Any

from fastapi import Query, Response

from src.config import get_curation_config
from src.core.wire_json import WireJSONResponse
from src.domain.detector_ids import detector_id
from src.routers.curation._api_error import (
    active_conflict_error,
    api_error,
    revision_conflict_error,
    unknown_revision_error,
)
from src.routers.curation._common import router
from src.routers.curation._ingest_profile_models import (
    IngestProfileActivateRequest,
    IngestProfileActivateResponse,
    IngestProfileCreateRequest,
    IngestProfileDeactivateRequest,
    IngestProfileDoc,
    IngestProfileFieldSchema,
    IngestProfileList,
    IngestProfileRevisionsResponse,
    IngestProfileRevisionSummary,
    IngestProfileRollbackRequest,
    IngestProfileSaveRequest,
    IngestProfileSchema,
    IngestProfileSummary,
    IngestProfileTemplateSummary,
    IngestProfileValidateRequest,
    IngestProfileValidation,
)
from src.schemas.curation.config_common import ActiveConfigResponse, ActiveRef
from src.schemas.curation.ingest_profile import IngestProfileBody
from src.services.config_store import ActiveConflictError, RevisionConflictError, get_config_store
from src.services.config_store.activation_view import build_active_config_response
from src.services.config_store.ingest_profile_validation import (
    taken_message,
    validate_ingest_profile,
)
from src.services.config_store.ingest_profiles import (
    IngestProfileRecord,
    activate_profile,
    all_known_names,
    build_record,
    delete_profile,
    get_revision_record,
    list_revisions,
    rollback_profile,
    save_profile,
    template_names,
)
from src.services.curation.ingest_detector import (
    IngestProfileUnresolvedError,
    project_ingest_profiles,
)


def _cost_sentence(calls: int) -> str:
    if calls == 1:
        return 'This profile runs one detector, so each photo costs one model call.'
    return (
        f'This profile runs {calls} detectors, so each photo costs {calls} model calls. '
        'Every added detector adds its own objects to the photo; none replaces another.'
    )


def _main_change_sentence(body: IngestProfileBody) -> str | None:
    """A warning, never a refusal: the first detector decides the ids photos already have."""
    try:
        active = project_ingest_profiles().detectors[0]
    except IngestProfileUnresolvedError as exc:
        raise api_error(503, 'config_store_unavailable', str(exc)) from exc
    if not active.detector_model:
        return None
    first = body.detectors[0]
    if (first.model, first.version) == (active.detector_model, active.detector_version):
        return None
    old = detector_id(active.detector_model, active.detector_version)
    return (
        'The first detector keeps the object ids photos already have. '
        f'Photos already in this project were found by {old}; a new ingest treats '
        f"{old}'s boxes as another detector's and adds new objects."
    )


def _cost(body: IngestProfileBody) -> dict[str, Any]:
    calls = len(body.detectors)
    return {
        'model_calls_per_photo': calls,
        'cost_sentence': _cost_sentence(calls),
        'main_change_sentence': _main_change_sentence(body),
    }


def _to_doc(record: IngestProfileRecord, *, validation: Any = None) -> IngestProfileDoc:
    body = IngestProfileBody.model_validate(record.body)
    return IngestProfileDoc(
        **_cost(body),
        name=record.name,
        source=record.source,
        read_only=record.read_only,
        revision=record.revision,
        etag=record.etag,
        description=record.description,
        body=body,
        created_at=record.created_at,
        updated_at=record.updated_at,
        cloned_from=record.cloned_from,
        active=record.active,
        active_revision=record.active_revision,
        validation=validation,
    )


def _to_summary(record: IngestProfileRecord) -> IngestProfileSummary:
    body = IngestProfileBody.model_validate(record.body)
    return IngestProfileSummary(
        name=record.name,
        source=record.source,
        read_only=record.read_only,
        revision=record.revision,
        etag=record.etag,
        models=[d.model for d in body.detectors],
        active=record.active,
        active_revision=record.active_revision,
        updated_at=record.updated_at,
    )


def _active_conflict(exc: ActiveConflictError) -> Any:
    return active_conflict_error('the active ingest profile', exc.current)


def _schema_rows() -> list[IngestProfileFieldSchema]:
    rows: list[IngestProfileFieldSchema] = []
    for scope in ('main', 'later'):
        rows.extend(
            [
                IngestProfileFieldSchema(
                    scope=scope,
                    field='model',
                    label='Triton model',
                    type='string',
                    help='A model loaded on Triton. Its boxes are added to the photo; '
                    'a model appears once in the list.',
                ),
                IngestProfileFieldSchema(
                    scope=scope, field='version', label='Model version', type='string', default='1'
                ),
                IngestProfileFieldSchema(
                    scope=scope,
                    field='output',
                    label='Output',
                    type='string',
                    default='fused',
                    choices=['fused', 'raw'],
                    help=(
                        'The main detector serves fused boxes only.'
                        if scope == 'main'
                        else 'Fused: boxes ready to use. Raw: boxes that need suppression.'
                    ),
                ),
                IngestProfileFieldSchema(
                    scope=scope,
                    field='input_size',
                    label='Input size',
                    type='int',
                    min=32,
                    max=4096,
                    help='Empty inherits the deployment value.',
                ),
                IngestProfileFieldSchema(
                    scope=scope,
                    field='labels_path',
                    label='Labels file',
                    type='string',
                    default='',
                    help='A labels.txt inside the model repository; empty reads the one in '
                    "the model's own directory.",
                ),
                IngestProfileFieldSchema(
                    scope=scope,
                    field='confidence_floor',
                    label='Confidence floor',
                    type='float',
                    min=0.0,
                    max=1.0,
                    help='Empty inherits the deployment value.',
                ),
                IngestProfileFieldSchema(
                    scope=scope,
                    field='batch_limit',
                    label='Batch limit',
                    type='int',
                    min=1,
                    max=256,
                    help='Empty inherits the deployment value.',
                ),
            ]
        )
    return rows


@router.get('/ingest_profiles/schema', response_model=IngestProfileSchema)
async def get_ingest_profile_schema() -> IngestProfileSchema:
    return IngestProfileSchema(
        fields=_schema_rows(), max_detectors=get_curation_config().ingest_max_detectors
    )


@router.post('/ingest_profiles/validate', response_model=IngestProfileValidation)
async def validate_ingest_profile_route(
    body: IngestProfileValidateRequest, for_activation: bool = False
) -> IngestProfileValidation:
    from src.app.resources import get_async_triton_pool

    await get_config_store().refresh()
    report = await validate_ingest_profile(
        body.name,
        body.body.model_dump(),
        existing_names=all_known_names(),
        for_activation=for_activation,
        pool_provider=get_async_triton_pool,
    )
    return IngestProfileValidation(**report.model_dump(), **_cost(body.body))


@router.get('/ingest_profiles/active', response_model=ActiveConfigResponse)
async def get_active_ingest_profile() -> ActiveConfigResponse:
    return await build_active_config_response(axis='ingest_profile')


@router.post('/ingest_profiles/active/rollback', response_model=ActiveConfigResponse)
async def rollback_active_ingest_profile(
    body: IngestProfileRollbackRequest,
) -> ActiveConfigResponse:
    expected = body.expected_active.model_dump() if body.expected_active is not None else None
    try:
        await rollback_profile(expected_active=expected)
    except LookupError as exc:
        if exc.args and exc.args[0] == 'previous_deleted':
            raise api_error(
                409, 'previous_deleted', 'the previous profile was deleted; cannot roll back to it'
            ) from exc
        raise api_error(
            409, 'no_previous', 'there is no previous activation to roll back to'
        ) from exc
    except ActiveConflictError as exc:
        raise _active_conflict(exc) from exc
    return await build_active_config_response(axis='ingest_profile')


@router.post('/ingest_profiles/deactivate', response_model=ActiveConfigResponse)
async def deactivate_ingest_profile(body: IngestProfileDeactivateRequest) -> ActiveConfigResponse:
    expected = body.expected_active.model_dump() if body.expected_active is not None else None
    try:
        await activate_profile(name=None, revision=None, expected_active=expected)
    except ActiveConflictError as exc:
        raise _active_conflict(exc) from exc
    return await build_active_config_response(axis='ingest_profile')


@router.get('/ingest_profiles', response_model=IngestProfileList)
async def list_ingest_profiles(
    include_templates: bool = Query(
        default=False,
        description='Also return the shipped example templates in `templates`; they are omitted by default.',
    ),
) -> IngestProfileList:
    store = get_config_store()
    await store.refresh()
    templates = set(template_names())
    records = [build_record(n) for n in sorted(all_known_names() - templates)]
    template_rows: list[IngestProfileTemplateSummary] = []
    if include_templates:
        for template_name in sorted(templates):
            rec = build_record(template_name)
            body = IngestProfileBody.model_validate(rec.body if rec else {})
            template_rows.append(
                IngestProfileTemplateSummary(
                    name=template_name,
                    path=f'examples/ingest_profiles/{template_name}.json',
                    models=[d.model for d in body.detectors],
                )
            )
    ref = store.current.active_ingest_profile
    active_name, active_revision = ref if isinstance(ref, tuple) else (None, None)
    return IngestProfileList(
        profiles=[_to_summary(r) for r in records if r is not None],
        templates=template_rows,
        active=ActiveRef(name=active_name, revision=active_revision),
        config_revision=store.current.config_revision,
        stale=store.current.stale,
    )


@router.post('/ingest_profiles', response_model=IngestProfileDoc, status_code=201)
async def create_ingest_profile(body: IngestProfileCreateRequest) -> IngestProfileDoc:
    await get_config_store().refresh()
    existing = all_known_names()
    report = await validate_ingest_profile(
        body.name, body.body.model_dump(), existing_names=existing - {body.name}
    )
    if any(
        e.code in ('ingest_profile_name_invalid', 'ingest_profile_name_reserved')
        for e in report.errors
    ):
        raise api_error(422, 'validation_failed', 'the profile name is not usable', report=report)
    if body.name in existing:
        raise api_error(409, 'name_conflict', taken_message(body.name))
    if not report.ok:
        raise api_error(
            422,
            'validation_failed',
            f'the profile has {len(report.errors)} error(s)',
            report=report,
        )
    record = await save_profile(
        name=body.name,
        body=body.body.model_dump(),
        expected_revision=None,
        description=body.description,
    )
    return _to_doc(record, validation=report)


@router.get('/ingest_profiles/{name}', response_model=IngestProfileDoc)
async def get_ingest_profile(name: str) -> Any:
    await get_config_store().refresh()
    record = build_record(name)
    if record is None:
        raise api_error(404, 'not_found', f'{name!r} is not a known ingest profile')
    return WireJSONResponse(
        content=_to_doc(record).model_dump(), headers={'ETag': f'"{record.etag}"'}
    )


@router.get('/ingest_profiles/{name}/revisions', response_model=IngestProfileRevisionsResponse)
async def list_ingest_profile_revisions(name: str) -> IngestProfileRevisionsResponse:
    revisions = await list_revisions(name)
    if revisions is None:
        raise api_error(404, 'not_found', f'{name!r} is not a stored ingest profile')
    return IngestProfileRevisionsResponse(
        name=name,
        revisions=[
            IngestProfileRevisionSummary(
                revision=r.revision,
                saved_at=r.saved_at,
                cloned_from=r.cloned_from,
                description=r.description,
            )
            for r in revisions
        ],
    )


@router.get('/ingest_profiles/{name}/revisions/{revision}', response_model=IngestProfileDoc)
async def get_ingest_profile_revision(name: str, revision: int) -> IngestProfileDoc:
    record = await get_revision_record(name, revision)
    if record is None:
        raise unknown_revision_error(name, revision)
    return _to_doc(record)


@router.put('/ingest_profiles/{name}', response_model=IngestProfileDoc)
async def save_ingest_profile(name: str, body: IngestProfileSaveRequest) -> IngestProfileDoc:
    await get_config_store().refresh()
    existing = build_record(name)
    if existing is None:
        raise api_error(404, 'not_found', f'{name!r} is not a known ingest profile')
    if existing.read_only:
        raise api_error(403, 'read_only', f'{name!r} is read-only')
    report = await validate_ingest_profile(name, body.body.model_dump(), existing_names=frozenset())
    if not report.ok:
        raise api_error(
            422,
            'validation_failed',
            f'the profile has {len(report.errors)} error(s)',
            report=report,
        )
    try:
        record = await save_profile(
            name=name,
            body=body.body.model_dump(),
            expected_revision=body.expected_revision,
            description=body.description if body.description is not None else existing.description,
        )
    except RevisionConflictError as exc:
        raise revision_conflict_error(name, exc.current_revision) from exc
    return _to_doc(record, validation=report)


@router.delete('/ingest_profiles/{name}', status_code=204)
async def delete_ingest_profile(name: str, expected_revision: int) -> None:
    store = get_config_store()
    await store.refresh()
    record = build_record(name)
    if record is None:
        raise api_error(404, 'not_found', f'{name!r} is not a known ingest profile')
    if record.read_only:
        raise api_error(403, 'read_only', f'{name!r} is read-only')
    ref = store.current.active_ingest_profile
    if isinstance(ref, tuple) and ref[0] == name:
        raise api_error(409, 'in_use', f'{name!r} is the active ingest profile')
    try:
        await delete_profile(name=name, expected_revision=expected_revision)
    except RevisionConflictError as exc:
        raise revision_conflict_error(name, exc.current_revision) from exc
    return Response(status_code=204)  # type: ignore[return-value]


@router.post('/ingest_profiles/{name}/activate', response_model=IngestProfileActivateResponse)
async def activate_ingest_profile(
    name: str, body: IngestProfileActivateRequest
) -> IngestProfileActivateResponse:
    from src.services.config_store.activation_gate import run_activation_gate

    await get_config_store().refresh()
    record = build_record(name, revision=body.revision)
    if record is None and body.revision is not None:
        # the snapshot holds only each profile's current revision; an older one is read
        record = await get_revision_record(name, body.revision)
    if record is None:
        raise api_error(404, 'not_found', f'{name!r} is not a known ingest profile')
    changes = _main_change_sentence(IngestProfileBody.model_validate(record.body))
    report = await run_activation_gate('ingest_profile', name, record.revision, force=body.force)
    expected = body.expected_active.model_dump() if body.expected_active is not None else None
    try:
        await activate_profile(name=name, revision=record.revision, expected_active=expected)
    except ActiveConflictError as exc:
        raise _active_conflict(exc) from exc
    response = await build_active_config_response(axis='ingest_profile')
    return IngestProfileActivateResponse(
        **response.model_dump(), validation=report, main_change_sentence=changes
    )


# POST /ingest_profiles/{name}/clone lives in _ingest_profile_clone.py (imported
# for its route-registration side effect).
from src.routers.curation import _ingest_profile_clone  # noqa: E402,F401  # bottom-of-module import breaks a circular import; imported for its side effect
