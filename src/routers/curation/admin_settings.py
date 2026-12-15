"""``/curation/admin/settings``: the deployment-wide server settings (sign-in, email, phones, videos, exports).

Class ``admin`` for both routes (``authenticate`` has enforced it); the write also asks for step-up
(INTERFACE section 6). Thin adapters over :mod:`src.services.server_settings`. A ``PATCH`` replaces each section it
names whole and answers with every section; a stale ``expected_revision`` is 409 ``revision_conflict`` and a value
outside its bounds is 422 naming the field. Each write adds a line to the audit log naming the sections, never a value.
"""

from __future__ import annotations

from fastapi import Depends, Request

from src.core.auth import request_context, require_reauth
from src.routers.curation._api_error import api_error
from src.routers.curation.projects import global_router
from src.schemas.curation.admin_settings import ServerSettingsAnswer, ServerSettingsPatch
from src.services.server_settings import service, store
from src.services.server_settings.service import RevisionConflictError


StepUp = Depends(require_reauth)


@global_router.get('/admin/settings', response_model=ServerSettingsAnswer, tags=['admin'])
async def get_server_settings() -> ServerSettingsAnswer:
    """Every section with its values (the defaults while nothing is saved), the revision to send back, and the
    words and options the settings screen shows."""
    return service.answer(await store.current_loaded())


@global_router.patch(
    '/admin/settings', response_model=ServerSettingsAnswer, tags=['admin'], dependencies=[StepUp]
)
async def patch_server_settings(
    body: ServerSettingsPatch, request: Request
) -> ServerSettingsAnswer:
    """Replace the sections named (a field a section leaves out takes its default). 409 `revision_conflict` when
    `expected_revision` is not the stored revision; 422 for a value outside its bounds, naming the field."""
    try:
        saved = await service.save(
            body.sections(),
            expected_revision=body.expected_revision,
            context=request_context(request),
        )
    except RevisionConflictError as exc:
        raise api_error(
            409,
            'revision_conflict',
            f'the server settings are at revision {exc.current_revision}',
            current_revision=exc.current_revision,
        ) from exc
    return service.answer(saved)
