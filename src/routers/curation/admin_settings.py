"""``/curation/admin/settings``: the deployment-wide server settings (sign-in, email, phones, videos, exports, models).

Class ``admin`` for both routes (``authenticate`` has enforced it); the write also asks for step-up
(INTERFACE section 6). Thin adapters over :mod:`src.services.server_settings`. A ``PATCH`` changes the fields it
sends of each section it names (a field it leaves out keeps its stored value) and answers with every section; a stale ``expected_revision`` is 409 ``revision_conflict`` and a value
outside its bounds is 422 naming the field. Each write adds a line to the audit log naming the sections, never a value.

The ``models`` section turns models off (``GET /models/catalog`` lists them): a name the catalog does not list is 422, a
model a profile in force runs is 409 ``in_use``, and a loaded model that was turned off is unloaded after the save.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError

from src.core.auth import request_context, require_reauth
from src.routers.curation._api_error import api_error
from src.routers.curation.projects import global_router
from src.schemas.curation.admin_settings import ServerSettingsAnswer, ServerSettingsPatch
from src.services.models import model_switch
from src.services.server_settings import service, sign_in_guard, store
from src.services.server_settings.model import InvalidSectionError, UnreadableServerSettingsError
from src.services.server_settings.service import RevisionConflictError


StepUp = Depends(require_reauth)


def _unreadable(exc: UnreadableServerSettingsError) -> HTTPException:
    """500 `server_settings_unreadable` naming the fields that do not validate (never a value), with the revision a
    repairing `PATCH` sends back."""
    fields = {} if exc.revision is None else {'current_revision': exc.revision}
    return api_error(500, 'server_settings_unreadable', str(exc), **fields)


@global_router.get('/admin/settings', response_model=ServerSettingsAnswer, tags=['admin'])
async def get_server_settings() -> ServerSettingsAnswer:
    """Every section with its values (the defaults while nothing is saved), the revision to send back, and the
    words and options the settings screen shows."""
    try:
        return service.answer(await store.current_loaded())
    except UnreadableServerSettingsError as exc:
        raise _unreadable(exc) from exc


@global_router.patch(
    '/admin/settings', response_model=ServerSettingsAnswer, tags=['admin'], dependencies=[StepUp]
)
async def patch_server_settings(
    body: ServerSettingsPatch, request: Request
) -> ServerSettingsAnswer:
    """Change the fields sent of the sections named: a field left out keeps its stored value, `null` clears it, and
    the merged section is validated whole. 409 `revision_conflict` when `expected_revision` is not the stored
    revision; 422 for a value outside its bounds, a half-set account, password sign-in turned off with no single sign-on
    provider that answers its discovery document or a model name the catalog does not list, naming the field; 409 `in_use`
    for a model that cannot be turned off; 500
    `server_settings_unreadable` while a stored section does not validate and the change leaves it so."""
    try:
        await sign_in_guard.check_password_off(
            body.changes(), expected_revision=body.expected_revision
        )
        turned_off = body.changes().get('models', {}).get('turned_off', ())
        newly_off = await model_switch.check_turn_off(turned_off)
        saved = await service.save(
            body.changes(),
            expected_revision=body.expected_revision,
            context=request_context(request),
        )
    except InvalidSectionError as exc:
        raise RequestValidationError(exc.errors) from exc
    except model_switch.UnknownModelError as exc:
        where = ('body', 'models', 'turned_off')
        raise RequestValidationError(
            [{'type': 'value_error', 'loc': where, 'msg': str(exc)}]
        ) from exc
    except model_switch.ModelKeptOnError as exc:
        raise api_error(409, 'in_use', str(exc), model=exc.model) from exc
    except UnreadableServerSettingsError as exc:
        raise _unreadable(exc) from exc
    except RevisionConflictError as exc:
        raise api_error(
            409,
            'revision_conflict',
            f'the server settings are at revision {exc.current_revision}',
            current_revision=exc.current_revision,
        ) from exc
    await model_switch.unload(newly_off)
    return service.answer(saved)
