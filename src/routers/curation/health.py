"""Curation health: the project-scoped ``{prefix}/health`` (on the shared
curation ``router``) and the probes it shares with the global, project-less
``{api_prefix}/health`` in :mod:`src.routers.curation.global_status`.

Which keys of the scoped response are the bound project's (review delta 1):

- ``project`` -- the bound project's slug;
- ``registry`` -- the bound project's class registry file;
- ``region_profile`` -- the active region profile the project's
  region-scoped UI keys on.

Every other key (``status``'s frame engine/VLM inputs, ``frame_engine``, ``vlm``,
``mlflow_public_url``) is a deployment fact, identical for every project and served on the global ``/health``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from sqlalchemy.exc import SQLAlchemyError

from src.config import get_curation_config
from src.config.engine_client import REFUSED_MESSAGE, engine_headers
from src.core.dependencies import AsyncFrameEngineDep
from src.core.logging import get_logger
from src.db.schema_check import ProbeFailedError, database_probe
from src.routers.curation._api_error import api_error
from src.routers.curation._common import get_class_registry, router
from src.routers.curation._health_models import HealthResponse
from src.services.classes.registry import ClassRegistryError
from src.services.labeling.run_labeler import get_vlm_labeler
from src.services.labeling.vlm_endpoints import VlmEndpointUnavailableError
from src.services.resource_links import service_url
from src.utils.retry import note_refused_sign_in


logger = get_logger(__name__)


async def _registry_status() -> dict[str, Any]:
    """The class registry's state: ``exists`` is true once it is readable."""
    try:
        doc = await get_class_registry().snapshot()
    except (ClassRegistryError, SQLAlchemyError) as exc:
        return {'exists': False, 'detail': str(exc)}
    return {
        'exists': True,
        'classes': len(doc.classes),
        'registry_revision': doc.registry_revision,
        'updated_at': doc.updated_at,
    }


_DATABASE_PROBE_TIMEOUT_S = 2.0


async def database_reachable() -> bool:
    """Whether the database answers, bounded; the datastore every other answer depends on."""
    try:
        await asyncio.wait_for(asyncio.to_thread(database_probe), timeout=_DATABASE_PROBE_TIMEOUT_S)
    except (ProbeFailedError, TimeoutError):
        return False
    return True


async def frame_engine_status(frame_engine: Any) -> dict[str, Any]:
    """``{reachable, detail}`` for the shared model client."""
    status: dict[str, Any] = {'reachable': False, 'detail': ''}
    try:
        # AsyncFrameEngineDep is a single AsyncInferenceServerClient, not the pool.
        # Both have is_server_live; fall back to is_server_ready.
        if hasattr(frame_engine, 'is_server_live'):
            ok = await frame_engine.is_server_live(headers=engine_headers())
        elif hasattr(frame_engine, 'health_check'):
            ok = await frame_engine.health_check()
        else:
            ok = False
        status['reachable'] = bool(ok)
        if ok and hasattr(frame_engine, 'is_server_ready'):
            # ``ServerLive`` needs no sign-in, so a wrong secret only shows on a signed call.
            await frame_engine.is_server_ready(headers=engine_headers())
    except Exception as exc:  # health boundary: an unreachable server is the answer, not a 500
        if note_refused_sign_in(exc):
            raise api_error(503, 'engine_credentials_refused', REFUSED_MESSAGE) from exc
        logger.warning('frame_engine_status_probe_failed', exc_info=True)
        status['detail'] = str(exc)
    return status


def _vlm_summary(status: dict[str, Any], *, scoped: bool) -> str:
    """One sentence for the state of the VLM: what a screen says instead of joining the fragments
    of ``status`` (a sentence that said "not reachable" and then "no endpoint is configured")."""
    whose = 'for this project' if scoped else 'of this deployment'
    if status.get('configured') is False:
        if scoped:
            return (
                'No VLM is turned on for this project. Add an endpoint, test it, then activate '
                'it for this project.'
            )
        return 'No VLM is set up for this deployment.'
    if status['reachable']:
        model = f' (model {status["model"]})' if status.get('model') else ''
        return f'The VLM {whose} answers{model}.'
    said = status.get('last_error') or status.get('detail')
    problem = f': {said}' if said else ''
    return f'The VLM {whose} does not answer{problem}. Test its endpoint, or choose another.'


async def vlm_status(*, scoped: bool = True) -> dict[str, Any]:
    """``{reachable, configured?, model?, last_error?, detail?, summary}`` for a VLM endpoint
    (``configured`` false: none is set up, which is not an outage; ``summary`` says it in one
    sentence): the bound project's active one (``scoped``), or -- for the project-less global
    health -- the deployment's ``env`` built-in."""
    status = await _probe_vlm(scoped=scoped)
    return {**status, 'summary': _vlm_summary(status, scoped=scoped)}


async def _probe_vlm(*, scoped: bool) -> dict[str, Any]:
    status: dict[str, Any] = {'reachable': False}
    try:
        from src.services.config_store import get_global_config_store
        from src.services.labeling.vlm_endpoints import (
            active_vlm_endpoint,
            env_builtin,
            refresh_vlm_state,
        )

        if scoped:
            await refresh_vlm_state()
            endpoint = active_vlm_endpoint()
        else:
            await get_global_config_store().ensure_fresh()
            endpoint = env_builtin()
        if endpoint is None:
            status['configured'] = False
            status['detail'] = 'no VLM endpoint is configured'
            return status
        status['configured'] = True
        from src.services.labeling.vlm_factory import assert_may_connect

        await assert_may_connect(endpoint)
        if scoped:
            labeler = get_vlm_labeler(endpoint=endpoint, usage_source=None)
        else:
            # A health probe sends no prompt, and the project-scoped pack
            # lookup `get_vlm_labeler` does needs a bound project.
            from src.services.labeling.vlm_factory import labeler_for
            from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK

            labeler = labeler_for(endpoint, GENERIC_ITEM_PACK, usage_source=None)
        h = await labeler.health()
        status['reachable'] = h.reachable
        status['model'] = h.model
        if h.last_error:
            status['last_error'] = h.last_error
    except (VlmEndpointUnavailableError, ValueError) as exc:
        # the egress policy refused the endpoint or no endpoint resolves, or a URL or the pack is not usable;
        # ``health()`` reports an endpoint that does not answer as ``reachable=False``
        status['detail'] = str(exc)
    return status


@router.get('/health', response_model=HealthResponse)
async def curation_health(
    model_pool: AsyncFrameEngineDep,
) -> HealthResponse:
    """Aggregated health for the bound project: the frame engine + VLM + the project's registry,
    and the database as the floor of ``status``. See the
    module docstring for which keys are project-bound."""
    frame_engine = await frame_engine_status(model_pool)

    database_up = await database_reachable()

    vlm = await vlm_status()

    registry_status = await _registry_status()

    overall: Literal['ok', 'degraded', 'down']
    if frame_engine['reachable'] and database_up and registry_status.get('exists'):
        overall = 'ok' if vlm['reachable'] else 'degraded'
    elif database_up:
        overall = 'degraded'
    else:
        overall = 'down'

    from src.services.curation.region_vocabulary import region_profile_summary
    from src.services.detection.profile_registry import get_active_region_profile
    from src.services.embedding_spaces.readers import max_boxes_per_write

    active_profile = get_active_region_profile()
    region_profile = (
        region_profile_summary(active_profile, max_boxes_per_write=await max_boxes_per_write())
        if active_profile is not None
        else None
    )

    cfg = get_curation_config()
    return HealthResponse(
        status=overall,
        project=cfg.project_slug,
        frame_engine=frame_engine,
        vlm=vlm,
        registry=registry_status,
        region_profile=region_profile,
        mlflow_public_url=service_url('mlflow'),
    )
