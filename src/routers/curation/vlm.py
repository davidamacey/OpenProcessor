"""VLM-based labeling endpoint.

``POST /curation/vlm/label_batch`` queues a job (202 with its id; the work is
:mod:`src.services.curation.vlm_batch`, run by a worker); per-box verification of stored boxes is
the ``verify`` action of an assist run.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import HTTPException, Query

from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.routers.curation._vlm_route_models import VlmBatchAccepted, VlmLabelBatchRequest
from src.routers.curation.pipeline_params import ACKNOWLEDGE_EXTERNAL_DESC, VLM_DESC
from src.services.curation import vlm_batch_jobs
from src.services.labeling.run_labeler import get_vlm_labeler, resolve_pack


async def _resolve_request(vlm: Any, acknowledge_external: Any) -> tuple[str | None, Any]:
    """``(pack_name, RunVlm)`` for one VLM route call, through the shared gate. The pack is the
    ``prompt_pack`` axis's effective default: the config store's active pack, else the process
    default pack."""
    from src.services.curation.autolabel.run_vlm import resolve_run_vlm
    from src.services.curation.strategy_defaults import resolve_effective_default

    pack_name = await resolve_effective_default('prompt_pack')
    run = await resolve_run_vlm(
        vlm,
        pack=resolve_pack(pack_name),
        acknowledge_external=acknowledge_external,
    )
    return pack_name, run


async def request_pins(vlm: Any, acknowledge_external: Any) -> dict[str, Any]:
    """Resolve and gate the request's pack and endpoint now (a 422 or 409 before queueing) and
    return what the job runs against, as pinned ``params``."""
    from src.services.curation.autolabel.run_vlm import labeler_unavailable, require_run_vlm
    from src.services.labeling.vlm_endpoints import VlmEndpointUnavailableError
    from src.services.labeling.vlm_factory import assert_may_connect

    pack_name, run = await _resolve_request(vlm, acknowledge_external)
    require_run_vlm(run)
    try:
        await assert_may_connect(run.endpoint)
    except VlmEndpointUnavailableError as exc:
        raise labeler_unavailable(exc) from exc
    return {
        'pack_name': pack_name,
        'vlm_endpoint': run.name,
        'vlm_endpoint_revision': run.revision,
    }


@router.post('/vlm/label_batch', status_code=202, response_model=VlmBatchAccepted)
async def vlm_label_batch(
    payload: VlmLabelBatchRequest,
    session: DbSessionDep,
    vlm: Annotated[str | None, Query(description=VLM_DESC)] = None,
    acknowledge_external: Annotated[bool, Query(description=ACKNOWLEDGE_EXTERNAL_DESC)] = False,
    _job_key: JobStartKey = None,
) -> dict[str, Any]:
    """Queue up to 64 crops for the VLM; answers 202 with the job id.

    Read the outcome (``predicted``, ``updated``, ``new_class_proposals``, or the
    ``no_classes`` / ``vlm_unreachable`` flags) from the job's ``result`` at
    ``GET /jobs/{job_id}``."""
    if len(payload.crop_ids) > 64:
        raise HTTPException(status_code=400, detail='maximum 64 crop_ids per call')
    # Resolved (and gated) before queueing: an unknown or unacknowledged endpoint is a
    # 422 up front, never a failed job.
    pins = await request_pins(vlm, acknowledge_external)
    return await vlm_batch_jobs.start(
        session, 'vlm_label_batch', {**pins, 'crop_ids': list(payload.crop_ids)}
    )


__all__ = ['get_vlm_labeler']
