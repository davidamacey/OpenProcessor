"""Curation router sub-module: pause and report the region stage of a project.

``GET /region_stage`` reports whether the stage is paused, how much work is
waiting and what the gate skipped, plus the reprocess request that re-runs the
skipped items. ``POST /region_stage/pause`` and ``POST /region_stage/resume``
flip the stage for this project only (idempotent); like every region route they
409 until a region profile is active. Pausing loses nothing, see
:mod:`~src.services.curation.region_stage_control`. A gate-skipped count that
ran over its budget answers 503: no number stands in for it.
"""

from __future__ import annotations

from fastapi import HTTPException

from src.core.db_session import DbSessionDep
from src.routers.curation._common import RegionProfileDep, router
from src.routers.curation._error_models import REGION_PROFILE_RESPONSES
from src.services.curation.region_stage_control import (
    GateSkippedCountError,
    RegionStageState,
    region_stage_state,
    set_region_stage_paused,
)


async def _state(session: DbSessionDep) -> RegionStageState:
    try:
        return await region_stage_state(session)
    except GateSkippedCountError as exc:
        raise HTTPException(
            status_code=503,
            detail='the gate-skipped count is not ready; retry',
            headers={'Retry-After': '5'},
        ) from exc


@router.get('/region_stage', response_model=RegionStageState, responses=REGION_PROFILE_RESPONSES)
async def get_region_stage(session: DbSessionDep, _profile: RegionProfileDep) -> RegionStageState:
    return await _state(session)


@router.post(
    '/region_stage/pause', response_model=RegionStageState, responses=REGION_PROFILE_RESPONSES
)
async def pause_region_stage(session: DbSessionDep, _profile: RegionProfileDep) -> RegionStageState:
    """Stop spending segmenter time on this project. Items stay
    ``pending_detection``; in-flight items past the segmenter finish."""
    set_region_stage_paused(True)
    return await _state(session)


@router.post(
    '/region_stage/resume', response_model=RegionStageState, responses=REGION_PROFILE_RESPONSES
)
async def resume_region_stage(
    session: DbSessionDep, _profile: RegionProfileDep
) -> RegionStageState:
    set_region_stage_paused(False)
    return await _state(session)
