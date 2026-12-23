"""Curation router sub-module — frozen test holdout: ``POST /test_holdout/freeze`` and stats."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import Depends, HTTPException, Query

from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._holdout_models import (
    TestHoldoutFreezePreview,
    TestHoldoutFreezeRequest,
    TestHoldoutFreezeResponse,
)
from src.routers.curation.near_dup_gate import require_near_dup_freezable
from src.schemas.curation.holdout import HoldoutStats
from src.services.curation import holdout_freeze as svc


_EXISTS = 'test holdout already exists; pass ?force=true to re-run'


@router.post(
    '/test_holdout/freeze',
    response_model=TestHoldoutFreezeResponse,
    dependencies=[Depends(require_near_dup_freezable)],
)
async def freeze_test_holdout(
    payload: TestHoldoutFreezeRequest,
    session: DbSessionDep,
    force: bool = Query(False, description='Allow re-running freeze (overwrites existing).'),
) -> TestHoldoutFreezeResponse:
    """Deterministic per-class sample of validated crops to ``test_holdout=true``.

    Cohort: ``class_validated=true``, whoever validated the class (a person, an import or a
    combine: a workspace built from an imported dataset has no other).
    Selection: SHA1-of-``crop_id`` deterministic per-class sampling with a 5-crop floor via
    :func:`select_test_holdout` — the single canonical holdout algorithm shared with an offline
    promotion script (Appendix C Decision 1). No seed (a ``seed`` field is a ``422``): the same cohort
    always freezes the same set. The response names the method in
    ``selection`` (``sha1_per_class``).

    Refuses to run if a holdout already exists unless ``force=true``.
    Refuses (422) to freeze zero rows — a freeze that freezes nothing is
    never a success, and silently returning 200 with ``sha256('')`` hid
    that this endpoint has never actually frozen anything. Persists a
    durable freeze record (a ``holdout_freezes`` row and a snapshot of the crop-id
    list) so a bad freeze can be diagnosed and reverted. The row, its operation and
    the selected set are written first, in one transaction; the items are then held
    out in chunks. A freeze cut short is continued by the next call over the same
    stored set; a call while another one is writing it answers 409.
    """
    try:
        result = await svc.freeze_test_holdout(session, percent=payload.percent, force=force)
    except svc.HoldoutExistsError as exc:
        raise HTTPException(status_code=409, detail=_EXISTS) from exc
    except svc.FreezeInProgressError as exc:
        raise HTTPException(status_code=409, detail='freeze in progress') from exc
    except svc.EmptyHoldoutCohortError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return TestHoldoutFreezeResponse(**asdict(result))


@router.get(
    '/test_holdout/freeze/preview',
    response_model=TestHoldoutFreezePreview,
    dependencies=[Depends(require_near_dup_freezable)],
)
async def preview_test_holdout_freeze(
    session: DbSessionDep,
    percent: int = Query(10, ge=1, le=50, description="As the freeze body's percent."),
    force: bool = Query(False, description='Preview a re-run of an existing freeze.'),
) -> TestHoldoutFreezePreview:
    """What ``POST /test_holdout/freeze`` would hold out, in objects and in photos, writing nothing.

    A photo with one held-out object is exported to ``test`` with all its objects, so a small
    sample of objects can move many photos. Refuses as the freeze does (409, 422).
    """
    try:
        result = await svc.preview_freeze(session, percent=percent, force=force)
    except svc.HoldoutExistsError as exc:
        raise HTTPException(status_code=409, detail=_EXISTS) from exc
    except svc.EmptyHoldoutCohortError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return TestHoldoutFreezePreview(**asdict(result))


@router.get('/test_holdout/stats', response_model=HoldoutStats)
async def test_holdout_stats(session: DbSessionDep) -> dict[str, Any]:
    """Per-class test-set counts."""
    return await svc.holdout_stats(session)
