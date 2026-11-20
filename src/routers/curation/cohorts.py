"""Curation router sub-module — the training-cohort catalog."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.domain.item_filter import ItemFilter
from src.routers.curation._common import RegistryDep, router
from src.routers.curation._crop_params import CropBrowse, crop_filter
from src.schemas.curation.cohorts import TrainingCohortList, TrainingCohortSummary
from src.services.curation.cohort_counts import CohortQuery, cohort_summary_counts, cohort_totals
from src.services.curation.cohort_summary import UNDECIDED, build_summary
from src.services.curation.training_candidates import UnknownCandidateModeError
from src.services.curation.training_cohorts import cohort_catalog
from src.services.detection.profile_registry import region_profile_or_neutral


def _query(params: dict[str, Any], row_kind: str, class_id: int | None) -> CohortQuery:
    """The items a cohort's rows are listed from (``GET /crops`` with its ``params``, or its
    ``training_candidates`` mode), for one class or, with no ``class_id``, for every item."""
    if row_kind == 'region':
        return CohortQuery(ItemFilter(class_id=class_id), params['mode'])
    return CohortQuery(
        crop_filter(
            ItemFilter(class_id=class_id, review_tab=params.get('review_tab')),
            CropBrowse(
                label_validated=params.get('label_validated'),
                classifier_conf_lt=params.get('classifier_conf_lt'),
            ),
        )
    )


@router.get('/training_cohorts', response_model=TrainingCohortList)
async def training_cohorts(
    session: DbSessionDep,
    class_id: Annotated[
        int | None,
        Query(description='Fold into every cohort query and count each cohort for this class.'),
    ] = None,
) -> dict[str, Any]:
    """``{cohorts: [{id, label, description, cutoffs, endpoint, params,
    row_kind, count}]}`` — fetch a cohort's rows with ``GET {prefix}{endpoint}``
    and ``params``. ``count`` is the cohort's size for ``class_id`` (null without one).
    Region cohorts appear only with a region profile."""
    cohorts = cohort_catalog(class_id)
    if class_id is None:
        return {'cohorts': [{**c, 'count': None} for c in cohorts]}  # flags default to false
    try:
        totals = await cohort_totals(
            session,
            current_project_id(),
            [_query(c['params'], c['row_kind'], class_id) for c in cohorts],
            region_profile_or_neutral(),
        )
    except (FilterNotMovedError, UnknownCandidateModeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        'cohorts': [
            {
                **c,
                'count': None if t.unknown else t.n,
                'count_capped': t.capped,
                'count_unknown': t.unknown,
            }
            for c, t in zip(cohorts, totals, strict=True)
        ]
    }


@router.get('/training_cohorts/summary', response_model=TrainingCohortSummary)
async def training_cohort_summary(session: DbSessionDep, registry: RegistryDep) -> dict[str, Any]:
    """Every class x every cohort, counted in one request: `{cohorts, rows}`.

    `cohorts` are the catalog's (`GET /training_cohorts`) with a `total`; `rows` has one row per
    active class (by id) with its count in each cohort, then one per detector label that is on
    items without a class and that the registry has no class for (`kind: detector`). The
    cohort *Detector proposals not decided* (the `to_label` queue: the item has no class yet) is
    listed only while such items exist, and is counted by the detector's own label, so a label
    the registry lacks is visible. The counts come from one grouped count per cohort (never per
    class), read in one transaction.
    """
    cohorts = cohort_catalog()
    try:
        counts, undecided = await cohort_summary_counts(
            session,
            current_project_id(),
            [_query(c['params'], c['row_kind'], None) for c in cohorts],
            _query(UNDECIDED.params, UNDECIDED.row_kind, None),
            region_profile_or_neutral(),
        )
    except (FilterNotMovedError, UnknownCandidateModeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return build_summary(
        cohorts,
        {c['id']: n for c, n in zip(cohorts, counts, strict=True)},
        undecided,
        (await registry.snapshot()).classes,
    )
