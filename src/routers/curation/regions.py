"""Curation router sub-module — region-of-interest browse endpoints.

Covers browsing items that carry a region-of-interest sub-bbox
(filtered by provenance/score/text/status), the curated training-cohort
picker, and the served region lifecycle / vocabulary catalogs. The
human-edit endpoints that set, clear and patch the sub-bbox live in
:mod:`src.routers.curation.regions_edit`.
"""

from __future__ import annotations

import contextlib
from typing import Any

from fastapi import HTTPException, Query

from src.config.project_context import current_project_id
from src.config.region_state import RegionStatus, region_status_catalog
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.domain.item_filter import ItemFilter
from src.domain.region_boxes import BOX_STATES
from src.domain.region_text import FuzzyNotSupportedError, TextMatch, TextTooShortError
from src.routers.curation._common import RegionProfileDep, router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._error_models import REGION_PROFILE_RESPONSES
from src.routers.curation._item_filter_params import ItemFilterQuery
from src.routers.curation._region_row_models import RegionRowPage
from src.routers.curation._region_status_models import RegionStatusCatalog
from src.routers.curation._region_vocabulary_models import RegionVocabularyResponse
from src.services.curation.list_cursor import CursorError
from src.services.curation.region_box_page import BoxQuery, region_page_to_wire, region_row_page
from src.services.curation.region_vocabulary import region_vocabulary_catalog
from src.services.curation.training_candidates import UnknownCandidateModeError, candidate_page
from src.services.curation.wire import item_list_source_excludes
from src.services.embedding_spaces.readers import max_boxes_per_write, vector_source_excludes
from src.services.labeling.vlm_endpoints import refresh_vlm_state


_STATUS_VALUES = frozenset(s.value for s in RegionStatus)


async def region_source_excludes() -> list[str]:
    """Large embedding fields (1024 floats) + class_id_history (a list-only field no browse
    renderer reads): excluded from the browse ``_source``."""
    return item_list_source_excludes(await vector_source_excludes())


@router.get(
    '/regions',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionRowPage}},
)
async def list_regions(
    session: DbSessionDep,
    profile: RegionProfileDep,
    item_filter: ItemFilterQuery,
    cursor: CursorQ = None,
    limit: int = Query(50, ge=1, le=200),
    cluster_uid: str | None = Query(
        None, description='Box filter: the box sits in this cluster of the serving partition.'
    ),
    min_score: float | None = Query(None, ge=0.0, le=1.0, description='Box filter.'),
    max_score: float | None = Query(None, ge=0.0, le=1.0, description='Box filter.'),
    verified: bool | None = Query(None),
    detector: str | None = Query(None, description='Box filter: the detector that found it.'),
    text: str | None = Query(None, description='Box filter: search on the box text.'),
    text_match: TextMatch | None = Query(
        None,
        description=(
            'How `text` matches: `exact`, `fuzzy` (one edit) or `fragment` compare the folded '
            'plate text (letters and digits only, confusables folded); omitted, `text` is a '
            'case-insensitive substring of the box text as read.'
        ),
    ),
    box_state: str | None = Query(
        None, description='Box filter: a box state (GET /regions/statuses box_states).'
    ),
    status: str | None = Query(
        None,
        description=(
            'Item filter: only items with this region_status (see GET /regions/statuses). '
            'Without it, and without a box filter, the rows are the accepted and '
            'false_positive boxes; with it every item in that status is listed (e.g. '
            'status=verify_rejected lists the verifier-rejected items) -- an item row has '
            'region_box_id null unless a box filter selects boxes too.'
        ),
    ),
    include_test: bool = False,
) -> dict[str, Any]:
    """Browse region rows filtered by provenance/score/text.

    Rows (:class:`RegionRowPage`): the box filters (``detector``,
    ``min_score``, ``max_score``, ``text``, ``cluster_uid``,
    ``box_state``) all select the SAME box, and
    each matching box is its own row (``region_box_id``). The item filters
    (``status``, ``verified`` and the shared item
    filter: ``class_name``, ``conf_min``/``conf_max``, ``min_area``/``max_area``,
    ``max_rank``, ``origin``, ``embedding_state``, ``review_status``)
    select items. ``cursor`` / ``limit`` page items; ``total`` counts
    items, ``total_rows`` rows.
    """
    if status is not None and status not in _STATUS_VALUES:
        raise HTTPException(
            status_code=400,
            detail=f'status must be one of {sorted(_STATUS_VALUES)}; got {status!r}',
        )
    if box_state is not None and box_state not in BOX_STATES:
        raise HTTPException(
            status_code=400,
            detail=f'box_state must be one of {sorted(BOX_STATES)}; got {box_state!r}',
        )
    if cluster_uid is not None:
        raise HTTPException(
            status_code=400,
            detail='Filtering boxes by cluster_uid is not available yet: the clusters filter '
            'has not moved to the new store.',
        )
    try:
        page = await region_row_page(
            session,
            current_project_id(),
            # `cluster_uids` of the item filter is the item's cluster; the box's is `cluster_uid`.
            item_filter.model_copy(update={'cluster_uids': []}),
            BoxQuery(box_state, detector, min_score, max_score, text, text_match),
            profile,
            status=status,
            verified=verified,
            include_test=include_test,
            cursor=cursor,
            limit=limit,
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except (TextTooShortError, FuzzyNotSupportedError) as exc:
        raise HTTPException(
            status_code=400, detail={'error': exc.code, 'message': str(exc)}
        ) from exc
    except (FilterNotMovedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return region_page_to_wire(page, limit)


@router.get(
    '/regions/training_candidates',
    response_model=None,
    responses={**REGION_PROFILE_RESPONSES, 200: {'model': RegionRowPage}},
)
async def training_candidates(
    session: DbSessionDep,
    profile: RegionProfileDep,
    mode: str = Query(
        ...,
        description=(
            'detector_blind_spots | low_conf_correct | disagreement | '
            'human_corrected | false_positives'
        ),
    ),
    cursor: CursorQ = None,
    limit: int = Query(50, ge=1, le=200),
    class_id: int | None = Query(None),
) -> dict[str, Any]:
    """Return regions filtered for the next training cycle.

    Powers the /train cockpit's Training-cohort picker. ``mode`` selects
    a curated slice of the items (see :func:`candidate_mode`): the
    box-predicate modes return one row per matching box, the
    item-predicate modes one row per item (``region_box_id: null``). Every
    row carries ``selection_reason``. Items page newest first by ``item_key``.
    """
    try:
        spec, page = await candidate_page(
            session,
            current_project_id(),
            mode,
            profile,
            f=ItemFilter(class_id=class_id),
            cursor=cursor,
            limit=limit,
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except UnknownCandidateModeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    body = region_page_to_wire(page, limit, {'selection_reason': spec.reason})
    return {**body, 'mode': mode, 'selection_reason': spec.reason}


@router.get('/regions/statuses', response_model=RegionStatusCatalog)
async def region_statuses() -> dict[str, Any]:
    """The region lifecycle vocabulary: every status with its ``label``,
    ``role``, ``terminal``, ``human_writable``, ``clears_box`` and
    ``wants_reason``, plus the ``confirm_status`` / ``reject_status`` /
    ``false_positive_status`` values. Generated from
    ``src/config/region_state.py``; the human writers enforce it."""
    return region_status_catalog()


@router.get('/regions/vocabulary', response_model=RegionVocabularyResponse)
async def regions_vocabulary() -> dict[str, Any]:
    """The deployment-configured detector/segmenter/verifier vocabulary.

    ``{detectors: [{id, label, role, filterable}], region_sources:
    [{id, label, role}], chain_actors: [{id, label, role}], text_rules,
    text_choices, rejection_reasons: [{id, label, kind, match,
    label_template}]}``. ``kind`` is ``model_verdict`` / ``automatic`` /
    ``needs_human``; ``match`` is ``exact`` or ``prefix``. Built from
    the active region profile / ingest profiles / the VLM endpoint registry --
    never a hardcoded model id. ``filterable`` marks the values that can
    appear in stored ``region_detector`` (the detector filter's exact
    option list). The frontend renders this instead of hardcoding a
    label/palette map keyed on private model ids."""
    with contextlib.suppress(Exception):
        # Best-effort: the verifier entries come from the endpoint registry;
        # an unreachable store just leaves them out.
        await refresh_vlm_state()
    return region_vocabulary_catalog(max_boxes_per_write=await max_boxes_per_write())
