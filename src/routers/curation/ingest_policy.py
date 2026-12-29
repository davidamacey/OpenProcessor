"""Curation router sub-module: the per-project ingest policy.

``GET/PUT /ingest/policy`` read and replace the project's detect filter and
embedding policy (see :mod:`src.services.curation.ingest_policy`);
``POST /ingest/policy/preview`` counts what a candidate policy would embed
over the items already stored, without writing anything.
"""

from __future__ import annotations

import contextlib
from typing import get_args

from src.clients.pe_encoder import PE_EMBEDDING_DIM
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._api_error import api_error
from src.routers.curation._common import get_class_registry, router
from src.routers.curation._ingest_policy_models import (
    IngestPolicyPreview,
    IngestPolicyPutResponse,
    IngestPolicyUpdate,
    PolicyPreviewClass,
)
from src.schemas.curation.config_common import ApiErrorResponse
from src.services.curation.detector_vocabulary import detector_labels
from src.services.curation.ingest_box_models import BoxModelStage
from src.services.curation.ingest_detector import project_ingest_profiles
from src.services.curation.ingest_library_settings import project_recipe
from src.services.curation.ingest_policy import IngestPolicy, IngestPolicyBody, unknown_names
from src.services.curation.ingest_policy_preview import preview_embedding
from src.services.curation.ingest_policy_store import get_ingest_policy, put_ingest_policy
from src.services.curation.policy_doc_store import PolicyConflictError
from src.services.curation.stage_model import stage_model_labels
from src.utils.class_names import normalize_class_name


async def _known_slugs() -> set[str]:
    """Names a policy can sensibly mention: registry classes, the labels of the detector the project will run
    and those of each box model (pose, rotated boxes) whose stage its processing choice runs."""
    known = {c.class_name for c in (await get_class_registry().snapshot()).classes}
    # An unresolvable profile propagates (503): an unknown-names answer built from
    # the wrong detector would be silently wrong.
    profile = project_ingest_profiles().detectors[0]
    if profile.detector_model:
        # a detector with no readable label list contributes no names
        with contextlib.suppress(ValueError, OSError):
            known |= {label.slug for label in detector_labels(profile)}
    recipe = await project_recipe()
    for stage in get_args(BoxModelStage):
        if recipe.runs(stage):
            known |= {normalize_class_name(name) for name in await stage_model_labels(stage)}
    return known


@router.get('/ingest/policy', response_model=IngestPolicy)
async def get_policy() -> IngestPolicy:
    """The project's ingest policy; the defaults (store and embed everything)
    when none was ever written."""
    return await get_ingest_policy()


@router.put(
    '/ingest/policy',
    response_model=IngestPolicyPutResponse,
    responses={409: {'model': ApiErrorResponse}},
)
async def put_policy(body: IngestPolicyUpdate) -> IngestPolicyPutResponse:
    """Replace the policy. ``409`` when ``expected_revision`` is not the stored
    revision (re-read and retry). Affects future ingests and explicit embed
    runs only, never stored data."""
    policy_body = IngestPolicyBody(detect=body.detect, embedding=body.embedding)
    known = (
        await _known_slugs()
    )  # before the write: a refused answer must not follow a stored policy
    try:
        stored = await put_ingest_policy(policy_body, expected_revision=body.expected_revision)
    except PolicyConflictError as exc:
        raise api_error(409, 'revision_conflict', f'ingest policy changed: {exc}') from exc
    return IngestPolicyPutResponse(
        **stored.model_dump(), unknown_names=unknown_names(policy_body, known)
    )


@router.post(
    '/ingest/policy/preview', response_model=IngestPolicyPreview, openapi_extra=READ_ONLY_POST
)
async def preview_policy(body: IngestPolicyBody, session: DbSessionDep) -> IngestPolicyPreview:
    """What ``body.embedding`` would embed over the stored items (one image's
    items at a time, the same function ingest runs). Read-only."""
    counts = await preview_embedding(session, current_project_id(), body.embedding)
    return IngestPolicyPreview(
        total_items=counts.total_items,
        scanned=counts.scanned,
        truncated=counts.truncated,
        would_embed=counts.would_embed,
        would_not_embed=counts.would_not_embed,
        embedded_because_labeled=counts.embedded_because_labeled,
        estimated_vector_mb=round(counts.would_embed * PE_EMBEDDING_DIM * 4 / 1_000_000, 2),
        by_class=[
            PolicyPreviewClass(
                name=c.name, would_embed=c.would_embed, would_not_embed=c.would_not_embed
            )
            for c in counts.by_class
        ],
    )
