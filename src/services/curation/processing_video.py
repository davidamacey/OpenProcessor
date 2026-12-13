"""The video choice of a library as the Processing routes serve it: read, preview and write, each answering the
view (:class:`~src.schemas.curation.processing.VideoChoiceView`).

The rules are :mod:`src.domain.video_choice`, the storage :mod:`src.services.curation.processing_store`, the facts
they are checked against :mod:`src.services.curation.video_processing_facts` and the rows
:mod:`src.services.curation.processing_view_video`; this module only puts them in order. A library only: the router
refuses a workspace before it gets here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.app.resources import get_video_engine
from src.db.repos.video_reanalysis_reads import waiting_by_reason
from src.db.session import project_tx
from src.services.curation import processing_store, video_processing_facts
from src.services.curation.processing_backfill import video_backfill_steps
from src.services.curation.processing_view_video import build_video_view
from src.services.library.people.face_switch import off_sentence
from src.services.library.settings import row_values


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.video_engine import ReplicaStatus
    from src.db.repos.settings import SettingsRow
    from src.domain.processing_choice import ProcessingStage
    from src.domain.stage_choice import Switch
    from src.domain.video_choice import VideoChoice, VideoFacts, VideoStage
    from src.schemas.curation.processing import (
        VideoBackfillStep,
        VideoChoiceBody,
        VideoChoiceUpdate,
        VideoChoiceView,
    )


async def _photo_stages(
    session: AsyncSession, project_id: uuid.UUID
) -> frozenset[ProcessingStage] | None:
    """The stages of the library's photo choice, ``None`` while it cannot be read (the page then says nothing
    about what videos do beyond it)."""
    try:
        async with project_tx(session, project_id):
            return (await processing_store.read_in_tx(session, project_id, 'library')).choice.stages
    except processing_store.StoredChoiceInvalidError:
        return None


async def engine_statuses() -> Sequence[ReplicaStatus] | None:
    """Every video engine's ``Status`` (sequential, each bounded by the client's timeout): what the page reads to say
    whether an engine runs the choice. ``None`` while there is no client (analysis off or a wrong engine setting):
    there is no engine to wait for, so the page says nothing about one."""
    engine = get_video_engine()
    return None if engine is None else await engine.statuses()


async def _waiting(session: AsyncSession, project_id: uuid.UUID) -> dict[str, int]:
    async with project_tx(session, project_id):
        return await waiting_by_reason(session, project_id)


async def _allowed(
    session: AsyncSession, project_id: uuid.UUID, row: SettingsRow | None
) -> frozenset[Switch]:
    async with project_tx(session, project_id):
        return await processing_store.video_switches(session, project_id, row)


async def _view(
    session: AsyncSession,
    project_id: uuid.UUID,
    choice: VideoChoice,
    row: SettingsRow | None,
    facts: VideoFacts,
    backfill: Sequence[VideoBackfillStep] = (),
) -> VideoChoiceView:
    return build_video_view(
        choice,
        facts,
        revision=0 if row is None else row.revision,
        allowed=await _allowed(session, project_id, row),
        faces_off_sentence=off_sentence(row_values(row)),
        photo_stages=await _photo_stages(session, project_id),
        backfill=backfill,
        waiting=await _waiting(session, project_id),
        replicas=await engine_statuses(),
    )


async def get(session: AsyncSession, project_id: uuid.UUID) -> VideoChoiceView:
    """The library's video choice with every decision the page needs.

    Raises:
        StoredChoiceInvalidError: the stored document breaks the rules (write a new one to repair it).
    """
    facts = await video_processing_facts.gather()
    stored = await processing_store.read_video(session, project_id, facts)
    return await _view(session, project_id, stored.choice, stored.row, facts)


async def preview(
    session: AsyncSession, project_id: uuid.UUID, body: VideoChoiceBody
) -> VideoChoiceView:
    """The view of a proposed choice, written nowhere.

    Raises:
        ChoiceError: the proposal breaks the rules.
    """
    facts = await video_processing_facts.gather()
    choice, row = await processing_store.preview_video(session, project_id, body, facts)
    return await _view(session, project_id, choice, row, facts)


async def put(
    session: AsyncSession, project_id: uuid.UUID, body: VideoChoiceUpdate
) -> VideoChoiceView:
    """Replace the choice. The answer's ``backfill`` has a step for each stage the write turned on, compared with the
    choice stored before it (a write that repairs a broken stored choice has none to compare with, so no step).

    Raises:
        ChoiceError: the proposal breaks the rules (nothing is written).
        RequestRejectedError: 409 ``revision_conflict`` for a stale ``expected_revision``.
    """
    facts = await video_processing_facts.gather()
    try:
        before: frozenset[VideoStage] | None = (
            await processing_store.read_video(session, project_id, facts)
        ).choice.stages
    except processing_store.StoredChoiceInvalidError:
        before = None
    stored = await processing_store.write_video(
        session, project_id, body, facts, expected_revision=body.expected_revision
    )
    steps = [] if before is None else video_backfill_steps(stored.choice.stages - before)
    return await _view(session, project_id, stored.choice, stored.row, facts, steps)
