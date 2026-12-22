"""Storage of a project's processing choice (``project_settings.processing``).

The choice is per-project state like the ingest and VLM policies, so it sits in a settings column,
under the settings row's one revision. It does not use :mod:`~src.services.curation.policy_doc_store`
because a library's ``faces`` stage is the library setting ``faces_enabled`` in another column of the
same row: a write that moves it must write both columns in one ``put_settings`` call under one
revision, after the same ``409 in_use`` guard as ``PATCH {L}/settings`` (design section 3.5), and that
needs the row locked in the caller's transaction. A library's ``plates`` stage is its plate mode, in the privacy
row: this module reads it (:mod:`~src.services.curation.stage_switches`) and never writes it.

A library's video choice (``project_settings.video_processing``) is the second document of the module
(:func:`read_video`, :func:`write_video`): it has no switch write of its own, because a switch is the library's
one setting and a video choice that names a switched stage past it is refused.

Reads fail closed: a stored document that breaks the rules of
:mod:`src.domain.processing_choice` raises :class:`~src.domain.stage_choice.ChoiceError` and is
never repaired.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from src.db.repos import erasure_purges, settings as settings_repo
from src.db.repos.config_base import RevisionConflictError
from src.db.session import project_tx
from src.domain import people_words, processing_words
from src.domain.processing_choice import (
    FAMILIES,
    STAGES,
    ChoiceKind,
    ProcessingChoice,
    resolve_choice,
    stored_choice,
    stored_form,
    stored_runs,
)
from src.domain.stage_choice import SWITCHES, ChoiceError
from src.domain.video_choice import (
    VIDEO_STAGES,
    VideoChoice,
    resolve_video_choice,
    stored_video_choice,
    stored_video_form,
)
from src.schemas.curation.library_create import LibrarySettingsPatch
from src.services.curation import stage_switches
from src.services.library.settings import (
    patched,
    row_values,
    stored_library as stored_library_of,
    values_of,
)
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.settings import SettingsRow
    from src.domain.processing_choice import ProcessingStage
    from src.domain.stage_choice import Switch
    from src.domain.video_choice import VideoFacts
    from src.schemas.curation.processing import ProcessingProposal, VideoChoiceBody


class StoredChoiceInvalidError(Exception):
    """The stored choice breaks the rules (a hand edit, a restored backup). ``error`` says which;
    ``revision`` is what a repairing write must send. Ingest of the project answers 409
    ``processing_invalid`` on it."""

    def __init__(self, error: ChoiceError, revision: int) -> None:
        super().__init__(str(error))
        self.error = error
        self.revision = revision


def refused(
    err: ChoiceError,
    status: int = 422,
    *,
    family: processing_words.FamilyWords[Any, Any] = processing_words.PHOTO,
) -> Exception:
    """The ``processing_invalid`` refusal of ``err`` as a service raises it: the reason code, the stage
    at fault and the sentence (the routes answer the same body)."""
    return rejection(
        status,
        'processing_invalid',
        processing_words.refusal(err.reason, err.stage, family),
        reason=err.reason,
        stage=err.stage,
    )


@dataclass(frozen=True)
class StoredProcessing:
    """A project's choice, the settings revision it was read at, and the row it was read from."""

    choice: ProcessingChoice
    revision: int
    row: SettingsRow | None


async def _switches(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, row: SettingsRow | None
) -> stage_switches.Switches:
    return await stage_switches.switches(
        session, project_id, None if kind == 'workspace' else row_values(row)
    )


def _read(
    kind: ChoiceKind, row: SettingsRow | None, switches: stage_switches.Switches
) -> StoredProcessing:
    revision = 0 if row is None else row.revision
    try:
        choice = stored_choice(
            kind,
            None if row is None else row.processing,
            allowed=switches.allowed,
            on=switches.on,
            off=switches.off,
        )
    except ChoiceError as err:
        raise StoredChoiceInvalidError(err, revision) from err
    return StoredProcessing(choice, revision, row)


async def read(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, *, as_stored: bool = False
) -> StoredProcessing:
    """The project's choice (``full`` when it never stored one), in its own project transaction. ``as_stored``
    keeps the stages of a model that is off, for a reader that copies the choice rather than runs it.

    Raises:
        StoredChoiceInvalidError: the stored document breaks the rules.
    """
    async with project_tx(session, project_id):
        return await read_in_tx(session, project_id, kind, as_stored=as_stored)


async def read_in_tx(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, *, as_stored: bool = False
) -> StoredProcessing:
    """:func:`read` inside the caller's project transaction.

    Raises:
        StoredChoiceInvalidError: the stored document breaks the rules.
    """
    row = await settings_repo.get_settings(session, project_id)
    switches = await _switches(session, project_id, kind, row)
    if as_stored:
        switches = replace(switches, off=frozenset())
    return _read(kind, row, switches)


async def runs_stage(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, stage: ProcessingStage
) -> bool:
    """Whether the project runs ``stage``, for a job that starts work only when it does; runs inside
    the caller's project transaction. A stored choice that breaks the rules answers ``False``: fail
    closed, nothing starts until a person writes a new choice (ingest answers 409
    ``processing_invalid`` meanwhile)."""
    try:
        return (await read_in_tx(session, project_id, kind)).choice.runs(stage)
    except StoredChoiceInvalidError:
        return False


def row_runs(row: SettingsRow | None, stage: ProcessingStage) -> bool:
    """Whether the settings ``row`` runs ``stage``, for a writer that marks work for a later job
    inside its own transaction (the row it already read). A document that breaks the rules counts as
    on: a mark costs one idempotent run, a missing one loses a change, and the person is told by the
    refused ingest. ``stage`` is not a switched stage (:func:`runs_stage` answers those)."""
    try:
        return stored_runs(None if row is None else row.processing, stage)
    except ChoiceError:
        return True


def _proposed(
    proposal: ProcessingProposal, kind: ChoiceKind, switches: stage_switches.Switches
) -> ProcessingChoice:
    """The choice a proposal asks for, under the deployment's switches and the models that are on (the rules
    decide)."""
    stages = None if proposal.stages is None else [s for s in STAGES if getattr(proposal.stages, s)]
    return resolve_choice(
        kind, preset=proposal.preset, stages=stages, allowed=switches.allowed, off=switches.off
    )


async def preview(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, proposal: ProcessingProposal
) -> tuple[ProcessingChoice, SettingsRow | None]:
    """The choice ``proposal`` would store and the row it would replace; nothing is written. The
    stored choice need not be valid: a person repairs it by writing a new one.

    Raises:
        ChoiceError: the proposal breaks the rules.
    """
    async with project_tx(session, project_id):
        row = await settings_repo.get_settings(session, project_id)
        switches = await _switches(session, project_id, kind, row)
        choice = _proposed(proposal, kind, switches)
        return _with_plates_as_read(choice, switches), row


def _with_plates_as_read(
    choice: ProcessingChoice, switches: stage_switches.Switches
) -> ProcessingChoice:
    """``choice`` as a read after the write would show it: ``plates`` follows the library's plate mode, which a
    write never moves, so a preview must not show the proposal's value of it. (``faces`` is written with the choice,
    so the proposal's value is what the write stores.)"""
    stages = choice.stages - {'plates'}
    if 'plates' in switches.on and 'detect' in stages:
        stages |= {'plates'}
    return ProcessingChoice(choice.kind, choice.preset, stages)


async def write(
    session: AsyncSession,
    project_id: uuid.UUID,
    kind: ChoiceKind,
    proposal: ProcessingProposal,
    *,
    expected_revision: int,
) -> StoredProcessing:
    """Store the choice. A library whose ``faces`` stage moves has its ``faces_enabled`` setting
    written in the same call, so the two columns never disagree. While the server has faces off (its
    switch or the face models) the stage cannot be chosen and the setting is left alone: it is the library's
    own wish for the day the server turns faces on (the contract of ``faces_enabled``), never moved as a side effect.

    Raises:
        ChoiceError: the proposal breaks the rules (nothing is written).
        StoredChoiceInvalidError: the saved row reads back invalid (cannot happen for a choice the
            rules just accepted; the read is the proof).
        RequestRejectedError: 409 ``in_use`` while a faces purge runs and faces would turn on; 409
            ``revision_conflict`` when ``expected_revision`` is not the row's revision.
    """
    async with project_tx(session, project_id):
        row = await settings_repo.get_settings(session, project_id, for_update=True)
        switches = await _switches(session, project_id, kind, row)
        choice = _proposed(proposal, kind, switches)
        changes: dict[str, object] = {'processing': stored_form(choice)}
        if kind == 'library' and 'faces' in switches.allowed:
            stored_library = stored_library_of(row)
            faces_now = 'faces' in choice.stages
            if faces_now != values_of(stored_library).faces_enabled:
                if faces_now and await erasure_purges.faces_purge_running(session, project_id):
                    raise rejection(409, 'in_use', people_words.PURGE_RUNNING)
                changes['library'] = patched(
                    stored_library,
                    LibrarySettingsPatch(
                        faces_enabled=faces_now, expected_revision=expected_revision
                    ),
                )
        elif (
            kind == 'workspace'
            and 'face_traits' in choice.stages
            and not _stored_on(row, 'face_traits')
            and await erasure_purges.faces_purge_running(session, project_id)
        ):
            # a workspace's faces are the purge's too: they cannot start while it runs (a write that keeps them as
            # they are, or off, is not blocked)
            raise rejection(409, 'in_use', people_words.PURGE_RUNNING)
        saved = await _put(session, project_id, changes, expected_revision)
        return _read(kind, saved, await _switches(session, project_id, kind, saved))


def _stored_on(row: SettingsRow | None, stage: ProcessingStage) -> bool:
    """Whether the stored document has ``stage`` on (a malformed or missing document: off)."""
    stored = None if row is None else row.processing
    stages = stored.get('stages') if isinstance(stored, dict) else None
    return isinstance(stages, dict) and stages.get(stage) is True


async def _put(
    session: AsyncSession,
    project_id: uuid.UUID,
    changes: dict[str, object],
    expected_revision: int,
) -> SettingsRow:
    """Write the settings columns of ``changes`` under ``expected_revision``; a stale one is 409
    ``revision_conflict`` naming the current revision."""
    try:
        return await settings_repo.put_settings(
            session, project_id, expected_revision=expected_revision, changes=changes
        )
    except RevisionConflictError as exc:
        raise rejection(
            409,
            'revision_conflict',
            'the processing choice changed since you loaded it',
            current_revision=exc.current_revision,
        ) from exc


def carried_stages(source: ProcessingChoice) -> frozenset[ProcessingStage]:
    """The stages a settings clone carries: every stage but the switched ones, which are library settings
    (a clone does not copy library settings), so a clone never moves a switch."""
    return source.stages - set(FAMILIES[source.kind].switched)


def check_clone(source: ProcessingChoice, target_kind: ChoiceKind) -> None:
    """Refuse, before the clone writes anything, a source choice the target's kind cannot run.

    Raises:
        ChoiceError: a carried stage the target kind has no store for (a library's text into a
            workspace); nothing is dropped to make it fit.
    """
    resolve_choice(target_kind, stages=carried_stages(source), allowed=SWITCHES)


async def clone_choice(
    session: AsyncSession, project_id: uuid.UUID, kind: ChoiceKind, source: ProcessingChoice
) -> None:
    """Store the carried stages of ``source`` as the project's choice (a settings clone). A library
    keeps its own switches; the stored name ignores them.

    Raises:
        ChoiceError: see :func:`check_clone`.
    """
    async with project_tx(session, project_id):
        row = await settings_repo.get_settings(session, project_id, for_update=True)
        choice = resolve_choice(kind, stages=carried_stages(source), allowed=SWITCHES)
        await settings_repo.put_settings(
            session,
            project_id,
            expected_revision=0 if row is None else row.revision,
            changes={'processing': stored_form(choice)},
        )


@dataclass(frozen=True)
class StoredVideoProcessing:
    """A library's video choice, the settings revision it was read at, and the row it was read from."""

    choice: VideoChoice
    revision: int
    row: SettingsRow | None


async def video_switches(
    session: AsyncSession, project_id: uuid.UUID, row: SettingsRow | None
) -> frozenset[Switch]:
    """The switches a stage of the library's videos may run under: the deployment's and the library's own, both on
    (a video choice has no write of a switch, so a stage set naming one past either is refused)."""
    return (await _switches(session, project_id, 'library', row)).on


def video_of_row(
    row: SettingsRow | None, live: frozenset[Switch], facts: VideoFacts | None = None
) -> StoredVideoProcessing:
    """The video choice stored in ``row`` under the switches ``live`` (:func:`video_switches`) and the model
    ``facts`` (left out: plates are judged from the kept classes alone)."""
    revision = 0 if row is None else row.revision
    try:
        choice = stored_video_choice(
            None if row is None else row.video_processing, allowed=live, on=live, facts=facts
        )
    except ChoiceError as err:
        raise StoredChoiceInvalidError(err, revision) from err
    return StoredVideoProcessing(choice, revision, row)


async def read_video_in_tx(
    session: AsyncSession, project_id: uuid.UUID, facts: VideoFacts | None = None
) -> StoredVideoProcessing:
    """The library's video choice (``full`` when it never stored one) inside the caller's project transaction.
    ``facts`` say what the detectors find (see :func:`video_of_row`).

    Raises:
        StoredChoiceInvalidError: the stored document breaks the rules.
    """
    row = await settings_repo.get_settings(session, project_id)
    return video_of_row(row, await video_switches(session, project_id, row), facts)


async def read_video(
    session: AsyncSession, project_id: uuid.UUID, facts: VideoFacts | None = None
) -> StoredVideoProcessing:
    """:func:`read_video_in_tx` in its own project transaction."""
    async with project_tx(session, project_id):
        return await read_video_in_tx(session, project_id, facts)


def proposed_video_choice(
    proposal: VideoChoiceBody, *, allowed: frozenset[Switch], facts: VideoFacts
) -> VideoChoice:
    """The choice a proposal asks for, under the switches ``allowed`` (the rules decide).

    Raises:
        ChoiceError: the proposal breaks the rules.
    """
    stages = (
        None
        if proposal.stages is None
        else [s for s in VIDEO_STAGES if getattr(proposal.stages, s)]
    )
    return resolve_video_choice(
        preset=proposal.preset,
        stages=stages,
        detector=proposal.detector,
        classes=proposal.classes,
        sample_every_s=proposal.sample_every_s,
        keep_stills=proposal.keep_stills,
        allowed=allowed,
        facts=facts,
    )


async def _proposed_video(
    session: AsyncSession,
    project_id: uuid.UUID,
    proposal: VideoChoiceBody,
    row: SettingsRow | None,
    facts: VideoFacts,
) -> VideoChoice:
    """The choice a proposal asks for, under the library's switches and the deployment's."""
    return proposed_video_choice(
        proposal, allowed=await video_switches(session, project_id, row), facts=facts
    )


async def preview_video(
    session: AsyncSession, project_id: uuid.UUID, proposal: VideoChoiceBody, facts: VideoFacts
) -> tuple[VideoChoice, SettingsRow | None]:
    """The choice ``proposal`` would store and the row it would replace; nothing is written. The stored choice
    need not be valid: a person repairs it by writing a new one.

    Raises:
        ChoiceError: the proposal breaks the rules.
    """
    async with project_tx(session, project_id):
        row = await settings_repo.get_settings(session, project_id)
        choice = await _proposed_video(session, project_id, proposal, row, facts)
        live = await video_switches(session, project_id, row)
        # as a read after the write would show it: the switched stages follow the library's settings
        return (
            stored_video_choice(stored_video_form(choice), allowed=live, on=live, facts=facts),
            row,
        )


async def write_video(
    session: AsyncSession,
    project_id: uuid.UUID,
    proposal: VideoChoiceBody,
    facts: VideoFacts,
    *,
    expected_revision: int,
) -> StoredVideoProcessing:
    """Store the video choice. The library's ``faces`` setting is read, never written: a proposal that names
    faces while it is off is refused.

    Raises:
        ChoiceError: the proposal breaks the rules (nothing is written).
        RequestRejectedError: 409 ``revision_conflict`` when ``expected_revision`` is not the row's revision.
    """
    async with project_tx(session, project_id):
        row = await settings_repo.get_settings(session, project_id, for_update=True)
        choice = await _proposed_video(session, project_id, proposal, row, facts)
        saved = await _put(
            session,
            project_id,
            {'video_processing': stored_video_form(choice)},
            expected_revision,
        )
        return video_of_row(saved, await video_switches(session, project_id, saved), facts)


async def clone_video(
    session: AsyncSession, project_id: uuid.UUID, document: dict[str, object]
) -> None:
    """Store ``document``, a video choice another library already holds, as this library's (a settings clone)."""
    async with project_tx(session, project_id):
        row = await settings_repo.get_settings(session, project_id, for_update=True)
        await _put(
            session,
            project_id,
            {'video_processing': document},
            0 if row is None else row.revision,
        )
