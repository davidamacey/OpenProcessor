"""The library's encoder: which model its photos were embedded with, which model the library chose,
which models this install has built, and the re-embed between them.

A library's frame, item and box vectors follow the encoder it chose (the ``encoder`` library setting,
:mod:`src.services.library.encoder_choice`; the install's ``OP_CORE_ENCODER`` until it chooses).
:func:`choose` saves a new choice, refused when the encoder is not built on this install, loads its
served models and starts the switch. A library embedded with the other encoder is refused by its
writers and answers through its old spaces; :func:`re_embed` queues the builds of the chosen
encoder's spaces (:mod:`src.services.embedding_spaces.switch`) and the library flips to them when
they are complete. Only the choice is stored; the rest is derived from the spaces and the runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target
from src.domain.job_states import CANCELLED, FAILED
from src.domain.search_floor import floor_key
from src.schemas.curation.library_encoder import (
    EncoderOption,
    EncoderProgress,
    EncoderState,
    LibraryEncoder,
    LibraryEncoderChoice,
)
from src.services import core_encoder
from src.services.core_encoder import (
    ENCODER_KEYS,
    ENCODER_LABELS,
    encoder_name_of_space,
    install_encoder,
)
from src.services.embedding_spaces import engine_state, switch
from src.services.embedding_spaces.engine_state import RETRY_AFTER_S
from src.services.embedding_spaces.switch import Snapshot, run_is_complete, run_is_live
from src.services.library import settings
from src.services.models.model_control import ModelControlService
from src.services.models.model_readiness import installed_models
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_NOUN = {
    Target.FRAME: 'photos',
    Target.ITEM: 'objects',
    Target.BOX: 'boxes',
    Target.VIDEO_FRAME: 'video frames',
    Target.VIDEO_TRACK: 'video tracks',
}
_DEAD_JOBS = (FAILED, CANCELLED)


def _built(snap: Snapshot) -> bool:
    """Whether every space still to flip is built and its run complete: only the flip is left."""
    return all(
        (s := snap.space(w.target, w.space_key)) is not None
        and s.status is Status.READY
        and s.role is Role.CANDIDATE
        and run_is_complete(snap.runs.get(w.target))
        for w in snap.unflipped()
    )


def _progress(snap: Snapshot) -> EncoderProgress:
    """Photos, boxes and objects visited so far against what each build started from (a backfill's
    total is the subjects still without a vector, not all of them; a target with no run yet counts
    all its subjects as not done)."""
    done = total = 0
    for w in snap.wanted:
        run = snap.runs.get(w.target)
        if run is None or run['docs_total'] is None:
            total += snap.subjects[w.target]
            continue
        total += int(run['docs_total'])
        done += min(int(run['docs_total']), int(run['docs_done']) + int(run['docs_skipped']))
    return EncoderProgress(done=done, total=total)


def _problems(snap: Snapshot) -> list[str]:
    """What stopped the re-embed, per target, in words; empty when nothing did."""
    found: list[str] = []
    for w in snap.wanted:
        space = snap.space(w.target, w.space_key)
        run = snap.runs.get(w.target)
        noun = _NOUN[w.target]
        if run is not None and not run_is_live(run) and run['docs_failed']:
            found.append(
                f'{run["docs_failed"]:,} of {run["docs_total"]:,} {noun} could not be embedded'
            )
        elif space is not None and (
            space.status is Status.FAILED or (run is not None and run['job_status'] in _DEAD_JOBS)
        ):
            found.append(f'the {noun} build stopped')
    return found


def _state(snap: Snapshot) -> tuple[EncoderState, list[str]]:
    if snap.on_chosen_encoder:
        return 'ready', []
    if any(run_is_live(r) for r in snap.runs.values()):
        return 're_embedding', []
    problems = _problems(snap)
    return ('failed', problems) if problems else ('switch_needed', [])


def describe(snap: Snapshot, built: list[str] | None) -> LibraryEncoder:
    """The answer for a snapshot: the state and its sentence, the progress while re-embedding.
    ``built`` is the encoders this install has built (``None``: the frame engine could not be asked).

    Raises:
        EmbeddingSpaceError: the library has no primary frame space (``embedding_space_not_found``).
    """
    primary = snap.primary(Target.FRAME)
    if primary is None or snap.frame_model is None:
        raise EmbeddingSpaceError(
            'embedding_space_not_found', 'this library has no primary frame space', status=404
        )
    name = encoder_name_of_space(primary.space_key)
    label = ENCODER_LABELS.get(name, name)
    install = install_encoder().key
    chosen = snap.encoder
    chosen_label = ENCODER_LABELS[chosen]
    state, problems = _state(snap)
    photos, objects = snap.subjects[Target.FRAME], snap.subjects[Target.ITEM]
    live = [r for r in snap.runs.values() if run_is_live(r)]
    progress = _progress(snap) if state == 're_embedding' else None
    reasons = {
        'ready': f'Search, things, memories and stacks use {label}, the model this library chose.',
        'switch_needed': (
            f'The {chosen_label} vectors of this library are built; start the re-embed to finish '
            f'the switch. Until then it answers with {label}.'
            if _built(snap)
            else (
                f"This library's photos were embedded with {label}; it is set to "
                f'{chosen_label}. Search, things, memories and stacks need a re-embed: '
                f'{photos:,} photos and {objects:,} objects, no re-ingest.'
            )
        ),
        're_embedding': (
            f'Re-embedding this library with {chosen_label}'
            + ('' if progress is None else f': {progress.done:,} of {progress.total:,} done')
            + f'. New photos wait until it finishes; until then it answers with {label}.'
        ),
        'failed': (
            f'The re-embed with {chosen_label} stopped: {"; ".join(problems)}. '
            f'Start it again to finish it; nothing was lost, and this library still answers with {label}.'
        ),
    }
    return LibraryEncoder(
        encoder=name,
        label=label,
        model=floor_key(snap.frame_model.model_key, snap.frame_model.version),
        chosen_encoder=chosen,
        chosen_label=chosen_label,
        install_encoder=install,
        install_label=ENCODER_LABELS[install],
        options=[
            EncoderOption(
                encoder=key,
                label=ENCODER_LABELS[key],
                built=None if built is None else key in built,
            )
            for key in ENCODER_KEYS
        ],
        revision=snap.settings_revision,
        state=state,
        reason=reasons[state],
        progress=progress,
        job_ids=[r['job_id'] for r in live],
    )


async def built_encoders() -> list[str] | None:
    """The encoders whose served models this install has built (listed serving or loadable in the
    repository index); ``None`` when the frame engine cannot be asked, never an empty list for an outage."""
    try:
        index = await ModelControlService().get_repository_index()
    except UpstreamError:
        return None
    return list(core_encoder.built_encoders(installed_models(index)))


async def status(session: AsyncSession, project_id: uuid.UUID) -> LibraryEncoder:
    """The library's encoder, read now."""
    snap = await switch.read(session, project_id)
    return describe(snap, await built_encoders())


async def _require_built(encoder: core_encoder.CoreEncoder) -> None:
    """Refuse an encoder whose models this install has not built (409 ``encoder_not_built``), or
    when the frame engine cannot be asked (503 ``embedding_model_unavailable``: fail closed)."""
    try:
        index = await ModelControlService().get_repository_index()
    except UpstreamError as exc:
        msg = f'The frame engine did not answer ({exc.reason}), so the models of {encoder.key} cannot be checked'
        raise EmbeddingSpaceError(
            'embedding_model_unavailable', msg, status=503, retry_after=RETRY_AFTER_S
        ) from exc
    installed = installed_models(index)
    missing = [m for m in core_encoder.encoder_models(encoder) if m not in installed]
    if missing:
        msg = (
            f'{ENCODER_LABELS[encoder.key]} is not built on this install (missing: '
            f'{", ".join(missing)}). Build it with ./openprocessor models install --only '
            f'{encoder.key}, then choose it again.'
        )
        raise EmbeddingSpaceError('encoder_not_built', msg, status=409)


async def choose(
    session: AsyncSession,
    project_id: uuid.UUID,
    choice: LibraryEncoderChoice,
    idempotency_key: str | None,
) -> tuple[LibraryEncoder, bool]:
    """Set the library's encoder and start the switch to it; answer the status after it.

    The order is the order of what can refuse without leaving anything behind: the built-in
    library (409 ``encoder_fixed``), an encoder this install has not built (409
    ``encoder_not_built``), its served models not loadable now (503, loaded here under
    ``OP_MODEL_ON_DEMAND``), a stale ``expected_revision`` (409 ``revision_conflict``). Then the
    choice is saved and the switch started (:func:`re_embed`'s builds); the second item is whether a
    build was queued now. A refusal of the switch itself (a wanted space still being cleared)
    leaves the choice saved: the status says a re-embed is needed and ``re_embed`` starts it.

    Raises:
        EmbeddingSpaceError: one of the refusals above, or of the switch.
        RequestRejectedError: 409 ``revision_conflict``.
    """
    if current_project().record.reserved:
        raise EmbeddingSpaceError(
            'encoder_fixed',
            'the built-in library follows OP_CORE_ENCODER, the encoder of this install',
            status=409,
        )
    encoder = core_encoder.encoder_of(choice.encoder)
    await _require_built(encoder)
    await engine_state.require_loaded(list(core_encoder.encoder_models(encoder)))
    await settings.set_encoder(session, project_id, encoder.key, choice.expected_revision)
    return await re_embed(session, project_id, idempotency_key)


async def re_embed(
    session: AsyncSession, project_id: uuid.UUID, idempotency_key: str | None
) -> tuple[LibraryEncoder, bool]:
    """Start the re-embed the library's chosen encoder needs, and answer the status after it.

    The second item is whether a job was queued now (the route answers 202) or there was nothing
    new to queue (200: the library is on its chosen encoder, its builds are running, or the
    job service answered the first job of a repeated key). A new attempt after a failed build
    needs a new ``Idempotency-Key``.

    Raises:
        EmbeddingSpaceError: the registry refuses (a wanted space is still being cleared,
            ``embedding_capacity_unknown``, ``embedding_model_unavailable``).
    """
    started = await switch.start_switch(session, project_id, idempotency_key=idempotency_key)
    return await status(session, project_id), any(s.created for s in started)
