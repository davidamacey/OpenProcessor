"""The library's encoder: which model its photos were embedded with, whether that is the model this
install serves, and the re-embed that fixes a difference.

A library's frame, item and box vectors follow the install's library encoder
(``OP_CORE_ENCODER``). A library embedded with the other one is refused by its writers and read
through the old spaces only while the old text tower is served; :func:`re_embed` queues the builds
of the install's spaces (:mod:`src.services.embedding_spaces.switch`) and the library flips to them
when they are complete. Nothing is stored here: the answer is derived from the spaces and the runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target
from src.domain.job_states import CANCELLED, FAILED
from src.domain.search_floor import floor_key
from src.schemas.curation.library_encoder import EncoderProgress, EncoderState, LibraryEncoder
from src.services.core_encoder import ENCODER_LABELS, core_encoder, encoder_name_of_space
from src.services.embedding_spaces import switch
from src.services.embedding_spaces.switch import Snapshot, run_is_complete, run_is_live


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_NOUN = {
    Target.FRAME: 'photos',
    Target.ITEM: 'objects',
    Target.BOX: 'boxes',
    Target.VIDEO_FRAME: 'video frames',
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
    if snap.on_install_encoder:
        return 'ready', []
    if any(run_is_live(r) for r in snap.runs.values()):
        return 're_embedding', []
    problems = _problems(snap)
    return ('failed', problems) if problems else ('switch_needed', [])


def describe(snap: Snapshot) -> LibraryEncoder:
    """The answer for a snapshot: the state and its sentence, the progress while re-embedding.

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
    install = core_encoder().key
    install_label = ENCODER_LABELS[install]
    state, problems = _state(snap)
    photos, objects = snap.subjects[Target.FRAME], snap.subjects[Target.ITEM]
    live = [r for r in snap.runs.values() if run_is_live(r)]
    progress = _progress(snap) if state == 're_embedding' else None
    reasons = {
        'ready': 'Search, things, memories and stacks use the same model as the rest of this setup.',
        'switch_needed': (
            f'The {install_label} vectors of this library are built; start the re-embed to finish '
            f'the switch. Until then it answers with {label}.'
            if _built(snap)
            else (
                f"This library's photos were embedded with {label}; this install serves "
                f'{install_label}. Search, things, memories and stacks need a re-embed: '
                f'{photos:,} photos and {objects:,} objects, no re-ingest.'
            )
        ),
        're_embedding': (
            f'Re-embedding this library with {install_label}'
            + ('' if progress is None else f': {progress.done:,} of {progress.total:,} done')
            + f'. New photos wait until it finishes; until then it answers with {label}.'
        ),
        'failed': (
            f'The re-embed with {install_label} stopped: {"; ".join(problems)}. '
            f'Start it again to finish it; nothing was lost, and this library still answers with {label}.'
        ),
    }
    return LibraryEncoder(
        encoder=name,
        label=label,
        model=floor_key(snap.frame_model.model_key, snap.frame_model.version),
        install_encoder=install,
        install_label=install_label,
        state=state,
        reason=reasons[state],
        progress=progress,
        job_ids=[r['job_id'] for r in live],
    )


async def status(session: AsyncSession, project_id: uuid.UUID) -> LibraryEncoder:
    """The library's encoder, read now."""
    return describe(await switch.read(session, project_id))


async def re_embed(
    session: AsyncSession, project_id: uuid.UUID, idempotency_key: str | None
) -> tuple[LibraryEncoder, bool]:
    """Start the re-embed the install's encoder needs, and answer the status after it.

    The second item is whether a job was queued now (the route answers 202) or there was nothing
    new to queue (200: the library is on the install's encoder, its builds are running, or the
    job service answered the first job of a repeated key). A new attempt after a failed build
    needs a new ``Idempotency-Key``.

    Raises:
        EmbeddingSpaceError: the registry refuses (a wanted space is still being cleared,
            ``embedding_capacity_unknown``, ``embedding_model_unavailable``).
    """
    started = await switch.start_switch(session, project_id, idempotency_key=idempotency_key)
    return await status(session, project_id), any(s.created for s in started)
