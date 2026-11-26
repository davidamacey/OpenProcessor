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

from src.domain.embedding_spaces import EmbeddingSpaceError, Status, Target
from src.domain.search_floor import floor_key
from src.schemas.curation.library_encoder import EncoderProgress, EncoderState, LibraryEncoder
from src.services.core_encoder import ENCODER_LABELS, core_encoder, encoder_name_of_space
from src.services.embedding_spaces import switch
from src.services.embedding_spaces.switch import Snapshot, run_is_live


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_NOUN = {Target.FRAME: 'photos', Target.ITEM: 'objects', Target.BOX: 'boxes'}
_DEAD_JOBS = ('failed', 'cancelled')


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
    progress = None
    if state == 're_embedding':
        total = sum(snap.subjects.values())
        done = sum(
            min(snap.subjects[t], r['docs_done'] + r['docs_skipped']) for t, r in snap.runs.items()
        )
        progress = EncoderProgress(done=done, total=total)
    reasons = {
        'ready': f"This library's photos are embedded with {label}, the encoder of this install.",
        'switch_needed': (
            f"This library's photos were embedded with {label}; this install serves "
            f'{install_label}. Search, things, memories and stacks need a re-embed: '
            f'{photos:,} photos and {objects:,} objects, no re-ingest.'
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

    The second item is whether builds were queued (the route answers 202) or there was nothing to
    queue (200: the library is on the install's encoder, or its builds are running).

    Raises:
        EmbeddingSpaceError: the registry refuses (a wanted space is retired,
            ``embedding_capacity_unknown``, ``embedding_model_unavailable``).
    """
    started = await switch.start_switch(session, project_id, idempotency_key=idempotency_key)
    return await status(session, project_id), bool(started)
