"""Whether background work may load a model now: not while a job holds the one card of a home footprint.

On ``tiny`` and ``small`` a training run, a probe or an engine build reserves the card and the home sequencer takes
the models off it (:mod:`src.services.periodic.home_sequencer`). A job or an ingest that loaded them again would take
the memory the holder was promised and lose each model to the next pass, so it waits for the card instead. A call a
person makes (a search, a detection) is not asked: it may load what it needs, and the next pass unloads it.

The reservations are read, not the sequencer's record, so the answer holds from the moment a job reserves the card
until it lets go, and the sequencer itself may load once the last holder is gone.
"""

from __future__ import annotations

from src.clients.engine_control import CardClaimedError
from src.config.footprint import sequencer_enabled
from src.db.repos import gpu_arbiter
from src.db.session import async_session_factory, deployment_tx


async def may_load(wanted: str) -> None:
    """The :class:`~src.clients.model_residency.MayLoad` rule of background work.

    Raises:
        CardClaimedError: a running job holds the card.
    """
    if not sequencer_enabled():
        return
    async with async_session_factory()() as session, deployment_tx(session, 'model load: card'):
        claims = await session.run_sync(gpu_arbiter.active_claims)
    if claims:
        raise CardClaimedError(wanted)
