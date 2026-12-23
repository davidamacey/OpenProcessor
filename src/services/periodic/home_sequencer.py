"""The home GPU sequencer: one heavy user of the one card at a time, without the Docker socket.

On ``tiny`` and ``small`` the frame engine, a training run, the probe and the video analysis share one card. A GPU job
reserves its card (``gpu_reservations``, :mod:`src.tasks.runtime.gpu_claim`) and waits until this pass has made
room and recorded the claim as confirmed in ``deployment_settings('vlm_paused_for_training')``, the document the
Docker-socket arbiter uses (:mod:`src.domain.gpu_arbiter_state`). The pass runs inside ``op.periodic.model_idle_unload``
(:mod:`src.services.periodic.model_idle_unload`) and, like the arbiter's tick, under the ``GPU_ARBITER`` advisory
lock, so the two cannot act together even by mistake (Postgres, "Explicit Locking",
https://www.postgresql.org/docs/18/explicit-locking.html#ADVISORY-LOCKS: a transaction-level lock ends with its
transaction and holds across every worker).

Each pass is two short transactions around the model calls:

1. intent: release dead holders, read the claims, and with a claim write the sequencer's hold (the bulk queues
   that reach frame engine, ``SEQUENCER_QUEUES``), so no queued job starts and loads a model back while the pass works;
2. The frame engine: :func:`src.services.models.idle_unload.serve_claims` unloads every READY model, or, once no claim is left,
   loads what an ingest needs and the start list again (``put_back``, in its order);
3. outcome: write the confirmed claims (a claim is acknowledged only once every model is off the card, one that is still loading or unloading too), the models
   still off, and the release of the hold. A queue that is released starts its jobs' queue wait again, as a person's
   resume does, so a job is not failed for the time the card was claimed.

The hold is a second source beside a person's queue pause (``queue_controls``). The worker's claim and the reaper
read both, a person's resume never ends this hold and this pass never ends a person's pause. A claim that is not
confirmed in time fails its job closed with ``gpu_busy`` (``OP_GPU_CLAIM_WAIT_S``). There is no vLLM sleep here:
the VLM is off on these footprints, and vLLM's sleep mode needs ``VLLM_SERVER_DEV_MODE=1`` and host memory a home box
does not have to spare.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.advisory_locks import GPU_ARBITER
from src.core.logging import get_logger
from src.db.repos import gpu_arbiter as repo, queue_controls
from src.db.session import async_session_factory, deployment_tx
from src.domain import gpu_arbiter_state as state
from src.services.models import idle_unload as rules
from src.services.periodic import gpu_arbiter
from src.services.periodic.runner import tick_lock
from src.tasks.runtime import sequencer_pass


if TYPE_CHECKING:
    from collections.abc import Sequence

logger = get_logger(__name__)


@dataclass(frozen=True)
class _Intent:
    shared: gpu_arbiter.Intent
    record: state.SequencerRecord

    @property
    def claims(self) -> tuple[str, ...]:
        return tuple(sorted(c.job_id for c in self.shared.claims))


def _read_intent(session: Any) -> _Intent:
    shared = gpu_arbiter.read_intent(session)
    record = state.sequencer_record(repo.read_value(session))
    if shared.claims and set(record.held_queues) != set(state.SEQUENCER_QUEUES):
        record = state.SequencerRecord(held_queues=state.SEQUENCER_QUEUES, unloaded=record.unloaded)
        repo.set_section(session, state.SEQUENCER, record.to_json())
    return _Intent(shared, record)


def _error(report: rules.ClaimReport) -> str | None:
    held = {**dict.fromkeys(report.still_on, 'still on the card'), **report.failures}
    return '; '.join(f'{m}: {why}' for m, why in held.items()) or None


def _record_outcome(session: Any, intent: _Intent, report: rules.ClaimReport) -> None:
    previous = intent.shared.previous
    arbiter = state.sequenced_record(
        intent.claims, previous, confirmed=report.confirmed, error=_error(report)
    )
    if not arbiter.claims and arbiter.error is None:
        repo.drop_section(session, state.ARBITER)
    elif (arbiter.claims, arbiter.acknowledged, arbiter.error) != (
        previous.claims,
        previous.acknowledged,
        previous.error,
    ):
        repo.set_section(session, state.ARBITER, arbiter.to_json())
    held = state.SEQUENCER_QUEUES if intent.claims else ()
    sequencer = state.SequencerRecord(held_queues=held, unloaded=report.off)
    if (held, report.off) != (intent.record.held_queues, intent.record.unloaded):
        if sequencer.active:
            repo.set_section(session, state.SEQUENCER, sequencer.to_json())
        else:
            repo.drop_section(session, state.SEQUENCER)
    for queue in sorted(set(intent.record.held_queues) - set(held)):
        queue_controls.restart_waits(session, queue)


async def serve(frame_engine: rules.SequencedServer, *, put_back: Sequence[str]) -> dict[str, Any]:
    """One sequencer pass; what it did for the tick's log line.

    A model that could not be unloaded or loaded is under ``failures`` (the pass is recorded and did the others; the
    caller raises them once its tick is done).

    Raises:
        UpstreamError: the frame engine cannot be asked (the hold stays, the claim stays unconfirmed).
    """
    async with tick_lock(GPU_ARBITER, 0) as held:
        if not held:
            return {'skipped': 'busy'}
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'home sequencer intent'),
        ):
            intent = await session.run_sync(_read_intent)
        if not intent.claims and not intent.record.active:
            return {'claims': 0}
        report = await rules.serve_claims(
            frame_engine,
            claimed=bool(intent.claims),
            put_back=put_back,
            off=intent.record.unloaded,
        )
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'home sequencer outcome'),
        ):
            await session.run_sync(lambda s: _record_outcome(s, intent, report))
    if report.failures:
        logger.warning('home_sequencer_failed', failures=report.failures, claims=len(intent.claims))
        return {
            'claims': len(intent.claims),
            **report.as_dict(),
            'failures': dict(report.failures),
        }
    if not intent.claims and report.loaded and report.off:
        # Stopped at its time budget: the rest follows with no idle card.
        await sequencer_pass.ask_for_pass()
    return {'claims': len(intent.claims), **report.as_dict()}
