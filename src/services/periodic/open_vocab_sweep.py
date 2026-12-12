"""``op.periodic.open_vocab_sweep``: finish the ingest-time open-vocabulary pass after an outage.

Ingest marks new photos ``pending`` in the analysis ledger (kind ``open_vocab``) and starts the
project's ``open_vocab_drain`` job while the project's choice runs the stage ``open_vocab``. A drain
that stopped early (segmenter down) leaves entries behind; this tick starts the next drain for a project
that runs the stage, has an active set and still has a pending photo (one probe of
``ix_analysis_ledger_open``). The job is exclusive per project, so a start while one is
queued or running adds nothing.
"""

from __future__ import annotations

from src.config.advisory_locks import OPEN_VOCAB_SWEEP
from src.config.project_context import current_project_id
from src.db.repos.rerun_reads import photos_in_ledger_states
from src.db.session import async_session_factory, project_tx
from src.services.curation import processing_store
from src.services.curation.open_vocab_ingest import start_drain
from src.services.curation.reprocess_open_vocab import current_active_set
from src.services.periodic.runner import TickProject, TickReport, for_each_project


async def tick() -> TickReport:
    async def one(tick: TickProject) -> None:
        if await current_active_set() is None:
            return
        project = current_project_id()
        async with async_session_factory()() as session, project_tx(session, project):
            if not await processing_store.runs_stage(
                session, project, tick.record.kind, 'open_vocab'
            ):
                return
            pending = await photos_in_ledger_states(
                session, project, 'open_vocab', ['pending'], after=0, limit=1
            )
        if pending:
            await start_drain()

    return await for_each_project(OPEN_VOCAB_SWEEP, one, task='op.periodic.open_vocab_sweep')
