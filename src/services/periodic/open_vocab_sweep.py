"""``op.periodic.open_vocab_sweep``: finish the ingest-time open-vocabulary pass after an outage.

Ingest marks new photos ``pending`` in the analysis ledger (kind ``open_vocab``) and starts the
project's ``open_vocab_drain`` job. A drain that stopped early (segmenter down) leaves entries behind;
this tick starts the next drain for a project that opts in on ingest and still has a pending photo
(one probe of ``ix_analysis_ledger_open``). The job is exclusive per project, so a start while one is
queued or running adds nothing.
"""

from __future__ import annotations

from src.config.advisory_locks import OPEN_VOCAB_SWEEP
from src.config.project_context import current_project_id
from src.db.repos.rerun_reads import photos_in_ledger_states
from src.db.session import async_session_factory, project_tx
from src.services.curation.open_vocab_ingest import start_drain
from src.services.curation.reprocess_open_vocab import current_active_set
from src.services.periodic.runner import TickProject, TickReport, for_each_project


async def tick() -> TickReport:
    async def one(_project: TickProject) -> None:
        active = await current_active_set()
        if active is None or not active[0].run_on_ingest:
            return
        project = current_project_id()
        async with async_session_factory()() as session, project_tx(session, project):
            pending = await photos_in_ledger_states(
                session, project, 'open_vocab', ['pending'], after=0, limit=1
            )
        if pending:
            await start_drain()

    return await for_each_project(OPEN_VOCAB_SWEEP, one, task='op.periodic.open_vocab_sweep')
