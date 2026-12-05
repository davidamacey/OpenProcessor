"""Task routes of the library's memories jobs."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_memories.run': TaskQueues.LIBRARY,
    'op.library_memory_refresh.run': TaskQueues.LIBRARY,
    'op.library_featured.run': TaskQueues.LIBRARY,
    'op.library_memory_ranking_fit.run': TaskQueues.LIBRARY,
    'op.library_memory_from_prompt.run': TaskQueues.LIBRARY,
    'op.library_graph.run': TaskQueues.LIBRARY,
}
