"""The job kinds of the library's memories (chapter 5, lanes L-C3a and L-C3c): the nightly and the
asked-for build of "on this day", trip, event, person and period memories, the day's featured photos and a
memory made from a person's words. A build slice per memory kind commits whole memories, so a killed or
paused job resumes where it was; two builds never overlap, while any number of memories from words may run
(each is its own job and its own memory). A refresh of one saved memory shares the build's exclusive group, so
it never runs beside a build. The fit of the learned ranking to the person's saved and dismissed memories has its
own group. The build of the knowledge graph the memories read is here too."""

from __future__ import annotations

from src.config.job_kinds.kind import NIGHT_WAIT_S, JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    JobKind(
        name='library_memories_build',
        task_name='op.library_memories.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=2 * 60 * 60,
        hard_limit_s=2 * 60 * 60 + 300,
        max_queue_wait_s=NIGHT_WAIT_S,
        exclusive_group='library_memories',
        auto_resume=True,
    ),
    JobKind(
        name='library_memory_refresh',
        task_name='op.library_memory_refresh.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=20 * 60,
        hard_limit_s=20 * 60 + 300,
        max_queue_wait_s=3600,
        exclusive_group='library_memories',
        auto_resume=True,
    ),
    JobKind(
        name='library_featured_build',
        task_name='op.library_featured.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=15 * 60,
        hard_limit_s=15 * 60 + 300,
        max_queue_wait_s=3600,
        exclusive_group='library_featured',
        auto_resume=True,
    ),
    JobKind(
        name='library_memory_ranking_fit',
        task_name='op.library_memory_ranking_fit.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=10 * 60 + 300,
        max_queue_wait_s=3600,
        exclusive_group='library_ranking',
        auto_resume=True,
    ),
    # the typed relations between persons, events, places, groups and holidays the memories read (the plan:
    # ``docs/design/photo_library/knowledge_graph_plan.md`` section 10): one build a project at a time, the exclusive
    # group is the lease; chunked transactions commit per chunk, so a killed or paused job starts again from its stage
    JobKind(
        name='library_graph_build',
        task_name='op.library_graph.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=NIGHT_WAIT_S,
        exclusive_group='library_graph',
        auto_resume=True,
    ),
    JobKind(
        name='library_memory_from_prompt',
        task_name='op.library_memory_from_prompt.run',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=20 * 60,
        hard_limit_s=20 * 60 + 300,
        max_queue_wait_s=3600,
        auto_resume=True,
    ),
)
