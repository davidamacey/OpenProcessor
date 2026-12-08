"""The graph build as a job: ``library_graph_build``.

It binds the library, reads the memories profile's ``graph`` numbers, the library's day and the persons a rule
excludes, then runs the registered stages (:data:`~src.services.library.graph.stages.STAGES`) in their order and
reports what each wrote, deleted and left. The scope ``full`` runs every stage; ``people`` runs only the stages a
change of persons can change (:data:`~src.services.library.graph.stages.PEOPLE_STAGES`). A job cancelled or paused
stops between stages (a stage checks again between its chunks) and says so; the next run does the stage again. A
statement the database cancels (every statement is bounded: :mod:`~src.services.library.graph.scope`) ends the job
``failed`` with the code ``query_canceled``.

Nothing is read twice and nothing is guessed: a profile that no longer fits its model, rules that cannot be read
and a stage with no version stop the build before any stage writes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import DBAPIError

from src.db.repos.analysers import graph_analyser
from src.db.session import async_session_factory, project_tx
from src.services.jobs.bound import bound_job_project
from src.services.library.graph import stages
from src.services.library.graph.exclusion import excluded_persons
from src.services.library.graph.scope import canceled, cancelled_stage, graph_tx
from src.services.library.memories.profile import load_profile
from src.services.library.settings import local_today


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_graph_build'


def _wanted(scope: str) -> list[tuple[str, stages.Stage, str]]:
    """The stages of ``scope`` in their order, each with its registered version."""
    if scope not in stages.SCOPES:
        msg = f'scope must be one of {", ".join(stages.SCOPES)}, not {scope!r}'
        raise ValueError(msg)
    wanted: list[tuple[str, stages.Stage, str]] = []
    for name, stage in stages.STAGES:
        if scope == stages.PEOPLE and name not in stages.PEOPLE_STAGES:
            continue
        version = stages.version_of(name)
        if version is None:
            msg = f'the graph stage {name!r} has no version in stages.VERSIONS'
            raise ValueError(msg)
        wanted.append((name, stage, version))
    return wanted


async def run_graph_job(ctx: JobContext) -> dict[str, Any]:
    """``library_graph_build``: the stages in order; the result counts per stage and in all, and says
    ``stopped: cancelled`` when the job was stopped before every stage ran.

    Raises:
        ValueError: an unknown scope, or a registered stage with no version.
        ProfileError: the stored ``memories_profile`` no longer fits its model.
    """
    scope = str(ctx.params.get('scope', 'full'))
    wanted = _wanted(scope)
    totals: dict[str, Any] = {
        'scope': scope,
        'stages': {},
        'written': 0,
        'deleted': 0,
        'unchanged': 0,
    }
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session:
            async with project_tx(session, project):
                profile = (await load_profile(session, project)).graph
            today = await local_today(session, project)
            excluded = await excluded_persons(session, project)
        params = profile.model_dump(mode='json')
        for done, (name, stage, version) in enumerate(wanted):
            if ctx.cancelled():
                totals['stopped'] = 'cancelled'
                break
            async with graph_tx(project) as session:
                analyser_id = await graph_analyser(
                    session, stage=name, version=version, params=params
                )
            try:
                result = await stage(
                    stages.StageContext(
                        project, analyser_id, profile, today, excluded, ctx.cancelled
                    )
                )
            except DBAPIError as exc:
                if not canceled(exc):
                    raise
                raise cancelled_stage(name) from exc
            totals['stages'][name] = {
                'written': result.written,
                'deleted': result.deleted,
                'unchanged': result.unchanged,
            }
            for key in ('written', 'deleted', 'unchanged'):
                totals[key] += getattr(result, key)
            await ctx.progress(done + 1, len(wanted), 'graph', totals)
    return totals
