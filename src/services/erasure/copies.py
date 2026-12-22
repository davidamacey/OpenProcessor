"""The copies of an erased library photo in other projects (lane ER-b).

A combine run copies a photo into a workspace project under the same content-derived ``image_id`` and
records a ``photo_provenance`` row of kind ``combine`` naming (source slug, source image id), so the
copies of an erased photo are found level by level: the copies of (library, ids), then the copies of
(each copy's project, the ids just found), until a level finds nothing.

The walk only reads (:func:`plan_copies`). It is then applied deepest level first, so a kill never
leaves a copy whose own copies can no longer be found: a copy a trained model saw stays (``kept.py``),
a photo the project ingested on its own that combine only matched stays, both losing only the link;
every other copy is erased by the runner's chunk and file steps in its own project, under that
project's own ``erasure_jobs`` row.
"""

from __future__ import annotations

import dataclasses
import itertools
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.repos import erasure as repo, project_members
from src.db.repos.projects import ProjectRow, get_by_id
from src.db.session import async_session_factory, deployment_tx
from src.services.erasure import files, kept
from src.services.projects.membership import acting_person


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


LOOKUP = 1_000
"""Image ids per ``find_copies`` statement."""
CHUNK = 1_000
_REASON = 'the erasure runner erases the copies of an erased photo in other projects'

LockedStep = Callable[[AsyncSession, ProjectRow, list[int]], Awaitable[tuple[list[int], int]]]
"""A step run inside the chunk's transaction once its photos are locked: the keys to erase among
those given, and the number it kept instead (a copy a trained model saw)."""

EraseChunk = Callable[
    [ProjectRow, repo.JobRow, tuple[int, ...], LockedStep | None], Awaitable[repo.JobRow]
]
"""The runner's chunk and file steps in one project: remove the row's pending files, erase the photo
keys (none: only the pending files) with the step run once they are locked, remove their files; the row
after."""


@dataclass(frozen=True)
class Copy:
    """A photo of another project found through one provenance row."""

    project_id: uuid.UUID
    slug: str
    photo_key: int
    image_id: uuid.UUID
    made_by_combine: bool
    origin_slug: str
    """The project the provenance row names (whose erased image id led here)."""


@dataclass(frozen=True)
class Layer:
    """One level of the walk: what was looked up, what was found and what stays."""

    sources: Mapping[str, tuple[uuid.UUID, ...]]
    """origin slug -> the erased image ids looked up in it."""
    projects: Mapping[uuid.UUID, ProjectRow]
    copies: tuple[Copy, ...]
    plan: kept.KeptPlan

    def erase_keys(self) -> dict[uuid.UUID, list[int]]:
        """Per project the copies a combine run made that no trained model saw."""
        keys: dict[uuid.UUID, set[int]] = {}
        for c in self.copies:
            if c.made_by_combine and c.photo_key not in self.plan.stay.get(c.project_id, ()):
                keys.setdefault(c.project_id, set()).add(c.photo_key)
        return {p: sorted(k) for p, k in keys.items()}

    def link_groups(self) -> dict[tuple[uuid.UUID, str], list[int]]:
        """Per (project, origin slug) the photos that stay and lose their link: kept copies and
        photos matched by content."""
        erased = self.erase_keys()
        groups: dict[tuple[uuid.UUID, str], set[int]] = {}
        for c in self.copies:
            if c.photo_key not in erased.get(c.project_id, ()):
                groups.setdefault((c.project_id, c.origin_slug), set()).add(c.photo_key)
        return {g: sorted(k) for g, k in groups.items()}


async def _projects(session: AsyncSession, ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, ProjectRow]:
    """The few projects of one level, read once each (id to slug and lock key)."""
    found: dict[uuid.UUID, ProjectRow] = {}
    for project_id in sorted(set(ids)):
        row = await get_by_id(session, project_id)
        if row is None:
            msg = f'project {project_id} of a provenance row does not exist'
            raise LookupError(msg)
        found[project_id] = row
    return found


async def plan_copies(
    session: AsyncSession, library: ProjectRow, image_ids: Iterable[uuid.UUID]
) -> list[Layer]:
    """Every level of copies of the library photos with ``image_ids``, shallowest first; reads only."""
    # Copies in another person's project are not this person's to erase: a walk run for a person reaches
    # the projects that person owns only, so erasing a photo never touches anyone else's library. The
    # system (an account deletion, a script) names its own projects and has no set to stay inside.
    person = acting_person()
    owned = None if person is None else await project_members.owned_project_ids(session, person)
    frontier: dict[str, set[uuid.UUID]] = {library.slug: set(image_ids)}
    seen: set[tuple[uuid.UUID, int]] = set()
    layers: list[Layer] = []
    while frontier:
        found: list[tuple[str, repo.CopyRow]] = []
        for slug, wanted in frontier.items():
            for batch in itertools.batched(sorted(wanted), LOOKUP):
                found += [
                    (slug, row)
                    for row in await repo.find_copies(session, slug, batch)
                    if owned is None or row.project_id in owned
                ]
        fresh = [(s, r) for s, r in found if (r.project_id, r.photo_key) not in seen]
        if not fresh:
            break
        projects = await _projects(session, (r.project_id for _, r in fresh))
        copies = [
            Copy(
                r.project_id,
                projects[r.project_id].slug,
                r.photo_key,
                r.image_id,
                r.made_by_combine,
                slug,
            )
            for slug, r in fresh
        ]
        seen.update((c.project_id, c.photo_key) for c in copies)
        plan = await kept.plan_kept_copies(session, copies)
        layer = Layer(
            {s: tuple(sorted(w)) for s, w in frontier.items()}, projects, tuple(copies), plan
        )
        layers.append(layer)
        frontier = _next_frontier(layer)
    return layers


def _next_frontier(layer: Layer) -> dict[str, set[uuid.UUID]]:
    """The erased copies of this level, by project slug: the ids the next level looks up."""
    erased = layer.erase_keys()
    frontier: dict[str, set[uuid.UUID]] = {}
    for c in layer.copies:
        if c.photo_key in erased.get(c.project_id, ()):
            frontier.setdefault(c.slug, set()).add(c.image_id)
    return frontier


async def _open(job_id: uuid.UUID, project_id: uuid.UUID, own_pass: bool) -> repo.JobRow:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await repo.open_job(session, job_id, project_id, 'photo', running_only=own_pass)


async def _clear_links(
    row: repo.JobRow, groups: Mapping[tuple[uuid.UUID, str], list[int]], layer: Layer, kept_n: int
) -> repo.JobRow:
    """One transaction in the copy project: the links of the photos that stay are cleared and the kept
    number joins the project's row, so a resumed job still reports the copies kept before a kill."""
    counts = dict(row.counts)
    counts['kept'] = counts.get('kept', 0) + kept_n
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await repo.set_guard(session, row.id)
        for (_, slug), keys in groups.items():
            for start in range(0, len(keys), CHUNK):
                await repo.clear_origin(
                    session, keys[start : start + CHUNK], slug, layer.sources[slug]
                )
        await repo.finish_chunk(session, row.project_id, row.id, counts, [])
    return dataclasses.replace(row, counts=counts)


def _late_protection(project_id: uuid.UUID, layer: Layer) -> LockedStep:
    """The step of a copy project's chunk, run once its photos are locked: a model a training run
    recorded since the plan was read still keeps its photos. Those stay whole, lose their link and are
    counted as kept; the rest of the chunk goes. A training export takes ``FOR KEY SHARE`` on a photo
    through its foreign key and the chunk's lock is ``FOR UPDATE``, so the two cannot interleave: an
    export committed first is seen here, one that comes later waits and then fails on the missing
    photo."""

    async def step(
        session: AsyncSession, project: ProjectRow, keys: list[int]
    ) -> tuple[list[int], int]:
        protected = await kept.protected_keys(session, project.id, keys)
        by_slug: dict[str, set[int]] = {}
        for c in layer.copies:
            if c.project_id == project_id and c.photo_key in protected:
                by_slug.setdefault(c.origin_slug, set()).add(c.photo_key)
        for slug, held in by_slug.items():
            await repo.clear_origin(session, sorted(held), slug, layer.sources[slug])
        return [k for k in keys if k not in protected], len(protected)

    return step


async def _apply_layer(job_id: uuid.UUID, layer: Layer, erase: EraseChunk, own_pass: bool) -> None:
    erased = layer.erase_keys()
    links = layer.link_groups()
    for project_id, project in layer.projects.items():
        row = await _open(job_id, project_id, own_pass)
        mine = {g: k for g, k in links.items() if g[0] == project_id}
        if mine:
            kept_n = len(layer.plan.stay.get(project_id, ()))
            row = await _clear_links(row, mine, layer, kept_n)
        keys = erased.get(project_id, [])
        gate = _late_protection(project_id, layer)
        for start in range(0, len(keys), CHUNK):
            row = await erase(project, row, tuple(keys[start : start + CHUNK]), gate)


async def finish_pending(job_id: uuid.UUID, library_id: uuid.UUID, erase: EraseChunk) -> None:
    """On a resumed job, remove the files a copy project's chunk left pending before a kill: that
    project may have no copy left to find, so nothing else would ever send them."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        rows = [
            r
            for r in await repo.job_rows(session, job_id)
            if r.project_id != library_id and r.pending_files
        ]
        projects = await _projects(session, (r.project_id for r in rows))
    for row in rows:
        await erase(projects[row.project_id], row, (), None)


def pending_image_ids(entries: Iterable[str]) -> list[uuid.UUID]:
    """The image ids of the ``derived:`` entries a library chunk left pending."""
    prefix = f'{files.DERIVED}:'
    return [uuid.UUID(e.removeprefix(prefix)) for e in entries if e.startswith(prefix)]


async def erase_copies(
    job_id: uuid.UUID,
    library: ProjectRow,
    image_ids: Sequence[uuid.UUID],
    erase: EraseChunk,
    *,
    own_pass: bool = False,
) -> None:
    """Erase, in every other project, the copies of the erased library photos with ``image_ids``,
    except those a trained model saw. The library photos are gone already (see the runner's
    ``_settle``); a kill leaves the copies that are left for the resumed job to find again.
    ``own_pass``: the job walks copies more than once, so a row it has finished is not used again."""
    if not image_ids:
        return
    for start in range(0, len(image_ids), LOOKUP):
        async with async_session_factory()() as session, deployment_tx(session, _REASON):
            layers = await plan_copies(session, library, image_ids[start : start + LOOKUP])
        for layer in reversed(layers):
            await _apply_layer(job_id, layer, erase, own_pass)
