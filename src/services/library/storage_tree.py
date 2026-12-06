"""The readable tree of uploaded originals: the screen's read, the build route's start and the build job.

A library may keep hard links to its uploaded originals under ``readable/<project slug>/``, laid out by the
library setting ``storage_tree_template`` (:mod:`src.domain.storage_tree`). The links are made by the Rust
front (``link_originals``); Python decides the paths and records each one in ``storage_tree_links``.

``GET {L}/storage_tree`` serves the setting, the links written under the current layout, how many uploaded
photos still wait and the last build, and counts nothing it can read from a row. ``POST
{L}/storage_tree/build`` starts the job ``library_storage_tree`` (one at a time per library), which

1. removes the links written under another layout (and their rows), so a layout change leaves nothing
   stale and the new paths do not depend on the old ones, then
2. walks the uploaded photos by key, gives each its path (a name two photos share gets `` (2)``, `` (3)``
   by key), links the photos whose path is new or changed, removes a photo's earlier link, and records the
   rows. A photo whose row already holds the path is not touched: a second build writes nothing.

A bucket store has no folders to link: the screen serves the refusal and the build is refused (409).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError, PhotoPathRefusedError
from src.config.storage import store_is_bucket
from src.core.exceptions import RequestRejectedError
from src.db.repos import storage_tree_links as repo
from src.db.repos.projects import get_by_id
from src.db.session import project_tx
from src.domain.storage_keys import original_sha
from src.domain.storage_tree import BUCKET_REFUSAL, TemplateError, TreeFacts, TreeTemplate, assign
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_tidy import StorageTree
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import settings
from src.services.rejections import rejection
from src.tasks.runtime.context import JobResult, Paused


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_storage_tree'
JOB_LABEL: Final = 'Readable folder tree'
PAGE: Final = 500
"""Photos per page of the build and links per call of the front."""
ROUNDS: Final = 20
SENTENCE: Final = (
    'Share the tree read-only: its files are the originals, so a change made through it would change '
    'them. Other tools can reach it only when the store is a folder on this host, shared '
    'read-only.'
)
ONE_MOUNT_REFUSAL: Final = (
    'The readable folder tree is on another disk than the originals, so it cannot link to them. Keep the '
    'whole store on one volume.'
)
OFF: Final = 'The readable folder tree is off. Switch on "Keep a readable folder tree" first.'


def refusal(template: str) -> str | None:
    """Why the tree cannot be kept now, or ``None``: a bucket store, or a layout the tree refuses."""
    if store_is_bucket():
        return BUCKET_REFUSAL
    try:
        TreeTemplate(template)
    except TemplateError as exc:
        return f'The folder layout is not usable: {exc}.'
    return None


def _iso(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z')


async def read_tree(session: AsyncSession, project: uuid.UUID) -> StorageTree:
    """``GET {L}/storage_tree``."""
    async with project_tx(session, project):
        values = await settings.read_values(session, project)
        why = refusal(values.storage_tree_template)
        rev = TreeTemplate(values.storage_tree_template).rev if why is None else -1
        n_links = await repo.links_count(session, project, rev)
        uploads = await repo.uploads_count(session, project)
        built = await repo.last_built(session, project, JOB_KIND)
    return StorageTree(
        enabled=values.storage_tree,
        template=values.storage_tree_template,
        n_links=n_links,
        n_pending=max(uploads - n_links, 0),
        last_built_at=_iso(built),
        refusal=why,
        sentence=SENTENCE,
    )


async def start_build(session: AsyncSession, project: uuid.UUID) -> JobRefWire:
    """``POST {L}/storage_tree/build``: start the build; while one runs, answer that job instead.
    409 ``invalid_request`` while the tree is off or refused."""
    async with project_tx(session, project):
        values = await settings.read_values(session, project)
    if not values.storage_tree:
        raise rejection(409, 'invalid_request', OFF)
    if (why := refusal(values.storage_tree_template)) is not None:
        raise rejection(409, 'invalid_request', why)
    try:
        started = await start_job(session, JOB_KIND, project, params={}, requested_by='api')
    except RequestRejectedError as exc:
        active = exc.detail.get('active_job_id') if isinstance(exc.detail, dict) else None
        busy = isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'
        if not busy or not active:
            raise
        return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(active), label=JOB_LABEL)
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)


@dataclass
class _State:
    phase: str = 'sweep'
    after_path: str = ''
    after_key: int = 0
    linked: int = 0
    unchanged: int = 0
    removed: int = 0
    failed: int = 0

    @classmethod
    def restore(cls, saved: Mapping[str, Any]) -> _State:
        state = cls()
        for name in ('after_path', 'phase'):
            setattr(state, name, str(saved.get(name, getattr(state, name))))
        for name in ('after_key', 'linked', 'unchanged', 'removed', 'failed'):
            setattr(state, name, int(saved.get(name, 0)))
        return state

    def cursor(self) -> dict[str, Any]:
        return {
            **self.tally(),
            'phase': self.phase,
            'after_path': self.after_path,
            'after_key': self.after_key,
        }

    def tally(self) -> dict[str, Any]:
        return {
            'linked': self.linked,
            'unchanged': self.unchanged,
            'removed': self.removed,
            'failed': self.failed,
        }


def _facts(row: repo.FactsRow) -> TreeFacts:
    return TreeFacts(
        photo_key=row.photo_key,
        name=row.source_identifier or to_wire(row.image_id),
        taken_local=row.taken_local,
        camera=row.camera,
        album=row.album,
    )


async def settle(
    session: AsyncSession, project: uuid.UUID, ordered: Sequence[tuple[int, str]]
) -> dict[int, str]:
    """Each photo's final path: the rendered one, or the first free ``(n)`` one. The paths other photos
    already hold are read in as many sets as the suffix depth needs, never one query per photo."""
    probed: set[str] = set()
    holders: dict[str, int] = {}
    for _ in range(ROUNDS):
        answer = assign(ordered, holders, frozenset(probed))
        if not answer.need:
            return dict(answer.paths)
        holders |= await repo.holders(session, project, sorted(answer.need))
        probed |= answer.need
    msg = f'the paths of {len(ordered)} photos did not settle in {ROUNDS} rounds'
    raise RuntimeError(msg)


@dataclass(frozen=True)
class _Tree:
    client: Any
    key: int
    slug: str


async def _sweep(ctx: JobContext, project: uuid.UUID, state: _State, rev: int, tree: _Tree) -> bool:
    """Remove the links of another layout. ``False`` when the job was paused or cancelled."""
    while state.phase == 'sweep':
        if ctx.cancelled() or ctx.paused():
            return False
        async with ctx.session() as session:
            stale = await repo.stale_paths(session, project, rev, state.after_path, PAGE)
        if not stale:
            state.phase = 'link'
            await ctx.checkpoint(state.cursor())
            break
        results = await tree.client.remove_links(tree.key, tree.slug, stale)
        gone = [p for p, r in zip(stale, results, strict=True) if not isinstance(r, PhotoPathError)]
        async with ctx.session() as session:
            await repo.forget(session, project, gone)
        state.removed += len(gone)
        state.failed += len(stale) - len(gone)
        state.after_path = stale[-1]
        await ctx.checkpoint(state.cursor())
    return True


async def _link_page(
    ctx: JobContext,
    project: uuid.UUID,
    state: _State,
    template: TreeTemplate,
    tree: _Tree,
    page: Sequence[repo.FactsRow],
) -> None:
    mine = [r for r in page if original_sha(r.storage_key, tree.key) is not None]
    async with ctx.session() as session:
        paths = await settle(
            session, project, [(r.photo_key, template.render(_facts(r))) for r in mine]
        )
    todo = [r for r in mine if r.link_path != paths[r.photo_key] or r.template_rev != template.rev]
    state.unchanged += len(mine) - len(todo)
    if not todo:
        return
    results = await tree.client.link_originals(
        tree.key, tree.slug, [(r.storage_key, paths[r.photo_key]) for r in todo]
    )
    made = [
        r for r, result in zip(todo, results, strict=True) if not isinstance(result, PhotoPathError)
    ]
    state.failed += len(todo) - len(made)
    state.linked += sum(1 for result in results if result is True)
    state.unchanged += sum(1 for result in results if result is False)
    earlier = sorted(
        {r.link_path for r in made if r.link_path and r.link_path != paths[r.photo_key]}
    )
    if earlier:
        await tree.client.remove_links(tree.key, tree.slug, earlier)
    async with ctx.session() as session:
        written = set(
            await repo.upsert(
                session, project, template.rev, [(r.photo_key, paths[r.photo_key]) for r in made]
            )
        )
    # a photo erased since the facts were read has no row for its erasure to find: take its link back
    orphans = sorted(paths[r.photo_key] for r in made if r.photo_key not in written)
    if orphans:
        await tree.client.remove_links(tree.key, tree.slug, orphans)
        state.linked -= len(orphans)


async def run_build_job(ctx: JobContext) -> JobResult | Paused:
    """``library_storage_tree``: sweep the links of another layout, then link every uploaded photo."""
    state = _State.restore(ctx.resume_from or {})
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            record = await get_by_id(session, project)
            values = await settings.read_values(session, project)
        if record is None:
            msg = f'project {project} is gone'
            raise LookupError(msg)
        if not values.storage_tree:
            raise RuntimeError(OFF)
        if (why := refusal(values.storage_tree_template)) is not None:
            raise RuntimeError(why)
        template = TreeTemplate(values.storage_tree_template)
        tree = _Tree(get_photo_path_client(), record.lock_key, record.slug)
        try:
            return await _build(ctx, project, state, template, tree)
        except PhotoPathRefusedError as exc:
            sentence = ONE_MOUNT_REFUSAL if exc.code == 'store_not_one_mount' else BUCKET_REFUSAL
            raise RuntimeError(sentence) from exc


async def _build(
    ctx: JobContext, project: uuid.UUID, state: _State, template: TreeTemplate, tree: _Tree
) -> JobResult | Paused:
    if not await _sweep(ctx, project, state, template.rev, tree):
        return Paused() if not ctx.cancelled() else JobResult({'cancelled': True, **state.tally()})
    want_album = '{album}' in template.text
    while True:
        if ctx.cancelled():
            return JobResult({'cancelled': True, **state.tally()})
        if ctx.paused():
            return Paused()
        async with ctx.session() as session:
            page = await repo.facts_page(session, project, state.after_key, PAGE, album=want_album)
        if not page:
            break
        await _link_page(ctx, project, state, template, tree, page)
        state.after_key = page[-1].photo_key
        await ctx.checkpoint(state.cursor())
        done = state.linked + state.unchanged + state.failed
        await ctx.progress(done, None, None, state.tally())
    return JobResult(state.tally(), with_errors=state.failed > 0)
