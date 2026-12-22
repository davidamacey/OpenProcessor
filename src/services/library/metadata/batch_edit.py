"""Edits of a selection of media: a dry run, up to :data:`INLINE_MAX` photos at once, more as a job.

The four edits (capture time, location, text, keywords) share one path. A request is an *edit name*
and a *body* (plain JSON, so a job can keep it); :func:`plan_of` turns them into the operation kind,
its params and the call that writes the claims through lane GF's act path
(:mod:`src.services.library.metadata.edits`, ``text``, ``keywords``). A dry run reads the served
values of a bounded sample and shows them before and after, writing nothing. Above
:data:`INLINE_MAX` photos the route starts the job ``library_metadata_edit``; the job opens the
operation once (its id is the job's checkpoint) and writes the claims in chunks through
``write_gallery_act``, so a killed run resumes on the same operation and appends nothing twice.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos import library_metadata as repo
from src.db.session import async_session_factory, project_tx
from src.domain.location_policy import position_within
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_metadata import MediaSelection, MetadataOpResponse, OpSample
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.metadata import edits, keywords, selection, text
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

INLINE_MAX = 200
"""Photos an edit writes inside the request; more go to the job."""
SAMPLE_MAX = 5
"""Photos a dry run shows."""
JOB_KIND = 'library_metadata_edit'


@dataclass(frozen=True)
class EditPlan:
    """One edit: its operation kind and params, how it writes ``keys`` (to a job's open operation
    when ``op_id`` is given) and what it would change for a sample."""

    kind: str
    params: Mapping[str, Any]
    write: Callable[[Sequence[int], uuid.UUID | None], Awaitable[edits.EditOutcome]]
    show: Callable[[Mapping[str, Any], list[str]], tuple[dict[str, Any], dict[str, Any]]]


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _time_change(body: Mapping[str, Any]) -> edits.TimeChange:
    try:
        taken = body.get('set_taken_local')
        return edits.TimeChange(
            shift_minutes=body.get('shift_minutes'),
            set_offset_minutes=body.get('set_offset_minutes'),
            set_taken_local=None if taken is None else dt.datetime.fromisoformat(taken),
        )
    except ValueError as exc:
        raise rejection(422, 'validation_failed', f'capture time: {exc}') from exc


def _time_show(
    change: edits.TimeChange,
) -> Callable[[Mapping[str, Any], list[str]], tuple[dict[str, Any], dict[str, Any]]]:
    def show(row: Mapping[str, Any], _paths: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        now = repo.EffectiveTime(row['taken_local'], row['taken_utc'])
        moved = edits.new_time(change, now)
        before = {'taken_local': _iso(row['taken_local'])}
        return before, {'taken_local': _iso(moved[0]) if moved else before['taken_local']}

    return show


def _location_show(
    lat: float, lon: float, policy: str
) -> Callable[[Mapping[str, Any], list[str]], tuple[dict[str, Any], dict[str, Any]]]:
    def show(row: Mapping[str, Any], _paths: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        # the old position may still be stored finer than the policy serves
        was = position_within(row['lat'], row['lon'], policy) or (None, None)
        return {'lat': was[0], 'lon': was[1]}, {'lat': lat, 'lon': lon}

    return show


def _paths_after(paths: list[str], add: Sequence[str], remove: Sequence[str]) -> list[str]:
    kept = [p for p in paths if p not in set(remove)]
    return sorted({*kept, *add})


async def plan_of(project: uuid.UUID, edit: str, body: Mapping[str, Any]) -> EditPlan:
    """The plan of ``edit`` with ``body``.

    Raises:
        RequestRejectedError: a malformed time (422), a location the project's policy forbids (409).
    """
    if edit == 'capture_time':
        change = _time_change(body)
        return EditPlan(
            'capture_edit',
            change.params(),
            lambda keys, op: edits.edit_capture_time(project, keys, change, op_id=op),
            _time_show(change),
        )
    if edit == 'location':
        lat, lon, alt = await edits.policy_position(
            body['lat'], body['lon'], body.get('altitude_m')
        )
        policy, _revision = await read_location_policy(fresh=True)
        return EditPlan(
            'location_edit',
            {'lat': lat, 'lon': lon},
            lambda keys, op: edits.edit_location(
                project, keys, lat=lat, lon=lon, altitude_m=alt, op_id=op
            ),
            _location_show(lat, lon, policy),
        )
    if edit == 'text':
        title, caption = body.get('title'), body.get('caption')

        def show_text(
            row: Mapping[str, Any], _p: list[str]
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            before = {'title': row['title'], 'caption': row['caption']}
            after = {
                'title': before['title'] if title is None else (title or None),
                'caption': before['caption'] if caption is None else (caption or None),
            }
            return before, after

        return EditPlan(
            'text_edit',
            {k: v for k, v in (('title', title), ('caption', caption)) if v is not None},
            lambda keys, op: text.edit_text(project, keys, title=title, caption=caption, op_id=op),
            show_text,
        )
    if edit == 'keywords':
        add, remove = list(body.get('add', [])), list(body.get('remove', []))

        async def write(keys: Sequence[int], op: uuid.UUID | None) -> edits.EditOutcome:
            tagged = await keywords.tag_photos(project, keys, add=add, remove=remove, op_id=op)
            return edits.EditOutcome(
                'written' if tagged.written else 'skipped',
                tagged.op_id,
                tagged.written,
                tagged.missing,
            )

        return EditPlan(
            'keyword_tag',
            {'add': add, 'remove': remove},
            write,
            lambda _row, paths: (
                {'keywords': ', '.join(paths)},
                {'keywords': ', '.join(_paths_after(paths, add, remove))},
            ),
        )
    msg = f'unknown metadata edit {edit!r}'
    raise ValueError(msg)


async def _samples(
    session: AsyncSession, project: uuid.UUID, plan: EditPlan, keys: Sequence[int]
) -> list[OpSample]:
    rows = await repo.sample_states(session, keys)
    paths = await repo.keyword_paths(session, project, keys)
    out = []
    for key in keys:
        if key in rows:
            before, after = plan.show(rows[key], paths.get(key, []))
            out.append(
                OpSample(media_id=to_wire(rows[key]['image_id']), before=before, after=after)
            )
    return out


async def run_media_edit(
    session: AsyncSession,
    project: uuid.UUID,
    edit: str,
    body: Mapping[str, Any],
    media: MediaSelection,
    *,
    dry_run: bool,
) -> MetadataOpResponse:
    """Dry-run, apply or queue ``edit`` for ``media``. ``session`` has no transaction open; a job
    start needs that."""
    plan = await plan_of(project, edit, body)
    target = selection.target_of(media)
    async with project_tx(session, project):
        if dry_run:
            total = await selection.count_media(session, project, target)
            keys, _missing = await selection.resolve_media(
                session, project, target, first_chunk=True
            )
            samples = await _samples(session, project, plan, keys[:SAMPLE_MAX])
            return MetadataOpResponse(
                dry_run=True, n_media=total.n, samples=samples, op_id=None, job_id=None
            )
        near = await selection.count_media(session, project, target, cap=INLINE_MAX)
        if near.capped:
            exact = await selection.count_media(session, project, target)
            watermark = await query.selection_watermark(session, project)
        else:
            keys, _missing = await selection.resolve_media(session, project, target)
    if near.capped:
        started = await start_job(
            session,
            JOB_KIND,
            project,
            params={
                'edit': edit,
                'body': dict(body),
                'selection': media.model_dump(mode='json'),
                'max_key': watermark,
            },
        )
        return MetadataOpResponse(
            dry_run=False, n_media=exact.n, samples=[], op_id=None, job_id=str(started.job.id)
        )
    if not keys:
        return MetadataOpResponse(dry_run=False, n_media=0, samples=[], op_id=None, job_id=None)
    outcome = await plan.write(keys, None)
    return MetadataOpResponse(
        dry_run=False, n_media=outcome.written, samples=[], op_id=outcome.op_id, job_id=None
    )


async def run_operation_job(
    ctx: JobContext,
    project: uuid.UUID,
    kind: str,
    params: Mapping[str, Any],
    write: Callable[[uuid.UUID], Awaitable[edits.EditOutcome]],
    photos: int,
) -> dict[str, Any]:
    """The body of a job that writes one operation: open it once (its id is the checkpoint, so a
    retry continues the same operation), then ``write`` to it."""
    op_id = (ctx.resume_from or {}).get('op_id')
    if op_id is None:
        async with async_session_factory()() as session, project_tx(session, project):
            opened = await human.open_operation(
                session,
                project,
                kind=kind,
                created_by=human.LIBRARY_WRITER,
                params=dict(params),
                job_id=ctx.job_id,
            )
        await ctx.checkpoint({'op_id': str(opened)})
        op = opened
    else:
        op = uuid.UUID(op_id)
    outcome = await write(op)
    return {
        'op_id': str(op),
        'photos': photos,
        'written': outcome.written,
        'missing': outcome.missing,
    }


async def run_edit_job(ctx: JobContext) -> dict[str, Any]:
    """``library_metadata_edit``: every photo of the stored selection, in chunks of one operation."""
    async with bound_job_project(ctx) as project:
        params = ctx.params
        plan = await plan_of(project, params['edit'], params['body'])
        target = selection.target_of(
            MediaSelection.model_validate(params['selection']), max_key=params['max_key']
        )
        async with async_session_factory()() as session, project_tx(session, project):
            keys, _missing = await selection.resolve_media(session, project, target)

        async def write(op_id: uuid.UUID) -> edits.EditOutcome:
            return await plan.write(keys, op_id)

        return await run_operation_job(ctx, project, plan.kind, plan.params, write, len(keys))
