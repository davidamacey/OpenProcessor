"""The names a file gave its faces become the library's people: the job ``library_face_regions``.

Lightroom, digiKam and Picasa write a person's name and the face's area into the photo (or its
sidecar) as a Metadata Working Group region list. The capture reader returns the named face regions of
a file (``CaptureMetadata.face_regions``, read through ExifTool's structured tags); this applies them,
when the library setting ``face_regions_import`` is on:

* each region is placed in the photo's displayed frame (:func:`~src.domain.face_regions.place_regions`),
  or refused and counted when its size cannot be checked against the photo (never a misplaced face);
* it is matched to the detected face it overlaps best (at least 0.3), else it becomes a face of its own
  (analyser ``face_region_import``, no landmarks and no score);
* the person is the live person with the name's key, else a new named person;
* the face is confirmed to the person by a claim of the ``import`` actor, so a grouping run never moves
  it and a person's own later decision (a rejection, a move, a rename) outranks it.

A face the library already confirmed (to anyone) is left alone. The job walks the photos above the
mark of its last run, a page at a time, and stops at the first photo the face detector has not
answered for (its regions are read once its faces exist). It starts after each library photo run
(:func:`start_after_run`) and by ``POST {L}/people/import_regions``, which reads every photo again.

**Idempotent.** A page's operation id is derived from the page's regions, so a second run over the same
files finds its operation written and writes nothing; one killed half way is finished by the next call
(``uq_claims_op_subject``). Face ids are derived from the photo and the region, so a retry inserts
nothing new. Each page is one transaction and one operation (kind ``face_confirm``), which the
library's undo withdraws.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.clients import photo_path, photo_path_errors
from src.core.logging import get_logger
from src.db.repos import face_regions as repo, library_report as report_repo
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.entities import create_entity
from src.db.repos.faces import face_keys_by_id
from src.db.repos.records import get_label_operation, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain import face_regions as domain
from src.domain.claim_kinds import ClaimKind
from src.domain.face_geometry import side_px
from src.domain.fold_entity import entity_name_key
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import JobRefWire
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library.settings import read_values
from src.services.periodic.runner import start_job_or_busy
from src.services.record import human
from src.services.record.apply import apply_gallery, gallery_scope
from src.services.rejections import rejection
from src.tasks.runtime.context import JobResult, Paused
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.claims import ClaimDraft
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND: Final = 'library_face_regions'
REQUESTER: Final = 'library-face-regions-chain'
OPERATION_KIND: Final = 'face_confirm'
"""The operation kind the page is recorded under: a yes on faces, undone by withdrawing its claims."""
PAGE: Final = 200
"""Photos per page: one call of the front, one transaction."""
NAMESPACE: Final = uuid.uuid5(uuid.NAMESPACE_URL, 'openprocessor:face_regions')
ANALYSER_NAME: Final = domain.ANALYSER_NAME
OFF_WORDS: Final = (
    'Reading names from photo files is off for this library. Turn on "Read face names from files" '
    'in the people settings first.'
)
READ_OUTAGE: Final = 'failed'
"""The front's item error for a read that failed for a reason of its own, not the file's."""


@dataclass
class Tally:
    """What the pages of a run did."""

    photos: int = 0
    """Photos walked (their regions looked at)."""
    with_regions: int = 0
    matched: int = 0
    new_faces: int = 0
    people_created: int = 0
    confirmed: int = 0
    kept: int = 0
    """Matched faces left as they were because the library already confirmed them."""
    refused: int = 0
    """Regions left out: the file's size does not match the photo (``REFUSED_SIZE_WORDS``)."""
    unreadable: int = 0
    """Photos whose file could not be read this time (the reader or the file): not marked done."""

    def add(self, other: Tally) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def wire(self) -> dict[str, Any]:
        """The tally as the job's result and progress: every count, and the served words of a refusal."""
        return {
            'photos': self.photos,
            'with_regions': self.with_regions,
            'matched': self.matched,
            'new_faces': self.new_faces,
            'people_created': self.people_created,
            'confirmed': self.confirmed,
            'kept': self.kept,
            'refused': self.refused,
            'unreadable': self.unreadable,
            'refused_words': domain.REFUSED_SIZE_WORDS if self.refused else None,
        }


@dataclass
class PagePlan:
    """What one page's regions ask for, before anything is written."""

    placed: dict[int, domain.Placement] = field(default_factory=dict)
    matches: list[tuple[repo.PhotoRow, repo.FaceRow, str]] = field(default_factory=list)
    """``(photo, face, name)`` of each region that took a detected face."""
    own: list[tuple[repo.PhotoRow, domain.RegionBox]] = field(default_factory=list)
    """Regions that are faces of their own."""
    kept: int = 0

    def names(self) -> dict[str, str]:
        """Name key to the name as the first region spelled it, for every region of the page."""
        out: dict[str, str] = {}
        for _p, _f, name in self.matches:
            out.setdefault(entity_name_key(name), name)
        for _p, box in self.own:
            out.setdefault(entity_name_key(box.name), box.name)
        return out


def _tidy(name: str) -> str:
    return ' '.join(name.split())


def face_id_of(image_id: uuid.UUID, box: domain.RegionBox) -> uuid.UUID:
    """The id of the face a region makes: from the photo, the person's name and the box, so the same
    file always gives the same face."""
    x1, y1, x2, y2 = box.bbox
    spec = f'face_region:{entity_name_key(box.name)}:{x1:.4f},{y1:.4f},{x2:.4f},{y2:.4f}'
    return uuid.uuid5(image_id, spec)


def plan_page(
    photos: Sequence[repo.PhotoRow],
    answers: Mapping[int, CaptureMetadata],
    faces: Mapping[int, Sequence[repo.FaceRow]],
) -> tuple[PagePlan, Tally]:
    """Place every region of the page's photos and match it to a face: pure."""
    plan, tally = PagePlan(), Tally()
    for photo in photos:
        answer = answers.get(photo.photo_key)
        if answer is None:
            tally.unreadable += 1
            continue
        tally.photos += 1
        if not answer.face_regions:
            continue
        placed = domain.place_regions(
            answer.face_regions, width=photo.width, height=photo.height, frame=photo.frame
        )
        tally.refused += placed.refused
        if not placed.boxes:
            continue
        tally.with_regions += 1
        plan.placed[photo.photo_key] = placed
        there = list(faces.get(photo.photo_key, ()))
        for found in domain.match_regions(placed.boxes, [f.bbox for f in there]):
            name = _tidy(found.region.name)
            if found.face_index is None:
                plan.own.append((photo, domain.RegionBox(name, found.region.bbox)))
                continue
            face = there[found.face_index]
            if face.person_state == 'confirmed':
                plan.kept += 1
            else:
                plan.matches.append((photo, face, name))
    tally.kept = plan.kept
    return plan, tally


def operation_id(project: uuid.UUID, plan: PagePlan) -> uuid.UUID:
    """The id of the operation of a page: the same regions of the same photos always give the same id."""
    rows = sorted(
        [p.photo_key, entity_name_key(n), list(f.bbox)] for p, f, n in plan.matches
    ) + sorted(
        [p.photo_key, entity_name_key(b.name), [round(v, 4) for v in b.bbox]] for p, b in plan.own
    )
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return uuid.uuid5(NAMESPACE, f'{project}:{digest}')


def _face_row(photo: repo.PhotoRow, box: domain.RegionBox, analyser: int) -> dict[str, Any]:
    bbox = [float(v) for v in box.bbox]
    return {
        'face_id': face_id_of(photo.image_id, box),
        'photo_key': photo.photo_key,
        'analyser_id': analyser,
        'bbox': bbox,
        'landmarks': None,
        'det_score': None,
        'quality': None,
        'sharpness': None,
        'yaw_deg': None,
        'eyes_open': None,
        'side_px': side_px(bbox, photo.width, photo.height),
        'person_item_key': None,
    }


@dataclass(frozen=True)
class _Prepared:
    people: dict[str, tuple[int, uuid.UUID]]
    made: frozenset[str]
    pairs: list[tuple[int, str]]
    """``(face key, name key)`` of every face to confirm."""
    photo_keys: list[int]


async def _prepare(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, plan: PagePlan
) -> _Prepared:
    names = plan.names()
    found = await repo.people_by_name(session, project, list(names))
    people = {nk: (p.entity_key, p.entity_id) for nk, p in found.items()}
    made: set[str] = set()
    for key in sorted(set(names) - set(found)):
        ref = await create_entity(session, project, 'person', op_id=str(op_id), slot=key)
        people[key] = (ref.entity_key, uuid.UUID(ref.entity_id))
        made.add(key)
    analyser = await get_or_create_analyser(
        session, kind='face_region_import', name=ANALYSER_NAME, version='1', params={}
    )
    rows = [_face_row(photo, box, analyser) for photo, box in plan.own]
    await repo.insert_faces(session, project, rows)
    keys = await face_keys_by_id(session, project, [to_wire(r['face_id']) for r in rows])
    pairs = [(face.face_key, entity_name_key(name)) for _p, face, name in plan.matches]
    pairs += [
        (keys[to_wire(row['face_id'])], entity_name_key(box.name))
        for row, (_p, box) in zip(rows, plan.own, strict=True)
    ]
    photos = sorted(
        {p.photo_key for p, _f, _n in plan.matches} | {p.photo_key for p, _b in plan.own}
    )
    return _Prepared(people, frozenset(made), pairs, photos)


def _drafts(
    prepared: _Prepared, names: Mapping[str, str], op_id: str, seen: human.GallerySeen
) -> list[ClaimDraft]:
    out: list[ClaimDraft] = []
    for key in sorted(prepared.made):
        out += domain.person_created(prepared.people[key][0], name=names[key], op_id=op_id)
    for face_key, name_key in sorted(set(prepared.pairs)):
        ref = seen.faces.get(face_key)
        if ref is None:
            continue
        person_key, person_id = prepared.people[name_key]
        out.append(
            domain.face_confirmed_by_file(
                ref, person_key=person_key, person_entity_id=person_id, op_id=op_id
            )
        )
    return out


async def write_page(project: uuid.UUID, plan: PagePlan, tally: Tally) -> bool:
    """Write the page's faces, people and claims as one operation in one transaction; ``False`` when
    the operation is already written (a second run over the same files)."""
    if not plan.matches and not plan.own:
        return False
    op_id = operation_id(project, plan)
    params = {'source': 'face_regions', 'n_faces': len(plan.matches) + len(plan.own)}
    async with async_session_factory()() as session, project_tx(session, project):
        existing = await get_label_operation(session, project, op_id)
        if existing is not None and existing.status == 'written':
            return False
        if existing is None:
            await human.open_operation(
                session,
                project,
                kind=OPERATION_KIND,
                created_by=human.LIBRARY_ONE_WRITER,
                params=params,
                op_id=op_id,
            )
        prepared = await _prepare(session, project, op_id, plan)
        subjects = human.GallerySubjects(
            photo_keys=tuple(prepared.photo_keys),
            entity_keys=tuple(sorted({k for k, _i in prepared.people.values()})),
            face_keys=tuple(sorted({k for k, _n in prepared.pairs})),
            people=True,
        )
        seen = await human.lock_gallery(session, project, subjects)
        drafts = _drafts(prepared, plan.names(), str(op_id), seen)
        if drafts:
            face_keys = {ref.face_id: key for key, ref in seen.faces.items()}
            await apply_gallery(
                session, project, claims=drafts, scope=gallery_scope(drafts, face_keys=face_keys)
            )
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={**params, 'count': len(drafts), 'finished_at': now_iso()},
        )
    tally.matched += len(plan.matches)
    tally.new_faces += len(plan.own)
    tally.people_created += len(prepared.made)
    tally.confirmed += sum(1 for d in drafts if d.kind is ClaimKind.FACE_CONFIRMED)
    return True


async def _read_files(
    rows: Sequence[repo.PhotoRow],
) -> tuple[dict[int, CaptureMetadata], set[int]]:
    """The capture of each photo's stored file, and the photos whose read failed for a reason of the
    reader (an outage: the front or ExifTool is down), which a later run reads again. A file that is
    gone or unreadable has no regions and is passed."""
    answers = await photo_path.get_photo_path_client().capture([r.storage_key for r in rows])
    out: dict[int, CaptureMetadata] = {}
    outage: set[int] = set()
    for row, answer in zip(rows, answers, strict=True):
        if isinstance(answer, photo_path_errors.PhotoPathError):
            if answer.kind == READ_OUTAGE:
                outage.add(row.photo_key)
        elif answer.parser is None:
            outage.add(row.photo_key)
        else:
            out[row.photo_key] = answer
    return out, outage


def _walkable(rows: Sequence[repo.PhotoRow]) -> tuple[list[repo.PhotoRow], bool]:
    """The photos of a page up to the first one the face detector has not answered for, and whether
    the page ended there. A photo it skipped or failed has no faces to match and is passed."""
    out: list[repo.PhotoRow] = []
    for row in rows:
        if row.ledger == 'pending':
            return out, True
        out.append(row)
    return out, False


async def import_page(
    project: uuid.UUID, after: int, limit: int = PAGE
) -> tuple[int, Tally, bool] | None:
    """One page above ``after``: ``(the last photo key walked, what it did, whether the walk cannot
    go on)``, or ``None`` past the last photo. The walk stops before the first photo the face
    detector has not answered for, or whose file the reader could not read (an outage)."""
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await repo.photos_page(session, project, after, limit)
    if not rows:
        return None
    walk, stuck = _walkable(rows)
    answers, outage = await _read_files([r for r in walk if r.ledger == 'done'])
    for i, row in enumerate(walk):
        if row.photo_key in outage:
            walk, stuck = walk[:i], True
            break
    done = [r for r in walk if r.ledger == 'done']
    async with async_session_factory()() as session, project_tx(session, project):
        faces = await repo.faces_of(session, project, [r.photo_key for r in done])
    plan, tally = plan_page(done, answers, faces)
    await write_page(project, plan, tally)
    tally.unreadable += len(outage)
    return (walk[-1].photo_key if walk else after), tally, stuck


async def mark_of_last_run(session: AsyncSession, project: uuid.UUID) -> int:
    """The photo key the last finished run stopped at (0 when none finished)."""
    stored = await report_repo.newest_result(session, project, KIND)
    return 0 if stored is None else int(stored.get('mark', 0))


async def require_on(session: AsyncSession, project: uuid.UUID) -> None:
    """409 ``validation_failed`` (the sentence says the setting is off) unless the library reads face names from files; an unreadable
    setting raises, so the import never runs on a guess."""
    async with project_tx(session, project):
        values = await read_values(session, project)
    if not values.face_regions_import:
        raise rejection(409, 'validation_failed', OFF_WORDS)


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the job after the photo run ``run_id`` of the bound project ended, when the library
    reads face names from files; ``True`` when a job was started. Refused with ``job_busy`` while one
    runs: it walks on from its mark, so nothing is lost."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        values = await read_values(session, project_id)
    if not values.face_regions_import:
        return False
    return await start_job_or_busy(
        project_id,
        KIND,
        f'{KIND}:run:{run_id}',
        requested_by=REQUESTER,
        parent_job_id=run_id,
    )


async def start_import(session: AsyncSession, project: uuid.UUID) -> JobRefWire:
    """``POST {L}/people/import_regions``: read every photo again. ``session`` has no transaction
    open. 409 ``validation_failed`` while the setting is off; 409 ``job_busy`` while a run is live."""
    await require_on(session, project)
    started = await start_job(session, KIND, project, params={'from_start': True})
    return JobRefWire(
        kind=KIND,
        kind_label='Read face names from files',
        id=str(started.job.id),
        label='Read face names from files',
    )


async def run_job(ctx: JobContext) -> JobResult | Paused:
    """``library_face_regions``: walk the photos above the stored mark (or from the start when the
    route asked) a page at a time; the result holds the next mark and the tally."""
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session, project_tx(session, project):
            values = await read_values(session, project)
            stored = await mark_of_last_run(session, project)
        if not values.face_regions_import:
            return JobResult({'mark': stored, 'skipped': 'off'})
        saved = ctx.resume_from or {}
        mark = int(saved.get('mark', 0 if ctx.params.get('from_start') else stored))
        total = Tally(**{k: int(saved.get(k, 0)) for k in Tally.__dataclass_fields__})
        while True:
            if ctx.cancelled():
                return JobResult({'cancelled': True, 'mark': mark, **total.wire()})
            if ctx.paused():
                return Paused()
            page = await import_page(project, mark)
            if page is None:
                break
            mark, tally, blocked = page
            total.add(tally)
            await ctx.checkpoint({'mark': mark, **total.wire()})
            await ctx.progress(total.photos, None, None, total.wire())
            if blocked:
                break
    return JobResult({'mark': mark, **total.wire()}, with_errors=total.unreadable > 0)
