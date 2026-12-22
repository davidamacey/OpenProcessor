"""``photo_state``: its one writer, and the one inserter of the month counts (delta kind 11).

Every function takes a session inside ``project_tx`` and never commits. :func:`store_photo_states`
folds each photo's capture row, file facts and live claims (:func:`src.domain.fold_photo.fold_photo`; the
file facts decide ``utility_by_metadata``, so a write of a photo's name, size, camera or software must be
followed by this writer; the library's camera clocks move the time the file said and its location policy bounds the
position, each read once per call), writes
the rows that differ and emits the kind-11 deltas of each change of month or visibility, so
``sum_timeline_now`` always equals a ``GROUP BY`` of this table. :func:`delete_photo_states` is the
erasure path: it removes the rows and emits the reversing deltas. Both are called from
``store_states`` (``src/db/repos/state.py``) for every photo insert, capture write and photo
deletion of a library project, and from ``apply_gallery`` for the photo claims of an act. This
module does not import ``state.py``: it inserts its own deltas, one statement per write.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Date, SmallInteger, bindparam, delete, select, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.gallery import PhotoState
from src.db.models.photos import Photo, PhotoCapture
from src.db.models.projects import Project
from src.db.repos import settings as settings_repo
from src.db.repos.analysers import LedgerEntry, geocoder_analyser, record_ledger
from src.db.repos.camera_clocks import clocks_of_library
from src.db.repos.claims import load_photo_claims
from src.db.repos.gallery_state import recount_persons_of_photos
from src.db.repos.library_advanced_state import store_photo_exclusions
from src.db.repos.photo_locks import lock_photos
from src.db.repos.search_copy import refresh as refresh_search_copy
from src.db.repos.upserts import any_of, upsert_returning
from src.domain import camera_clock, tallies
from src.domain.fold_gallery_state import PhotoCaptureView, PhotoFileFacts
from src.domain.fold_photo import fold_photo
from src.domain.location_policy import COARSE_DECIMALS


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

LIBRARY = 'library'

_INSERT_TIMELINE = text(
    """INSERT INTO sum_deltas (project_id, kind, bucket, vis, n)
SELECT :p, u.kind, u.bucket, u.vis, u.n FROM unnest(:kind, :bucket, :vis, :n) AS u(kind, bucket, vis, n)"""
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)),
    bindparam('kind', type_=ARRAY(SmallInteger())),
    bindparam('bucket', type_=ARRAY(Date())),
    bindparam('vis', type_=ARRAY(SmallInteger())),
    bindparam('n', type_=ARRAY(BigInteger())),
)
_KEY_COLUMNS = ('taken_local', 'trashed_at', 'hidden', 'archived', 'locked')
_RETURNING = {
    'k': 'new.photo_key',
    'inserted': 'old.photo_key IS NULL',
    'text': (
        'old.photo_key IS NULL OR old.title IS DISTINCT FROM new.title '
        'OR old.caption IS DISTINCT FROM new.caption'
    ),
    'moved': (
        '(new.lat IS NOT NULL OR old.lat IS NOT NULL) AND (old.photo_key IS NULL '
        'OR old.lat IS DISTINCT FROM new.lat OR old.lon IS DISTINCT FROM new.lon)'
    ),
    **{f'o_{c}': f'old.{c}' for c in _KEY_COLUMNS},
    **{f'n_{c}': f'new.{c}' for c in _KEY_COLUMNS},
}
# half a step of the coarse grid, and the width of a float: the most a rounding moves a coordinate
_HALF_STEP = 0.5 * 10**-COARSE_DECIMALS + 1e-9
_ONLY_ROUNDED = ' AND '.join(f'abs(new.{c} - old.{c}) < {_HALF_STEP!r}' for c in ('lat', 'lon'))


def _returning(policy: str) -> dict[str, str]:
    """:data:`_RETURNING` under ``policy``. Under ``store_coarse`` a position that was only rounded is no
    move: the places computed from the exact point stay (named again from the rounded one they could fall in a
    neighbouring region, and a rule that hides the first region would let the photo back)."""
    if policy != 'store_coarse':
        return _RETURNING
    moved = f'({_RETURNING["moved"]}) AND NOT COALESCE({_ONLY_ROUNDED}, false)'
    return {**_RETURNING, 'moved': moved}


_FOLDED = tuple(f.name for f in dataclasses.fields(PhotoCaptureView))


def _seen(row: Any, prefix: str) -> bool:
    """Whether a person sees the photo in their library: not locked, hidden or in the trash (archived stays)."""
    return not (
        getattr(row, f'{prefix}locked')
        or getattr(row, f'{prefix}hidden')
        or getattr(row, f'{prefix}trashed_at') is not None
    )


async def is_library(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the project is a library: one read of ``projects.kind``, which never changes."""
    kind = (
        await session.execute(select(Project.kind).where(Project.id == project))
    ).scalar_one_or_none()
    return kind == LIBRARY


def _key(row: Any, prefix: str) -> tallies.TimelineKey:
    return tallies.timeline_key(*(getattr(row, f'{prefix}{c}') for c in _KEY_COLUMNS))


def _timeline_params(project: uuid.UUID, deltas: Iterable[tallies.Delta]) -> dict[str, Any] | None:
    """The deltas summed per (month, visibility), zeros dropped, as the values of one ``INSERT ... unnest``
    (``None``: nothing to write)."""
    summed: Counter[tuple[int, tuple[tuple[str, Any], ...]]] = Counter()
    for d in deltas:
        summed[d.kind, d.key] += d.n
    rows = [(kind, dict(key), n) for (kind, key), n in sorted(summed.items()) if n]
    if not rows:
        return None
    return {
        'p': project,
        'kind': [kind for kind, _key, _n in rows],
        'bucket': [key['bucket'] for _kind, key, _n in rows],
        'vis': [key['vis'] for _kind, key, _n in rows],
        'n': [n for _kind, _key, n in rows],
    }


async def _insert_timeline(
    session: AsyncSession, project: uuid.UUID, deltas: Iterable[tallies.Delta]
) -> int:
    """Write the deltas; the rows written."""
    params = _timeline_params(project, deltas)
    if params is None:
        return 0
    await session.execute(_INSERT_TIMELINE, params)
    return len(params['n'])


def insert_timeline_sync(
    session: Session, project: uuid.UUID, deltas: Iterable[tallies.Delta]
) -> None:
    """The same deltas in a blocking session: the restore's carry of photo marks (``restore_visibility``)."""
    params = _timeline_params(project, deltas)
    if params is not None:
        session.execute(_INSERT_TIMELINE, params)


async def _inputs(
    session: AsyncSession, keys: Sequence[int]
) -> tuple[dict[int, PhotoCaptureView], dict[int, PhotoFileFacts], dict[int, str | None]]:
    """The capture view and the file facts of each photo, and the key of its camera body, in one read of ``photos`` by
    its primary key with ``photo_capture`` left-joined on its own (a photo with no capture row folds as an empty
    view)."""
    columns = [getattr(PhotoCapture, c) for c in _FOLDED]
    rows = await session.execute(
        select(
            Photo.photo_key,
            Photo.source_identifier,
            Photo.width,
            Photo.height,
            Photo.media_kind,
            PhotoCapture.camera_make,
            PhotoCapture.camera_model,
            PhotoCapture.software,
            PhotoCapture.camera_serial,
            *columns,
        )
        .select_from(Photo)
        .outerjoin(PhotoCapture, PhotoCapture.photo_key == Photo.photo_key)
        .where(any_of(Photo.photo_key, keys))
    )
    captures: dict[int, PhotoCaptureView] = {}
    files: dict[int, PhotoFileFacts] = {}
    bodies: dict[int, str | None] = {}
    for r in rows:
        bodies[r.photo_key] = camera_clock.camera_key_of(
            r.camera_serial, r.camera_make, r.camera_model
        )
        captures[r.photo_key] = PhotoCaptureView(*(getattr(r, c) for c in _FOLDED))
        files[r.photo_key] = PhotoFileFacts(
            r.source_identifier,
            r.width,
            r.height,
            r.camera_make,
            r.camera_model,
            r.software,
            r.media_kind,
        )
    return captures, files, bodies


def _clock_of(
    clocks: Mapping[str, Sequence[camera_clock.Segment]],
    body: str | None,
    capture: PhotoCaptureView | None,
) -> timedelta | None:
    """The offset of the photo's body for the time its file said, when a segment of the body holds it."""
    if body is None or capture is None:
        return None
    return camera_clock.offset_for(clocks.get(body, ()), capture.taken_local)


async def store_photo_states(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Refold the photos and write the rows that differ, with their kind-11 deltas; the rows
    changed.

    The photos are locked here (rank 5, ``FOR NO KEY UPDATE``, key order) before the capture rows and
    claims are read, so no caller can fold from a read another writer is about to overwrite: under
    READ COMMITTED the second upsert would write the values it folded from stale reads. A caller that
    holds them already (an act, attach, an insert of its own rows) re-locks them for free; a caller
    must hold no lock of a higher rank. Three reads (capture rows, claims, then the upsert's own
    ``RETURNING`` of the old and new month and visibility) and at most one delta insert; then the
    word-search copy of the photos inserted or whose title or caption changed
    (:mod:`src.db.repos.search_copy`) and, for the photos whose position was set, moved or removed,
    a ``pending`` ``geocoder`` ledger row each (the place job's work list). The photos' exclusion
    decisions (``photo_exclusions``) are folded from the same claims in the same transaction
    (:func:`src.db.repos.library_advanced_state.store_photo_exclusions`)."""
    keys = sorted(set(photo_keys))
    if not keys:
        return 0
    await lock_photos(session, keys)
    captures, files, bodies = await _inputs(session, keys)
    claims = await load_photo_claims(session, keys)
    clocks = await clocks_of_library(session, project)
    policy = await settings_repo.location_policy_for_write(session, project)
    now = datetime.now(UTC)
    rows = [
        {
            'photo_key': k,
            'project_id': project,
            **dataclasses.asdict(
                fold_photo(
                    captures.get(k),
                    claims[k],
                    files.get(k),
                    _clock_of(clocks, bodies.get(k), captures.get(k)),
                    location_policy=policy,
                )
            ),
            'updated_at': now,
        }
        for k in keys
    ]
    written = await upsert_returning(
        session,
        PhotoState,
        rows,
        key=('photo_key',),
        returning=_returning(policy),
        no_compare=('updated_at',),
    )
    await _insert_timeline(
        session,
        project,
        (
            d
            for r in written
            for d in tallies.timeline_deltas(None if r.inserted else _key(r, 'o_'), _key(r, 'n_'))
        ),
    )
    await store_photo_exclusions(session, project, claims)
    texts = [r.k for r in written if r.text]
    if texts:
        await refresh_search_copy(session, texts)
    await recount_persons_of_photos(
        session,
        [r.k for r in written if not r.inserted and _seen(r, 'o_') != _seen(r, 'n_')],
    )
    moved = [r.k for r in written if r.moved]
    if moved:
        await _open_place_work(session, project, moved)
    return len(written)


async def _open_place_work(
    session: AsyncSession, project: uuid.UUID, photo_keys: list[int]
) -> None:
    """A ``pending`` ``geocoder`` ledger row for each photo whose effective position was set, moved
    or removed, in the writer's own transaction: the place job reads these open rows
    (``ix_analysis_ledger_open``) and recomputes the photos' places."""
    analyser = await geocoder_analyser(session)
    await record_ledger(
        session, project, [LedgerEntry(k, 'geocoder', analyser, 'pending') for k in photo_keys]
    )


async def delete_photo_states(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Delete the photos' rows and emit the deltas that reverse their counts; the rows deleted. The
    caller holds the photos ``FOR UPDATE`` (rank 5) and deletes them after."""
    keys = sorted(set(photo_keys))
    if not keys:
        return 0
    statement: Any = (
        delete(PhotoState)
        .where(any_of(PhotoState.photo_key, keys))
        .returning(*(getattr(PhotoState, c).label(f'o_{c}') for c in _KEY_COLUMNS))
    )
    gone = list(await session.execute(statement))
    await _insert_timeline(
        session, project, (d for r in gone for d in tallies.timeline_deltas(_key(r, 'o_'), None))
    )
    return len(gone)


async def photo_revisions(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, int]:
    """``photo_state.revision`` of each photo that has a row (the primary key): what an act's
    ``expected_revision`` is compared with, read under the photo lock."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(PhotoState.photo_key, PhotoState.revision).where(
            PhotoState.project_id == project, any_of(PhotoState.photo_key, wanted)
        )
    )
    return {r.photo_key: r.revision for r in rows}
