"""The ``expressions`` reprocess scope: judge the blink and the smile of the faces a photo already has.

Photos stored before the stage existed (or while it was off) have faces with no scores and no ``photo_face_traits`` row.
This scope reads each waiting photo's stored faces, sends the photo to the frame engine by its stored key with only the
``expressions`` branch and the faces as ``expressions.given`` (their pixel boxes and the five points the detector found),
and writes the two scores onto the faces that are there (:func:`~src.db.repos.face_scores.put_scores`). The detector is not
run again, so no face is made, moved or lost and every key, person and claim stays. A face a person drew has no detector
points and is not judged: its scores stay empty and it is no part of the counts.

A photo waits when its ``face_detector`` ledger row is ``done`` and its ``face_expressions`` row is absent, ``pending``
or ``skipped`` for ``stage_off`` (:func:`~src.db.repos.pending_analysis.waiting_among`, read before the engine call and
again under the photo's lock). A photo with no machine face needs no engine call: it gets its row of zeros, so "no face"
and "not judged" differ. The transaction awaits nothing but PostgreSQL: the engine calls come first. A photo whose faces
changed between the read and the write is left waiting and counted ``faces_changed``. With faces switched off meanwhile
(the deployment's or the library's) a chunk judges nothing and counts its photos ``faces_off``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.config.project_context import current_project_id
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, face_expressions_analyser, record_ledger
from src.db.repos.face_scores import StoredFace, put_scores, stored_faces
from src.db.repos.pending_analysis import waiting_among
from src.db.repos.photo_locks import lock_photos
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.face_expressions import FaceTrait, photo_counts
from src.domain.face_geometry import side_px
from src.domain.frame_engine_faces import MAX_GIVEN_FACES, GivenFace
from src.domain.staged_analysis import LEDGER_KIND
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.ingest_gpu_decode import EngineFailure, call_engine, engine_failure_kind
from src.services.curation.ingest_library import LIBRARY_BRANCHES
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE
from src.services.engine_faces import expression_spec
from src.services.library.people.face_switch import faces_on, library_values
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.reprocess_models import ReprocessScopeResult

logger = get_logger(__name__)

KIND = LEDGER_KIND['expressions']
_READ_FAILED = 'read_failed'
Scores = tuple[float | None, float | None]


@dataclass(frozen=True)
class PhotoRead:
    """What the engine said of one photo's faces: the scores of each judged face by its key."""

    faces: tuple[StoredFace, ...]
    scores: dict[int, Scores]


def _machine(faces: Sequence[StoredFace]) -> list[StoredFace]:
    """The faces the detector found, the ones that can be judged, at most what one plan carries."""
    return [f for f in faces if f.landmarks is not None][:MAX_GIVEN_FACES]


def _given(face: StoredFace) -> GivenFace | None:
    """The face as the plan names it: pixel box and five points of the displayed frame; ``None`` for a box with no area."""
    w, h = face.width, face.height
    x1, y1, x2, y2 = (v * k for v, k in zip(face.bbox, (w, h, w, h), strict=True))
    if face.landmarks is None or x2 <= x1 or y2 <= y1:
        return None
    return GivenFace(
        (x1, y1, x2, y2), tuple(v * k for v, k in zip(face.landmarks, (w, h) * 5, strict=True))
    )


def expressions_plan(faces: Sequence[GivenFace]) -> wire.EnginePlan:
    """The plan of a backfill: the ``expressions`` branch alone, on the stored ``faces`` (no ``faces`` branch)."""
    spec = expression_spec()
    return wire.EnginePlan(
        branches=('expressions',),
        expressions=wire.ExpressionSpec(
            landmarker=spec.landmarker,
            blendshapes=spec.blendshapes,
            batch=spec.batch,
            min_side_px=spec.min_side_px,
            given=tuple(faces),
        ),
    )


def _scores_of(outputs: Mapping[str, object], keys: Sequence[int]) -> dict[int, Scores]:
    """The scores of the faces ``keys`` (in the order the plan named them) from the engine's two tensors."""
    marks = np.asarray(outputs[engine_out.FACE_EXPRESSIONS], np.float32).reshape(-1, 2)
    expressed = np.asarray(outputs[engine_out.FACE_EXPRESSED], np.bool_).reshape(-1)
    if len(marks) != len(keys) or len(expressed) != len(keys):
        raise UpstreamError('frame_engine', 'expressions_failed')
    return {
        key: (float(row[0]), float(row[1])) if on and np.isfinite(row).all() else (None, None)
        for key, row, on in zip(keys, marks, expressed, strict=True)
    }


async def _read(
    service: CurationIngestService, photo: StoredPhoto, faces: Sequence[StoredFace]
) -> PhotoRead | str:
    """The scores of one photo's stored faces, or the reason it has none (a ``failed`` row).

    Raises:
        EngineUnavailableError: the engine is down, overloaded or still loading its models.
    """
    judged = [(f, g) for f in _machine(faces) if (g := _given(f)) is not None]
    if not judged:
        return PhotoRead(tuple(faces), {})
    file = await photo_file_for_key(photo.storage_key)
    if file is None:
        return _READ_FAILED
    answer = await call_engine(
        service.frame_engine,
        file,
        expressions_plan([g for _, g in judged]),
        caller='reprocess_expressions',
        tolerate=LIBRARY_BRANCHES,
    )
    if isinstance(answer, EngineFailure):
        if engine_failure_kind(answer) == ERROR_KIND_ENGINE_UNAVAILABLE:
            raise EngineUnavailableError(answer.detail)
        return answer.reason
    state = answer.branches.get('expressions', ('error', 'missing'))
    if state[0] != 'ok':
        return state[1] or state[0]
    return PhotoRead(tuple(faces), _scores_of(answer.outputs, [f.face_key for f, _ in judged]))


def _trait_row(read: PhotoRead, photo_key: int, analyser: int) -> dict[str, int]:
    """The ``photo_face_traits`` row from the photo's machine faces and the scores just read."""
    traits = [
        FaceTrait(side_px(f.bbox, f.width, f.height), *read.scores.get(f.face_key, (None, None)))
        for f in read.faces
        if f.landmarks is not None
    ]
    counts = photo_counts(traits)
    return {
        'photo_key': photo_key,
        'analyser_id': analyser,
        'judged_faces': counts.judged,
        'closed_faces': counts.closed,
        'smiling_faces': counts.smiling,
    }


async def _faces_unchanged(
    session: AsyncSession, project: uuid.UUID, reads: dict[int, PhotoRead]
) -> set[int]:
    """The photos of ``reads`` whose stored faces are still the ones that were read (the keys, in order)."""
    now = await stored_faces(session, project, list(reads))
    by_photo: dict[int, list[int]] = {}
    for face in now:
        by_photo.setdefault(face.photo_key, []).append(face.face_key)
    return {k for k, r in reads.items() if by_photo.get(k, []) == [f.face_key for f in r.faces]}


async def _write(
    reads: dict[int, PhotoRead], unread: dict[int, str], res: ReprocessScopeResult
) -> int:
    """One transaction: under the photos' locks, drop the photos that stopped waiting (``already_done``), were erased
    (``not_found``) or whose faces changed (``faces_changed``), then write the scores, the counts and the ledger rows.
    Returns how many photos it wrote a row for."""
    project = current_project_id()
    asked = {*reads, *unread}
    async with async_session_factory()() as session, project_tx(session, project):
        held = set(await lock_photos(session, asked))
        waiting = await waiting_among(session, project, KIND, sorted(held))
        res.add_count('already_done', len(held) - len(waiting))
        res.not_found += len(asked) - len(held)
        analyser = await face_expressions_analyser(session, expression_spec())
        ledger = [
            LedgerEntry(k, KIND, analyser, 'failed', why)
            for k, why in unread.items()
            if k in waiting
        ]
        live = {k: r for k, r in reads.items() if k in waiting}
        steady = await _faces_unchanged(session, project, live)
        res.add_count('faces_changed', len(live) - len(steady))
        scores = [
            (key, *s)
            for k in sorted(steady)
            for f in live[k].faces
            for key, s in [(f.face_key, live[k].scores.get(f.face_key, (None, None)))]
            if f.landmarks is not None
        ]
        await put_scores(session, project, scores)
        await upsert_results(
            session,
            project,
            [
                ResultWrite(
                    'photo_face_traits', [_trait_row(live[k], k, analyser) for k in sorted(steady)]
                )
            ],
        )
        ledger += [LedgerEntry(k, KIND, analyser, 'done') for k in sorted(steady)]
        await record_ledger(session, project, ledger)
        return len(steady) + len([e for e in ledger if e.state == 'failed'])


async def analyse_chunk(
    service: CurationIngestService, photos: Sequence[StoredPhoto], res: ReprocessScopeResult
) -> None:
    """Judge the faces of a chunk of stored photos, accumulating into ``res``; only the photos that wait are read.

    Raises:
        EngineUnavailableError: the engine cannot take photos now; no row was written for the chunk's photos.
    """
    project = current_project_id()
    if not faces_on(await library_values(project)):
        # faces were switched off after the run was planned: nothing is judged, written or kept for them
        res.add_count('faces_off', len(photos))
        return
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await waiting_among(session, project, KIND, [p.photo_key for p in photos])
        faces = await stored_faces(session, project, sorted(keys))
    res.add_count('already_done', len(photos) - len(keys))
    by_photo: dict[int, list[StoredFace]] = {}
    for face in faces:
        by_photo.setdefault(face.photo_key, []).append(face)
    reads: dict[int, PhotoRead] = {}
    unread: dict[int, str] = {}
    for photo in (p for p in photos if p.photo_key in keys):
        try:
            found = await _read(service, photo, by_photo.get(photo.photo_key, []))
        except EngineUnavailableError:
            raise
        except (ValueError, UpstreamError) as exc:
            logger.warning('reprocess_expressions_failed', image_id=photo.image_id, error=str(exc))
            res.failed += 1
            unread[photo.photo_key] = 'engine_error'
            continue
        if isinstance(found, str):
            res.failed += 1
            unread[photo.photo_key] = found
        else:
            reads[photo.photo_key] = found
    if reads or unread:
        res.queued += await _write(reads, unread, res)


__all__ = ['analyse_chunk', 'expressions_plan']
