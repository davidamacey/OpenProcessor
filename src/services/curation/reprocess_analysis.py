"""The ``faces``, ``ocr``, ``signals`` and ``focus`` reprocess scopes: read the faces, the whole-photo text, the colors
and sharpness or the focus map of stored photos that wait for it (the ``expressions`` scope judges faces already stored:
:mod:`src.services.curation.reprocess_expressions`).

A library on the ``tiny`` footprint ingests staged, so a photo's ``face_detector`` and ``text_reader`` ledger rows
start ``pending`` (:mod:`src.domain.staged_analysis`); a photo stored while the project's processing choice had a
stage off has the row ``skipped`` for ``stage_off``. A scope takes the photos of its chunk whose row is still
``pending`` or ``stage_off`` (a person asking for the stage after turning it on; read before the engine call and again under the photo lock, so a photo another run or an ingest already
analysed is left alone and counted ``already_done``), sends each to the frame engine by its stored key with only that
branch (the engine decodes; nothing decodes here), and writes the answer the way ingest does
(:func:`~src.services.curation.ingest_library.store_library`, its faces or its text part), with the same ledger
rows. The transaction awaits nothing but PostgreSQL: the engine calls come first.

A branch that fails is a ledger row ``failed`` with the engine's reason, as at ingest; a photo the engine cannot read
is ``failed`` too. An engine that is down or still loading models is not a fact about the photo: the pass raises
:class:`~src.core.exceptions.EngineUnavailableError` and every row stays ``pending``. A photo that already holds
faces of the machine (a refreshed photo whose faces a staged ingest kept) is ``skipped`` with ``faces_kept``: the face
rule of a refresh owns those faces. Faces a person drew or confirmed are never rewritten: the write adds the engine's
faces by id and the people's claims live in their own rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.config.project_context import current_project_id, current_project_key
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.analysers import (
    LedgerEntry,
    clear_stage_off,
    face_detector_analyser,
    focus_grid_analyser,
    photo_text_analyser,
    record_ledger,
    signals_analyser,
)
from src.db.repos.pending_analysis import waiting_among
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_refresh import faces_of_photos
from src.db.session import async_session_factory, project_tx
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire, model_sets
from src.domain.staged_analysis import (
    FACES_KEPT_REASON,
    LEDGER_KIND,
    AnalysisScope,
    is_analysis_scope,
)
from src.services.curation import stage_switches
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.ingest_gpu_decode import (
    EngineFailure,
    call_engine,
    engine_failure_kind,
    face_outage,
)
from src.services.curation.ingest_library import (
    LIBRARY_BRANCHES,
    LibraryPhoto,
    is_library,
    library_answer,
    store_focus,
    store_library,
)
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE
from src.services.curation.ingest_vectors import write_spaces
from src.services.curation.reprocess_expressions import analyse_chunk as analyse_expressions
from src.services.curation.reprocess_targets import ReprocessTargetsError
from src.services.engine_faces import FACE_CONFIDENCE, face_spec
from src.services.engine_inference import ocr_spec
from src.services.library.people.face_switch import library_values, off_sentence
from src.services.models import residency
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.reprocess_models import ReprocessScopeResult

logger = get_logger(__name__)

COUNT_CHUNK = 5_000
"""Photos per ledger read of a dry run's count."""
_READ_FAILED = 'read_failed'


def engine_plan(scope: AnalysisScope) -> wire.EnginePlan:
    """The engine plan of a scope: the face branches (a vector per face), the whole-photo text or the signals (the
    ``focus`` scope keeps only the grid of its answer), and nothing else. The ``expressions`` scope has no plan here:
    it names the stored faces of each photo (:func:`~src.services.curation.reprocess_expressions.expressions_plan`)."""
    if scope == 'faces':
        return wire.EnginePlan(branches=('faces', 'face_embed'), faces=face_spec(FACE_CONFIDENCE))
    if scope in ('signals', 'focus'):
        return wire.EnginePlan(branches=('signals',))
    if scope == 'expressions':
        msg = 'the expressions scope plans each photo by its stored faces'
        raise ValueError(msg)
    if scope == 'classify':
        msg = 'the classify scope plans each photo by its stored boxes'
        raise ValueError(msg)
    if scope == 'obb':
        msg = 'the obb scope runs the rotated-box model, not a store-filling plan'
        raise ValueError(msg)
    return wire.EnginePlan(branches=('ocr',), ocr=ocr_spec())


async def require_library_for(scopes: Sequence[str]) -> None:
    """Refuse the analysis scopes where they cannot run: they read the photos of a library, and ``faces`` and
    ``expressions`` only while face recognition is on for it (``pose``, ``obb`` and ``classify`` run in either kind).

    Raises:
        ReprocessTargetsError: a workspace project, or ``faces`` or ``expressions`` with face recognition off.
    """
    wanted = [s for s in scopes if is_analysis_scope(s) and s not in ('pose', 'obb', 'classify')]
    if not wanted:
        return
    if not is_library():
        raise ReprocessTargetsError(
            f'{", ".join(wanted)} are scopes of a library, not of a workspace'
        )
    if 'faces' in wanted or 'expressions' in wanted:
        sentence = off_sentence(await library_values(current_project_id()))
        if sentence is not None:
            raise ReprocessTargetsError(sentence)


#: The stages of the processing choice a reprocess scope runs; a scope not here runs no model a person turns off.
_SCOPE_STAGES: Final[Mapping[str, frozenset[str]]] = {
    'embed': frozenset({'embed_frame', 'embed_crops'}),
    'faces': frozenset({'faces'}),
    'expressions': frozenset({'expressions'}),
    'ocr': frozenset({'ocr'}),
    'pose': frozenset({'pose'}),
    'obb': frozenset({'obb'}),
    'classify': frozenset({'classify'}),
}


async def refuse_off_scopes(scopes: Sequence[str]) -> None:
    """Refuse the scopes whose stage a turned-off model takes away; checked when a run is planned and again when
    its job starts.

    Raises:
        RequestRejectedError: 409 ``model_disabled``, naming the model.
    """
    off = await residency.turned_off()
    if not off or not any(s in _SCOPE_STAGES for s in scopes):
        return
    encoder = await stage_switches.vector_encoder()
    for model in sorted(off):
        lost = model_sets.stages_off([model], encoder=encoder)
        if any(_SCOPE_STAGES.get(s, frozenset()) & lost for s in scopes):
            residency.refuse_off([model], off)


async def count_pending(scope: AnalysisScope, photos: Sequence[StoredPhoto]) -> int:
    """How many of ``photos`` wait for ``scope`` (what a dry run reports)."""
    project = current_project_id()
    kind = LEDGER_KIND[scope]
    waiting = 0
    for at in range(0, len(photos), COUNT_CHUNK):
        keys = [p.photo_key for p in photos[at : at + COUNT_CHUNK]]
        async with async_session_factory()() as session, project_tx(session, project):
            waiting += len(await waiting_among(session, project, kind, keys))
    return waiting


async def waiting_photos(scope: AnalysisScope, photos: Sequence[StoredPhoto]) -> list[StoredPhoto]:
    """The photos among ``photos`` whose ledger row of ``scope`` is ``pending`` or ``stage_off``."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await waiting_among(
            session, project, LEDGER_KIND[scope], [p.photo_key for p in photos]
        )
    return [p for p in photos if p.photo_key in keys]


async def _read(
    service: CurationIngestService, scope: AnalysisScope, photo: StoredPhoto
) -> LibraryPhoto | str:
    """The engine's answer for one photo as a :class:`LibraryPhoto`, or the reason it has none (a ``failed`` row).

    Raises:
        EngineUnavailableError: the engine is down, overloaded or still loading its models.
    """
    file = await photo_file_for_key(photo.storage_key)
    if file is None:
        return _READ_FAILED
    answer = await call_engine(
        service.frame_engine,
        file,
        engine_plan(scope),
        caller='reprocess_analysis',
        tolerate=LIBRARY_BRANCHES,
    )
    if isinstance(answer, EngineFailure):
        if engine_failure_kind(answer) == ERROR_KIND_ENGINE_UNAVAILABLE:
            raise EngineUnavailableError(answer.detail)
        return answer.reason
    if scope == 'faces' and (outage := await face_outage(answer)) is not None:
        raise EngineUnavailableError(outage.detail)
    width, height = (int(v) for v in answer.outputs[engine_out.SIZE])
    return LibraryPhoto(
        photo.photo_key,
        photo.image_id,
        width,
        height,
        library_answer(
            answer,
            width,
            height,
            faces_on=scope == 'faces',
            text_on=scope == 'ocr',
            signals_on=scope in ('signals', 'focus'),
        ),
    )


def _failed(scope: AnalysisScope, photo_key: int, analyser: int, reason: str) -> LedgerEntry:
    return LedgerEntry(photo_key, LEDGER_KIND[scope], analyser, 'failed', reason)


async def _analyser_of(session: AsyncSession, scope: AnalysisScope) -> int:
    """The registered analyser whose ledger rows ``scope`` writes."""
    if scope == 'faces':
        return await face_detector_analyser(session, face_spec(FACE_CONFIDENCE))
    if scope == 'ocr':
        return await photo_text_analyser(session, ocr_spec())
    if scope == 'focus':
        return await focus_grid_analyser(session)
    return await signals_analyser(session)


async def _write(
    scope: AnalysisScope,
    answers: dict[int, LibraryPhoto],
    unread: dict[int, str],
    res: ReprocessScopeResult,
) -> int:
    """One transaction: under the photos' locks, drop the photos that stopped waiting (counted ``already_done``) or
    were erased meanwhile (``not_found``), then store the answers and the ``failed`` rows. Returns how many photos
    it wrote a row for."""
    project = current_project_id()
    lock_key = current_project_key()
    asked = {*answers, *unread}
    async with async_session_factory()() as session, project_tx(session, project):
        held = set(await lock_photos(session, asked))
        waiting = await waiting_among(session, project, LEDGER_KIND[scope], sorted(held))
        res.add_count('already_done', len(held) - len(waiting))
        res.not_found += len(asked) - len(held)
        analyser = await _analyser_of(session, scope)
        ledger = [_failed(scope, k, analyser, why) for k, why in unread.items() if k in waiting]
        stored = [a for k, a in answers.items() if k in waiting]
        if scope == 'faces' and stored:
            stored, kept = await _without_machine_faces(session, project, stored)
            ledger += [
                LedgerEntry(k, LEDGER_KIND[scope], analyser, 'skipped', FACES_KEPT_REASON)
                for k in kept
            ]
            res.add_count('faces_kept', len(kept))
        if stored and scope == 'focus':
            ledger += await store_focus(session, project, stored, analyser)
        elif stored:
            spaces = await write_spaces(session, project, lock_key, library=True)
            assert spaces.face is not None
            ledger += await store_library(
                session,
                project,
                lock_key,
                spaces.face,
                stored,
                faces_part=scope == 'faces',
                text_part=scope == 'ocr',
            )
        if scope == 'signals':
            # the stage ran on these photos now: the right state is "no row", not a stage_off one
            await clear_stage_off(session, project, [p.photo_key for p in stored], 'signals')
        await record_ledger(session, project, ledger)
    return len(waiting)


async def _without_machine_faces(
    session: AsyncSession, project: uuid.UUID, photos: list[LibraryPhoto]
) -> tuple[list[LibraryPhoto], list[int]]:
    """``photos`` without the ones that already hold faces of the machine, and those photos' keys."""
    held = {
        f.photo_key
        for f in await faces_of_photos(session, project, [p.photo_key for p in photos])
        if f.analyser_kind == 'face_detector'
    }
    return [p for p in photos if p.photo_key not in held], sorted(held)


async def analyse_chunk(
    service: CurationIngestService,
    scope: AnalysisScope,
    photos: Sequence[StoredPhoto],
    res: ReprocessScopeResult,
) -> None:
    """Run ``scope`` over a chunk of stored photos, accumulating into ``res``; only the photos whose ledger row is
    ``pending`` are read.

    Raises:
        EngineUnavailableError: the engine cannot take photos now; no row was written for the chunk's photos.
    """
    if scope == 'expressions':
        await analyse_expressions(service, photos, res)
        return
    waiting = await waiting_photos(scope, photos)
    res.add_count('already_done', len(photos) - len(waiting))
    answers: dict[int, LibraryPhoto] = {}
    unread: dict[int, str] = {}
    for photo in waiting:
        try:
            found = await _read(service, scope, photo)
        except EngineUnavailableError:
            raise
        except (ValueError, UpstreamError) as exc:
            logger.warning(
                'reprocess_analysis_failed', scope=scope, image_id=photo.image_id, error=str(exc)
            )
            res.failed += 1
            unread[photo.photo_key] = 'engine_error'
            continue
        if isinstance(found, str):
            res.failed += 1
            unread[photo.photo_key] = found
        else:
            answers[photo.photo_key] = found
    if answers or unread:
        res.queued += await _write(scope, answers, unread, res)


__all__ = [
    'analyse_chunk',
    'count_pending',
    'engine_plan',
    'refuse_off_scopes',
    'require_library_for',
    'waiting_photos',
]
