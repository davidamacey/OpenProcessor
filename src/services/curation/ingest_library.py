"""What ingest stores for a library project besides objects: faces, their vectors and states, the
photo's sharpness and exposure, its whole-photo text, its search row and the ledger rows that say which photos went through
which analyser.

The engine stage reads the engine's face, text and quality answers into a :class:`LibraryAnswer` with the
parsers the public routes use (:func:`~src.services.engine_inference.face_result`,
:func:`~src.services.engine_inference.ocr_result`); :func:`store_library` writes it in the group's
transaction of :func:`~src.services.curation.ingest_index.commit_group`, after the photos, items
and vectors. A workspace project has no such step.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.config.project_context import current_project
from src.db.repos.analysers import (
    LedgerEntry,
    face_detector_analyser,
    face_grouping_analyser,
    photo_text_analyser,
    signals_analyser,
)
from src.db.repos.faces import face_keys_by_id, lock_faces
from src.db.repos.gallery_state import store_face_states
from src.db.repos.photo_colours import replace_colours
from src.db.repos.results import ResultWrite, upsert_results
from src.db.repos.search_copy import refresh as refresh_search_copy
from src.db.repos.text_search import put_photo_text
from src.db.repos.vectors import VectorRow, insert_vectors, replace_vectors
from src.domain import frame_engine_outputs as engine_out
from src.domain.embedding_spaces import Target
from src.domain.face_geometry import side_px, yaw_deg
from src.domain.quality_signals import QualityValues, photo_quality
from src.domain.staged_analysis import STAGE_OFF_REASON, STAGED_REASON
from src.domain.wire_ids import to_uuid, to_wire
from src.services.engine_inference import (
    FACE_CONFIDENCE,
    Engine,
    face_result,
    face_spec,
    ocr_result,
    ocr_spec,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients import frame_engine
    from src.db.repos.embedding_spaces import SpaceRow
    from src.domain.colours import ColourHit

#: The engine branches a library photo tolerates failing: the photo is still stored, the face
#: ledger row says ``failed``, no text rows are written and the ``photo_signals`` row holds NULL values.
LIBRARY_BRANCHES = frozenset({'faces', 'face_embed', 'ocr', 'signals'})

FaceStatus = Literal['done', 'failed', 'skipped', 'pending']


@dataclass(frozen=True)
class LibraryAnswer:
    """One photo's faces and text as the engine answered them (``None`` for a part that did not
    run), and what became of the faces branch."""

    faces: dict[str, Any] | None
    """``face_result`` with vectors: normalised boxes and landmarks, scores, quality, unit vectors;
    ``None`` unless ``faces_status`` is ``done``."""
    text: dict[str, Any] | None
    """``ocr_result`` unfiltered: the text lines in reading order; ``None`` when the branch failed."""
    faces_status: FaceStatus
    faces_reason: str | None = None
    """The engine's reason when ``faces_status`` is ``failed``."""
    signals: QualityValues | None = None
    """The photo's sharpness and exposure; ``None`` when the plan did not ask for the ``signals``
    branch or it failed."""
    text_reason: str | None = None
    """The engine's reason when the ``ocr`` branch was asked for and failed; ``None`` otherwise (``text``
    is then the lines, or ``None`` because no text branch was asked for)."""
    text_pending: bool = False
    """The text is left for the ``ocr`` scope of the reprocess (staged ingest): its ledger row is written ``pending``."""
    signals_off: bool = False
    """The project's processing choice runs no ``signals``: the photo's ledger row says ``skipped``/``stage_off``."""
    signals_failed: bool = False
    """The ``signals`` branch was asked for and failed: the photo still gets a ``photo_signals`` row, with
    every value NULL and ``colours_read`` false, so the photos without colours (``ix_photo_signals_no_colours``) count it."""


def is_library() -> bool:
    """Whether the bound project is a library."""
    return current_project().record.kind == 'library'


def library_answer(
    answer: frame_engine.EngineAnswer,
    width: int,
    height: int,
    *,
    faces_on: bool,
    text_on: bool = True,
    faces_pending: bool = False,
    text_pending: bool = False,
    signals_on: bool = True,
) -> LibraryAnswer:
    """Read the faces and text of an engine answer whose frame is ``width`` x ``height`` pixels.

    A failed branch is a status, not an exception: the photo keeps its objects and the ledger
    records the failure. With ``faces_on`` false no face branch was asked for, and with ``text_on``
    false no text branch was (the photo gets no text rows). ``faces_pending`` and ``text_pending`` say the part was
    left for the reprocess (staged ingest): the ledger records ``pending``, not ``skipped``.
    """
    eng = Engine(answer, width, height)
    faces: dict[str, Any] | None = None
    status: FaceStatus = 'pending' if faces_pending and not faces_on else 'skipped'
    reason: str | None = None
    if faces_on:
        reason = eng.branch_error('faces') or eng.branch_error('face_embed')
        status = 'failed' if reason else 'done'
        if not reason:
            faces = face_result(eng, embedded=True)
    text_reason = eng.branch_error('ocr') if text_on else None
    text = (
        None
        if not text_on or text_reason
        else ocr_result(eng, filter_by_score=False, min_det_score=0.0, min_rec_score=0.0)
    )
    return LibraryAnswer(
        faces,
        text,
        status,
        reason,
        _signals(eng),
        text_reason=text_reason or None,
        text_pending=text_pending and not text_on,
        signals_off=not signals_on,
        signals_failed=eng.branch_error('signals') is not None,
    )


def _signals(eng: Engine) -> QualityValues | None:
    """The values of the ``signals`` branch's ``quality_sums`` and ``colour_counts``, ``None`` when
    it did not run."""
    if eng.branch_error('signals') or engine_out.QUALITY_SUMS not in eng.outputs:
        return None
    counts = eng.outputs.get(engine_out.COLOUR_COUNTS)
    return photo_quality(
        eng.outputs[engine_out.QUALITY_SUMS].reshape(-1).tolist(),
        eng.width,
        eng.height,
        None if counts is None else counts.tolist(),
    )


def encoder_targets() -> tuple[Target, ...]:
    """The vector spaces an ingest of the bound project writes encoder vectors into: the item
    space, and a library's face space."""
    return (Target.ITEM, Target.FACE) if is_library() else (Target.ITEM,)


@dataclass(frozen=True)
class LibraryPhoto:
    """A photo stored by this group, with the engine's answer about its faces and text."""

    photo_key: int
    image_id: str
    width: int
    height: int
    answer: LibraryAnswer
    face_ids: Sequence[uuid.UUID] | None = None
    """The id of each face of the answer, in order, for a refreshed photo (the face rule matched some to old faces);
    ``None``: :func:`face_id_of` by place."""


@dataclass(frozen=True)
class LibraryAnalysers:
    face: int
    text: int
    grouping: int
    signals: int | None
    """``None`` when no photo of the group carries signals."""


@dataclass(frozen=True)
class LibraryRows:
    """Everything :func:`store_library` writes, as plain rows."""

    faces: list[dict[str, Any]]
    vectors: dict[uuid.UUID, list[float]]
    """Face id to its vector."""
    text: dict[int, list[dict[str, Any]]]
    """Photo key to its whole-photo lines; absent when the text branch did not run."""
    signals: list[dict[str, Any]]
    """One ``photo_signals`` row per photo whose answer carries the signals, or whose signals branch failed (NULLs)."""
    colours: dict[int, tuple[ColourHit, ...]]
    """Photo key to the colours it keeps, for every photo that has a signals row; empty when none counted."""
    ledger: list[LedgerEntry]


def face_id_of(image_id: str, index: int) -> uuid.UUID:
    """The id of the ``index``-th face of a photo: derived from the photo's id and the face's place
    in the engine's answer, so the same bytes and build give the same ids and a retry stores nothing
    new."""
    return uuid.uuid5(to_uuid(image_id), f'face:{index}')


def _face_rows(
    photo: LibraryPhoto, analyser: int
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    faces = photo.answer.faces
    if faces is None:
        return [], []
    rows = []
    for i, (box, marks, score, quality, sharp) in enumerate(
        zip(
            faces['face_boxes'],
            faces['face_landmarks'],
            faces['face_scores'],
            faces['face_quality'],
            faces['face_sharpness'],
            strict=True,
        )
    ):
        rows.append(
            {
                'face_id': face_id_of(photo.image_id, i)
                if photo.face_ids is None
                else photo.face_ids[i],
                'photo_key': photo.photo_key,
                'analyser_id': analyser,
                'bbox': box,
                'landmarks': marks,
                'det_score': score,
                'quality': quality,
                'sharpness': sharp,
                'yaw_deg': yaw_deg(marks, photo.width, photo.height),
                'eyes_open': None,
                'side_px': side_px(box, photo.width, photo.height),
                'person_item_key': None,
            }
        )
    return rows, [[float(v) for v in vec] for vec in faces['face_embeddings']]


def _text_rows(text: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    scale = [1 / width, 1 / height] * 4
    return [
        {
            'text': words,
            'box_norm': box,
            'polygon': [v * k for v, k in zip(quad, scale, strict=True)],
            'det_score': det,
            'rec_score': rec,
        }
        for words, box, quad, det, rec in zip(
            text['texts'],
            text['boxes_normalized'],
            text['boxes'],
            text['det_scores'],
            text['rec_scores'],
            strict=True,
        )
    ]


def _text_entry(photo: LibraryPhoto, analyser: int) -> LedgerEntry:
    """The ``text_reader`` row of a photo: what became of its whole-photo text in this ingest."""
    if photo.answer.text_pending:
        return LedgerEntry(photo.photo_key, 'text_reader', analyser, 'pending', STAGED_REASON)
    if photo.answer.text is not None:
        return LedgerEntry(photo.photo_key, 'text_reader', analyser, 'done')
    if photo.answer.text_reason:
        return LedgerEntry(
            photo.photo_key, 'text_reader', analyser, 'failed', photo.answer.text_reason
        )
    return LedgerEntry(photo.photo_key, 'text_reader', analyser, 'skipped', STAGE_OFF_REASON)


def library_rows(
    photos: Sequence[LibraryPhoto],
    analysers: LibraryAnalysers,
    *,
    faces_part: bool = True,
    text_part: bool = True,
) -> LibraryRows:
    """The rows of the new photos of a library group: one face row and vector per face, the
    whole-photo text lines, and three ledger entries per photo: ``face_detector`` (``done``,
    ``failed`` with the engine's reason, or ``skipped`` with faces off; no face is ``done``),
    ``face_grouping`` (``pending``, the work list of the people service; ``skipped`` with faces off, ``stage_off``), and ``text_reader`` (``done``
    when the text was read, no line included; ``failed`` with the engine's reason; ``skipped`` with
    text reading off, ``stage_off``): the state the ``text_read`` trigger of a rule waits for, and what tells "no
    text found" from "text not read" to the meanings' keep-out band.

    ``faces_part`` and ``text_part`` name the parts this write covers: the reprocess of one of them
    leaves the other's rows and ledger entries as they are."""
    faces: list[dict[str, Any]] = []
    vectors: dict[uuid.UUID, list[float]] = {}
    text: dict[int, list[dict[str, Any]]] = {}
    ledger: list[LedgerEntry] = []
    signals: list[dict[str, Any]] = []
    colours: dict[int, tuple[ColourHit, ...]] = {}
    for photo in photos:
        if faces_part:
            rows, vecs = _face_rows(photo, analysers.face)
            faces += rows
            vectors.update(zip((r['face_id'] for r in rows), vecs, strict=True))
        if text_part and photo.answer.text is not None:
            text[photo.photo_key] = _text_rows(photo.answer.text, photo.width, photo.height)
        values = photo.answer.signals
        if photo.answer.signals_off and analysers.signals is not None:
            ledger.append(
                LedgerEntry(
                    photo.photo_key, 'signals', analysers.signals, 'skipped', STAGE_OFF_REASON
                )
            )
        elif values is not None or photo.answer.signals_failed:
            if analysers.signals is None:
                raise ValueError('a photo carries signals but the group has no signals analyzer')
            signals.append(
                {
                    'photo_key': photo.photo_key,
                    'analyser_id': analysers.signals,
                    'sharpness': None if values is None else values.sharpness,
                    'exposure': None if values is None else values.exposure,
                    'colours_read': values is not None and values.colours is not None,
                }
            )
            colours[photo.photo_key] = () if values is None else values.colours or ()
        if faces_part:
            status = photo.answer.faces_status
            reason = photo.answer.faces_reason if status == 'failed' else None
            if status == 'skipped':
                reason = STAGE_OFF_REASON
            elif status == 'pending':
                reason = STAGED_REASON
            ledger.append(
                LedgerEntry(photo.photo_key, 'face_detector', analysers.face, status, reason)
            )
            # no face was asked for: the people service has nothing to place, so the row is closed here
            # and not left ``pending`` for ever (a library with faces off would never be idle)
            grouping = (
                LedgerEntry(
                    photo.photo_key,
                    'face_grouping',
                    analysers.grouping,
                    'skipped',
                    STAGE_OFF_REASON,
                )
                if status == 'skipped'
                else LedgerEntry(photo.photo_key, 'face_grouping', analysers.grouping, 'pending')
            )
            ledger.append(grouping)
        if text_part:
            ledger.append(_text_entry(photo, analysers.text))
    return LibraryRows(faces, vectors, text, signals, colours, ledger)


async def pending_face_work(
    session: AsyncSession, media_kinds: Mapping[int, str]
) -> list[LedgerEntry]:
    """The face ledger rows ``pending`` for photos new to the bound library (``photo_key`` to its ``media_kind``).

    A photo gets ``face_detector`` and ``face_grouping`` (INTERFACE section 7, through
    :func:`~src.services.curation.ingest_index.store_new_photos`), so the hidden set of a person rule
    finds each photo not yet checked for faces through ``ix_analysis_ledger_open`` and never reads the
    library for a row that is not there. A video gets only ``face_detector``: its ``face_grouping`` row
    is written when its analysis finishes (``analyse_ports.Ports.finish_video``), so the people work
    list never reads the backlog of unanalysed videos; its open detector row keeps it hidden meanwhile.
    :func:`store_library` then records the face branch's answer over the first row; a photo the engine
    gave no library answer keeps its rows ``pending``.
    """
    if not media_kinds:
        return []
    detector = await face_detector_analyser(session, face_spec(FACE_CONFIDENCE))
    grouping = await face_grouping_analyser(session)
    entries: list[LedgerEntry] = []
    for key in sorted(media_kinds):
        entries.append(LedgerEntry(key, 'face_detector', detector, 'pending'))
        if media_kinds[key] != 'video':
            entries.append(LedgerEntry(key, 'face_grouping', grouping, 'pending'))
    return entries


async def _store_face_vectors(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    face_space: SpaceRow,
    rows: LibraryRows,
    replacing: bool,
) -> None:
    keys = await face_keys_by_id(session, project, [to_wire(face_id) for face_id in rows.vectors])
    write_face_vectors = replace_vectors if replacing else insert_vectors
    await write_face_vectors(
        session,
        project,
        lock_key,
        face_space,
        [VectorRow(keys[to_wire(face_id)], vector) for face_id, vector in rows.vectors.items()],
    )
    face_keys = sorted(keys.values())
    await lock_faces(session, face_keys)
    await store_face_states(session, project, face_keys)


async def store_library(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    face_space: SpaceRow,
    photos: Sequence[LibraryPhoto],
    *,
    replacing: bool = False,
    faces_part: bool = True,
    text_part: bool = True,
) -> list[LedgerEntry]:
    """Write the faces (with their sharpness), face vectors and states, the photos' sharpness and
    exposure, whole-photo text and search rows of the group's new library photos, in the caller's transaction; the ledger entries for the caller to record.

    The faces of a new photo are new in this transaction, so nothing else holds them; their lock (rank 7, the last) is
    taken before their state is folded, as :func:`store_face_states` requires. With ``replacing`` (a group holding a
    refreshed photo) a face the rule matched to an old one keeps its row, state and claims through the upsert and its
    vector is replaced, not inserted; those faces, and the ones the rule deletes, were locked together in key order
    before the first write (:func:`~src.services.curation.ingest_refresh.forget_old_faces`), and the lock here only
    adds the new rows. With ``faces_part`` or ``text_part`` false the write leaves that part's rows and ledger
    entries alone (the ``faces`` and ``ocr`` scopes of the reprocess each write their own part).
    """
    if not photos:
        return []
    analysers = LibraryAnalysers(
        await face_detector_analyser(session, face_spec(FACE_CONFIDENCE)),
        await photo_text_analyser(session, ocr_spec()),
        await face_grouping_analyser(session),
        await signals_analyser(session)
        if any(p.answer.signals or p.answer.signals_failed or p.answer.signals_off for p in photos)
        else None,
    )
    rows = library_rows(photos, analysers, faces_part=faces_part, text_part=text_part)
    await upsert_results(
        session,
        project,
        [ResultWrite('faces', rows.faces), ResultWrite('photo_signals', rows.signals)],
    )
    await replace_colours(session, project, rows.colours)
    if faces_part:
        await _store_face_vectors(session, project, lock_key, face_space, rows, replacing)
    if rows.text:
        await put_photo_text(session, project, analysers.text, rows.text)
    await refresh_search_copy(session, [p.photo_key for p in photos])
    return rows.ledger
