"""The core ``/ingest`` routes on the library: from the request's options to an ingest recipe, and
from the ingest results back to what the core answer carries.

The photos' bytes never pass through Python: the Rust front lands them and calls ``uploaded``
(:mod:`src.routers.internal.ingest`). Here the options of that call are turned into the recipe the
``core`` project ingests with (:func:`recipe_of`), and the stored photos are read once after the
commit to give each its core counts, its client id and its near-duplicate candidates
(:func:`core_batch`). The front builds the wire answer from them.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from src.config.faces import faces_enabled
from src.core.exceptions import RequestRejectedError
from src.db.repos import core_ingest_reads as reads, photos as photos_repo
from src.db.repos.vector_search import knn_by_keys
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.domain.object_classes import DetectionCategory, category_of_name
from src.domain.wire_ids import public_image_id, to_uuid
from src.schemas.curation.internal_ingest import CoreBatch, CoreCandidate, CorePhoto
from src.schemas.curation.processing import StageOverride
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.ingest_library_settings import project_recipe
from src.services.curation.ingest_models import IngestResult, IngestSummary
from src.services.library.search import frame_space
from src.services.near_duplicates import profiles
from src.services.vector_index.search import apply_plain_settings


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.embedding_spaces import ResolvedSpace
    from src.schemas.curation.internal_ingest import CoreOptions, UploadedRequest
    from src.services.curation.ingest_models import BatchIngestResult
    from src.services.curation.ingest_recipe import IngestRecipe

#: Neighbours read per photo; a request lists at most this many candidates.
CANDIDATE_K = 10


def _refusal(code: str, detail: str) -> RequestRejectedError:
    return RequestRejectedError(status_code=422, detail={'code': code, 'detail': detail})


def override_of(options: CoreOptions) -> StageOverride:
    """What the request's switches say about this run: a switch that is off turns its stage off (the
    stages that need it go too, :func:`~src.domain.processing_choice.narrow`); one that is on asks for
    the stage, which the library's choice must have on (else 422 ``stage_not_in_choice``); one the
    form did not carry says nothing, so the library's own choice decides. ``detect_near_duplicates``
    is also off with ``defer_heavy_ops``."""
    return StageOverride(
        detect=options.enable_detection,
        embed_frame=options.enable_clip,
        faces=options.enable_faces,
        ocr=options.enable_ocr,
        near_duplicates=False if options.defer_heavy_ops else options.detect_near_duplicates,
    )


async def recipe_of(options: CoreOptions) -> IngestRecipe:
    """The recipe a core request ingests with: the core library's processing choice narrowed by the
    request's switches.

    A request with every ``enable_*`` switch off is valid: the photo is stored with no analysis.

    Raises:
        RequestRejectedError: 422 for ``skip_duplicates=false`` (the library stores one copy per
            content, so a repeat is answered as a duplicate; erase the photo first to send it again).
    """
    if not options.skip_duplicates:
        raise _refusal(
            'core_duplicates_not_reingested',
            'skip_duplicates=false is not supported: a photo is stored once per content; '
            'erase it first (DELETE /query/image/{image_id}) to send it again',
        )
    return await project_recipe(override_of(options))


def client_metadata_of(request: UploadedRequest) -> list[dict[str, Any] | None]:
    """What the client sent with each photo, as stored in ``photos.client_metadata``: the
    ``metadata`` object and the photo's ``image_path`` (read back by ``/query/image`` and the
    searches under that key); ``None`` for a photo that came with neither.

    Raises:
        RequestRejectedError: 400 for a ``metadata`` that is not a JSON object.
    """
    assert request.options is not None
    options = request.options
    base: dict[str, Any] = {}
    if options.metadata:
        try:
            parsed = json.loads(options.metadata)
        except json.JSONDecodeError as exc:
            raise RequestRejectedError(400, f'Invalid metadata JSON: {exc}') from exc
        if not isinstance(parsed, dict):
            raise RequestRejectedError(400, 'Metadata must be a JSON object')
        base = parsed
    paths = options.image_paths
    found: list[dict[str, Any] | None] = []
    for photo in request.photos:
        path = paths[photo.index] if photo.index < len(paths) else None
        meta = {**base, **({'image_path': path} if path else {})}
        found.append(meta or None)
    return found


def client_ids(request: UploadedRequest) -> list[str | None]:
    """The client's id of each photo (``None``: the photo is named by its content)."""
    assert request.options is not None
    return [(request.options.image_ids[p.index] or None) for p in request.photos]


ERROR_KIND_ID_TAKEN = 'image_id_taken'


async def refuse_taken_ids(request: UploadedRequest) -> dict[int, IngestResult]:
    """The photos whose client id already names other bytes in the library, by position: a client
    id names one photo, so a different photo may not take it."""
    ids = client_ids(request)
    wanted = sorted({cid for cid in ids if cid})
    if not wanted:
        return {}
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        held = await photos_repo.known_source_identifiers(session, project, wanted)
        by_content = await photos_repo.photos_by_sha256(
            session, project, [bytes.fromhex(p.sha256) for p in request.photos]
        )
    refused: dict[int, IngestResult] = {}
    for position, (photo, cid) in enumerate(zip(request.photos, ids, strict=True)):
        owner = held.get(cid) if cid else None
        same = by_content.get(bytes.fromhex(photo.sha256))
        if owner is not None and (same is None or same[1] != owner):
            refused[position] = IngestResult(
                status='failed',
                image_path=photo.identifier,
                imohash=photo.imohash,
                error=f'image_id {cid!r} already holds other bytes',
                error_kind=ERROR_KIND_ID_TAKEN,
                source_identifier=cid,
            )
    return refused


def _counts(classes: dict[str | None, int]) -> tuple[int, int, int]:
    total = sum(classes.values())
    vehicles = sum(
        n for name, n in classes.items() if category_of_name(name) is DetectionCategory.VEHICLE
    )
    people = sum(
        n for name, n in classes.items() if category_of_name(name) is DetectionCategory.PERSON
    )
    return total, vehicles, people


async def _candidates(
    session: AsyncSession,
    project: uuid.UUID,
    space: ResolvedSpace,
    keys: list[int],
) -> dict[int, list[tuple[int, float]]]:
    """Per new photo, the photos at or above the project's image dedup cut (closest first): one
    lateral nearest-neighbour statement per chunk of photos, served by the frame space's vchordrq index
    at the plain search's probes."""
    cut = (await profiles.active_profile(session, project)).body.image.dedup_cosine
    found: dict[int, list[tuple[int, float]]] = {}
    await apply_plain_settings(session, space.vector_table, CANDIDATE_K)
    neighbours = await knn_by_keys(
        session, project, table=space.vector_table, keys=keys, k=CANDIDATE_K, target=Target.FRAME
    )
    for n in neighbours:
        score = 1.0 - n.distance
        if score >= cut:
            found.setdefault(n.key, []).append((n.other_key, score))
    return found


def _photo(
    result: IngestResult,
    client_id: str | None,
    fallback: str,
    names: dict[str, reads.PhotoName],
    stats: _Stats,
) -> CorePhoto:
    stored = names.get(result.image_id)
    if result.status == 'failed':
        return CorePhoto(
            status='failed',
            image_id=client_id or fallback,
            error=result.error or 'Unknown error',
        )
    if result.status == 'duplicate':
        return CorePhoto(
            status='duplicate',
            image_id=client_id or result.image_id,
            imohash=result.imohash,
            existing_image_id=public_image_id(
                stored.source_identifier if stored else None, result.image_id
            ),
            existing_image_path=stored.image_path if stored else None,
        )
    key = stored.photo_key if stored else -1
    total, vehicles, people = _counts(stats.classes.get(key, {}))
    texts = stats.texts.get(key)
    return CorePhoto(
        status='success',
        image_id=client_id or result.image_id,
        imohash=result.imohash,
        num_detections=total,
        num_faces=stats.faces.get(key, 0),
        vehicles=vehicles,
        people=people,
        frame_vector=stats.frame_vectors,
        ocr_texts=(texts[0] if texts else 0) if stats.ocr_ran else None,
        ocr_text=texts[1] if texts else '',
        candidates=[
            CoreCandidate(image_id=public_image_id(n.source_identifier, n.image_id), cosine=score)
            for n, score in stats.near.get(key, [])
        ],
        errors=[f'{e.model}: {e.error}' for e in result.detector_errors],
    )


class _Stats:
    """What the stored photos of one request hold, read once."""

    def __init__(self, recipe: IngestRecipe) -> None:
        self.classes: dict[int, dict[str | None, int]] = {}
        self.faces: dict[int, int] = {}
        self.texts: dict[int, tuple[int, str]] = {}
        self.near: dict[int, list[tuple[reads.PhotoName, float]]] = {}
        self.frame_vectors = recipe.runs('embed_frame')
        self.ocr_ran = recipe.runs_text()


async def _read_stats(
    batch: BatchIngestResult, recipe: IngestRecipe
) -> tuple[dict[str, reads.PhotoName], _Stats]:
    """The stored photos of ``batch`` by content id, and what the new ones hold."""
    project = await bound_project_id()
    wants_near = recipe.stage('near_duplicates')
    space = await frame_space() if wants_near else None  # before the session opens
    stats = _Stats(recipe)
    stored_ids = [to_uuid(r.image_id) for r in batch.results if r.status != 'failed' and r.image_id]
    names: dict[str, reads.PhotoName] = {}
    async with async_session_factory()() as session, project_tx(session, project):
        if stored_ids:
            names = await reads.photo_names_by_image_id(session, project, stored_ids)
        new_keys = [
            names[r.image_id].photo_key
            for r in batch.results
            if r.status == 'success' and r.image_id in names
        ]
        if new_keys:
            stats.classes = await reads.item_class_counts(session, project, new_keys)
            stats.faces = await reads.face_counts(session, project, new_keys)
            stats.texts = await reads.whole_photo_text(session, project, new_keys)
        if space is not None and new_keys:
            near = await _candidates(session, project, space, new_keys)
            neighbours = await reads.photo_names_by_key(
                session, project, sorted({k for hits in near.values() for k, _ in hits})
            )
            stats.near = {
                key: [(neighbours[k], score) for k, score in hits if k in neighbours]
                for key, hits in near.items()
            }
    return names, stats


async def core_batch(
    request: UploadedRequest, batch: BatchIngestResult, recipe: IngestRecipe
) -> CoreBatch:
    """The core part of the answer for ``batch`` (one entry per photo of ``request``, in order)."""
    ids = client_ids(request)
    names, stats = await _read_stats(batch, recipe)
    photos = [
        _photo(result, ids[i], request.photos[i].identifier, names, stats)
        for i, result in enumerate(batch.results)
    ]
    return CoreBatch(faces_enabled=faces_enabled(), photos=photos)


async def core_totals(batch: BatchIngestResult) -> IngestSummary:
    """``batch``'s summary with the library counts of the photos it stored: the frame vectors,
    vehicles, people, faces and photos with text indexed, and the photos with near-duplicate
    candidates (the numbers the core ``/ingest/batch`` answer carries under ``indexed``), read under the
    core library's own choice."""
    names, stats = await _read_stats(batch, await project_recipe())
    totals = batch.summary.model_copy()
    for result in batch.results:
        stored = names.get(result.image_id)
        if result.status != 'success' or stored is None:
            continue
        key = stored.photo_key
        _, vehicles, people = _counts(stats.classes.get(key, {}))
        texts = stats.texts.get(key)
        totals.indexed_global += int(stats.frame_vectors)
        totals.indexed_vehicles += vehicles
        totals.indexed_people += people
        totals.indexed_faces += stats.faces.get(key, 0)
        totals.indexed_ocr += int(stats.ocr_ran and texts is not None and texts[0] > 0)
        totals.near_duplicates += int(bool(stats.near.get(key)))
    return totals
