"""The flow of ``POST /ingest/objects``: objects of an S3-compatible store become library photos.

The Rust front fetches each object into the landing folder (:meth:`PhotoPathClient.land`: bounded
in-flight bytes, classified per-object failures) and keeps it in the project's store
(:meth:`PhotoPathClient.keep`); the one ingest flow (:func:`ingest_landed`) then reads it by key.
The stored reference of the original is ``source_identifier`` (``s3://bucket/key#etag=...``); an
object whose exact reference is already stored is answered ``duplicate`` without a download. A
caller that holds the photo's own name (a direct upload: the key is the server's) passes it as the
object's identifier: it is then the stored ``source_identifier`` and the answered one, exactly as
the byte upload's client identifier is, and the content dedup of the ingest flow decides what is a
duplicate (two different photos may share a name, so the name alone never skips one).

A per-object failure is a value (a ``failed`` :class:`IngestResult` with its ``error_kind``), never
an exception; only a front that cannot answer at all raises
:class:`~src.core.exceptions.EngineUnavailableError` (503).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from src.clients import photo_path, photo_path_errors, photo_path_keys
from src.config.project_context import current_project_id, current_project_key
from src.core.exceptions import EngineUnavailableError
from src.db.repos.photos import known_source_identifiers
from src.db.session import async_session_factory, project_tx
from src.domain.content_ref import PhotoFile
from src.services.curation.bulk_ingest.object_store import ObjectRef
from src.services.curation.ingest_models import (
    ERROR_KIND_EMPTY,
    ERROR_KIND_TOO_LARGE,
    ERROR_KIND_UNSUPPORTED_TYPE,
    BatchIngestResult,
    IngestResult,
)
from src.services.curation.upload_ingest import ingest_landed
from src.services.library.video.uploads import (
    LandedVideo,
    is_video,
    register_landed_videos,
    with_results,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.ingest import CurationIngestService

#: The error kind a failed ``land`` item reports (``INTERFACE.md`` 3.1: the front's kinds).
_KIND_OF_LAND_ERROR = {
    'not_found': 'gone',
    'not_allowed': 'forbidden',
    'too_large': ERROR_KIND_TOO_LARGE,
    'failed': 'fetch_error',
}


@dataclass
class ObjectIngestOutcome:
    """What one ``/ingest/objects`` call did, in the order the answer lists it: the objects already
    stored (``duplicate``), the objects that never reached the ingest flow (``failed``) and the
    ingest flow's own batch."""

    duplicates: list[IngestResult] = field(default_factory=list)
    failed: list[IngestResult] = field(default_factory=list)
    batch: BatchIngestResult | None = None


@dataclass(frozen=True)
class _Item:
    """One object to ingest and the identifier its photo is stored and answered under."""

    ref: ObjectRef
    identifier: str
    named: bool  # the caller's own name, not the object reference


def _extension(key: str) -> str:
    return PurePosixPath(key).suffix.lower()


def _failure(item: _Item, error_kind: str, error: str) -> IngestResult:
    return IngestResult(
        status='failed',
        image_path=item.ref.to_uri(),
        error=error,
        error_kind=error_kind,
        source_identifier=item.identifier,
    )


async def _already_stored(uris: list[str]) -> dict[str, str]:
    """``{source_identifier: image_id}`` for the exact references already stored."""
    if not uris:
        return {}
    project_id = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        return await known_source_identifiers(session, project_id, uris)


def _refuse_unsupported(
    items: list[_Item], accepted: Sequence[str]
) -> tuple[list[IngestResult], list[_Item]]:
    """The objects whose extension is not accepted as failed results (never fetched), and the rest."""
    failed: list[IngestResult] = []
    fetchable: list[_Item] = []
    for item in items:
        extension = _extension(item.ref.key)
        if extension in accepted:
            fetchable.append(item)
        else:
            detail = f'{extension!r} is not an accepted extension ({", ".join(accepted)})'
            failed.append(_failure(item, ERROR_KIND_UNSUPPORTED_TYPE, detail))
    return failed, fetchable


def _split_landed(
    items: list[_Item], landed: list[photo_path.LandedObject | photo_path_errors.PhotoPathError]
) -> tuple[list[tuple[_Item, photo_path.LandedObject]], list[IngestResult]]:
    """The fetched objects, and a failed result for each that the front could not fetch or that is empty."""
    fetched: list[tuple[_Item, photo_path.LandedObject]] = []
    failed: list[IngestResult] = []
    for item, outcome in zip(items, landed, strict=True):
        if isinstance(outcome, photo_path_errors.PhotoPathError):
            kind = _KIND_OF_LAND_ERROR.get(outcome.kind, 'fetch_error')
            failed.append(_failure(item, kind, outcome.detail))
        elif outcome.content.size == 0:
            failed.append(_failure(item, ERROR_KIND_EMPTY, 'empty upload'))
        else:
            fetched.append((item, outcome))
    return fetched, failed


def _identifier_of(item: _Item, landed: photo_path.LandedObject) -> str:
    """The name a kept object's photo is stored under: the caller's own, else its object address."""
    if item.named:
        return item.identifier
    return ObjectRef(
        landed.bucket, landed.key, landed.etag, landed.version_id, landed.content.size
    ).to_uri()


def _kept_photos(
    fetched: list[tuple[_Item, photo_path.LandedObject]],
    kept: list[photo_path.KeptFile | photo_path_errors.PhotoPathError],
) -> tuple[list[PhotoFile], list[str], list[str | None], list[IngestResult]]:
    """The files to ingest with their stored paths and object addresses, and a failed result for
    each object the front could not keep."""
    files: list[PhotoFile] = []
    paths: list[str] = []
    identifiers: list[str | None] = []
    failed: list[IngestResult] = []
    for (item, landed), answer in zip(fetched, kept, strict=True):
        if isinstance(answer, photo_path_errors.PhotoPathError):
            failed.append(_failure(item, 'fetch_error', answer.detail))
            continue
        files.append(PhotoFile(answer.key, landed.content))
        paths.append(photo_path_keys.kept_location(answer.key))
        identifiers.append(_identifier_of(item, landed))
    return files, paths, identifiers, failed


def _split_videos(
    fetched: list[tuple[_Item, photo_path.LandedObject]],
    kept: list[photo_path.KeptFile | photo_path_errors.PhotoPathError],
) -> tuple[
    list[tuple[_Item, photo_path.LandedObject]],
    list[photo_path.KeptFile | photo_path_errors.PhotoPathError],
    list[tuple[_Item, LandedVideo]],
    list[IngestResult],
]:
    """The kept objects that are photos, with their answers, and the kept videos (registered as library
    items, never decoded); a video the front could not keep is a failed result."""
    photos: list[tuple[_Item, photo_path.LandedObject]] = []
    answers: list[photo_path.KeptFile | photo_path_errors.PhotoPathError] = []
    videos: list[tuple[_Item, LandedVideo]] = []
    failed: list[IngestResult] = []
    for (item, landed), answer in zip(fetched, kept, strict=True):
        if not is_video(_extension(item.ref.key)):
            photos.append((item, landed))
            answers.append(answer)
        elif isinstance(answer, photo_path_errors.PhotoPathError):
            failed.append(_failure(item, 'fetch_error', answer.detail))
        else:
            videos.append(
                (item, LandedVideo(answer.key, _identifier_of(item, landed), landed.content))
            )
    return photos, answers, videos, failed


async def _land_and_keep(
    items: list[_Item],
) -> tuple[list[tuple[_Item, photo_path.LandedObject]], list[IngestResult], list[Any]]:
    project_key = current_project_key()
    client = photo_path.get_photo_path_client()
    try:
        landed = await client.land(project_key, [item.ref for item in items])
        fetched, lost = _split_landed(items, landed)
        kept = (
            await client.keep(project_key, [o.landing_key for _, o in fetched]) if fetched else []
        )
    except photo_path_errors.PhotoPathUnavailableError as exc:
        raise EngineUnavailableError(str(exc)) from exc
    return fetched, lost, list(kept)


def _items(refs: list[ObjectRef], identifiers: Sequence[str | None] | None) -> list[_Item]:
    if identifiers is not None and len(identifiers) != len(refs):
        raise ValueError('identifiers must match the refs')
    names = identifiers if identifiers is not None else [None] * len(refs)
    return [
        _Item(ref, name or ref.to_uri(), named=bool(name))
        for ref, name in zip(refs, names, strict=True)
    ]


async def ingest_objects(
    service: CurationIngestService,
    refs: list[ObjectRef],
    *,
    accepted_extensions: Sequence[str],
    source: str,
    run_id: str | None,
    identifiers: Sequence[str | None] | None = None,
) -> ObjectIngestOutcome:
    """Land, keep and ingest ``refs`` (already checked against the allowed buckets).

    ``identifiers`` holds, per ref, the name the photo is stored and answered under (``None``: the
    object reference). A ref with a name is never skipped by the exact-reference lookup.

    Raises :class:`~src.core.exceptions.EngineUnavailableError` when the front cannot answer.
    """
    items = _items(refs, identifiers)
    lookup = [i for i in items if not i.named and i.ref.etag]
    stored = await _already_stored([i.identifier for i in lookup])
    known = [i for i in lookup if i.identifier in stored]
    outcome = ObjectIngestOutcome(
        duplicates=[
            IngestResult(
                status='duplicate',
                image_id=stored[i.identifier],
                image_path=i.identifier,
                source_identifier=i.identifier,
            )
            for i in known
        ]
    )
    todo = [i for i in items if i not in known]
    outcome.failed, fetchable = _refuse_unsupported(todo, accepted_extensions)
    if not fetchable:
        return outcome
    fetched, lost, kept = await _land_and_keep(fetchable)
    outcome.failed += lost
    fetched, kept, videos, lost = _split_videos(fetched, kept)
    outcome.failed += lost
    files, paths, names, lost = _kept_photos(fetched, kept)
    outcome.failed += lost
    if files:
        outcome.batch = await ingest_landed(
            service, files, image_paths=paths, source=source, identifiers=names, run_id=run_id
        )
    if videos:
        registered = await register_landed_videos([v for _item, v in videos], source=source)
        outcome.batch = with_results(outcome.batch, registered)
    return outcome
