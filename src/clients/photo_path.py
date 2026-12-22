"""The client of the Rust front's internal photo calls.

A photo is a file under a mounted folder, named by a key (the grammar is in
:mod:`src.clients.photo_path_keys`); :class:`PhotoPathClient` asks the front for hashes, capture
metadata, the durable copy of an upload and the object-store fetch. Python never writes or deletes a file in the store: the front does.

Every key sent to the front goes through :func:`rust_key` and every key received through
:func:`python_key`. An item that fails is a :class:`PhotoPathError` value in the answer list; a call
the front cannot take at all raises :class:`PhotoPathUnavailableError`.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.clients.photo_path_answers import (
    Fingerprint,
    RawPreview,
    capture_from_document,
    content_of,
    error_of,
    fingerprint_of,
    raw_preview_of,
    tracks_from_document,
    tracks_read_timeout,
)
from src.clients.photo_path_errors import (
    PhotoPathCallError,
    PhotoPathError,
    PhotoPathRefusedError,
    PhotoPathUnavailableError,
)
from src.config.curation_accessors import base_curation_config
from src.config.env import EnvError
from src.config.storage import require_storage_url
from src.domain.derived_keys import check_image_id
from src.domain.storage_keys import python_key, rust_key
from src.schemas.curation.phone import AdoptAnswer, AdoptRequest


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.content_ref import ContentRef
    from src.domain.gps_track import FileTracks

PHOTO_PATH_URL_VAR = 'OP_PHOTO_PATH_URL'
API_PREFIX = '/internal/photo-path/v1'
#: The front refuses a call of more items (422); longer lists are sent in several calls.
MAX_ITEMS = 512
CONNECT_TIMEOUT_SECONDS = 5.0
#: The wait for a free connection of the pool (``MAX_CONNECTIONS``). httpx sets it to the single
#: value of ``Timeout(120)`` as well, so a full pool would hold a request for the whole read timeout.
POOL_TIMEOUT_SECONDS = 5.0
#: Hashing or reading 512 photos; a fetch of objects (``land``) gets its own, longer bound.
READ_TIMEOUT_SECONDS = 120.0
LAND_READ_TIMEOUT_SECONDS = 600.0
#: A RAW is hashed and read twice by ExifTool, so ``raw_preview`` takes fewer keys per call than
#: ``MAX_ITEMS`` and waits as long as a fetch of objects.
RAW_PREVIEW_BATCH = 64
#: Links made or removed per call of ``link_originals`` (the front takes up to ``MAX_ITEMS``).
LINK_BATCH = 500
#: Retries after the first try, for a refused connection or a 503 (the front is starting or full).
RETRIES = 3
MAX_CONNECTIONS = 16
RETRY_WAIT = wait_exponential_jitter(multiplier=0.2, max=2.0)


class ObjectLike(Protocol):
    """The fields of one object version that ``land`` sends (``ObjectRef`` of the bulk ingest)."""

    @property
    def bucket(self) -> str: ...
    @property
    def key(self) -> str: ...
    @property
    def etag(self) -> str: ...
    @property
    def version_id(self) -> str | None: ...
    @property
    def size(self) -> int | None: ...


@dataclass(frozen=True)
class KeptFile:
    """One file kept in the durable store; ``key`` is in the Python form ``store/projects/...``."""

    key: str
    size: int
    created: bool


@dataclass(frozen=True)
class QuarantineMove:
    """One move of ``quarantine_files``: ``source`` to ``destination`` (both ``source/<root>/...`` keys,
    one inside the root's ``.op-quarantine`` folder). ``sha256`` is the content the file must have; it
    is what makes a move that an earlier call finished answer ``moved=False`` instead of an error."""

    source: str
    destination: str
    sha256: str | None = None


@dataclass(frozen=True)
class MovedFile:
    """A file ``quarantine_files`` moved (``moved``) or found already moved, with the SHA-256 of its bytes."""

    key: str
    size: int
    sha256: str
    moved: bool


@dataclass(frozen=True)
class SidecarItem:
    """One sidecar to write: the photo's key (``source/<root name>/<relative path>``), the sidecar's
    key in the Rust store (:func:`src.domain.sidecar_tags.sidecar_key`) and the tag values."""

    key: str
    destination: str
    tags: Mapping[str, str | list[str]]


@dataclass(frozen=True)
class SidecarWritten:
    """One sidecar kept in the store; ``size`` is the byte count of the file."""

    key: str
    destination: str
    size: int


@dataclass(frozen=True)
class ExportCopyItem:
    """One copy to make: the key of its source (a photo of a source folder, a kept original ``store/...`` or a
    burned picture of the project's outbound copies), the key of the copy in the store
    (``store/projects/<project key>/derived/exports/...``) and the location choice: ``keep``, ``coarse``, ``drop``
    or ``strip``. ``allow_list`` makes the copy of a share: every tag is removed and only what the choice serves is
    copied back (``strip`` is always such a copy). ``position`` is the photo's stored position (a burned source holds
    none; ``keep`` writes it, ``coarse`` rounds it) and ``tags`` the tags to write
    (:func:`src.domain.sidecar_tags.copy_tags`); ``strip``, an allow-list copy and ``drop`` take no position, and
    ``strip`` and an allow-list copy no tag."""

    key: str
    destination: str
    location: str
    allow_list: bool = False
    position: Mapping[str, float] | None = None
    tags: Mapping[str, str | list[str]] | None = None


@dataclass(frozen=True)
class MotionItem:
    """One photo to read for a motion photo's video: its key and the wire id its clip is kept under."""

    key: str
    image_id: str


@dataclass(frozen=True)
class MotionAnswer:
    """The answer for one photo: the clip's ``destination`` and ``size`` when one was kept, else the
    ``reason`` code (a closed set, see ``src/domain/motion_photo.py``)."""

    key: str
    destination: str | None
    size: int | None
    reason: str | None


@dataclass(frozen=True)
class ExportCopied:
    """One copy kept in the store; ``size`` is its byte count."""

    key: str
    destination: str
    size: int


@dataclass(frozen=True)
class LandedObject:
    """One object fetched into the landing folder."""

    bucket: str
    key: str
    etag: str
    version_id: str | None
    landing_key: str
    extension: str
    content: ContentRef


@dataclass(frozen=True)
class CopyItem:
    """One photo to copy into another library's landing folder: ``key`` is a source file, a kept original (the
    Python key of its ``storage_key``) or the kept still of a video frame (``video_frames.still_key``), ``sha256``
    the hash its record holds."""

    key: str
    sha256: str


@dataclass(frozen=True)
class LandedCopy:
    """One photo landed by :meth:`PhotoPathClient.land_copy`: ``key`` is the one asked for."""

    key: str
    landing_key: str
    content: ContentRef


def _batches[T](items: Sequence[T], size: int = MAX_ITEMS) -> list[Sequence[T]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def _grouped(pairs: Sequence[tuple[str, str]], field: str = 'names') -> list[dict[str, Any]]:
    """``[(image id, name), ...]`` as the wire's ``[{"image_id": ..., field: [...]}]`` (``names``
    or ``box_ids``), in first-seen order."""
    by_photo: dict[str, list[str]] = {}
    for image_id, name in pairs:
        by_photo.setdefault(image_id, []).append(name)
    return [{'image_id': i, field: ns} for i, ns in by_photo.items()]


# ---------------------------------------------------------------- client


class _BusyError(Exception):
    """The front answered 503."""


def _timeout(read_seconds: float) -> httpx.Timeout:
    """httpx timeouts (https://www.python-httpx.org/advanced/timeouts/): the read and write of a
    call, a short connect, and a short wait for a free connection of the pool."""
    return httpx.Timeout(read_seconds, connect=CONNECT_TIMEOUT_SECONDS, pool=POOL_TIMEOUT_SECONDS)


class PhotoPathClient:
    """One async client of the front's internal photo calls (``OP_PHOTO_PATH_URL``)."""

    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url = base_url
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def _client(self) -> httpx.AsyncClient:
        """The httpx client of the running event loop; a connection pool is not shared across loops.

        A worker that starts a loop per task would leak one pool per task, so the client of the
        previous loop is closed first (``AsyncClient.aclose``). Its loop is usually gone, and a
        transport that cannot close on a closed loop only loses its sockets to the garbage collector.
        """
        loop = asyncio.get_running_loop()
        if self._http is None or self._loop is not loop:
            previous, self._http, self._loop = self._http, None, None
            if previous is not None:
                with contextlib.suppress(RuntimeError):  # 'Event loop is closed'
                    await previous.aclose()
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                transport=self._transport,
                timeout=_timeout(READ_TIMEOUT_SECONDS),
                limits=httpx.Limits(max_connections=MAX_CONNECTIONS),
            )
            self._loop = loop
        return self._http

    async def aclose(self) -> None:
        """Close the connection pool of the current loop."""
        if self._http is not None and self._loop is asyncio.get_running_loop():
            await self._http.aclose()
        self._http = None
        self._loop = None

    async def _post(
        self, call: str, body: dict[str, Any], *, read_timeout: float | None = None
    ) -> dict[str, Any]:
        """One call: refused connections and a 503 are retried (jittered backoff, ``RETRIES`` times)."""
        timeout = _timeout(read_timeout or READ_TIMEOUT_SECONDS)
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception_type(
                    (httpx.ConnectError, httpx.ConnectTimeout, _BusyError)
                ),
                stop=stop_after_attempt(RETRIES + 1),
                wait=RETRY_WAIT,
                reraise=True,
            ):
                with attempt:
                    client = await self._client()
                    response = await client.post(f'{API_PREFIX}/{call}', json=body, timeout=timeout)
                    if response.status_code == httpx.codes.SERVICE_UNAVAILABLE:
                        raise _BusyError
        except (httpx.TransportError, _BusyError) as exc:
            raise PhotoPathUnavailableError(
                f'photo-path {call}: {type(exc).__name__} {exc}'
            ) from exc
        if response.status_code == httpx.codes.CONFLICT:
            detail = response.json().get('detail', {})
            raise PhotoPathRefusedError(
                call, str(detail.get('error', 'conflict')), str(detail.get('message', ''))
            )
        if response.status_code != httpx.codes.OK:
            raise PhotoPathCallError(
                f'photo-path {call} answered {response.status_code}: {response.text[:200]}'
            )
        answer: dict[str, Any] = response.json()
        return answer

    async def _results(
        self,
        call: str,
        extra: dict[str, Any],
        field: str,
        items: Sequence[Any],
        *,
        read_timeout: float | None = None,
        batch_size: int = MAX_ITEMS,
    ) -> list[dict[str, Any]]:
        """The entries of ``call`` for ``items`` (several calls of at most ``batch_size``, by
        default ``MAX_ITEMS``), in input order."""
        entries: list[dict[str, Any]] = []
        for batch in _batches(items, batch_size):
            answer = await self._post(
                call, {**extra, field: list(batch)}, read_timeout=read_timeout
            )
            results = answer['results']
            if len(results) != len(batch):
                raise PhotoPathCallError(
                    f'photo-path {call}: {len(results)} results for {len(batch)} items'
                )
            entries.extend(results)
        return entries

    @overload
    async def fingerprint(
        self, keys: Sequence[str], *, dimensions: Literal[True]
    ) -> list[Fingerprint | PhotoPathError]: ...

    @overload
    async def fingerprint(
        self, keys: Sequence[str], *, dimensions: Literal[False] = False
    ) -> list[ContentRef | PhotoPathError]: ...

    async def fingerprint(self, keys: Sequence[str], *, dimensions: bool = False) -> list[Any]:
        """Size, ``imohash`` and SHA-256 of each file, in input order.

        With ``dimensions`` the front also reads each header (an ExifTool read) and each answer is
        a :class:`Fingerprint` with the oriented width and height; a file whose header cannot be
        read is then a ``not_readable`` error value. A caller that does not use the size leaves it
        off and pays for no header read.
        """
        entries = await self._results(
            'fingerprint',
            {'dimensions': True} if dimensions else {},
            'keys',
            [rust_key(k) for k in keys],
        )
        build = fingerprint_of if dimensions else content_of
        return [error_of(e, k) or build(e) for e, k in zip(entries, keys, strict=True)]

    async def capture(self, keys: Sequence[str]) -> list[CaptureMetadata | PhotoPathError]:
        """The capture metadata of each file, before the location policy."""
        entries = await self._results('capture', {}, 'keys', [rust_key(k) for k in keys])
        return [
            error_of(e, k) or capture_from_document(e['capture'])
            for e, k in zip(entries, keys, strict=True)
        ]

    async def raw_preview(
        self, project_key: int, keys: Sequence[str]
    ) -> list[RawPreview | PhotoPathError]:
        """The embedded JPEG of each camera RAW, made once under the RAW's content (an ExifTool
        read) and kept in the project's derived folder, in input order.

        A file that ExifTool does not read as a camera RAW or a picture is a ``not_a_raw`` error
        value; a RAW with no JPEG is a ``no_embedded_jpeg`` one and a listed JPEG that is none a ``not_a_jpeg`` one (the
        engine then decodes the RAW itself); the detail names the format and the reason. A kept preview carries the
        size a full decode of the RAW yields (``full_size``). A picture of its own (a JPEG with a RAW name) is a
        preview with no ``key``.
        """
        entries = await self._results(
            'raw_preview',
            {'project_key': project_key},
            'keys',
            [rust_key(k) for k in keys],
            read_timeout=LAND_READ_TIMEOUT_SECONDS,
            batch_size=RAW_PREVIEW_BATCH,
        )
        return [error_of(e, k) or raw_preview_of(e) for e, k in zip(entries, keys, strict=True)]

    async def tracks(self, key: str, size_bytes: int) -> FileTracks | PhotoPathError:
        """The streams and the embedded GPS track of one video, before the location policy.

        One key per call: a track read is long. ``size_bytes`` sets the read timeout (see
        :func:`tracks_read_timeout`); an unreadable file or a timeout is a :class:`PhotoPathError`
        value, a track of more than 50 segments is its ``too_large`` kind.
        """
        entries = await self._results(
            'tracks',
            {},
            'keys',
            [rust_key(key)],
            read_timeout=tracks_read_timeout(size_bytes),
            batch_size=1,
        )
        entry = entries[0]
        return error_of(entry, key) or tracks_from_document(entry['tracks'])

    async def keep(self, project_key: int, keys: Sequence[str]) -> list[KeptFile | PhotoPathError]:
        """Keep each file in the project's part of the durable store under its content key."""
        entries = await self._results(
            'keep', {'project_key': project_key}, 'keys', [rust_key(k) for k in keys]
        )
        return [
            error_of(e, k)
            or KeptFile(key=python_key(e['key']), size=e['size'], created=e['created'])
            for e, k in zip(entries, keys, strict=True)
        ]

    async def originals_present(
        self, project_key: int, keys: Sequence[str]
    ) -> list[bool | PhotoPathError]:
        """Whether each kept original of the project is in the durable store, in input order.

        The front looks each key up in the store it holds (a ``head`` of the object), local folder
        or object store alike. A key that is not an original of ``project_key`` is a
        :class:`PhotoPathError` value, as is a lookup the store could not answer.
        """
        entries = await self._results(
            'originals_present', {'project_key': project_key}, 'keys', [rust_key(k) for k in keys]
        )
        return [error_of(e, k) or bool(e['present']) for e, k in zip(entries, keys, strict=True)]

    async def link_originals(
        self, project_key: int, slug: str, links: Sequence[tuple[str, str]]
    ) -> list[bool | PhotoPathError]:
        """Hard-link kept originals into the project's readable tree: ``links`` are
        ``(original key, path under the tree)``. ``True`` for a link made, ``False`` for one already
        there with the original's inode; a path with another file at it is a :class:`PhotoPathError`
        (``conflict``), never overwritten. Raises :class:`PhotoPathRefusedError` when the store is a
        bucket or the tree is on another file system than the originals."""
        entries = await self._results(
            'link_originals',
            {'project_key': project_key, 'slug': slug},
            'links',
            [{'key': rust_key(key), 'path': path} for key, path in links],
            batch_size=LINK_BATCH,
        )
        return [
            error_of(e, k) or bool(e['linked']) for e, (k, _) in zip(entries, links, strict=True)
        ]

    async def remove_links(
        self, project_key: int, slug: str, paths: Sequence[str]
    ) -> list[bool | PhotoPathError]:
        """Delete link files of the project's readable tree, and the folders they leave empty; ``False``
        for a path with nothing at it, which is every path of a bucket store (it has no tree). Only a
        regular file is removed, never an original."""
        entries = await self._results(
            'link_originals',
            {'project_key': project_key, 'slug': slug},
            'remove',
            list(paths),
            batch_size=LINK_BATCH,
        )
        return [error_of(e, p) or bool(e['removed']) for e, p in zip(entries, paths, strict=True)]

    async def remove_tree(self, project_key: int, slug: str) -> bool:
        """Delete the project's whole readable tree (a project delete). ``False`` when there was no
        tree, which is not an error; any other failure raises."""
        answer = await self._post(
            'link_originals', {'project_key': project_key, 'slug': slug, 'remove_tree': True}
        )
        return bool(answer['results'][0]['removed'])

    async def forget_originals(self, project_key: int, keys: Sequence[str] | None = None) -> int:
        """Remove kept originals; ``None`` removes every original of the project. Returns the count."""
        if keys is None:
            answer = await self._post('forget_originals', {'project_key': project_key, 'all': True})
            return int(answer['deleted'])
        if not keys:
            raise ValueError(
                'forget_originals needs keys, or None for every original of the project'
            )
        deleted = 0
        for batch in _batches([rust_key(k) for k in keys]):
            answer = await self._post(
                'forget_originals', {'project_key': project_key, 'keys': list(batch)}
            )
            deleted += int(answer['deleted'])
        return deleted

    async def forget_derived(
        self,
        project_key: int,
        image_ids: Sequence[str] | None = None,
        *,
        names: Mapping[str, Sequence[str]] | None = None,
        boxes: Mapping[str, Sequence[str]] | None = None,
        paths: Sequence[str] | None = None,
    ) -> int:
        """Erase derived files (``INTERFACE.md`` 3.5); returns the count the front reports.

        Exactly one form: ``image_ids`` (every crop and thumbnail of those photos), ``names`` (a
        mapping from image id to the crop file names to remove), ``boxes`` (a mapping from image id
        to the box ids whose crop files of every variant are removed) or ``paths`` (files relative to
        the project's derived folder). None given removes every derived file of the project; only
        the project delete does that. An empty list or mapping is a ``ValueError``.
        """
        given = [form for form in (image_ids, names, boxes, paths) if form is not None]
        if len(given) > 1:
            raise ValueError('forget_derived takes one of image_ids, names, boxes and paths')
        if not given:
            answer = await self._post('forget_derived', {'project_key': project_key, 'all': True})
            return int(answer['deleted'])
        if not given[0]:
            raise ValueError('forget_derived needs a non-empty list or mapping, or none for all')
        bodies: list[dict[str, Any]]
        if image_ids is not None:
            bodies = [{'image_ids': [check_image_id(i) for i in b]} for b in _batches(image_ids)]
        elif paths is not None:
            bodies = [{'paths': list(batch)} for batch in _batches(paths)]
        elif boxes is not None:
            box_pairs = [(check_image_id(i), b) for i, group in boxes.items() for b in group]
            bodies = [{'boxes': _grouped(batch, 'box_ids')} for batch in _batches(box_pairs)]
        else:
            pairs = [(check_image_id(i), n) for i, group in (names or {}).items() for n in group]
            bodies = [{'names': _grouped(batch)} for batch in _batches(pairs)]
        deleted = 0
        for body in bodies:
            answer = await self._post('forget_derived', {'project_key': project_key, **body})
            deleted += int(answer['deleted'])
        return deleted

    async def sidecar(
        self, project_key: int, items: Sequence[SidecarItem]
    ) -> list[SidecarWritten | PhotoPathError]:
        """Write one XMP sidecar per item with ExifTool (never a hand-built file) into the project's
        derived folder. The front refuses, per item, a destination outside
        ``projects/<project key>/derived/sidecars/``, one that does not end in ``.xmp`` and a key
        that is not a photo of a source folder; the original is never written."""
        wire = [
            {'key': rust_key(i.key), 'destination': i.destination, 'tags': dict(i.tags)}
            for i in items
        ]
        entries = await self._results('sidecar', {'project_key': project_key}, 'items', wire)
        return [
            error_of(e, i.key)
            or SidecarWritten(key=i.key, destination=e['destination'], size=e['size'])
            for e, i in zip(entries, items, strict=True)
        ]

    async def export_copy(
        self, project_key: int, items: Sequence[ExportCopyItem]
    ) -> list[ExportCopied | PhotoPathError]:
        """Make a copy of each photo with its place rewritten and tags written by ExifTool (one run per copy) and
        keep it in the project's derived exports folder; the source is read, never written. The front refuses, per
        item, a destination outside that folder, a choice other than the four, a file too large to rewrite, a
        position or a tag where the choice writes none (``strip``, an allow-list copy, ``drop``), a tag outside its
        list and a copy that still holds a detail it may not (``allow_list`` and ``strip``)."""
        wire = [
            {
                'key': rust_key(i.key),
                'destination': rust_key(i.destination),
                'location': i.location,
                'allow_list': i.allow_list,
                **({'position': dict(i.position)} if i.position else {}),
                **({'tags': dict(i.tags)} if i.tags else {}),
            }
            for i in items
        ]
        entries = await self._results('export_copy', {'project_key': project_key}, 'items', wire)
        return [
            error_of(e, i.key) or ExportCopied(key=i.key, destination=i.destination, size=e['size'])
            for e, i in zip(entries, items, strict=True)
        ]

    async def motion_photos(
        self, project_key: int, items: Sequence[MotionItem], *, max_bytes: int
    ) -> list[MotionAnswer | PhotoPathError]:
        """Take the video out of each Android motion photo and keep it under the photo's derived
        folder, in input order. The front checks the container's range against the file first; a file
        that holds no clip answers with a ``reason`` code and nothing is kept, a clip longer than
        ``max_bytes`` is refused (``too_large``). The original is read, never written."""
        entries = await self._results(
            'motion_photo',
            {'project_key': project_key, 'max_bytes': max_bytes},
            'items',
            [{'key': rust_key(i.key), 'image_id': i.image_id} for i in items],
        )
        return [
            error_of(e, i.key)
            or MotionAnswer(
                key=i.key,
                destination=python_key(e['destination']) if 'destination' in e else None,
                size=e.get('size'),
                reason=e.get('reason'),
            )
            for e, i in zip(entries, items, strict=True)
        ]

    async def land(
        self, project_key: int, objects: Sequence[ObjectLike]
    ) -> list[LandedObject | PhotoPathError]:
        """Fetch objects of the object store into the landing folder."""
        wire = [
            {
                'bucket': o.bucket,
                'key': o.key,
                'etag': o.etag,
                'version_id': o.version_id,
                'size': o.size,
            }
            for o in objects
        ]
        entries = await self._results(
            'land',
            {'project_key': project_key},
            'objects',
            wire,
            read_timeout=LAND_READ_TIMEOUT_SECONDS,
        )
        return [
            error_of(e, f's3://{o.bucket}/{o.key}')
            or LandedObject(
                bucket=e['bucket'],
                key=e['key'],
                etag=e['etag'],
                version_id=e['version_id'],
                landing_key=e['landing_key'],
                extension=e['extension'],
                content=content_of(e),
            )
            for e, o in zip(entries, objects, strict=True)
        ]

    async def land_copy(
        self, project_key: int, items: Sequence[CopyItem]
    ) -> list[LandedCopy | PhotoPathError]:
        """Stream source files, kept originals and kept video stills into the landing folder of library ``project_key``.

        The front reads each file without following a symbolic link and refuses one whose SHA-256 is not
        the item's (``digest_mismatch``); an answer is one entry per item, in input order.
        """
        wire = [
            {'key': rust_key(i.key), 'project_key': project_key, 'sha256': i.sha256} for i in items
        ]
        entries = await self._results(
            'land_copy', {}, 'items', wire, read_timeout=LAND_READ_TIMEOUT_SECONDS
        )
        return [
            error_of(e, i.key)
            or LandedCopy(key=i.key, landing_key=e['landing_key'], content=content_of(e))
            for e, i in zip(entries, items, strict=True)
        ]

    async def adopt_upload(self, project_key: int, path: str, expect_sha256: str) -> AdoptAnswer:
        """Take a finished phone upload into landing, read once; a refusal is a ``PhotoPathRefusedError``
        coded ``digest_mismatch``, ``not_allowed``, ``cross_device`` or ``not_found``."""
        request = AdoptRequest(project_key=project_key, path=path, expect_sha256=expect_sha256)
        wire = request.model_dump()
        # a finished upload is read once in software SHA-256: as long as a fetch of objects
        body = await self._post('adopt_upload', wire, read_timeout=LAND_READ_TIMEOUT_SECONDS)
        return AdoptAnswer.model_validate(body)

    async def quarantine_files(
        self, moves: Sequence[QuarantineMove]
    ) -> list[MovedFile | PhotoPathError]:
        """Move each file into (or back out of) its source root's ``.op-quarantine`` folder, in input order.

        One ``rename`` inside the root, with the SHA-256 read before and after; never a copy and a
        delete, and nothing is removed. A refused move is a :class:`PhotoPathError` value whose
        ``kind`` is ``read_only`` (a read-only mount or a refused permission), ``cross_device`` (the
        rename would cross a mount), ``conflict`` (the target exists), ``failed`` with a ``changed:``
        detail (the content is not the expected one), ``not_found`` or ``not_allowed``.
        """
        entries = await self._results(
            'quarantine_files',
            {},
            'moves',
            [
                {'from': m.source, 'to': m.destination}
                | ({'sha256': m.sha256} if m.sha256 is not None else {})
                for m in moves
            ],
        )
        return [
            error_of(e, m.source)
            or MovedFile(key=m.destination, size=e['size'], sha256=e['sha256'], moved=e['moved'])
            for e, m in zip(entries, moves, strict=True)
        ]

    async def quarantine_writable(self, roots: Sequence[str]) -> dict[str, str | None]:
        """For each source root name (the second segment of a ``source/<root>/...`` key) why the front
        cannot write to it, or ``None`` when it can (it then holds the root's ``.op-quarantine`` folder)."""
        answer: dict[str, str | None] = {}
        for batch in _batches(list(dict.fromkeys(roots))):
            body = await self._post('quarantine_writable', {'roots': list(batch)})
            for entry in body['results']:
                answer[entry['root']] = None if entry['writable'] else str(entry['detail'])
        return answer


@lru_cache(maxsize=4)
def _client_for(url: str) -> PhotoPathClient:
    return PhotoPathClient(url)


def require_front_settings() -> None:
    """Refuse the start of a process that calls the front (ingest, keep, combine, project delete)
    when ``OP_PHOTO_PATH_URL`` or ``OP_STORAGE_URL`` is missing or malformed; the error names it."""
    get_photo_path_client()
    require_storage_url()


def get_photo_path_client() -> PhotoPathClient:
    """The process's client. Raises :class:`EnvError` naming ``OP_PHOTO_PATH_URL`` when it is not set."""
    url = base_curation_config().photo_path_url
    if not url:
        raise EnvError(PHOTO_PATH_URL_VAR, '', "not set: the URL of the front's internal listener")
    return _client_for(url)
