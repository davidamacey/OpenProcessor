"""Photo keys and the client of the Rust front's internal photo calls.

A photo is a file under a mounted folder, named by a key (the interface of chapter 1, section 2).
:func:`file_key` and :func:`key_path` turn a stored absolute path into its key and back;
:class:`PhotoPathClient` asks the front for hashes, capture metadata, the durable copy of an upload
and the object-store fetch. Python never writes or deletes a file in the store: the front does.

Every key sent to the front goes through :func:`rust_key` and every key received through
:func:`python_key`. An item that fails is a :class:`PhotoPathError` value in the answer list; a call
the front cannot take at all raises :class:`PhotoPathUnavailableError`.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.clients.storage.roots import RootNotConfiguredError
from src.config.curation_accessors import base_curation_config, get_curation_config
from src.config.env import EnvError, env_float
from src.config.storage import (
    PROJECT_STATE_ROOT,
    SOURCE_ROOT_NAME,
    require_storage_url,
    store_is_bucket,
    store_local_dir,
)
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.content_ref import ContentRef
from src.domain.derived_keys import check_image_id
from src.domain.gps_track import (
    TRACKS_READER_VERSION,
    AudioStreamFacts,
    FileTracks,
    StreamFacts,
    TrackFix,
    VideoStreamFacts,
)
from src.domain.storage_keys import STORE_ROOT, make_key, parse_key, python_key, rust_key
from src.schemas.curation.phone import AdoptAnswer, AdoptRequest


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.config.curation import CurationConfig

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
#: The `tracks` call reads one video; the front bounds the read by the base plus the per-gigabyte
#: part times the size (``OP_EXIFTOOL_TRACKS_TIMEOUT_*``, at most four hours), and this client
#: waits that long plus a margin.
TRACKS_TIMEOUT_BASE_VAR = 'OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S'
TRACKS_TIMEOUT_PER_GB_VAR = 'OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S'
TRACKS_MAX_BOUND_SECONDS = 4 * 3600.0
TRACKS_READ_MARGIN_SECONDS = 30.0
_GIB = 1024**3
#: Retries after the first try, for a refused connection or a 503 (the front is starting or full).
RETRIES = 3
MAX_CONNECTIONS = 16
RETRY_WAIT = wait_exponential_jitter(multiplier=0.2, max=2.0)

_ORIGINAL = re.compile(
    r'projects/(?P<project>\d+)/originals/(?P<xx>[0-9a-f]{2})/(?P<sha>[0-9a-f]{64})'
)


class UnservablePathError(ValueError):
    """A path or key that fits no root a photo can live under."""


class PhotoPathCallError(RuntimeError):
    """The front answered a call in a way this client cannot use (a refused or malformed call)."""


class PhotoPathRefusedError(PhotoPathCallError):
    """The front refused a call as a whole with a 409 and a code (``store_not_local``,
    ``store_not_one_mount``): the store cannot do what the call asks, whatever is retried."""

    def __init__(self, call: str, code: str, message: str) -> None:
        super().__init__(f'photo-path {call} refused ({code}): {message}')
        self.code = code
        self.message = message


class PhotoPathUnavailableError(RuntimeError):
    """The front could not take the call: unreachable, a timeout, or a 503 after the bounded retries."""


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
class PhotoPathError:
    """What went wrong for one item of a call: the front's ``kind`` and ``detail``."""

    key: str
    kind: str
    detail: str


@dataclass(frozen=True)
class Fingerprint(ContentRef):
    """A :class:`ContentRef` and the oriented size of the picture, read from its header."""

    width: int
    height: int


@dataclass(frozen=True)
class KeptFile:
    """One file kept in the durable store; ``key`` is in the Python form ``store/projects/...``."""

    key: str
    size: int
    created: bool


@dataclass(frozen=True)
class RawPreview:
    """The JPEG a camera RAW carries, kept in the store; ``key`` is in the Python form
    (``store/projects/<key>/derived/raw_previews/...``) and ``created`` says this call made it.
    A file with a RAW name that is a picture of its own (a JPEG, a PNG, ...) has no ``key``: the
    file itself is what the engine decodes, and ``size`` is the file's."""

    key: str | None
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
class LocationCopyItem:
    """One copy to make: the photo's key (``source/...`` or a kept original ``store/...``), the key of the
    copy in the store (``store/projects/<project key>/derived/exports/...``) and the choice, ``coarse``
    or ``drop``."""

    key: str
    destination: str
    location: str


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
class LocationCopied:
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


# ---------------------------------------------------------------- keys


def originals_dir(project_key: int) -> Path | None:
    """``<store dir>/projects/<project key>/originals``; ``None`` when the store has no local directory."""
    store = store_local_dir()
    return None if store is None else store / 'projects' / str(project_key) / 'originals'


def _original_key(path: Path, store: Path) -> str | None:
    try:
        relative = path.relative_to(store.resolve()).as_posix()
    except ValueError:
        return None
    found = _ORIGINAL.fullmatch(relative)
    if found is None or found['sha'][:2] != found['xx']:
        return None
    return f'{STORE_ROOT}/{relative}'


def _named_roots(cfg: CurationConfig) -> list[tuple[str, Path]]:
    """Root names in the order of ``source_root_name``: aliases first, then the others."""
    return [
        *cfg.source_path_aliases.items(),
        (SOURCE_ROOT_NAME, cfg.source_root),
        (PROJECT_STATE_ROOT, cfg.state_dir / 'projects'),
    ]


def file_key(path: str, config: CurationConfig | None = None) -> str:
    """The key of a stored absolute path.

    ``source/<root name>/<relative path>`` for a path under ``source_root`` or an alias;
    ``source/project_state/<relative path>`` for a path under ``<state_dir>/projects``;
    ``store/projects/<key>/originals/<xx>/<sha256>`` for a kept original of any project.
    Raises :class:`UnservablePathError` for any other path (the guard of ``is_servable_image_path``).
    """
    if not path.startswith('/'):
        raise UnservablePathError(f'not an absolute path: {path!r}')
    cfg = config or get_curation_config()
    try:
        candidate = Path(path).resolve()
    except OSError as exc:
        raise UnservablePathError(f'cannot resolve {path!r}: {exc}') from exc
    store = store_local_dir()
    if store is not None and (kept := _original_key(candidate, store)) is not None:
        return kept
    best: tuple[str, Path, Path] | None = None
    for name, root in _named_roots(cfg):
        resolved = root.resolve()
        if candidate.is_relative_to(resolved) and (
            best is None or len(resolved.parts) > len(best[1].parts)
        ):
            best = (name, resolved, candidate.relative_to(resolved))
    if best is None:
        raise UnservablePathError(f'{path!r} is not under a configured photo root')
    name, _, relative = best
    try:
        return make_key('source', name, *relative.parts)
    except ValueError as exc:
        raise UnservablePathError(f'{path!r} has no key: {exc}') from exc


def key_path(key: str) -> Path:
    """The absolute path of a ``source/...`` or ``store/...`` key; the inverse of :func:`file_key`."""
    try:
        parsed = parse_key(key)
    except ValueError as exc:
        raise UnservablePathError(f'not a photo key: {key!r}: {exc}') from exc
    if parsed.root == STORE_ROOT:
        store = store_local_dir()
        if store is None:
            raise RootNotConfiguredError(
                f'{key!r} needs a local store directory: set OP_STORAGE_URL to a file:// URL'
            )
        return store.joinpath(*parsed.parts)
    if parsed.root != 'source' or len(parsed.parts) < 2:
        raise UnservablePathError(f'not a photo key: {key!r}')
    name, *relative = parsed.parts
    cfg = get_curation_config()
    roots = dict(_named_roots(cfg))
    if name not in roots:
        raise UnservablePathError(f'{key!r} names no configured root {name!r}')
    return roots[name].joinpath(*relative)


def in_bucket(key: str) -> bool:
    """Whether ``key`` is an object of a bucket store, which has no file path: a ``store/...`` key while
    ``OP_STORAGE_URL`` is ``s3://...``. A ``source/...`` file is always a folder's.

    Raises:
        ValueError: ``key`` is not a storage key.
    """
    return store_is_bucket() and parse_key(key).root == STORE_ROOT


def kept_location(key: str) -> str:
    """The name of the stored photo ``key`` where a path is wanted (a result, a log, a crop
    request): its absolute path, or, for an object of a bucket store (which has no path), the key
    itself. A reader of the bytes asks the front by the key, never by this name.

    Raises :class:`UnservablePathError` for a value that is not a photo key or names no root."""
    try:
        bucket_object = in_bucket(key)
    except ValueError as exc:
        raise UnservablePathError(f'not a photo key: {key!r}: {exc}') from exc
    return key if bucket_object else str(key_path(key))


# ---------------------------------------------------------------- wire parsing


def _capture_from_document(document: Mapping[str, Any]) -> CaptureMetadata:
    fields = dict(document)
    location = fields.pop('location', None)
    keywords = tuple(fields.pop('keywords_read', ()) or ())
    try:
        return CaptureMetadata(
            **fields,
            keywords_read=keywords,
            location=None if location is None else CaptureLocation(**location),
        )
    except TypeError as exc:
        raise PhotoPathCallError(
            f'the capture document does not fit CaptureMetadata: {exc}'
        ) from exc


def _error_of(entry: Mapping[str, Any], subject: str) -> PhotoPathError | None:
    error = entry.get('error')
    if error is None:
        return None
    return PhotoPathError(
        key=subject, kind=str(error.get('kind', 'failed')), detail=str(error.get('detail', ''))
    )


def _raw_preview_of(entry: Mapping[str, Any]) -> RawPreview:
    kept = entry['preview_key']
    return RawPreview(
        key=None if kept is None else python_key(kept), size=entry['size'], created=entry['created']
    )


def _content_of(entry: Mapping[str, Any]) -> ContentRef:
    return ContentRef(size=entry['size'], imohash=entry['imohash'], sha256=entry['sha256'])


def _fingerprint_of(entry: Mapping[str, Any]) -> Fingerprint:
    return Fingerprint(
        size=entry['size'],
        imohash=entry['imohash'],
        sha256=entry['sha256'],
        width=entry['width'],
        height=entry['height'],
    )


_TRACKS_KEYS = {'reader', 'has_track', 'device', 'content_identifier', 'streams', 'segments'}
_STREAMS_KEYS = {
    'duration_s',
    'width',
    'height',
    'frame_rate',
    'rotation_deg',
    'container',
    'video',
    'audio',
}
_VIDEO_KEYS = {'fourcc', 'codec_string', 'bit_depth', 'transfer'}
_AUDIO_KEYS = {'fourcc', 'codec_string'}
_POINT_KEYS = {'t_utc', 't_media_s', 'lat', 'lon', 'alt_m', 'speed_mps', 'heading_deg'}


def _closed(document: Mapping[str, Any], keys: set[str], what: str) -> None:
    """Refuse a wire object whose keys are not exactly ``keys``: the front and this client are one
    contract, so a difference is a bug on one side, not data to guess from."""
    if set(document) != keys:
        raise PhotoPathCallError(
            f'the tracks answer has the wrong keys in {what}: '
            f'unexpected {sorted(set(document) - keys)}, missing {sorted(keys - set(document))}'
        )


def _fix_of(point: Mapping[str, Any]) -> TrackFix:
    _closed(point, _POINT_KEYS, 'a point')
    return TrackFix(
        t_utc=datetime.fromisoformat(point['t_utc']),
        lat=point['lat'],
        lon=point['lon'],
        t_media_s=point['t_media_s'],
        alt_m=point['alt_m'],
        speed_mps=point['speed_mps'],
        heading_deg=point['heading_deg'],
    )


def _streams_of(streams: Mapping[str, Any]) -> StreamFacts:
    _closed(streams, _STREAMS_KEYS, 'streams')
    video, audio = streams['video'], streams['audio']
    if video is not None:
        _closed(video, _VIDEO_KEYS, 'streams.video')
    if audio is not None:
        _closed(audio, _AUDIO_KEYS, 'streams.audio')
    return StreamFacts(
        duration_s=streams['duration_s'],
        width=streams['width'],
        height=streams['height'],
        frame_rate=streams['frame_rate'],
        rotation_deg=streams['rotation_deg'],
        container=streams['container'],
        video=None if video is None else VideoStreamFacts(**video),
        audio=None if audio is None else AudioStreamFacts(**audio),
    )


def _tracks_from_document(document: Mapping[str, Any]) -> FileTracks:
    try:
        _closed(document, _TRACKS_KEYS, 'tracks')
        if document['reader'] != TRACKS_READER_VERSION:
            msg = (
                f'the front reads tracks as {document["reader"]!r}, '
                f'this code stores {TRACKS_READER_VERSION!r}'
            )
            raise ValueError(msg)
        segments = []
        for segment in document['segments']:
            _closed(segment, {'points'}, 'a segment')
            segments.append(tuple(_fix_of(p) for p in segment['points']))
        return FileTracks(
            has_track=document['has_track'],
            device=document['device'],
            content_identifier=document['content_identifier'],
            streams=_streams_of(document['streams']),
            segments=tuple(segments),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PhotoPathCallError(f'the tracks answer does not fit FileTracks: {exc}') from exc


def tracks_read_timeout(size_bytes: int) -> float:
    """How long to wait for the front's ``tracks`` read of a file of ``size_bytes``: the front's own
    bound for that size (``OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S`` plus ``..._PER_GB_S`` per gigabyte,
    at most four hours) and a margin for the queue and the answer."""
    base = env_float(TRACKS_TIMEOUT_BASE_VAR, 30.0, minimum=0.001, maximum=3600.0)
    per_gb = env_float(TRACKS_TIMEOUT_PER_GB_VAR, 60.0, minimum=0.0, maximum=3600.0)
    bound = min(base + per_gb * size_bytes / _GIB, TRACKS_MAX_BOUND_SECONDS)
    return math.ceil(bound) + TRACKS_READ_MARGIN_SECONDS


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
        build = _fingerprint_of if dimensions else _content_of
        return [_error_of(e, k) or build(e) for e, k in zip(entries, keys, strict=True)]

    async def capture(self, keys: Sequence[str]) -> list[CaptureMetadata | PhotoPathError]:
        """The capture metadata of each file, before the location policy."""
        entries = await self._results('capture', {}, 'keys', [rust_key(k) for k in keys])
        return [
            _error_of(e, k) or _capture_from_document(e['capture'])
            for e, k in zip(entries, keys, strict=True)
        ]

    async def raw_preview(
        self, project_key: int, keys: Sequence[str]
    ) -> list[RawPreview | PhotoPathError]:
        """The embedded JPEG of each camera RAW, made once under the RAW's content (an ExifTool
        read) and kept in the project's derived folder, in input order.

        A file that ExifTool does not read as a camera RAW or a picture is a ``not_a_raw`` error
        value and a RAW with no JPEG a ``no_embedded_jpeg`` one; the detail names the format and
        the reason. A picture of its own (a JPEG with a RAW name) is a preview with no ``key``.
        """
        entries = await self._results(
            'raw_preview',
            {'project_key': project_key},
            'keys',
            [rust_key(k) for k in keys],
            read_timeout=LAND_READ_TIMEOUT_SECONDS,
            batch_size=RAW_PREVIEW_BATCH,
        )
        return [_error_of(e, k) or _raw_preview_of(e) for e, k in zip(entries, keys, strict=True)]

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
        return _error_of(entry, key) or _tracks_from_document(entry['tracks'])

    async def keep(self, project_key: int, keys: Sequence[str]) -> list[KeptFile | PhotoPathError]:
        """Keep each file in the project's part of the durable store under its content key."""
        entries = await self._results(
            'keep', {'project_key': project_key}, 'keys', [rust_key(k) for k in keys]
        )
        return [
            _error_of(e, k)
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
        return [_error_of(e, k) or bool(e['present']) for e, k in zip(entries, keys, strict=True)]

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
            _error_of(e, k) or bool(e['linked']) for e, (k, _) in zip(entries, links, strict=True)
        ]

    async def remove_links(
        self, project_key: int, slug: str, paths: Sequence[str]
    ) -> list[bool | PhotoPathError]:
        """Delete link files of the project's readable tree, and the folders they leave empty; ``False``
        for a path with nothing at it. Only a regular file is removed, never an original."""
        entries = await self._results(
            'link_originals',
            {'project_key': project_key, 'slug': slug},
            'remove',
            list(paths),
            batch_size=LINK_BATCH,
        )
        return [_error_of(e, p) or bool(e['removed']) for e, p in zip(entries, paths, strict=True)]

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
            _error_of(e, i.key)
            or SidecarWritten(key=i.key, destination=e['destination'], size=e['size'])
            for e, i in zip(entries, items, strict=True)
        ]

    async def location_copy(
        self, project_key: int, items: Sequence[LocationCopyItem]
    ) -> list[LocationCopied | PhotoPathError]:
        """Make a copy of each photo with its place rewritten by ExifTool (``coarse`` or ``drop``) and keep
        it in the project's derived exports folder; the original is read, never written. The front refuses,
        per item, a destination outside that folder, a choice other than ``coarse`` and ``drop``, and a file
        too large to rewrite."""
        wire = [
            {
                'key': rust_key(i.key),
                'destination': rust_key(i.destination),
                'location': i.location,
            }
            for i in items
        ]
        entries = await self._results('location_copy', {'project_key': project_key}, 'items', wire)
        return [
            _error_of(e, i.key)
            or LocationCopied(key=i.key, destination=i.destination, size=e['size'])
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
            _error_of(e, i.key)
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
            _error_of(e, f's3://{o.bucket}/{o.key}')
            or LandedObject(
                bucket=e['bucket'],
                key=e['key'],
                etag=e['etag'],
                version_id=e['version_id'],
                landing_key=e['landing_key'],
                extension=e['extension'],
                content=_content_of(e),
            )
            for e, o in zip(entries, objects, strict=True)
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
            _error_of(e, m.source)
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
