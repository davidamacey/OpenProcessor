"""Stand-ins for the exact-content table (in memory, for the offline tier), for the Rust front's
photo calls (over real files) and for the mounted photo roots of a deployment (``OfflinePhotos``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.clients import photo_path
from src.clients.photo_path import PhotoPathError, file_key
from src.domain.capture_metadata import unknown_capture
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.near_duplicates.content_key import (
    ClaimOutcome,
    ContentKeyChangedError,
    CoreClaims,
    Verdict,
    content_image_id,
    content_sha256,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pytest

    from src.domain.capture_metadata import CaptureMetadata
    from src.services.near_duplicates.content_key import CoreEntry
    from src.services.near_duplicates.ingest_claim import PhotoWrite


class ContentRows:
    """One test's rows with the bound calls the code makes.

    ``rows`` maps a key to an image id: the ``imohash`` of the first image with it, and the
    SHA-256 of a file that collided with a stored ``imohash``. A row seeded by a test has no
    content, so a file with its ``imohash`` is a duplicate of it; a row a claim wrote keeps the
    file's content, so the comparison the real key makes by SHA-256 happens here too.
    """

    def __init__(self) -> None:
        self.rows: dict[str, str] = {}
        self.files: dict[str, ContentRef] = {}
        self.core_rows: dict[str, tuple[str, str, bytes | None]] = {}
        """The core index's rows: key to ``(image id, path, bytes)``; a row a test seeds has no
        bytes, so a file with its ``imohash`` is a duplicate of it."""

    def _decide(self, content: ContentRef) -> Verdict:
        holder = self.rows.get(content.imohash)
        if holder is None:
            return Verdict(None, content.imohash, content.sha256)
        stored = self.files.get(holder)
        sha = content.sha256
        if stored is None or stored.sha256 == sha:
            return Verdict(holder, content.imohash, sha)
        return Verdict(self.rows.get(sha), sha, sha)

    async def resolve_many_bound(self, entries: Sequence[ContentRef]) -> list[Verdict]:
        return [self._decide(content) for content in entries]

    async def claim_bound(self, image_id: str, _image_path: str, content: ContentRef) -> str | None:
        verdict = self._decide(content)
        if verdict.holder is not None:
            return verdict.holder
        if content_image_id(verdict.key) != image_id:
            raise ContentKeyChangedError(image_id)
        self.rows[verdict.key] = image_id
        self.files[image_id] = content
        return None

    async def claim_and_mark_in_session(
        self, _session: object, _project_id: object, photos: Sequence[PhotoWrite]
    ) -> list[ClaimOutcome]:
        """The group step: each photo claims, then its pending rows are recorded (the per-photo
        calls the pending fake counts)."""
        from src.services.near_duplicates import pending

        outcomes: list[ClaimOutcome] = []
        for photo in photos:
            outcome = ClaimOutcome()
            if photo.claim is not None:
                claim = photo.claim
                try:
                    holder = await self.claim_bound(claim.image_id, claim.image_path, claim.content)
                except ValueError as exc:
                    outcome = ClaimOutcome(error=exc)
                else:
                    outcome = ClaimOutcome(holder=holder)
            outcomes.append(outcome)
            if outcome.holder is None and outcome.error is None:
                await pending.enqueue_pending_bound('item', photo.item_ids, 'added')
                if photo.claim is not None:
                    await pending.enqueue_pending_bound('image', [photo.claim.image_id], 'added')
        return outcomes

    async def record_copy_bound(
        self, imohash: str, image_id: str, _image_path: str, _size: int, _sha256: str | None = None
    ) -> None:
        self.rows.setdefault(imohash, image_id)

    async def release_bound(self, image_ids: object) -> int:
        gone = set(image_ids)  # type: ignore[call-overload]
        before = len(self.rows)
        self.rows = {k: i for k, i in self.rows.items() if i not in gone}
        self.files = {i: b for i, b in self.files.items() if i not in gone}
        return before - len(self.rows)

    def _core_decide(self, imohash: str, data: bytes) -> Verdict:
        held = self.core_rows.get(imohash)
        if held is None:
            return Verdict(None, imohash, None)
        sha = content_sha256(data)
        if held[2] is None or content_sha256(held[2]) == sha:
            return Verdict(held[0], imohash, sha, held[1])
        other = self.core_rows.get(sha)
        return Verdict(other[0] if other else None, sha, sha, other[1] if other else None)

    async def resolve_many_core(self, entries: Sequence[tuple[str, bytes]]) -> list[Verdict]:
        return [self._core_decide(h, data) for h, data in entries]

    async def claim_many_core(self, entries: Sequence[CoreEntry]) -> CoreClaims:
        duplicates: dict[str, Verdict] = {}
        conflicts: dict[str, str] = {}
        for entry in sorted(entries, key=lambda e: e.imohash):
            verdict = self._core_decide(entry.imohash, entry.data)
            if verdict.holder is not None:
                duplicates[entry.image_id] = verdict
                continue
            if any(row[0] == entry.image_id for row in self.core_rows.values()):
                conflicts[entry.image_id] = f'image {entry.image_id} already holds other content'
                continue
            self.core_rows[verdict.key] = (entry.image_id, entry.image_path, entry.data)
        return CoreClaims(duplicates, conflicts)

    async def release_core(self, image_ids: object) -> int:
        gone = set(image_ids)  # type: ignore[call-overload]
        before = len(self.core_rows)
        self.core_rows = {k: v for k, v in self.core_rows.items() if v[0] not in gone}
        return before - len(self.core_rows)


class FrontCalls:
    """The front's ``fingerprint`` and ``capture``: a key is read where ``key_path`` puts it and
    hashed, as the front does. ``captures`` answers a key's capture (a document, or an item
    error); any other key answers the unknown capture. ``calls`` records ``(call, keys)``."""

    def __init__(self) -> None:
        self.captures: dict[str, CaptureMetadata | PhotoPathError] = {}
        self.calls: list[tuple[str, list[str]]] = []

    async def fingerprint(self, keys: Sequence[str]) -> list[ContentRef | PhotoPathError]:
        self.calls.append(('fingerprint', list(keys)))
        out: list[ContentRef | PhotoPathError] = []
        for key in keys:
            try:
                out.append(ContentRef.of_bytes(photo_path.key_path(key).read_bytes()))
            except OSError as exc:
                out.append(PhotoPathError(key, 'not_found', str(exc)))
        return out

    async def capture(self, keys: Sequence[str]) -> list[CaptureMetadata | PhotoPathError]:
        self.calls.append(('capture', list(keys)))
        return [self.captures.get(key, unknown_capture()) for key in keys]


class PhotoFront(FrontCalls):
    """The front over the files under ``root``, the configured source root."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root

    def put(self, name: str, data: bytes) -> str:
        """Write a photo under the root; its absolute path."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    def file(self, name: str, data: bytes) -> PhotoFile:
        """Write a photo under the root; its :class:`PhotoFile`, as the front would describe it."""
        return PhotoFile(file_key(self.put(name, data)), ContentRef.of_bytes(data))


def _content_of(data: bytes) -> ContentRef:
    """What the service itself would hash the bytes to (a test may replace ``content_ref_of`` there)."""
    from src.services.curation import ingest

    return ingest.content_ref_of(data)


#: The root name of the keys :class:`OfflinePhotos` makes (no deployment has a root of that name).
OFFLINE_ROOT = 'offline'


class OfflinePhotos(FrontCalls):
    """The offline tier has no mounted photo roots. Most ingest tests hand the service a photo's
    bytes and a path (``/tmp/a.jpg``, ``a``); the service takes files, so :meth:`install` makes
    ``ingest_one`` and ``ingest_batch`` of the test's service accept bytes too: the bytes are written
    to a temporary folder and named ``source/offline/<n>``, a key only this fake resolves; the
    recorded ``image_path`` stays the test's. Bytes under a path a root holds are that file's
    key. A stored absolute path no root holds (a test's ``tmp_path`` file) gets an ``offline``
    key too, so the front can read it. It is also the front's client."""

    def __init__(self, make_root: Callable[[], Path]) -> None:
        super().__init__()
        self._make_root = make_root
        self._root: Path | None = None  # made on the first photo
        self.paths: dict[str, Path] = {}

    def _offline_key(self, path: Path) -> str:
        key = f'source/{OFFLINE_ROOT}/{len(self.paths)}'
        self.paths[key] = path
        return key

    def file(self, data: bytes) -> PhotoFile:
        if self._root is None:
            self._root = self._make_root()
        path = self._root / str(len(self.paths))
        path.write_bytes(data)
        return PhotoFile(self._offline_key(path), _content_of(data))

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from src.services.curation.ingest import CurationIngestService

        real_key_path, real_file_key = photo_path.key_path, photo_path.file_key
        real_one, real_batch = CurationIngestService.ingest_one, CurationIngestService.ingest_batch

        def any_file_key(path: str, config: Any = None) -> str:
            try:
                return real_file_key(path, config)
            except photo_path.UnservablePathError:
                if not path.startswith('/'):
                    raise
                return self._offline_key(Path(path))

        def as_file(photo: bytes | PhotoFile, path: str) -> PhotoFile:
            if isinstance(photo, PhotoFile):
                return photo
            try:
                return PhotoFile(real_file_key(path), _content_of(photo))
            except photo_path.UnservablePathError:
                return self.file(photo)

        async def ingest_one(
            service: Any, photo: bytes | PhotoFile, image_path: str, *args: Any, **kwargs: Any
        ) -> Any:
            return await real_one(service, as_file(photo, image_path), image_path, *args, **kwargs)

        async def ingest_batch(
            service: Any,
            photos: Sequence[bytes | PhotoFile],
            image_paths: Sequence[str],
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            files = [as_file(p, path) for p, path in zip(photos, image_paths, strict=True)]
            return await real_batch(service, files, image_paths, *args, **kwargs)

        def key_path(key: str) -> Path:
            return self.paths[key] if key in self.paths else real_key_path(key)

        monkeypatch.setattr(CurationIngestService, 'ingest_one', ingest_one)
        monkeypatch.setattr(CurationIngestService, 'ingest_batch', ingest_batch)
        monkeypatch.setattr(photo_path, 'key_path', key_path)
        monkeypatch.setattr(photo_path, 'file_key', any_file_key)
        monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: self)
