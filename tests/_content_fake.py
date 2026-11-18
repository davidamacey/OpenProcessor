"""Stand-ins for the exact-content table (in memory, for the offline tier), for the Rust front's
photo calls (over real files) and for the mounted photo roots of a deployment (``OfflinePhotos``)."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from PIL import Image

from src.clients import photo_path
from src.clients.photo_path import Fingerprint, PhotoPathError, file_key
from src.domain.capture_metadata import unknown_capture
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.near_duplicates.content_key import (
    ClaimOutcome,
    ContentKeyChangedError,
    CoreClaims,
    Verdict,
    content_image_id,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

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
        self.core_rows: dict[str, tuple[str, str, ContentRef | None]] = {}
        """The core index's rows: key to ``(image id, path, content)``; a row a test seeds has no
        content, so a file with its ``imohash`` is a duplicate of it."""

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

    def _core_decide(self, content: ContentRef) -> Verdict:
        held = self.core_rows.get(content.imohash)
        if held is None:
            return Verdict(None, content.imohash, content.sha256)
        if held[2] is None or held[2].sha256 == content.sha256:
            return Verdict(held[0], content.imohash, content.sha256, held[1])
        other = self.core_rows.get(content.sha256)
        return Verdict(
            other[0] if other else None,
            content.sha256,
            content.sha256,
            other[1] if other else None,
        )

    async def resolve_many_core(self, entries: Sequence[ContentRef]) -> list[Verdict]:
        return [self._core_decide(content) for content in entries]

    async def claim_many_core(self, entries: Sequence[CoreEntry]) -> CoreClaims:
        duplicates: dict[str, Verdict] = {}
        conflicts: dict[str, str] = {}
        for entry in sorted(entries, key=lambda e: e.content.imohash):
            verdict = self._core_decide(entry.content)
            if verdict.holder is not None:
                duplicates[entry.image_id] = verdict
                continue
            if any(row[0] == entry.image_id for row in self.core_rows.values()):
                conflicts[entry.image_id] = f'image {entry.image_id} already holds other content'
                continue
            self.core_rows[verdict.key] = (entry.image_id, entry.image_path, entry.content)
        return CoreClaims(duplicates, conflicts)

    async def release_core(self, image_ids: object) -> int:
        gone = set(image_ids)  # type: ignore[call-overload]
        before = len(self.core_rows)
        self.core_rows = {k: v for k, v in self.core_rows.items() if v[0] not in gone}
        return before - len(self.core_rows)


def _oriented_size(data: bytes) -> tuple[int, int]:
    """The oriented size of a picture as the front reads it from the header; ``(0, 0)`` for bytes
    that are no picture (the real front answers ``not_readable``: only the tests that exercise
    that build the error themselves, the many that hash placeholder bytes do not look at it)."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            turned = image.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    except (OSError, ValueError, Image.DecompressionBombError):
        return 0, 0
    return (height, width) if turned else (width, height)


class FrontCalls:
    """The front's ``fingerprint`` and ``capture``: a key is read where ``key_path`` puts it and
    hashed, as the front does (the size of its header only when asked: ``sized`` holds the keys of
    each call that asked). ``captures`` answers a key's capture (a document, or an item
    error); any other key answers the unknown capture. ``calls`` records ``(call, keys)``."""

    def __init__(self) -> None:
        self.captures: dict[str, CaptureMetadata | PhotoPathError] = {}
        self.calls: list[tuple[str, list[str]]] = []
        self.sized: list[list[str]] = []

    async def fingerprint(
        self, keys: Sequence[str], *, dimensions: bool = False
    ) -> list[Fingerprint | ContentRef | PhotoPathError]:
        self.calls.append(('fingerprint', list(keys)))
        if dimensions:
            self.sized.append(list(keys))
        out: list[Fingerprint | ContentRef | PhotoPathError] = []
        for key in keys:
            try:
                data = photo_path.key_path(key).read_bytes()
            except OSError as exc:
                out.append(PhotoPathError(key, 'not_found', str(exc)))
                continue
            content = ContentRef.of_bytes(data)
            if not dimensions:
                out.append(content)
                continue
            width, height = _oriented_size(data)
            out.append(Fingerprint(**vars(content), width=width, height=height))
        return out

    async def capture(self, keys: Sequence[str]) -> list[CaptureMetadata | PhotoPathError]:
        self.calls.append(('capture', list(keys)))
        return [self.captures.get(key, unknown_capture()) for key in keys]

    async def forget_derived(self, project_key: int, *args: object, **kwargs: object) -> int:
        """The erase of derived files: the offline tier holds none, so it removes nothing."""
        return 0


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


def serve_photos_from(monkeypatch: pytest.MonkeyPatch, root: Path) -> PhotoFront:
    """Make ``root`` the one configured photo root and answer every photo call from the files under
    it: a ``db`` test that runs the engine stage needs a root the keys resolve under."""
    from src.config import curation_accessors
    from src.services.curation import image_serving

    resolved = root.resolve()
    monkeypatch.setenv('OP_SOURCE_ROOT', str(resolved))
    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    monkeypatch.setattr(image_serving, '_configured_roots', lambda *_a, **_k: (resolved,))
    front = PhotoFront(resolved)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
    return front


def _content_of(data: bytes) -> ContentRef:
    """What the service itself would hash the bytes to."""
    from src.services.near_duplicates import content_key

    return content_key.content_ref_of(data)


#: The root name of the keys :class:`OfflinePhotos` makes (no deployment has a root of that name).
OFFLINE_ROOT = 'offline'


#: The :class:`OfflinePhotos` of the running test (set by its ``install``, undone by monkeypatch).
_ACTIVE: OfflinePhotos | None = None


def offline_file(data: bytes) -> PhotoFile:
    """The :class:`PhotoFile` of ``data`` written by the test's ``offline_photos`` fixture, for a
    test that hands the ingest service a photo's bytes: ``svc.ingest_one(offline_file(data), path)``."""
    if _ACTIVE is None:
        msg = 'offline_file needs the offline_photos fixture (pytest.mark.usefixtures)'
        raise RuntimeError(msg)
    return _ACTIVE.file(data)


def offline_files(photos: Sequence[bytes]) -> list[PhotoFile]:
    """:func:`offline_file` of each photo, in order."""
    return [offline_file(data) for data in photos]


class OfflinePhotos(FrontCalls):
    """Photos for the offline tier, which has no mounted photo roots: :meth:`file` writes the bytes
    to a temporary folder and names the file ``source/offline/<n>``, a key only :meth:`install`'s
    ``key_path`` resolves. It is also the front's client for the test."""

    def __init__(self, make_root: Callable[[], Path]) -> None:
        super().__init__()
        self._make_root = make_root
        self._root: Path | None = None  # made on the first photo
        self.paths: dict[str, Path] = {}

    def file(self, data: bytes) -> PhotoFile:
        if self._root is None:
            self._root = self._make_root()
        path = self._root / str(len(self.paths))
        path.write_bytes(data)
        key = f'source/{OFFLINE_ROOT}/{len(self.paths)}'
        self.paths[key] = path
        return PhotoFile(key, _content_of(data))

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_key_path = photo_path.key_path

        def key_path(key: str) -> Path:
            return self.paths[key] if key in self.paths else real_key_path(key)

        monkeypatch.setattr(photo_path, 'key_path', key_path)
        monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: self)
        monkeypatch.setattr('_content_fake._ACTIVE', self)
