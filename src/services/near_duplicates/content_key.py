"""The exact duplicate key: ``imohash`` first, SHA-256 only to confirm, one ``image_contents`` row
per image.

``imohash`` (py-imohash: 16 KiB samples of the start, middle and end plus the size) is cheap and
is the key of every image. It is not a content identity (its README says not to use it for file
verification), so a second file that lands on a stored ``imohash`` is compared by SHA-256:

* no row has the ``imohash``: the file is new and its row is written with the SHA-256 the front
  already computed for it;
* a row has it: an equal stored SHA-256 is a duplicate of that image. A row stored before the
  SHA-256 was kept (chapter 2 wipes them) is filled first from its stored file (the Rust front
  hashes it: :meth:`~src.clients.photo_path.PhotoPathClient.fingerprint`);
* no SHA-256 is equal: an ``imohash`` collision. The file is a new image whose id derives from
  its SHA-256, and ``op_exact_key_imohash_collisions_total`` counts each one stored.

A file is described by a :class:`~src.domain.content_ref.ContentRef` (size, ``imohash`` and
SHA-256, hashed by the front), so no decision reads a photo's bytes.

The lookup and the insert are one transaction under ``pg_advisory_xact_lock`` on the project's
``imohash`` (:func:`src.db.repos.image_contents.lock_imohash`), so workers on any process meet
there and the second one is told which image holds the content instead of racing past an index
that has not refreshed (#358). A row is written before the images document it describes and is
removed when the image is deleted.

The core global index (``visual_search_global``) keeps its rows in the same table with no project
(``*_core`` functions, under ``core_tx``): it is the same decision under the same lock, except that
a core image's id is chosen by the caller, so a collision stores the new file under its own id.
The core API keeps its bytes: its functions take them and build the ``ContentRef`` themselves.
"""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from prometheus_client import Counter

from src.clients import photo_path
from src.core.logging import get_logger
from src.db.repos import image_contents as repo
from src.db.session import async_session_factory, core_tx, project_tx
from src.domain import content_ref
from src.domain.content_ref import ContentRef
from src.services.config_store.bound_project import bound_project_id
from src.utils.stage_timing import stage_timer


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


logger = get_logger(__name__)

IMOHASH_COLLISIONS = Counter(
    'op_exact_key_imohash_collisions_total',
    'Files whose imohash matched a stored image but whose SHA-256 did not (both are kept).',
)


class ContentKeyChangedError(ValueError):
    """The bytes resolved to another image id between the lookup and the claim (an ``imohash``
    collision that another writer stored in between): nothing was written, a retry resolves it."""


@dataclass(frozen=True)
class Verdict:
    """What the content key says about one file."""

    holder: str | None
    """The image that already holds these exact bytes, else ``None``."""
    key: str
    """The string a NEW image of these bytes derives its id from: the ``imohash``, or the
    SHA-256 after an ``imohash`` collision."""
    sha256: str | None
    """The SHA-256 a new row stores (the front computed it); ``None`` only on the core resolve,
    which has not hashed the bytes yet."""
    holder_path: str | None = None
    """Where the holder's bytes are stored (the core duplicate answer reports it)."""


def content_imohash(data: bytes) -> str:
    """Lowercase hex ``imohash`` of the bytes (32 characters)."""
    with stage_timer('hash', nbytes=len(data)):
        return content_ref.imohash_hex(data)


def content_sha256(data: bytes) -> str:
    """Lowercase hex SHA-256 of the whole byte string."""
    with stage_timer('hash', nbytes=len(data)):
        return content_ref.sha256_hex(data)


def content_ref_of(data: bytes) -> ContentRef:
    """:meth:`ContentRef.of_bytes` under the ``hash`` stage timer: the edge of a path that holds
    the bytes (the core API, the host stage's decode, a request that sent bytes)."""
    with stage_timer('hash', nbytes=len(data)):
        return ContentRef.of_bytes(data)


def content_image_id(key: str) -> str:
    """``sha256(key)[:32]``: the images-doc id every ingest path derives. It names the content,
    not the path, so the ``create`` of the images doc stays a second guard behind the
    ``image_contents`` row when copies race (#358)."""
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def read_stored_file(path: str) -> bytes | None:
    """The stored image's bytes, or ``None`` when its file cannot be read."""
    if not path:
        return None
    try:
        with stage_timer('file_read'):
            return Path(path).read_bytes()
    except OSError:
        return None


def _file_keys(rows: Sequence[repo.ContentRow]) -> list[tuple[repo.ContentRow, str]]:
    """Each row with the key of its stored file; a row whose path has no key cannot be confirmed."""
    keyed: list[tuple[repo.ContentRow, str]] = []
    for row in rows:
        try:
            keyed.append((row, photo_path.file_key(row.image_path)))
        except photo_path.UnservablePathError:
            logger.warning('content_key_stored_file_unverifiable', image_id=row.image_id)
    return keyed


async def _fill_sha256(session: AsyncSession, rows: list[repo.ContentRow]) -> None:
    """Record the SHA-256 of every row that has none, from its stored file, hashed by the front
    (one ``fingerprint`` call for all of them). New rows are written with their SHA-256, so this
    serves only rows stored before the key was kept.

    A row whose file is gone or no longer has the recorded size cannot be confirmed and stays
    empty. A row whose bytes equal another row's (two images stored before the key existed) keeps
    none either: the SHA-256 is unique, and the first row stands for the content.
    """
    empty = [r for r in rows if r.content_sha256 is None]
    if not empty:
        return
    keyed = await asyncio.to_thread(_file_keys, empty)
    if not keyed:
        return
    answers = await photo_path.get_photo_path_client().fingerprint([key for _, key in keyed])
    taken = {r.content_sha256 for r in rows if r.content_sha256}
    for (row, _), answer in zip(keyed, answers, strict=True):
        if isinstance(answer, photo_path.PhotoPathError) or answer.size != row.size_bytes:
            logger.warning('content_key_stored_file_unverifiable', image_id=row.image_id)
            continue
        sha = answer.sha256
        row.content_sha256 = sha
        if sha in taken:
            continue
        taken.add(sha)
        await repo.set_sha256(session, row.id, sha)


async def _verdict(
    session: AsyncSession, rows: list[repo.ContentRow], content: ContentRef
) -> Verdict:
    """The verdict for ``content`` given the content ``rows`` that share its ``imohash`` (read
    under the ``imohash`` lock)."""
    if not rows:
        return Verdict(None, content.imohash, content.sha256)
    await _fill_sha256(session, rows)
    for row in rows:
        if row.content_sha256 == content.sha256:
            return Verdict(row.image_id, content.imohash, content.sha256, row.image_path)
    return Verdict(None, content.sha256, content.sha256)


async def _decide(
    session: AsyncSession, project_id: uuid.UUID | None, content: ContentRef
) -> Verdict:
    """The verdict for ``content``; takes the project's ``imohash`` lock, so call it in a
    transaction that ends right after the insert it may be followed by."""
    await repo.lock_imohash(session, project_id, content.imohash)
    rows = await repo.rows_for_imohash(session, project_id, content.imohash)
    return await _verdict(session, rows, content)


async def resolve_many_bound(entries: Sequence[ContentRef]) -> list[Verdict]:
    """One verdict per file. One query finds the imohashes the project stores; only those files
    are compared, each in its own locked transaction."""
    if not entries:
        return []
    project_id = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        known = await repo.imohashes_with_rows(session, project_id, (c.imohash for c in entries))
    verdicts: list[Verdict] = []
    for content in entries:
        if content.imohash not in known:
            verdicts.append(Verdict(None, content.imohash, content.sha256))
            continue
        async with async_session_factory()() as session, project_tx(session, project_id):
            verdicts.append(await _decide(session, project_id, content))
    return verdicts


@dataclass(frozen=True)
class ContentClaim:
    """One image's claim on its content: what :func:`claim_bound` takes."""

    image_id: str
    image_path: str
    content: ContentRef

    @property
    def imohash(self) -> str:
        """The ``imohash`` the claim locks and is stored under."""
        return self.content.imohash


@dataclass(frozen=True)
class ClaimOutcome:
    """How one claim of :func:`claim_in_session` ended: stored now (both fields ``None``), held
    by another image (``holder``), or refused for this image alone (``error``)."""

    holder: str | None = None
    error: Exception | None = None
    """Why this image alone was refused (the content key's own refusals, or the database)."""


async def claim_in_session(
    session: AsyncSession, project_id: uuid.UUID, claims: Sequence[ContentClaim]
) -> list[ClaimOutcome]:
    """:func:`claim_bound` for several images in the caller's transaction: the same decision and
    the same answers, one outcome per claim in order, and a refused claim never touches the others.

    The ``imohash`` locks of all claims are taken first, in sorted order (a transaction that takes
    several advisory locks takes them in one order everywhere, so concurrent batches cannot wait
    on each other in a cycle: https://www.postgresql.org/docs/18/explicit-locking.html, "Deadlocks"),
    the rows of all of them are read in one query and the new rows are inserted in one statement.
    The claims must have distinct ``imohash`` values: copies of one content are decided one after
    the other, never in one call.
    """
    imohashes = [c.imohash for c in claims]
    if len(set(imohashes)) != len(imohashes):
        msg = 'a batch claims each imohash once'
        raise ValueError(msg)
    await repo.lock_imohashes(session, project_id, sorted(imohashes))
    rows = await repo.rows_for_imohashes(session, project_id, imohashes)
    outcomes: list[ClaimOutcome | None] = [None] * len(claims)
    staged: list[tuple[int, repo.NewContent, Verdict]] = []
    for i, claim in enumerate(claims):
        verdict = await _verdict(session, rows[claim.imohash], claim.content)
        if verdict.holder is not None:
            outcomes[i] = ClaimOutcome(holder=verdict.holder)
        elif content_image_id(verdict.key) != claim.image_id:
            msg = f'image {claim.image_id} no longer names these bytes (imohash collision stored first)'
            outcomes[i] = ClaimOutcome(error=ContentKeyChangedError(msg))
        else:
            new = repo.NewContent(
                claim.imohash,
                verdict.sha256,
                claim.image_id,
                claim.image_path,
                claim.content.size,
            )
            staged.append((i, new, verdict))
    inserted = await repo.insert_contents(session, project_id, [new for _, new, _ in staged])
    for i, new, verdict in staged:
        holder: str | None = None
        if new.image_id not in inserted:  # a retry of this image's own row, or a taken SHA-256
            try:
                holder = await repo.insert_content(
                    session,
                    project_id,
                    imohash=new.imohash,
                    sha256=new.sha256,
                    image_id=new.image_id,
                    image_path=new.image_path,
                    size_bytes=new.size_bytes,
                )
            except repo.ContentKeyConflictError as exc:
                outcomes[i] = ClaimOutcome(error=exc)
                continue
        if holder is None and verdict.key != new.imohash:
            IMOHASH_COLLISIONS.inc()
            logger.warning(
                'exact_key_imohash_collision', imohash=new.imohash, image_id=new.image_id
            )
        outcomes[i] = ClaimOutcome(holder=holder)
    return [o for o in outcomes if o is not None]


async def claim_bound(image_id: str, image_path: str, content: ContentRef) -> str | None:
    """Store the content for ``image_id``; ``None`` when stored now, else the holder's image id.

    One claim of :func:`claim_in_session` in its own transaction. Raises
    :class:`ContentKeyChangedError` when ``image_id`` is not the id this content now derives (an
    ``imohash`` collision stored by another writer since the lookup).
    """
    project_id = await bound_project_id()
    claim = ContentClaim(image_id, image_path, content)
    async with async_session_factory()() as session, project_tx(session, project_id):
        [outcome] = await claim_in_session(session, project_id, [claim])
    if outcome.error is not None:
        raise outcome.error
    return outcome.holder


async def record_copy_bound(
    imohash_hex: str, image_id: str, image_path: str, size: int, sha256: str | None = None
) -> None:
    """Record the content of an image a combine copied under its own id (it names the path,
    not the content), so a later ingest of the same file finds it. No bytes are read. The caller
    passes ``sha256`` when it knows it (a kept original's key is its SHA-256); without it the
    SHA-256 stays empty until an ``imohash`` match needs it. A resumed chunk records it again
    as a no-op; the insert takes the same ``imohash`` lock as every claim."""
    project_id = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        await repo.lock_imohash(session, project_id, imohash_hex)
        await repo.insert_content(
            session,
            project_id,
            imohash=imohash_hex,
            sha256=sha256,
            image_id=image_id,
            image_path=image_path,
            size_bytes=size,
        )


async def release_bound(image_ids: Iterable[str]) -> int:
    """Forget the contents of deleted (or never written) images of the bound project."""
    ids = list(image_ids)
    if not ids:
        return 0
    project_id = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        return await repo.release_contents(session, project_id, ids)


# --- The core global index: the same key, rows with no project ---------------------------------


@dataclass(frozen=True)
class CoreEntry:
    """One core image to claim: its ``imohash``, the caller's image id, where it is stored (a
    label: the API keeps no copy of an upload), and the bytes."""

    imohash: str
    image_id: str
    image_path: str
    data: bytes


@dataclass(frozen=True)
class CoreClaims:
    """The outcome of one batch of claims; an image in neither map was stored."""

    duplicates: dict[str, Verdict]
    """Image id to the verdict that names the image already holding these exact bytes."""
    conflicts: dict[str, str]
    """Image id to why it was refused: the id already holds other bytes."""


@asynccontextmanager
async def _core_session() -> AsyncIterator[AsyncSession]:
    async with async_session_factory()() as session, core_tx(session, 'core exact content key'):
        yield session


async def resolve_many_core(entries: Sequence[tuple[str, bytes]]) -> list[Verdict]:
    """:func:`resolve_many_bound` for the core index: one verdict per ``(imohash, bytes)``."""
    if not entries:
        return []
    async with _core_session() as session:
        known = await repo.imohashes_with_rows(session, None, (h for h, _ in entries))
    verdicts: list[Verdict] = []
    for imohash_hex, data in entries:
        if imohash_hex not in known:
            verdicts.append(Verdict(None, imohash_hex, None))
            continue
        content = await asyncio.to_thread(content_ref_of, data)
        async with _core_session() as session:
            verdicts.append(await _decide(session, None, content))
    return verdicts


async def claim_many_core(entries: Sequence[CoreEntry]) -> CoreClaims:
    """Store the content of each core image in one transaction, in ``imohash`` order (so two
    concurrent batches never wait on each other in a cycle), under each ``imohash`` lock.

    The core API keeps no copy of an upload, so a stored row could never be confirmed later from
    its file: the SHA-256 of every new core image is computed here, from the bytes in hand, and
    stored with its row. A duplicate within the batch is found the same way: the first of two
    equal files inserts its row and the second sees it.
    """
    if not entries:
        return CoreClaims({}, {})
    contents = await asyncio.to_thread(lambda: [content_ref_of(e.data) for e in entries])
    duplicates: dict[str, Verdict] = {}
    conflicts: dict[str, str] = {}
    async with _core_session() as session:
        for i in sorted(range(len(entries)), key=lambda n: contents[n].imohash):
            entry, content = entries[i], contents[i]
            verdict = await _decide(session, None, content)
            if verdict.holder is not None:
                duplicates[entry.image_id] = verdict
                continue
            try:
                holder = await repo.insert_content(
                    session,
                    None,
                    imohash=content.imohash,
                    sha256=content.sha256,
                    image_id=entry.image_id,
                    image_path=entry.image_path,
                    size_bytes=content.size,
                )
            except repo.ContentKeyConflictError as exc:
                conflicts[entry.image_id] = str(exc)
                continue
            if holder is not None:  # the image's own row, from a retry: it is stored already
                duplicates[entry.image_id] = Verdict(
                    holder, content.imohash, content.sha256, entry.image_path
                )
            elif verdict.key != content.imohash:
                IMOHASH_COLLISIONS.inc()
                logger.warning(
                    'exact_key_imohash_collision', imohash=content.imohash, image_id=entry.image_id
                )
    return CoreClaims(duplicates, conflicts)


async def release_core(image_ids: Iterable[str]) -> int:
    """Forget the contents of deleted (or never indexed) core images."""
    ids = list(image_ids)
    if not ids:
        return 0
    async with _core_session() as session:
        return await repo.release_contents(session, None, ids)
