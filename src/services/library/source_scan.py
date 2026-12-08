"""The ``library_source_scan`` job: a library's photos follow their files when a person moves, renames
or deletes them in the source folders (chapter 4, N10). Nothing under a source folder is written.

For each folder source the scan lists the file names under the root (names only; the walk of the
ingest) and reads the stored photos whose key starts with the root's key prefix, by keyset on
``photo_key``. A stored key with no file is a *gone* candidate, confirmed with one ``stat`` (a listing
that missed a file, a permission error and a symlink never make a photo missing); a listed file no
photo holds is an *unknown* one.

* A photo whose file is back is ``present`` again, but only when the bytes at its key fingerprint to its own
  ``content_sha256`` (:func:`verify_back`). Another file saved under a deleted photo's name is not that photo
  coming back: the photo stays ``missing`` and the file is one no photo holds. A photo with no stored hash
  cannot be checked and stays as it is.
* A file with the size of a gone photo is fingerprinted by the Rust front (``fingerprint``); the same
  SHA-256 as a gone photo means the file moved: the photo's ``storage_key`` and, when it names the old
  file, ``source_identifier`` are repointed together, under the photo lock and re-read under it, and
  only a key under a source root is touched. Two new files with one content repoint the photo to one
  of them; no photo is ever created here. The old key's exported sidecar is removed in the same
  transaction (``apply_repoints``).
* A gone photo no file took the place of is ``missing``. Its derived files, labels and rows stay.

**The unmounted root (ruling K3).** A root that is unreachable (not a directory, or outside every
configured root), or that lists no file while photos of it are ``present``, is skipped with no change
and named in the result's ``root_unmounted``. A source has no marker file (sources are read-only), so
the signal is the listing itself; the scan never marks a whole root missing.

After the repoints and the missing marks, :func:`record_scan_findings` writes the health report's findings from
what the scan holds (the files no photo holds, the photos with no file, the roots it could not reach); it changes
no photo and no file.

Photos only: videos and members keep the ``source_state`` the metadata scan gives them.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import UnservablePathError, file_key, key_path
from src.db.repos.library_files import photos_after
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_state import store_photo_states
from src.db.repos.photos import (
    Repoint,
    keys_still_held,
    load_photos,
    lock_storage_keys,
    photos_by_sha256,
    repoint_photos,
    set_source_state,
)
from src.db.repos.projects import get_by_id
from src.domain.sidecar_tags import sidecar_relative
from src.services.curation.bulk_ingest.sources import list_sources
from src.services.curation.bulk_ingest.walk import WalkStats, iter_image_paths
from src.services.jobs.bound import bound_job_project
from src.services.jobs.front_outage import through_front_outage
from src.services.library.health_report import (
    MissingPhoto,
    RootReading,
    record_scan_findings,
    source_prefix,
)
from src.services.library.source_edits import queue_edited_files
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import PhotoPathClient
    from src.db.repos.photos import PhotoRow
    from src.services.curation.bulk_ingest.sources import IngestSource
    from src.tasks.runtime.context import JobContext

CHUNK: Final = 500
STAT_CHUNK: Final = 2000
STEP_READ: Final = 'read'
STEP_REPOINT: Final = 'repoint'
PRESENT: Final = 'present'
MISSING: Final = 'missing'


@dataclass
class Tally:
    """What a scan did; ``failed`` files could not be fingerprinted and are tried again next scan."""

    repointed: int = 0
    missing: int = 0
    present_again: int = 0
    failed: int = 0
    edited: int = 0
    edits_queued: int = 0
    edit_runs: int = 0
    root_unmounted: list[str] = field(default_factory=list)

    def counters(self) -> dict[str, Any]:
        """The job's counters and result: what changed, and the roots that were left alone."""
        return {
            'repointed': self.repointed,
            'missing': self.missing,
            'present_again': self.present_again,
            'failed': self.failed,
            'edited': self.edited,
            'edits_queued': self.edits_queued,
            'edit_runs': self.edit_runs,
            'root_unmounted': list(self.root_unmounted),
        }


@dataclass(frozen=True)
class Root:
    name: str
    path: Path
    prefix: str
    extensions: frozenset[str]


@dataclass(frozen=True)
class Gone:
    """A stored photo whose key names no listed file."""

    photo_key: int
    key: str
    size: int
    state: str


@dataclass
class Reading:
    """One root read: ``unknown`` starts as the whole listing and loses every key a photo holds."""

    listing: frozenset[str]
    unknown: set[str] = field(init=False)
    gone: list[Gone] = field(default_factory=list)
    # photos not present whose key has a file: candidates until verify_back checks their own bytes
    back: dict[int, str] = field(default_factory=dict)
    shas: dict[int, bytes | None] = field(default_factory=dict)
    present_keys: set[str] = field(default_factory=set)
    holds_present: bool = False

    def __post_init__(self) -> None:
        self.unknown = set(self.listing)

    def take(self, rows: Iterable[PhotoRow]) -> None:
        for row in rows:
            self.holds_present |= row.source_state == PRESENT
            if row.source_state == PRESENT:
                self.present_keys.add(row.storage_key)
            else:
                self.shas[row.photo_key] = row.content_sha256
            if row.storage_key in self.listing:
                self.unknown.discard(row.storage_key)
                if row.source_state != PRESENT:
                    self.back[row.photo_key] = row.storage_key
            else:
                self.gone.append(
                    Gone(row.photo_key, row.storage_key, row.size_bytes, row.source_state)
                )


@dataclass(frozen=True)
class Move:
    """Every photo that held ``old_key`` (the frames of one file) and the key their file has now."""

    old_key: str
    new_key: str
    photo_keys: tuple[int, ...]


def list_root(root: Root, should_stop: object) -> frozenset[str] | None:
    """The keys of the files under ``root`` (blocking), or ``None`` when it is not a directory. A
    directory the walk could not read lists less; every key it then misses is confirmed by ``stat``."""
    if not root.path.is_dir():
        return None
    keys: set[str] = set()
    for path in iter_image_paths(
        root.path,
        root.extensions,
        stats=WalkStats(),
        should_stop=should_stop,  # type: ignore[arg-type]
    ):
        try:
            keys.add(file_key(str(path)))
        except UnservablePathError:
            continue
    return frozenset(keys)


def _stat_all(keys: Sequence[str]) -> dict[str, int | None]:
    """Size of each file, ``None`` when it does not exist; a key whose state cannot be read (a
    permission error) is left out, so the caller changes nothing for it."""
    found: dict[str, int | None] = {}
    for key in keys:
        try:
            found[key] = key_path(key).stat().st_size
        except (FileNotFoundError, NotADirectoryError):
            found[key] = None
        except (OSError, UnservablePathError):
            continue
    return found


def _under(key: str, prefixes: Sequence[str]) -> bool:
    return any(key.startswith(prefix) for prefix in prefixes)


def root_of(source: IngestSource) -> Root | None:
    """The root of a folder source, ``None`` when its path is outside every configured root."""
    if (prefix := source_prefix(source)) is None:
        return None
    return Root(
        source.name, Path(source.path), prefix, frozenset(e.lower() for e in source.extensions)
    )


async def _read_root(
    ctx: JobContext, client: PhotoPathClient, project_id: uuid.UUID, root: Root, tally: Tally
) -> Reading | None:
    """The stored photos of ``root`` against its files, or ``None`` when the root is skipped."""
    listing = await asyncio.to_thread(list_root, root, ctx.cancelled)
    if listing is None:
        tally.root_unmounted.append(root.name)
        return None
    reading = Reading(listing)
    after = 0
    while True:
        async with ctx.session() as session:
            page = await photos_after(session, project_id, after, key_prefix=root.prefix)
            rows = await load_photos(session, project_id, [key for key, _ in page])
        if not page:
            break
        after = page[-1][0]
        reading.take(rows)
    if not listing and reading.holds_present:
        tally.root_unmounted.append(root.name)
        return None
    await _confirm_gone(reading)
    await verify_back(client, reading, tally)
    return reading


async def verify_back(client: PhotoPathClient, reading: Reading, tally: Tally) -> None:
    """Keep as ``back`` only the photos whose file now holds their own bytes. The file at a key that
    holds other bytes joins ``unknown`` (unless a present photo holds the key); a file the front could
    not read changes nothing and is tried again next scan."""
    keys = sorted(set(reading.back.values()))
    found: dict[str, str] = {}
    unread: set[str] = set()
    for start in range(0, len(keys), CHUNK):
        chunk = keys[start : start + CHUNK]
        for key, answer in zip(chunk, await client.fingerprint(chunk), strict=True):
            if isinstance(answer, PhotoPathError):
                unread.add(key)
                tally.failed += 1
            else:
                found[key] = answer.sha256
    back: dict[int, str] = {}
    for photo_key, key in reading.back.items():
        sha = reading.shas.get(photo_key)
        if key in found and sha is not None and sha.hex() == found[key]:
            back[photo_key] = key
        elif key not in unread and key in reading.listing and key not in reading.present_keys:
            reading.unknown.add(key)
    reading.back = back


async def _confirm_gone(reading: Reading) -> None:
    """Keep as gone only the photos whose file a ``stat`` cannot find; a file that is there after all
    is present (``back`` when the photo held another state), an unreadable one changes nothing."""
    keys = sorted({g.key for g in reading.gone})
    sizes: dict[str, int | None] = {}
    for start in range(0, len(keys), STAT_CHUNK):
        sizes.update(await asyncio.to_thread(_stat_all, keys[start : start + STAT_CHUNK]))
    gone = []
    for g in reading.gone:
        if g.key not in sizes:
            continue
        if sizes[g.key] is None:
            gone.append(g)
        elif g.state != PRESENT:
            reading.back[g.photo_key] = g.key
    reading.gone = gone


async def _locked_current(
    session: AsyncSession,
    project_id: uuid.UUID,
    expected: dict[int, str],
    prefixes: Sequence[str],
) -> list[PhotoRow]:
    """Lock the photos (``FOR NO KEY UPDATE``, key order, rank 5) and read them again under the lock:
    the rows that still hold the key we found them at, under a source root. An erased photo is gone
    from the answer; a photo another writer repointed is left alone."""
    locked = await lock_photos(session, expected)
    rows = await load_photos(session, project_id, locked)
    return [
        r
        for r in rows
        if r.storage_key == expected[r.photo_key] and _under(r.storage_key, prefixes)
    ]


async def apply_repoints(
    session: AsyncSession,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    project_key: int,
    moves: Sequence[Move],
    prefixes: Sequence[str],
) -> int:
    """Repoint the photos of ``moves`` under their locks, in one statement; the number of photos
    repointed.

    An exported sidecar is named by the photo's key (``sidecars/<root>/<path>.xmp``), so a photo that
    follows its file would leave the sidecar of its old key behind, with its caption, keywords and place,
    for the next file at that path to inherit. The same transaction removes it, before the commit and
    through the front (the one writer of derived files, so nothing is written to a source folder). A
    failed call rolls the repoint back and the next scan retries it; a sidecar removed for a repoint
    that then fails to commit is only made again by the next export, from the database. A key another
    photo still holds (another frame of the file) keeps its sidecar.
    """
    target = {pk: move for move in moves for pk in move.photo_keys}
    # the folder-key locks first, as an ingest takes them (before the photo locks): an ingest of an edited file that
    # holds the old key and this repoint take turns, and the ingest re-reads the photo's key under its photo lock
    await lock_storage_keys(
        session, project_id, sorted({k for m in moves for k in (m.old_key, m.new_key)})
    )
    rows = await _locked_current(
        session, project_id, {pk: move.old_key for pk, move in target.items()}, prefixes
    )
    repoints = [
        Repoint(
            row.photo_key,
            target[row.photo_key].old_key,
            target[row.photo_key].new_key,
            str(key_path(target[row.photo_key].old_key)),
            str(key_path(target[row.photo_key].new_key)),
        )
        for row in rows
        if _under(target[row.photo_key].new_key, prefixes)
    ]
    done = await repoint_photos(session, project_id, repoints)
    # the new name is a file fact of the metadata utility rule: refold under the locks held above
    await store_photo_states(session, project_id, sorted(done))
    left = {r.old_key for r in repoints if r.photo_key in done}
    left -= await keys_still_held(session, project_id, sorted(left))
    if left:
        await client.forget_derived(project_key, paths=[sidecar_relative(k) for k in sorted(left)])
    return len(done)


async def apply_state(
    session: AsyncSession,
    project_id: uuid.UUID,
    expected: dict[int, str],
    prefixes: Sequence[str],
    state: str,
) -> int:
    """Set ``state`` on the photos that still hold their key, under their locks."""
    rows = await _locked_current(session, project_id, expected, prefixes)
    return await set_source_state(session, project_id, [r.photo_key for r in rows], state)


async def _set_states(
    ctx: JobContext,
    project_id: uuid.UUID,
    expected: dict[int, str],
    prefixes: Sequence[str],
    state: str,
) -> int:
    keys = sorted(expected)
    changed = 0
    for start in range(0, len(keys), CHUNK):
        chunk = {k: expected[k] for k in keys[start : start + CHUNK]}
        async with ctx.session() as session:
            changed += await apply_state(session, project_id, chunk, prefixes, state)
    return changed


async def _candidates(unknown: set[str], gone: Sequence[Gone]) -> list[str]:
    """The unknown files with the size of some gone photo (names and sizes only; the rest cannot be
    the moved file and is never read)."""
    wanted = {g.size for g in gone}
    ordered = sorted(unknown)
    found: list[str] = []
    for start in range(0, len(ordered), STAT_CHUNK):
        chunk = ordered[start : start + STAT_CHUNK]
        sizes = await asyncio.to_thread(_stat_all, chunk)
        found.extend(key for key in chunk if sizes.get(key) in wanted)
    return found


def _moves(
    fingerprints: dict[str, str],
    holders: dict[bytes, int],
    by_photo: dict[int, Gone],
    by_key: dict[str, list[Gone]],
    claimed: set[str],
) -> list[Move]:
    """``fingerprints`` is ``{new key: sha256 hex}`` and ``holders`` ``{sha256: photo_key}``. A gone
    photo takes the first (key order) file of its content; an old key is moved once."""
    moves: list[Move] = []
    for new_key, sha in sorted(fingerprints.items()):
        holder = holders.get(bytes.fromhex(sha))
        gone = by_photo.get(holder) if holder is not None else None
        if gone is None or gone.key in claimed or gone.key == new_key:
            continue
        claimed.add(gone.key)
        moves.append(Move(gone.key, new_key, tuple(sorted(g.photo_key for g in by_key[gone.key]))))
    return moves


async def _repoint(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    gone: Sequence[Gone],
    unknown: set[str],
    prefixes: Sequence[str],
    tally: Tally,
) -> set[str]:
    """Find the files the gone photos moved to and repoint the photos; the old keys repointed."""
    claimed: set[str] = set()
    if not gone or not unknown:
        return claimed
    by_photo = {g.photo_key: g for g in gone}
    by_key: dict[str, list[Gone]] = {}
    for g in gone:
        by_key.setdefault(g.key, []).append(g)
    candidates = await _candidates(unknown, gone)
    async with ctx.session() as session:
        record = await get_by_id(session, project_id)
    if record is None:
        msg = f'project {project_id} is gone'
        raise LookupError(msg)
    project_key = record.lock_key
    for start in range(0, len(candidates), CHUNK):
        if ctx.cancelled():
            break
        keys = candidates[start : start + CHUNK]
        fingerprints: dict[str, str] = {}
        for key, found in zip(keys, await client.fingerprint(keys), strict=True):
            if isinstance(found, PhotoPathError):
                tally.failed += 1
            else:
                fingerprints[key] = found.sha256
        async with ctx.session() as session:
            held = await photos_by_sha256(
                session, project_id, [bytes.fromhex(s) for s in fingerprints.values()]
            )
        moves = _moves(
            fingerprints, {sha: pk for sha, (pk, _) in held.items()}, by_photo, by_key, claimed
        )
        async with ctx.session() as session:
            tally.repointed += await apply_repoints(
                session, client, project_id, project_key, moves, prefixes
            )
        await ctx.progress(tally.repointed, len(candidates), STEP_REPOINT, tally.counters())
    return claimed


async def scan_sources(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    sources: Sequence[IngestSource],
) -> JobResult:
    """The scan of the given folder sources of one library."""
    tally = Tally()
    roots: list[Root] = []
    for source in sources:
        if (root := root_of(source)) is None:
            tally.root_unmounted.append(source.name)
        else:
            roots.append(root)
    gone: list[Gone] = []
    back: dict[int, str] = {}
    unknown: set[str] = set()
    prefixes: list[str] = []
    source_ids = {source.name: source.source_id for source in sources}
    read: list[tuple[RootReading, list[Gone]]] = []
    by_name = {source.name: source for source in sources}
    listed_present: list[tuple[IngestSource, list[str]]] = []
    for root in roots:
        if ctx.cancelled():
            return JobResult({'cancelled': True})
        if (reading := await _read_root(ctx, client, project_id, root, tally)) is None:
            continue
        prefixes.append(root.prefix)
        listed_present.append((by_name[root.name], sorted(reading.present_keys & reading.listing)))
        gone += reading.gone
        back |= reading.back
        unknown |= reading.unknown
        read.append(
            (
                RootReading(
                    root.name, root.prefix, root.path, source_ids[root.name], set(reading.unknown)
                ),
                list(reading.gone),
            )
        )
        await ctx.progress(len(gone), None, STEP_READ, tally.counters())
    tally.present_again += await _set_states(ctx, project_id, back, prefixes, PRESENT)
    moved = await _repoint(ctx, client, project_id, gone, unknown, prefixes, tally)
    if ctx.cancelled():
        return JobResult({'cancelled': True})
    lost = {g.photo_key: g.key for g in gone if g.state != MISSING and g.key not in moved}
    tally.missing += await _set_states(ctx, project_id, lost, prefixes, MISSING)
    for found, gone_here in read:
        found.missing = [MissingPhoto(g.photo_key, g.key) for g in gone_here if g.key not in moved]
    await record_scan_findings(ctx, project_id, [found for found, _ in read], tally.root_unmounted)
    for source, keys in listed_present:
        edits = await queue_edited_files(ctx, project_id, source, keys)
        tally.edited += edits.edited
        tally.edits_queued += edits.queued
        tally.edit_runs += edits.run_started
    return JobResult(tally.counters(), with_errors=tally.failed > 0)


async def run(ctx: JobContext) -> JobResult:
    """``library_source_scan``: every folder source of the project."""
    async with bound_job_project(ctx) as project_id:
        sources = [s for s in await list_sources() if s.backend == 'folder']
        return await through_front_outage(
            lambda: scan_sources(ctx, get_photo_path_client(), project_id, sources)
        )
