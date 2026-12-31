"""Split-assignment, atomic-write and image-copy helpers shared by the
curation dataset exporters.

Both exporters (:mod:`src.services.curation.export` and
:mod:`src.services.curation.export_single_class`) import these building
blocks directly, so they share one sampler, one splitter, one image-copy stage
and one atomic-write primitive rather than growing divergent copies.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess  # nosec B404 - only used with a fixed argv + resolved executable, see _code_sha
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.clients import photo_path_keys
from src.clients.exiftool_client import ExifToolError, get_exiftool_client
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.clients.storage.scratch import remove_inside
from src.config.env import env_optional_str
from src.config.project_context import current_project_key
from src.config.projects import EXPORTS_DIR
from src.config.storage import scratch_exports_dir, storage_root_paths, store_is_bucket
from src.core.logging import get_logger
from src.domain.storage_keys import STORE_ROOT, parse_key, store_kind_key
from src.schemas.curation.exports import ExportRef
from src.services.curation.derived_files import (
    CropCut,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_keys,
    derived_bytes,
)
from src.services.curation.export_models import ARTIFACT_FILENAMES, MANIFEST_FILENAME
from src.utils.task_group import run_all


if TYPE_CHECKING:
    import random
    from collections.abc import Callable, Iterable, Sequence

    from src.clients.storage.roots import RootedStore
    from src.services.classes.registry import RegistryClassEntry


logger = get_logger(__name__)


@dataclass
class _ExportRow:
    """One label row scrolled off the items index, en route to a label file.

    Structurally satisfies ``src.services.near_duplicates.collapse.CollapsibleRow``
    (``image_id`` + ``has_test_crop``) so the same row objects can be
    handed straight to :func:`~src.services.near_duplicates.collapse.collapse_near_duplicates`.
    """

    item_id: str
    image_id: str
    image_path: str
    bbox_norm: list[float]
    class_id: int
    class_name: str
    # Named to match CollapsibleRow's protocol attribute directly
    # (rather than a differently-named field + an adapter property) -- this
    # is also this export's frozen ``test_holdout`` flag: a row with
    # has_test_crop=True forces its whole split group (its source image) to
    # 'test'.
    has_test_crop: bool = False
    export_class_id: int = -1
    # Dataset-import provenance: the split the frame was filed under
    # and the stem its label file had in the export it was imported from.
    dataset_split: str | None = None
    import_source_stem: str | None = None
    # The integer key of the photo: an export records the photos it holds by it.
    photo_key: int | None = None


def hash_split(key: str, seed: int, train_ratio: float, val_ratio: float) -> str:
    """Deterministic ``(seed, key)`` -> ``{'train','val','test'}`` bucket.

    Stable across export re-runs with the same seed. Retained as a
    standalone primitive (used by :func:`stratified_split` for its
    per-stratum ordering key) and for any caller that only needs a single
    unstratified bucket assignment.
    """
    digest = hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    if frac < train_ratio:
        return 'train'
    if frac < train_ratio + val_ratio:
        return 'val'
    return 'test'


def even_stratified_sample[T](
    rows: list[T], n: int | None, key_fn: Callable[[T], str], rng: random.Random
) -> list[T]:
    """Round-robin cap ``rows`` to ~``n`` with EVEN per-stratum representation.

    A *sampler*, not a splitter — the counterpart to :func:`stratified_split`,
    which answers a different question (which split does each kept row land
    in). Each stratum (the ``key_fn`` value, e.g. an item's class id)
    contributes one row per pass, so small strata survive a cap intact and
    large strata are the ones trimmed. Plain ``rows[:n]`` truncation instead
    lets whatever sorts first monopolize the budget and can drop a rare
    stratum entirely.

    Args:
        rows: Candidate rows to sample from.
        n: Target count. ``None`` or ``>= len(rows)`` keeps everything.
        key_fn: Maps a row to its stratum key.
        rng: Seeded RNG, so the same export seed reproduces the same sample.

    Returns:
        At most ``n`` rows, every non-empty stratum represented as long as
        ``n >= `` the number of strata.
    """
    if n is None or n >= len(rows):
        return list(rows)
    if n <= 0:
        return []
    buckets: dict[str, list[T]] = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    order = list(buckets)
    rng.shuffle(order)  # no key-order bias on the final, partial pass
    picked: list[T] = []
    while len(picked) < n:
        progressed = False
        for key in order:
            bucket = buckets[key]
            if bucket:
                picked.append(bucket.pop())
                progressed = True
                if len(picked) >= n:
                    break
        if not progressed:  # pragma: no cover - unreachable: n < len(rows)
            break
    return picked


def label_content_sha(
    export_dir: Path,
    class_names: Sequence[str] | None = None,
    *,
    truncate: int | None = 16,
    split: str | None = None,
) -> str:
    """Checksum over the exported label *content* (not just item identity).

    Hashes sorted ``(relative label path, sha256(file bytes))`` pairs, so
    two exports agree only if the same frames, in the same splits, AND
    the same boxes were written. A checksum over item ids alone (the
    dropped ``dataset_checksum``) called two datasets identical after a
    split reassignment or a corrected box — exactly the changes a
    training lineage most needs to see. The relative path includes the
    split directory (``labels/<split>/...``), so moving an item between
    splits changes the digest even when its label bytes don't.

    Label files only carry dense integer class ids, not names, so two
    exports with byte-identical label files but a different class map
    (e.g. a registry rename with no id change, or a differently-ordered
    ``names:`` list) would otherwise collide. Pass ``class_names`` (the
    export's ordered id -> name list) to fold that into the digest too;
    callers whose class map can never vary independently of the label
    bytes (or that don't need the distinction) may omit it.

    ``truncate`` (default 16 hex chars) is enough that an accidental
    collision is not a practical concern while staying short enough to
    read in a log line or a manifest diff; pass ``None`` for the full
    64-char sha256 hex digest.

    ``split=None`` (default) hashes every label file under ``labels/``.
    ``split='test'`` scopes the hash to ``labels/test/`` only, and -- with
    ``class_names=None`` and the default ``truncate=16`` -- is then
    byte-for-byte identical to
    :func:`scripts.curation.bakeoff.freeze.test_sha`. That parity is what
    lets the trainer-side lock file and this exporter's own
    ``test_label_sha`` manifest field agree on the same value without
    either importing the other; it only holds when ``class_names`` is
    omitted, since ``freeze.test_sha`` never folds class names in.
    """
    labels_dir = (export_dir / 'labels' / split) if split else (export_dir / 'labels')
    if not labels_dir.is_dir():
        return ''
    h = hashlib.sha256()
    for path in sorted(labels_dir.rglob('*.txt')):
        rel = path.relative_to(export_dir).as_posix()
        h.update(rel.encode('utf-8'))
        h.update(b'\0')
        h.update(hashlib.sha256(path.read_bytes()).hexdigest().encode('ascii'))
        h.update(b'\n')
    if class_names is not None:
        h.update(b'\0names\0')
        for name in class_names:
            h.update(name.encode('utf-8'))
            h.update(b'\n')
    digest = h.hexdigest()
    return digest[:truncate] if truncate else digest


def frozen_sha_of_names(names: Iterable[str]) -> str:
    """The test-split identity digest over label file names (``''`` for none).
    Shared by :func:`frozen_test_sha_of` (the names on disk) and
    :func:`source_frozen_test_sha` (the names the frames had in the export
    they were imported from), so the two can only agree by construction."""
    ordered = sorted(names)
    if not ordered:
        return ''
    h = hashlib.sha256()
    for name in ordered:
        h.update(name.encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()[:16]


def frozen_test_sha_of(export_dir: Path) -> str:
    """Checksum over the test split's *identity* — which frames are in it.

    Deliberately filenames only, not content: the guarantee being made is
    "the held-out evaluation set is the same set of frames as last time",
    which must keep holding after a label correction inside the test set.
    Content changes there are caught by ``test_label_sha``
    (:func:`label_content_sha` with ``split='test'``) instead. Returns
    ``''`` when there is no test split.
    """
    test_labels = export_dir / 'labels' / 'test'
    if not test_labels.is_dir():
        return ''
    return frozen_sha_of_names(p.name for p in test_labels.glob('*.txt'))


def source_frozen_test_sha(test_stems: Iterable[str | None], fallback_stems: Iterable[str]) -> str:
    """:func:`frozen_test_sha_of`'s digest over the test rows' *source* stems.

    ``test_stems`` are the ``import_source_stem`` of each test row (``None``
    when the row was never imported); a row without one contributes its own
    written stem from ``fallback_stems`` (same order). ``''`` unless at least
    one test row carries an imported stem: then a re-export of an imported
    dataset reproduces the source manifest's ``frozen_test_sha`` although the
    label files are named by this project's own ids.
    """
    stems = list(test_stems)
    if not any(stems):
        return ''
    return frozen_sha_of_names(
        f'{stem or own}.txt' for stem, own in zip(stems, fallback_stems, strict=True)
    )


def _build_export_id_map(classes: list[RegistryClassEntry]) -> dict[int, int]:
    """Registry ``class_id`` -> contiguous dense export id (0-indexed).

    Deprecated classes are skipped entirely — they never occupy a dense
    slot. Order is ascending registry ``class_id``, so the mapping only
    changes when the live registry's set of non-deprecated classes
    changes, not on export-to-export scroll-order noise (the previous
    behavior assigned dense ids in first-seen scroll order, which was
    silently non-deterministic).
    """
    live_ids = sorted(c.class_id for c in classes if not c.deprecated)
    return {registry_id: dense_id for dense_id, registry_id in enumerate(live_ids)}


def _remap_rows_to_export_ids(rows: list[_ExportRow], id_map: dict[int, int]) -> list[_ExportRow]:
    """Apply ``id_map`` to every row's ``class_id``, in place.

    Rows whose ``class_id`` has no entry in ``id_map`` (deprecated or
    otherwise not in the live registry) are dropped — there is no valid
    dense id to write into a label file for them.
    """
    kept: list[_ExportRow] = []
    for row in rows:
        dense = id_map.get(row.class_id)
        if dense is None:
            logger.warning(
                'export_row_dropped_unmapped_class',
                item_id=row.item_id,
                class_id=row.class_id,
            )
            continue
        row.export_class_id = dense
        kept.append(row)
    return kept


def _resolve_source_path(storage_key: str) -> Path | None:
    """The file of a photo's storage key (``source/...`` or ``store/projects/<key>/originals/...``),
    resolved as the image server resolves it (:func:`src.clients.photo_path_keys.key_path`).

    Returns ``None`` (never raises) for a key that names no configured root or no file: a missing
    source image skips that one file's pixel copy, not the export (its labels are already written).
    """
    if store_is_bucket() and storage_key.startswith(f'{STORE_ROOT}/'):
        # A stored original of a bucket has no file: the key goes on as the job's source (see
        # ``is_stored_original``) and the copy step fetches it. Its absence is that image's failure.
        try:
            parse_key(storage_key)
        except ValueError:
            return None
        return Path(storage_key)
    try:
        path = photo_path_keys.key_path(storage_key)
    except (photo_path_keys.UnservablePathError, RootNotConfiguredError):
        return None
    return path if path.is_file() else None


def is_stored_original(src: str) -> bool:
    """Whether an :class:`ImageJob` source is the key of a stored original of a bucket (``store/...``),
    not a file path. Paths of files are absolute, so the two never meet."""
    return store_is_bucket() and src.startswith(f'{STORE_ROOT}/')


@dataclass(frozen=True)
class ImageJob:
    """One image of an export: the source file, the copy to write, the photo's wire id (the key of
    its derived files) and, for a crop export, the normalised box to cut out."""

    src: str
    dest: str
    image_id: str
    box: tuple[float, float, float, float] | None = None


def plan_picture(
    storage_key: str,
    folder: Path,
    stem: str,
    image_id: str,
    *,
    suffix: str | None = None,
    box: tuple[float, float, float, float] | None = None,
) -> ImageJob | None:
    """The copy of one picture to ``<folder>/<stem><suffix>`` (the source's suffix by default);
    ``None``, logged, when the source cannot be found."""
    source = _resolve_source_path(storage_key)
    if source is None:
        logger.warning('export_source_image_unresolved', image_id=image_id, image_path=storage_key)
        return None
    dest = folder / f'{stem}{suffix or source.suffix or ".jpg"}'
    # A named folder built again may hold an earlier copy: a file there afterwards is this run's.
    dest.unlink(missing_ok=True)
    return ImageJob(str(source), str(dest), image_id, box)


def has_picture(job: ImageJob | None) -> bool:
    """Whether the copy of :func:`plan_picture` is on disk (ask after the copy step)."""
    return job is not None and Path(job.dest).is_file()


_WHOLE_FRAME = (0.0, 0.0, 1.0, 1.0)
_CopyOutcome = tuple[str, str | None]


def _copy_file(job: ImageJob, strip_gps: bool) -> _CopyOutcome:
    """Copy the file as it is (blocking); ``(dest, error)``, ``error`` None on success.

    ``strip_gps`` (a ``drop`` project's export) makes it a lossless ExifTool write without the GPS
    tags; a failed strip fails that image, it never falls back to a plain copy."""
    try:
        Path(job.dest).parent.mkdir(parents=True, exist_ok=True)
        if strip_gps:
            Path(job.dest).unlink(missing_ok=True)
            get_exiftool_client().strip_gps(job.src, job.dest)
        else:
            shutil.copyfile(job.src, job.dest)
    except OSError as exc:
        # A file at the destination means the picture is there: a half copy must not stay.
        Path(job.dest).unlink(missing_ok=True)
        return job.dest, str(exc)
    except ExifToolError as exc:
        Path(job.dest).unlink(missing_ok=True)
        return job.dest, str(exc)
    return job.dest, None


def _write_derived(keys: Sequence[str], dests: Sequence[str]) -> list[_CopyOutcome]:
    """Write each derived file's bytes to its copy (blocking)."""
    outcomes: list[_CopyOutcome] = []
    for key, dest in zip(keys, dests, strict=True):
        try:
            data = derived_bytes(key)
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(data)
        except OSError as exc:
            Path(dest).unlink(missing_ok=True)
            outcomes.append((dest, str(exc)))
        else:
            outcomes.append((dest, None))
    return outcomes


async def _copy_photo(jobs: Sequence[ImageJob], max_side: int) -> list[_CopyOutcome]:
    """The cuts of one photo: one ``crop_store_keys`` call, then each file written to its copy.
    A photo that cannot be cut fails its images only; ``DerivedBusyError`` is not caught."""
    src = jobs[0].src
    photo = DerivedPhoto(
        jobs[0].image_id, src, storage_key=src if is_stored_original(src) else None
    )
    cuts = [CropCut(job.box or _WHOLE_FRAME, max_side=max_side) for job in jobs]
    try:
        keys = await crop_store_keys(photo, cuts)
    except (FileNotFoundError, DerivedRenderError, ValueError, OSError) as exc:
        return [(job.dest, f'{job.src}: {exc}') for job in jobs]
    return await asyncio.to_thread(_write_derived, keys, [job.dest for job in jobs])


async def copy_image_jobs(
    jobs: Sequence[ImageJob], *, max_side: int, max_workers: int, strip_gps: bool = False
) -> dict[str, Any]:
    """Write the copy of every job; returns the manifest's ``image_copy`` block.

    A job with no box and no ``max_side`` is a file copy. Any other is the engine's cut of the
    photo (the whole frame, or the box) with its long side at most ``max_side`` (0 = the source
    size): the crops of one photo are one engine call and the derived file is what is written, so
    no picture is decoded here. At most ``max_workers`` copies run at once.
    """
    if not jobs:
        return {'attempted': 0, 'copied': 0, 'failed': 0, 'errors': []}
    gate = asyncio.Semaphore(max_workers)

    async def one_copy(job: ImageJob) -> list[_CopyOutcome]:
        async with gate:
            return [await asyncio.to_thread(_copy_file, job, strip_gps)]

    async def one_photo(group: list[ImageJob]) -> list[_CopyOutcome]:
        async with gate:
            return await _copy_photo(group, max_side)

    plain = [job for job in jobs if job.box is None and max_side == 0]
    by_photo: dict[str, list[ImageJob]] = {}
    for job in jobs:
        if job.box is not None or max_side > 0:
            by_photo.setdefault(job.image_id, []).append(job)
    work = [one_copy(job) for job in plain] + [one_photo(g) for g in by_photo.values()]
    outcomes = [o for batch in await run_all(work) for o in batch]
    errors = [error for _dest, error in outcomes if error]
    return {
        'attempted': len(jobs),
        'copied': len(outcomes) - len(errors),
        'failed': len(errors),
        'errors': errors[:20],
    }


def exports_key(*parts: str, project_key: int | None = None) -> str:
    """The key of a project's exports folder (the bound project's by default), or of a part below it."""
    key = current_project_key() if project_key is None else project_key
    return store_kind_key(str(key), EXPORTS_DIR, *parts)


def export_store() -> RootedStore:
    """The deployment's rooted store, the one every export step reads and writes through."""
    return build_rooted_store(storage_root_paths())


def export_path(key: str, *, write: bool = False) -> Path:
    """The disk path of an export key: its place in the local store; with a bucket store its place in
    the scratch folder where exports are built (the bucket holds only finished exports, and has no
    path)."""
    if not store_is_bucket():
        return export_store().local_path_for(key, write=write)
    parts = parse_key(key).parts
    if len(parts) < 4 or parts[0] != 'projects' or parts[2:4] != ('derived', EXPORTS_DIR):
        raise ValueError(f'not an export key: {key!r}')
    return scratch_exports_dir(int(parts[1])).joinpath(*parts[4:])


class ExportNotFoundError(LookupError):
    """A ref names no export folder under the project's exports folder."""


def resolve_export(ref: ExportRef, *, project_key: int | None = None) -> Path:
    """The folder of ``ref`` under the project's exports folder (the bound project's by default).

    Only a real export version is answered: a directory (neither it nor its profile folder a
    symlink) inside the exports folder that holds a ``manifest.json``. The client never builds a
    path; anything else is :class:`ExportNotFoundError`. With a bucket the export is a manifest
    object under its prefix and the answer is the logical path ``<exports folder>/<name>`` (the
    scratch build path; it holds nothing once the export was uploaded: readers go through
    :mod:`src.services.curation.export_fetch`). Blocking file checks and store requests: async
    callers run this in ``asyncio.to_thread``.
    """
    root = export_path(exports_key(project_key=project_key))
    names = (ref.export_name,) if ref.profile_name is None else (ref.profile_name, ref.export_name)
    where = '/'.join(names)
    store = export_store()
    if store.remote(STORE_ROOT):
        manifest_key = exports_key(*names, ARTIFACT_FILENAMES['manifest'], project_key=project_key)
        if not store.exists(manifest_key):
            raise ExportNotFoundError(where)
        return root.joinpath(*names)
    folder = root
    for name in names:
        folder = folder / name
        if folder.is_symlink():
            raise ExportNotFoundError(where)
    if not folder.is_dir() or not folder.resolve().is_relative_to(root.resolve()):
        raise ExportNotFoundError(where)
    if not (folder / ARTIFACT_FILENAMES['manifest']).is_file():
        raise ExportNotFoundError(where)
    return folder


def export_ref_of(folder: Path) -> ExportRef:
    """The ref of an export folder of the bound project: depth one is multi-class, depth two is
    a single-class profile's version. The inverse of :func:`resolve_export`."""
    root = export_path(exports_key()).resolve()
    relative = folder.resolve().relative_to(root).parts
    if len(relative) == 1:
        return ExportRef(export_name=relative[0])
    if len(relative) == 2:
        return ExportRef(profile_name=relative[0], export_name=relative[1])
    msg = f'{folder} is not an export folder of this project'
    raise ValueError(msg)


def allocate_export_dir(parent_key: str, now: datetime) -> str:
    """Claim a new auto-named export folder under ``parent_key``; returns its key.

    The name is the UTC timestamp (``%Y%m%dT%H%M%SZ``, the shape
    ``export_retention`` recognises). Two exports started in the same second
    would otherwise share one directory and the second would overwrite the
    first's labels and manifest, so the clock is advanced a second at a time
    until ``mkdir`` claims a directory that did not exist. With a bucket the claim is made in the
    scratch folder, and a name that already has objects in the bucket is taken too.
    """
    store = export_store()
    in_bucket = store.remote(STORE_ROOT)
    while True:
        key = f'{parent_key}/{now.strftime("%Y%m%dT%H%M%SZ")}'
        candidate = export_path(key, write=True)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        if in_bucket and store.list_prefix(key):
            now += timedelta(seconds=1)
            continue
        try:
            candidate.mkdir()
        except FileExistsError:
            now += timedelta(seconds=1)
            continue
        return key


class ExportNameTakenError(Exception):
    """The name a person chose holds an export, or what an unfinished one left."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f'an export named {name!r} already exists or was left unfinished; choose another name'
        )


def claim_export_dir(parent_key: str, custom_key: str | None, now: datetime) -> str:
    """The key of the folder a new export is built in: ``custom_key`` (a name the person chose), else
    a fresh timestamped one under ``parent_key`` (:func:`allocate_export_dir`).

    A name already in use is refused (:class:`ExportNameTakenError`): building over an export takes
    the pictures from under a training that reads it. A local folder of that name takes it. With a
    bucket a finished export (its manifest, sent last) takes it; what a crashed run left there or in
    the scratch folder is cleared."""
    if custom_key is None:
        return allocate_export_dir(parent_key, now)
    store = export_store()
    folder = export_path(custom_key, write=True)
    name = custom_key.rsplit('/', 1)[-1]
    if store.remote(STORE_ROOT):
        if store.exists(f'{custom_key}/{MANIFEST_FILENAME}'):
            raise ExportNameTakenError(name)
        remove_inside(folder)
        return custom_key
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError:
        raise ExportNameTakenError(name) from None
    return custom_key


def atomic_write_text(path: Path, payload: str) -> None:
    """tmp-write + fsync + rename.

    Never leaves a partially-written file visible to a concurrent reader
    (e.g. a preflight scan reading ``manifest.json`` while an export
    rewrites it).
    """
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    with tmp_path.open('w', encoding='utf-8') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def atomic_symlink_flip(symlink_path: Path, target: Path) -> None:
    """Point ``symlink_path`` at ``target`` via a write-then-rename.

    A reader that resolves the link mid-flip always sees either the old
    or the new target, never a missing/half-written symlink. The tmp name
    carries the pid so two processes flipping the same link concurrently
    can't clobber each other's staging entry.

    a relative, non-absolute
    ``target`` (e.g. ``data/exports/20260925T143527Z``, from the default
    relative export root such as ``./data/projects/default/exports``) used to be passed straight
    to ``symlink_to`` verbatim. Symlink targets resolve relative to the
    *link's own directory*, not the process cwd -- so
    ``data/exports/current`` ended up pointing at
    ``data/exports/data/exports/20260925T143527Z``, a path that doesn't
    exist, and every export-artifact download 404'd. When ``target`` sits
    directly inside ``symlink_path``'s parent (the normal case: both are
    ``<export_root>/<name>``), link with just the sibling name so the
    symlink stays valid even if the export root is bind-mounted at a
    different absolute path inside a container than on the host. Anywhere
    else, resolve ``target`` to an absolute path so the link is still
    correct regardless of the reader's cwd.
    """
    symlink_path.parent.mkdir(parents=True, exist_ok=True)
    target = Path(target)
    if target.parent.resolve() == symlink_path.parent.resolve():
        link_target: Path = Path(target.name)
    else:
        link_target = target.resolve()
    tmp_symlink = symlink_path.with_name(f'.{symlink_path.name}.tmp.{os.getpid()}')
    if tmp_symlink.exists() or tmp_symlink.is_symlink():
        tmp_symlink.unlink()
    tmp_symlink.symlink_to(link_target, target_is_directory=True)
    tmp_symlink.replace(symlink_path)


def _code_sha() -> str:
    """Best-effort code provenance for the manifest.

    ``OP_BUILD_SHA`` lets a container image built outside a git checkout
    (no ``.git`` dir) still stamp a real commit sha baked in at build
    time; falls back to a live ``git rev-parse HEAD`` in a dev checkout,
    and to ``'unknown'`` if neither is available.
    """
    override = env_optional_str('OP_BUILD_SHA')
    if override:
        return override
    git_bin = shutil.which('git')
    if not git_bin:
        return 'unknown'
    try:
        out = subprocess.run(  # nosec B603 B607 - fixed argv, resolved executable, no user input
            [git_bin, 'rev-parse', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return 'unknown'


__all__ = [
    'atomic_symlink_flip',
    'atomic_write_text',
    'even_stratified_sample',
    'frozen_test_sha_of',
    'hash_split',
    'label_content_sha',
]
