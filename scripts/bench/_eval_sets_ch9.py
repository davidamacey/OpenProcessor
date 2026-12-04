"""The public test sets of chapter 9 (lane EK9), each made from public files by a seed, each with a manifest.

``library_eval_completeness.py --prepare`` calls the set makers here. A maker reads only the input paths it is
given, writes only under the ``--work`` folder (:class:`WorkTree` refuses any other path) and ends with
``<work>/<set>/manifest.json``: the seed, every source with its licence, the SHA-256 of every file written and
the truth the rows score against, so an expected value never comes from the product.

Documentation the formats and the tags follow (read for this lane):

* ExifTool writing XMP and MWG regions: https://exiftool.org/TagNames/MWG.html (``RegionInfo``: ``Area`` is the
  centre of the region with its size, ``AppliedToDimensions`` the size the area is relative to) and
  https://exiftool.org/TagNames/XMP.html#GPano (panorama tags). ``-xmp<=file`` copies a whole XMP packet.
* Android Motion Photo format 1.0, https://developer.android.com/media/platform/motion-photo-format: the primary
  image carries the ``Container:Directory`` in its XMP, the video is the last item of the file, its start is the
  file size minus its ``Item:Length`` (a primary item's ``Padding`` moves the start of the first secondary item).
* TextOCR, https://textvqa.org/textocr/ (annotations CC BY 4.0; photos are Open Images photos, each with its own
  Flickr licence, listed in Open Images' image table).
* Pillow's writers for the formats it makes: https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html
* Google Takeout and Immich field lists: note RN9c.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


MANIFEST_NAME = 'manifest.json'
DEFAULT_SEED = 0
HASH_BLOCK = 1 << 20

FOLDER_PHOTOS = 2_000
FOLDER_DEPTH = 6
# Names that sort next to "a/" under a linguistic collation: the siblings the folder tree must not mix up.
SIBLING_NAMES = ('a', 'a-b', 'a0', 'a b', 'a_b')
OTHER_FOLDER_NAMES = ('b', 'trip', '2019', 'café', 'x', 'Z', 'raw')
HEALTH_PHOTOS = 300
UNKNOWN_FAULT = 'unknown_fault.jpg'
DECOY_FILE = 'repeat_of_stored.jpg'
EDITED_FILE = 'edited_in_place.jpg'
DECOY_AGE_S = 3600  # well past the folder scan's settle delay
NS_PER_S = 1_000_000_000
EXIFTOOL_PARAMS = ('-overwrite_original', '-n')


class PathEscapeError(ValueError):
    """A write was asked for a path outside the ``--work`` folder."""


@dataclass(frozen=True)
class Source:
    """Where files came from: a name the manifest's file rows point at, the page and the licence."""

    name: str
    url: str
    licence: str
    note: str = ''


class Exif(Protocol):
    """The ExifTool calls the makers need (PyExifTool in a run, a recorder in a test)."""

    def set_tags(self, path: Path, tags: Mapping[str, str | int | float]) -> None: ...

    def get_tag(self, path: Path, tag: str) -> str | None: ...

    def write_xmp(self, path: Path, packet: bytes) -> None: ...


class ExifToolSession:
    """One long-running ExifTool process (PyExifTool's ``ExifToolHelper``) behind the ``Exif`` protocol."""

    def __enter__(self) -> ExifToolSession:
        from exiftool import ExifToolHelper

        self._helper = ExifToolHelper()
        self._helper.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._helper.__exit__(None, None, None)

    def set_tags(self, path: Path, tags: Mapping[str, str | int | float]) -> None:
        self._helper.set_tags(str(path), dict(tags), params=list(EXIFTOOL_PARAMS))

    def get_tag(self, path: Path, tag: str) -> str | None:
        found = self._helper.get_tags(str(path), [tag], params=['-G1'])
        values = [v for k, v in found[0].items() if k != 'SourceFile']
        return str(values[0]) if values else None

    def write_xmp(self, path: Path, packet: bytes) -> None:
        """Copy a whole XMP packet into ``path`` (``-xmp<=file``, https://exiftool.org/exiftool_pod.html)."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'packet.xmp'
            source.write_bytes(packet)
            self._helper.execute(EXIFTOOL_PARAMS[0], f'-xmp<={source}', str(path))


class WorkTree:
    """The ``--work`` folder: the one place a maker writes; a path that leaves it raises."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def under(self, *parts: str | Path) -> Path:
        path = self.root.joinpath(*parts).resolve()
        if path != self.root and self.root not in path.parents:
            raise PathEscapeError(f'{path} is outside the work folder {self.root}')
        return path

    def copy(self, src: Path, *parts: str | Path) -> Path:
        dest = self.under(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        return dest

    def write(self, data: bytes, *parts: str | Path) -> Path:
        dest = self.under(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def finish(
    tree: WorkTree,
    name: str,
    *,
    seed: int,
    sources: Sequence[Source],
    origin: Mapping[str, str],
    truth: dict[str, Any],
) -> dict[str, Any]:
    """Write ``<work>/<name>/manifest.json`` for everything under ``<work>/<name>/``.

    ``origin`` maps a path prefix (relative to the set folder; ``''`` matches every file), or ``*<suffix>`` for a
    file-name ending, to the name of a source; a suffix rule beats a prefix, then the longest key wins, and a file no prefix covers is an error: the manifest lists every file's
    source and licence.
    """
    base = tree.under(name)
    known = {s.name for s in sources}
    unknown = sorted(set(origin.values()) - known)
    if unknown:
        raise ValueError(f'origin names sources the set does not list: {unknown}')
    files: list[dict[str, Any]] = []
    empty_dirs = sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob('*')
        if p.is_dir() and not any(p.iterdir())
    )
    for path in sorted(p for p in base.rglob('*') if p.is_file() and p.name != MANIFEST_NAME):
        rel = path.relative_to(base).as_posix()
        prefixes = [k for k in origin if rel.endswith(k[1:]) if k.startswith('*')] or [
            k for k in origin if not k.startswith('*') and rel.startswith(k)
        ]
        if not prefixes:
            raise ValueError(f'{name}/{rel} has no source in the manifest')
        files.append(
            {
                'path': rel,
                'sha256': sha256_of(path),
                'bytes': path.stat().st_size,
                'source': origin[max(prefixes, key=len)],
            }
        )
    manifest = {
        'set': name,
        'seed': seed,
        'sources': [asdict(s) for s in sources],
        'files': files,
        'empty_dirs': empty_dirs,
        'truth': truth,
    }
    tree.write(json.dumps(manifest, indent=1, sort_keys=True).encode(), name, MANIFEST_NAME)
    return manifest


def read_manifest(tree: WorkTree, name: str) -> dict[str, Any]:
    path = tree.under(name, MANIFEST_NAME)
    if not path.is_file():
        raise SystemExit(f'set {name!r} is not made: run --prepare --set {name} first')
    return dict(json.loads(path.read_text()))


def slice_pool(pool: Sequence[Path], sizes: Mapping[str, int], seed: int) -> dict[str, list[Path]]:
    """Disjoint, seeded slices of one photo pool, one per set, so no two sets share a photo's bytes.

    A library holding several sets drops a second file with equal bytes as a duplicate (ingest), which would
    move every count; the slices keep the sets apart. The pool is sorted before the seeded shuffle, so the
    slices do not depend on the order the file system listed it.
    """
    if sum(sizes.values()) > len(pool):
        raise SystemExit(
            f'the photo pool has {len(pool)} photos; the sets need {sum(sizes.values())}'
        )
    order = sorted(pool)
    random.Random(seed).shuffle(order)
    out: dict[str, list[Path]] = {}
    at = 0
    for name, n in sizes.items():
        out[name] = order[at : at + n]
        at += n
    return out


# ------------------------------------------------------------------ folders


def plan_folders(rng: random.Random) -> list[str]:
    """Every folder path of the tree, parents before children, at most ``FOLDER_DEPTH`` levels deep.

    The top level always holds the siblings of ``SIBLING_NAMES``; one chain reaches the full depth.
    """
    folders: list[str] = []

    def grow(parent: str, depth: int) -> None:
        names = rng.sample(OTHER_FOLDER_NAMES + SIBLING_NAMES, k=rng.randint(1, 3))
        for name in names:
            path = f'{parent}/{name}'
            folders.append(path)
            if depth < FOLDER_DEPTH and (depth < 3 or rng.random() < 0.4):
                grow(path, depth + 1)

    for name in (*SIBLING_NAMES, *rng.sample(OTHER_FOLDER_NAMES, k=2)):
        folders.append(name)
        grow(name, 2)
    deepest = max(folders, key=lambda f: f.count('/'))
    while deepest.count('/') + 1 < FOLDER_DEPTH:
        deepest = f'{deepest}/{rng.choice(OTHER_FOLDER_NAMES)}'
        folders.append(deepest)
    return sorted(set(folders), key=lambda f: (f.count('/'), f))


def folder_counts(file_folders: Mapping[str, str], folders: Sequence[str] = ()) -> dict[str, int]:
    """The photos in each folder and below it, counted from the files' own folders (the rows' truth).

    ``file_folders`` maps a file to its folder (``''`` is the root); ``folders`` adds folders that hold no
    photo at all so they appear with 0.
    """
    counts = dict.fromkeys(folders, 0)
    for folder in file_folders.values():
        parts = folder.split('/') if folder else []
        for depth in range(1, len(parts) + 1):
            key = '/'.join(parts[:depth])
            counts[key] = counts.get(key, 0) + 1
    return counts


def make_folders(
    tree: WorkTree, photos: Sequence[Path], source: Source, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """``FOLDER_PHOTOS`` photos copied into a six-level tree with uneven counts and one empty folder."""
    if len(photos) < FOLDER_PHOTOS:
        raise SystemExit(f'the folders set needs {FOLDER_PHOTOS} photos, got {len(photos)}')
    rng = random.Random(seed)
    folders = plan_folders(rng)
    leaves = [f for f in folders if not any(o.startswith(f + '/') for o in folders) and '/' in f]
    empty = rng.choice(leaves)
    filled = [f for f in folders if f != empty]
    weights = [rng.paretovariate(1.1) for _ in filled]
    order = sorted(photos)[:FOLDER_PHOTOS]
    rng.shuffle(order)
    homes = [*filled, *rng.choices(filled, weights, k=FOLDER_PHOTOS - len(filled))]
    rng.shuffle(homes)
    file_folders: dict[str, str] = {}
    for photo, folder in zip(order, homes, strict=True):
        rel = f'{folder}/{photo.name}'
        tree.copy(photo, 'folders', 'tree', rel)
        file_folders[rel] = folder
    tree.under('folders', 'tree', empty).mkdir(parents=True, exist_ok=True)
    return finish(
        tree,
        'folders',
        seed=seed,
        sources=[source],
        origin={'': source.name},
        truth={
            'file_folders': file_folders,
            'folders': folders,
            'empty_folder': empty,
            'counts': folder_counts(file_folders, folders),
        },
    )


# ------------------------------------------------------------------ health


def plan_health(
    rng: random.Random, names: Sequence[str], sizes: Mapping[str, int]
) -> dict[str, Any]:
    """Which photo is removed, which gets a flipped byte (and where), which is edited in place, and the planted
    unknown file and decoy.

    ``sample`` takes the three older picks first, so a seed gives the same removed, flipped and repeated photo as it
    did before the edit was added."""
    removed, flipped, repeated, edited = rng.sample(sorted(names), 4)
    return {
        'unknown': {'file': UNKNOWN_FAULT, 'kind': 'unknown_file'},
        'removed': {'file': removed, 'kind': 'missing_original'},
        'flipped': {
            'file': flipped,
            'kind': 'checksum_mismatch',
            'offset': rng.randrange(sizes[flipped] // 4, sizes[flipped] - 1),
        },
        'decoy': {'file': DECOY_FILE, 'of': repeated, 'kind': None},
        'edited': {'file': edited, 'replacement': EDITED_FILE, 'kind': None},
    }


def make_health(
    tree: WorkTree,
    photos: Sequence[Path],
    unknown_photo: Path,
    source: Source,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """A copy of ``HEALTH_PHOTOS`` photos and the plan of the faults the row applies after the ingest.

    ``faults/`` holds the three files the plan adds: an unknown file, a byte-for-byte repeat of a stored photo (which is
    not a fault) and the other app's edit of one stored photo (``edit_image``), which :func:`plant_edit` saves over
    that photo's file.
    """
    if len(photos) < HEALTH_PHOTOS:
        raise SystemExit(f'the health set needs {HEALTH_PHOTOS} photos, got {len(photos)}')
    rng = random.Random(seed)
    chosen = sorted(photos)[:HEALTH_PHOTOS]
    for photo in chosen:
        tree.copy(photo, 'health', 'photos', photo.name)
    plan = plan_health(rng, [p.name for p in chosen], {p.name: p.stat().st_size for p in chosen})
    tree.copy(unknown_photo, 'health', 'faults', UNKNOWN_FAULT)
    tree.copy(tree.under('health', 'photos', plan['decoy']['of']), 'health', 'faults', DECOY_FILE)
    # imported here: the edited set's module imports this one
    from scripts.bench._eval_sets_edited import edit_image

    replacement = tree.under('health', 'faults', EDITED_FILE)
    edit_image(tree.under('health', 'photos', plan['edited']['file']), replacement, seed)
    plan['edited']['sha256_after'] = sha256_of(replacement)
    plan['flipped']['sha256_after'] = hashlib.sha256(
        flip_byte(
            tree.under('health', 'photos', plan['flipped']['file']).read_bytes(),
            plan['flipped']['offset'],
        )
    ).hexdigest()
    return finish(
        tree,
        'health',
        seed=seed,
        sources=[source],
        origin={'': source.name},
        truth={'plan': plan},
    )


def flip_byte(data: bytes, offset: int) -> bytes:
    """``data`` with one bit of the byte at ``offset`` inverted (the planted damage)."""
    return data[:offset] + bytes([data[offset] ^ 0x01]) + data[offset + 1 :]


def plant_decoy(set_dir: Path, plan: Mapping[str, Any]) -> None:
    """Put the byte-for-byte repeat of a stored photo into the watched folder, as a copy that keeps an old time
    (``cp -p``, a camera import). The row runs the folder's ingest after this, so the ingest records the repeat
    as a duplicate (which makes it a known file, not an unknown one); a file written in the last few seconds
    is left for the next pass by the folder scan (``folder_scan.SETTLE_S``) and would get no record."""
    item = plan['decoy']
    target = set_dir / 'photos' / item['file']
    target.write_bytes((set_dir / 'faults' / item['file']).read_bytes())
    settled = time.time_ns() - DECOY_AGE_S * NS_PER_S
    os.utime(target, ns=(settled, settled))


def plant_edit(set_dir: Path, plan: Mapping[str, Any]) -> None:
    """Save the edited picture over the stored photo's file, as an editor does: new bytes at the same path and a
    modified time of now, later than the photo's first ingest. The row ingests that path once more and expects the
    same photo back, refreshed, and no second photo."""
    item = plan['edited']
    (set_dir / 'photos' / item['file']).write_bytes(
        (set_dir / 'faults' / item['replacement']).read_bytes()
    )


def apply_faults(set_dir: Path, plan: Mapping[str, Any]) -> None:
    """Plant the three faults of ``plan`` in ``<set_dir>/photos`` (the folder the library's source reads).

    The flipped byte keeps the file's modified time: real bit rot does not touch it, and a rewrite with a new
    time is an edit (:func:`plant_edit`), which the library keeps as the same photo; a byte flip with the old
    time is refused and stays a finding."""
    photos, faults = set_dir / 'photos', set_dir / 'faults'
    (photos / plan['removed']['file']).unlink()
    target = photos / plan['flipped']['file']
    write_keeping_mtime(target, flip_byte(target.read_bytes(), plan['flipped']['offset']))
    (photos / plan['unknown']['file']).write_bytes((faults / plan['unknown']['file']).read_bytes())


def write_keeping_mtime(path: Path, data: bytes) -> None:
    """Write ``data`` over ``path`` and put its modified time back (bit rot and its repair leave the time alone)."""
    stat = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def repair_faults(set_dir: Path, plan: Mapping[str, Any], originals: Mapping[str, bytes]) -> None:
    """Undo :func:`apply_faults` for the three real faults (the repeat is left): the row's "repaired" step."""
    photos = set_dir / 'photos'
    (photos / plan['unknown']['file']).unlink()
    (photos / plan['removed']['file']).write_bytes(originals[plan['removed']['file']])
    flipped = photos / plan['flipped']['file']
    write_keeping_mtime(flipped, originals[flipped.name])
