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
import random
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np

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
EXIFTOOL_PARAMS = ('-overwrite_original', '-n')

EDITED_BASE_PHOTOS = 1_000
EDITED_PAIRS = 150
BURST_EDITS = 30
BURST_LEN = 6
BURST_STRIDE = 2  # frames between two burst frames
BURST_FIRST_S = 2.0
BURST_EVERY_S = 3.0  # bursts of one clip start this far apart, so two bursts are never one scene
BURST_STEP_S = 0.4  # the capture-time gap of two burst frames (a burst of 6 spans 2 s)
FRAME_WIDTH = 960
JPEG_QUALITY = 90
MIN_GAP_S = 600  # the least time between two unrelated photos, so no two of them can pair by time
CAMERAS = (
    ('Canon', 'Canon EOS 80D'),
    ('NIKON CORPORATION', 'NIKON D750'),
    ('SONY', 'ILCE-7M3'),
    ('FUJIFILM', 'X-T3'),
)
CAMERA_SOFTWARE = 'Ver.1.00'  # the camera's own firmware string
EDITORS = (
    'Adobe Photoshop Lightroom Classic 13.2',
    'Snapseed 2.0',
    'GIMP 2.10.36',
    'darktable 4.6.1',
)
FIRST_CAPTURE = datetime(2021, 3, 1, 8, 0, 0, tzinfo=UTC)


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
    """Which photo is removed, which gets a flipped byte (and where), and the planted unknown file and decoy."""
    removed, flipped, repeated = rng.sample(sorted(names), 3)
    return {
        'unknown': {'file': UNKNOWN_FAULT, 'kind': 'unknown_file'},
        'removed': {'file': removed, 'kind': 'missing_original'},
        'flipped': {
            'file': flipped,
            'kind': 'checksum_mismatch',
            'offset': rng.randrange(sizes[flipped] // 4, sizes[flipped] - 1),
        },
        'decoy': {'file': DECOY_FILE, 'of': repeated, 'kind': None},
    }


def make_health(
    tree: WorkTree,
    photos: Sequence[Path],
    unknown_photo: Path,
    source: Source,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """A copy of ``HEALTH_PHOTOS`` photos and the plan of the faults the row applies after the ingest.

    ``faults/`` holds the two files the plan adds
    (an unknown file and a byte-for-byte repeat of a stored photo, which is not a fault).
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


# ------------------------------------------------------------------ edited copies and bursts


@dataclass(frozen=True)
class VideoSource:
    """A public clip the bursts are cut from, and the name of its source in the manifest."""

    path: Path
    source: str


def burst_starts(frame_count: int, fps: float) -> list[int]:
    """First frames of the bursts of one clip: ``BURST_FIRST_S`` in, then every ``BURST_EVERY_S`` while a burst fits."""
    span = (BURST_LEN - 1) * BURST_STRIDE
    return list(range(round(BURST_FIRST_S * fps), frame_count - span, round(BURST_EVERY_S * fps)))


def probe_video(path: Path) -> tuple[int, float]:
    """The frame count and frame rate of a clip (OpenCV's ``VideoCapture``)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def grab_frames(path: Path, wanted: Sequence[int]) -> dict[int, np.ndarray]:
    """The frames at ``wanted`` indices, read in one pass from frame 0 (a seek can land on a key frame)."""
    import cv2

    want = set(wanted)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(max(want) + 1):
            if not cap.grab():
                raise SystemExit(f'{path} ends before frame {i}')
            if i in want:
                _, frame = cap.retrieve()
                if frame.shape[1] > FRAME_WIDTH:
                    height = round(frame.shape[0] * FRAME_WIDTH / frame.shape[1])
                    frame = cv2.resize(frame, (FRAME_WIDTH, height), interpolation=cv2.INTER_AREA)
                out[i] = frame
    finally:
        cap.release()
    return out


def edit_image(src: Path, dest: Path, seed: int) -> None:
    """A copy as another app would leave it: cropped by 4 to 10 percent, lighter or darker, one mild filter (Pillow)."""
    from PIL import Image, ImageEnhance, ImageFilter

    rng = random.Random(seed)
    with Image.open(src) as opened:
        image = opened.convert('RGB')
    width, height = image.size
    cut = rng.uniform(0.04, 0.10)
    left, top = int(width * cut * rng.random()), int(height * cut * rng.random())
    image = image.crop(
        (left, top, width - int(width * cut) + left, height - int(height * cut) + top)
    )
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.2))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.15))
    image = [
        image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2)),
        ImageEnhance.Color(image).enhance(rng.uniform(1.15, 1.4)),
        ImageEnhance.Color(image).enhance(rng.uniform(0.6, 0.85)),
    ][rng.randrange(3)]
    image.save(dest, quality=JPEG_QUALITY)


def exif_time(moment: datetime) -> dict[str, str]:
    """``DateTimeOriginal`` and its sub-second part (milliseconds) for ``moment``."""
    return {
        'EXIF:DateTimeOriginal': moment.strftime('%Y:%m:%d %H:%M:%S'),
        'EXIF:SubSecTimeOriginal': f'{moment.microsecond // 1000:03d}',
    }


def make_edited(
    tree: WorkTree,
    photos: Sequence[Path],
    videos: Sequence[VideoSource],
    sources: Sequence[Source],
    exif: Exif,
    *,
    seed: int = DEFAULT_SEED,
    base_photos: int = EDITED_BASE_PHOTOS,
    pairs: int = EDITED_PAIRS,
    burst_edits: int = BURST_EDITS,
) -> dict[str, Any]:
    """``base_photos`` photos with bursts, ``pairs`` edited copies of single photos and edits of burst frames.

    A burst is ``BURST_LEN`` consecutive frames (every ``BURST_STRIDE``-th) of a public clip, written as JPEGs with
    one camera and software and capture times ``BURST_STEP_S`` apart. An edited copy has its original's capture
    time and camera and a different ``Software`` tag. ``burst_edits`` edits are of a burst frame ``k`` (never
    the first or last frame), so the one that must stack with frame ``k`` has frame ``k + 1`` beside it. The
    files get opaque names, so no order of names tells a pair from a burst.
    """
    rng = random.Random(seed)
    plan = []
    for video in videos:
        count, fps = probe_video(video.path)
        plan += [(video, start) for start in burst_starts(count, fps)]
    singles_n = base_photos - pairs - len(plan) * BURST_LEN
    if singles_n < 0 or len(photos) < pairs + singles_n:
        raise SystemExit(
            f'the edited set needs {pairs + max(singles_n, 0)} photos and {len(plan)} bursts fit '
            f'({len(photos)} photos given)'
        )
    pool = sorted(photos)
    rng.shuffle(pool)
    originals, singles = pool[:pairs], pool[pairs : pairs + singles_n]
    total = base_photos + pairs + burst_edits
    slots = list(range(total))
    rng.shuffle(slots)
    names = iter(f'IMG_{slot:05d}.jpg' for slot in slots)

    def put(name: str) -> Path:
        return tree.under('edited', 'photos', name)

    written: dict[str, dict[str, str]] = {}

    def tag(name: str, tags: dict[str, str]) -> None:
        written[name] = tags
        exif.set_tags(put(name), tags)

    moment = FIRST_CAPTURE

    def next_moment() -> datetime:
        nonlocal moment
        moment += timedelta(seconds=rng.randint(MIN_GAP_S, 6 * MIN_GAP_S))
        return moment

    truth: dict[str, Any] = {'pairs': [], 'bursts': [], 'burst_edits': [], 'singles': []}
    origin: dict[str, str] = {'': sources[0].name}
    for original in originals:
        name, edit_name = next(names), next(names)
        make, model = rng.choice(CAMERAS)
        when = {**exif_time(next_moment()), 'EXIF:Make': make, 'EXIF:Model': model}
        tree.copy(original, 'edited', 'photos', name)
        tag(name, {**when, 'EXIF:Software': CAMERA_SOFTWARE})
        editor = rng.choice(EDITORS)
        edit_image(put(name), put(edit_name), rng.randrange(2**31))
        tag(edit_name, {**when, 'EXIF:Software': editor})
        truth['pairs'].append({'original': name, 'edit': edit_name, 'editor': editor})
    for single in singles:
        name = next(names)
        make, model = rng.choice(CAMERAS)
        tree.copy(single, 'edited', 'photos', name)
        tag(
            name,
            {
                **exif_time(next_moment()),
                'EXIF:Make': make,
                'EXIF:Model': model,
                'EXIF:Software': CAMERA_SOFTWARE,
            },
        )
        truth['singles'].append(name)
    frames_of = {
        id(video): grab_frames(
            video.path,
            [s + i * BURST_STRIDE for v, s in plan if v is video for i in range(BURST_LEN)],
        )
        for video in videos
    }
    import cv2

    for number, (video, start) in enumerate(plan):
        make, model = rng.choice(CAMERAS)
        begin = next_moment()
        frames = []
        for i in range(BURST_LEN):
            name, index = next(names), start + i * BURST_STRIDE
            path = put(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(path), frames_of[id(video)][index], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            tag(
                name,
                {
                    **exif_time(begin + timedelta(seconds=i * BURST_STEP_S)),
                    'EXIF:Make': make,
                    'EXIF:Model': model,
                    'EXIF:Software': CAMERA_SOFTWARE,
                },
            )
            origin[f'photos/{name}'] = video.source
            frames.append({'file': name, 'frame_index': index, 'video': video.source})
        truth['bursts'].append(
            {'burst': number, 'video': video.source, 'start_frame': start, 'frames': frames}
        )
    inside = [(b['burst'], k) for b in truth['bursts'] for k in range(1, BURST_LEN - 1)]
    for number, k in sorted(rng.sample(inside, burst_edits)):
        frames = truth['bursts'][number]['frames']
        name = next(names)
        edit_image(put(frames[k]['file']), put(name), rng.randrange(2**31))
        tag(name, {**written[frames[k]['file']], 'EXIF:Software': rng.choice(EDITORS)})
        origin[f'photos/{name}'] = frames[k]['video']
        truth['burst_edits'].append(
            {
                'edit': name,
                'burst': number,
                'k': k,
                'frame': frames[k]['file'],
                'neighbour': frames[k + 1]['file'],
            }
        )
    return finish(tree, 'edited', seed=seed, sources=sources, origin=origin, truth=truth)


def apply_faults(set_dir: Path, plan: Mapping[str, Any]) -> None:
    """Plant the faults of ``plan`` in ``<set_dir>/photos`` (the folder the library's source reads)."""
    photos, faults = set_dir / 'photos', set_dir / 'faults'
    (photos / plan['removed']['file']).unlink()
    target = photos / plan['flipped']['file']
    target.write_bytes(flip_byte(target.read_bytes(), plan['flipped']['offset']))
    for item in (plan['unknown'], plan['decoy']):
        (photos / item['file']).write_bytes((faults / item['file']).read_bytes())


def repair_faults(set_dir: Path, plan: Mapping[str, Any], originals: Mapping[str, bytes]) -> None:
    """Undo :func:`apply_faults` for the three real faults (the repeat is left): the row's "repaired" step."""
    photos = set_dir / 'photos'
    (photos / plan['unknown']['file']).unlink()
    for key in ('removed', 'flipped'):
        name = plan[key]['file']
        (photos / name).write_bytes(originals[name])
