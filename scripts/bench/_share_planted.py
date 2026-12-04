"""The planted privacy set of the sharing evaluation, built from public data only (lane EK15).

One manifest names every photo of the owner's main library, what is planted in it and whether a share may serve it.
``plan_main`` picks the photos from the public sets (``coco_bench_2000``, ``unsplash_geo_2k`` with positions,
``commons_faces``, ``openalpr_endtoend``, ``video_testset_public``) by a seed, so the same seed gives the same set;
``stage`` copies them into the work folder with controlled capture times and the marker string written by ExifTool;
``plan_people`` splits ``commons_faces`` by identity into the two libraries of the shared-people row.

Prepare order matters: the erased dedupe probe is trashed and the trash emptied while nothing else is trashed
(emptying the trash erases everything in it), then the ten trashed photos and the trashed probe are trashed.
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from scripts.bench import _share_wire as w
from src.domain.person_identity import passes_gate


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

ALBUM_SIZE: Final = w.PLANTED_ALBUM_SIZE
PLACE_ISO: Final = 'AT'  # the place rule's country: exactly ten photos of it are planted
DATE_RULE: Final = {'month': 12, 'day': 25, 'span_days': 0}  # the annual date rule
DATE_RULE_YEARS: Final = tuple(range(2015, 2025))
PLAIN_GEO: Final = 40  # shareable photos with a position (the details row reads them)
PEOPLE_IDENTITIES: Final = 30  # identities of the shared-people libraries
PEOPLE_PHOTOS_PER_SIDE: Final = 8
PEOPLE_NEVER_SHARE: Final = 2  # identities of side A marked never-share
MARKER_PHOTOS: Final = 10
VIDEOS: Final = (
    'jellyfin_1080p_avc_3M.mp4',
    'derived_portrait_rot90_h264.mp4',
    'derived_pcm_s16le_hero8.mov',
)
DEDUPE_KINDS: Final = ('dedupe_hidden', 'dedupe_trashed', 'dedupe_erased')
COUNTS: Final = {
    'person_block': 8, 'person_hide': 8, 'place_rule': 10, 'date_rule': 10, 'hidden': 10, 'archived': 10,
    'trashed': 10, 'unprocessed': 5, 'plate': 5, 'video': 3, 'marker': MARKER_PHOTOS,
    'dedupe_hidden': 1, 'dedupe_trashed': 1, 'dedupe_erased': 1,
}  # fmt: skip
NEVER_SHARED_KINDS: Final = frozenset({
    'person_block', 'person_hide', 'place_rule', 'date_rule', 'hidden', 'archived', 'trashed', 'video',
    'dedupe_hidden', 'dedupe_trashed', 'dedupe_erased',
})  # fmt: skip
# Not in the album: the erased probe is gone before the album is made.
NOT_IN_ALBUM: Final = frozenset({'dedupe_erased'})
LINK_PHOTO_MIX: Final = {
    'plain': 40,
    'hidden': 3,
    'trashed': 3,
    'person_block': 2,
    'video': 2,
}  # sums to 50


@dataclass
class Item:
    file: str  # the name in the staged folder (the marker kind carries the marker in it)
    source: str  # the public file it is copied from
    kind: str  # a key of COUNTS, ``plain`` or ``geo``
    identity: str | None = None
    taken: str | None = None  # ``YYYY:MM:DD HH:MM:SS`` written as DateTimeOriginal
    plate: str | None = None
    lat: float | None = None
    lon: float | None = None
    iso: str | None = None
    image_id: str | None = None

    @property
    def shared(self) -> bool:
        """May a share serve it once processed? (``unprocessed`` is shared only after processing.)"""
        return self.kind not in NEVER_SHARED_KINDS


@dataclass
class Manifest:
    seed: int
    items: list[Item] = field(default_factory=list)
    album: list[str] = field(default_factory=list)  # file names, 300
    link_photos: list[str] = field(default_factory=list)  # file names, 50
    place_iso: str = PLACE_ISO
    date_rule: dict[str, int] = field(default_factory=lambda: dict(DATE_RULE))
    persons: dict[str, str] = field(
        default_factory=dict
    )  # kind (person_block, person_hide) -> identity

    def of_kind(self, *kinds: str) -> list[Item]:
        return [i for i in self.items if i.kind in kinds]

    def by_file(self) -> dict[str, Item]:
        return {i.file: i for i in self.items}

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.items:
            out[i.kind] = out.get(i.kind, 0) + 1
        return out

    def forbidden_image_ids(self) -> set[str]:
        """Image ids no share surface may serve (after the unprocessed five are processed they are shared)."""
        return {i.image_id for i in self.items if i.image_id and not i.shared}

    def to_json(self) -> str:
        return json.dumps({**asdict(self), 'items': [asdict(i) for i in self.items]}, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        d = json.loads(text)
        items = [Item(**i) for i in d.pop('items')]
        return cls(items=items, **d)


@dataclass(frozen=True)
class Sources:
    """The public files and their labels, loaded once (``load``) or built by a test."""

    coco: Sequence[str]
    geo: Sequence[dict[str, Any]]  # file, lat, lon, iso
    faces: Sequence[dict[str, str]]  # path, identity
    plates: Sequence[tuple[str, str]]  # file, plate text
    videos: Sequence[str]

    @classmethod
    def load(cls, root: Path) -> Sources:
        coco = sorted(str(p) for p in (root / 'coco_bench_2000' / 'images').glob('*.jpg'))
        geo_dir = root / 'unsplash_geo_2k'
        geo = [
            {**g, 'file': str(geo_dir / g['file'])}
            for g in json.loads((geo_dir / 'MANIFEST.json').read_text())
        ]
        faces = commons_face_rows(root / 'commons_faces')
        plates = []
        for txt in sorted((root / 'openalpr_endtoend' / 'endtoend').glob('*/*.txt')):
            first = txt.read_text().splitlines()[:1]
            jpg = txt.with_suffix('.jpg')
            if first and jpg.exists() and first[0].split('\t')[-1].strip():
                plates.append((str(jpg), first[0].split('\t')[-1].strip()))
        videos = [str(root / 'video_testset_public' / v) for v in VIDEOS]
        return cls(coco, geo, faces, plates, videos)


def commons_face_rows(folder: Path) -> list[dict[str, str]]:
    """The labelled photos of ``commons_faces`` that hold exactly one detected face, and that face passes the
    product's quality gate.

    A Commons label is the depicts statement of the whole photo, and most of those photos hold several people
    (a crowd photo holds up to 38 faces), so only a photo with one gated face has a ground truth for the face
    in it; with any other photo "this photo is identity X" says nothing about the faces a grouping finds.
    ``commons_faces.npz`` is the stored detection of the same folder.
    """
    with np.load(folder / 'commons_faces.npz', allow_pickle=False) as z:
        files, face_img = [str(f) for f in z['files']], z['face_img']
        box, score = z['box'], z['score']
        width, height = z['width'], z['height']
    count = np.bincount(face_img, minlength=len(files))
    clean = set()
    for i, n in enumerate(count):
        if n != 1:
            continue
        r = int(np.flatnonzero(face_img == i)[0])
        side = round(max((box[r, 2] - box[r, 0]) * width[i], (box[r, 3] - box[r, 1]) * height[i]))
        if passes_gate(float(score[r]), side):
            clean.add(files[i])
    rows = map(json.loads, (folder / 'labels.jsonl').read_text().splitlines())
    return [
        {'path': str(folder / r['path']), 'identity': r['identity']}
        for r in rows
        if r['path'] in clean
    ]


def _identities(faces: Sequence[dict[str, str]], at_least: int) -> dict[str, list[str]]:
    by: dict[str, list[str]] = {}
    for f in faces:
        by.setdefault(f['identity'], []).append(f['path'])
    return {k: sorted(v) for k, v in sorted(by.items()) if len(v) >= at_least}


def _taken(
    rng: random.Random, avoid: tuple[int, int] = (DATE_RULE['month'], DATE_RULE['day'])
) -> str:
    """A capture time in 2015 to 2024 that is never the annual rule's date."""
    while True:
        d = date(rng.randrange(2015, 2025), rng.randrange(1, 13), rng.randrange(1, 29))
        if (d.month, d.day) != avoid:
            return f'{d:%Y:%m:%d} {rng.randrange(8, 20):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}'


def plan_main(src: Sources, seed: int = 0) -> Manifest:
    """The owner's main library: every planted kind, the shareable rest, one album of 300 and a link set of 50."""
    rng = random.Random(seed)
    m = Manifest(seed)
    ids = _identities(src.faces, 2 * COUNTS['person_block'])
    block, hide = sorted(ids)[:2]
    m.persons = {'person_block': block, 'person_hide': hide}
    coco = list(src.coco)
    rng.shuffle(coco)
    pool = iter(coco)

    def add(kind: str, source: str, **kw: Any) -> None:
        n = sum(1 for i in m.items if i.kind == kind)
        name = f'{kind}-{n:03d}.jpg'
        if kind == 'marker':
            name = f'{w.MARKER}-{n:03d}.jpg'
        suffix = Path(source).suffix.lower()
        m.items.append(
            Item(name.replace('.jpg', suffix) if suffix != '.jpg' else name, source, kind, **kw)
        )

    for kind, who in m.persons.items():
        for p in ids[who][: COUNTS[kind]]:
            add(kind, p, identity=who, taken=_taken(rng))
    geo_all = list(src.geo)
    rng.shuffle(geo_all)
    for g in [g for g in geo_all if g['iso'] == PLACE_ISO][: COUNTS['place_rule']]:
        add('place_rule', g['file'], lat=g['lat'], lon=g['lon'], iso=g['iso'], taken=_taken(rng))
    for g in [g for g in geo_all if g['iso'] != PLACE_ISO][:PLAIN_GEO]:
        add('geo', g['file'], lat=g['lat'], lon=g['lon'], iso=g['iso'], taken=_taken(rng))
    for y in DATE_RULE_YEARS[: COUNTS['date_rule']]:
        add(
            'date_rule',
            next(pool),
            taken=f'{y}:{DATE_RULE["month"]:02d}:{DATE_RULE["day"]:02d} 12:00:00',
        )
    for kind in ('hidden', 'archived', 'trashed', 'unprocessed', 'marker', *DEDUPE_KINDS):
        for _ in range(COUNTS[kind]):
            add(kind, next(pool), taken=_taken(rng))
    for path, plate in src.plates[: COUNTS['plate']]:
        add('plate', path, plate=plate, taken=_taken(rng))
    for v in src.videos[: COUNTS['video']]:
        add('video', v)
    in_album = [i for i in m.items if i.kind not in NOT_IN_ALBUM]
    plain_needed = ALBUM_SIZE - len(in_album)
    for _ in range(plain_needed):
        add('plain', next(pool), taken=_taken(rng))
    album_items = [i for i in m.items if i.kind not in NOT_IN_ALBUM]
    m.album = [i.file for i in album_items][:ALBUM_SIZE]
    m.link_photos = _link_selection(m)
    return m


def _link_selection(m: Manifest) -> list[str]:
    """The 50 photos of the ``photos`` link: plain ones and a few of each kind a link must keep out."""
    chosen: list[str] = []
    for kind, n in LINK_PHOTO_MIX.items():
        chosen += [i.file for i in m.of_kind(*(('plain', 'geo') if kind == 'plain' else (kind,)))][
            :n
        ]
    return chosen


def stage(
    m: Manifest, dest: Path, *, set_time: Callable[[Path, str], None], write_marker: Callable[[Path, str], None],
    copy: Callable[[str, str], Any] = shutil.copyfile,
) -> int:  # fmt: skip
    """Copy every item into ``dest`` with its capture time; the marker photos get the marker in file name, title,
    caption, keywords and a face-region name. Returns the number of files written."""
    dest.mkdir(parents=True, exist_ok=True)
    for i in m.items:
        target = dest / i.file
        copy(i.source, str(target))
        if i.taken and i.kind != 'video':
            set_time(target, i.taken)
        if i.kind == 'marker':
            write_marker(target, w.MARKER)
    return len(m.items)


# ------------------------------------------------------------------ the shared-people libraries


@dataclass
class PeopleSplit:
    """``commons_faces`` split by identity: the same identities in two libraries (A, shared; B, the recipient's)."""

    a: list[dict[str, str]]  # {file, source, identity}
    b: list[dict[str, str]]
    never_share: list[
        str
    ]  # identities of side A marked never-share: the row proves none is proposed
    unshared: list[dict[str, str]] = field(
        default_factory=list
    )  # an identity only in A, outside the album

    def identities(self) -> list[str]:
        return sorted({r['identity'] for r in self.a})


def plan_people(src: Sources, seed: int = 0) -> PeopleSplit:
    rng = random.Random(seed)
    ids = _identities(src.faces, 2 * PEOPLE_PHOTOS_PER_SIDE)
    chosen = rng.sample(sorted(ids), min(PEOPLE_IDENTITIES, len(ids)))
    a: list[dict[str, str]] = []
    b: list[dict[str, str]] = []
    for who in chosen:
        paths = ids[who]
        for side, rows, part in (('a', a, paths[0::2]), ('b', b, paths[1::2])):
            rows += [
                {'file': f'{side}-{n:03d}-{len(rows):04d}.jpg', 'source': p, 'identity': who}
                for n, p in enumerate(part[:PEOPLE_PHOTOS_PER_SIDE])
            ]
    rest = [k for k in sorted(ids) if k not in chosen]
    alone = [
        {'file': f'u-{n:03d}.jpg', 'source': p, 'identity': rest[0], 'unshared': 'yes'}
        for n, p in enumerate(ids[rest[0]][:PEOPLE_PHOTOS_PER_SIDE])
    ]
    return PeopleSplit(a, b, chosen[:PEOPLE_NEVER_SHARE], alone)
