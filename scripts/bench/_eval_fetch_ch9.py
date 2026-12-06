"""The public-data fetchers of chapter 9 (lane EK9b): Open Images faces, TextOCR photos, Commons files, samples.

Documentation read: Open Images V7 download page (https://storage.googleapis.com/openimages/web/download_v7.html:
box files with ``XMin XMax YMin YMax`` as fractions, class ``Human face``, image rows with ``License`` and
``OriginalLandingURL``; annotations CC BY 4.0, images CC BY 2.0); the MediaWiki Action API
(https://www.mediawiki.org/wiki/API:Imageinfo and API:Categorymembers: ``iiprop`` ``url|size|mime|extmetadata``,
the ``LicenseShortName`` and ``Artist`` metadata, a descriptive ``User-Agent``, ``Retry-After`` on a 429);
the GitHub REST API (git trees with ``recursive=1``, ``GET /repos/{owner}/{repo}/license``).

A fetch writes only under its own work folder (``WorkTree`` refuses any other path), counts every byte against a
budget, sends a generic client name, waits between requests and honours ``Retry-After``. Every row it returns
carries its source, its licence and the SHA-256 of the file; downloads are untrusted data.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _eval_sets_people_text as people_sets
from scripts.bench._eval_sets_ch9 import DEFAULT_SEED, Source


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scripts.bench._eval_sets_ch9 import WorkTree

HEADERS = {'User-Agent': 'dataset-fetcher/1.0 (public-data evaluation kit)'}
BUDGET_BYTES = 5 * 10**9
REQUEST_DELAY_S = 2.0
RETRIES = 5
MAX_REDIRECTS = 5
BACKOFF_S = 15.0  # the first wait after a 429 that names none; it doubles
RETRY_AFTER_CAP_S = 120.0
TIMEOUT_S = 120.0
CHUNK = 1 << 16

OI_BASE = 'https://storage.googleapis.com/openimages'
OI_CLASSES_URL = f'{OI_BASE}/v7/oidv7-class-descriptions-boxable.csv'
OI_BOXES_URL = f'{OI_BASE}/v5/validation-annotations-bbox.csv'
OI_IMAGES_URL = f'{OI_BASE}/2018_04/validation/validation-images-with-rotation.csv'
OI_PHOTO_URL = 'https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg'
OI_IMAGE_LICENCE = '/by/2.0/'
OI_LICENCE_TEXT = 'CC BY 2.0 (image), CC BY 4.0 (annotation)'
FACE_CLASS = 'Human face'
FACE_CANDIDATES = 600
FACE_MIN_AREA = 0.0005  # fraction of the photo; smaller is too small to see
FACE_MAX_AREA = 0.08  # larger faces are not the hard ones

COMMONS_API = 'https://commons.wikimedia.org/w/api.php'
PANORAMA_CATEGORY = 'Category:360° panoramas'
SVG_CATEGORY = 'Category:SVG icons'
PANORAMA_COUNT = 12
PANORAMA_MAX_BYTES = 12_000_000
SVG_MAX_BYTES = 200_000
COMMONS_PAGE = 50

JXL_REPO = 'libjxl/testdata'
JXL_MIN_BYTES = 500  # the test data holds only small codestreams; below this they are 1x1 files
GITHUB_API = 'https://api.github.com/repos'
GITHUB_RAW = 'https://raw.githubusercontent.com'

REGION_PHOTOS = 100
COMMONS_FACES = Path('commons_faces')
HEIC_FOLDER = Path('coco_heic_400')
TEXT_PHOTO_URL = OI_PHOTO_URL
TEXT_SUBSET = 'train'  # TextOCR names its photos 'train/<id>.jpg'


class RedirectError(RuntimeError):
    """A reply redirected more than ``MAX_REDIRECTS`` times."""


class BudgetError(RuntimeError):
    """A download would take the fetch past its byte budget."""


@dataclass(frozen=True)
class Downloaded:
    path: Path
    sha256: str
    size: int


class Fetcher:
    """Polite, bounded HTTP into one work folder."""

    def __init__(
        self,
        tree: WorkTree,
        client: httpx.Client,
        budget: int = BUDGET_BYTES,
        delay: float = REQUEST_DELAY_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.tree, self.client, self.budget, self.delay, self.sleep = (
            tree,
            client,
            budget,
            delay,
            sleep,
        )
        self.spent = 0

    def _send(self, request: httpx.Request) -> httpx.Response:
        """One streamed GET, following at most ``MAX_REDIRECTS`` redirects one by one (the client itself
        never follows one: ``Response.next_request``, https://www.python-httpx.org/api/#response)."""
        reply = self.client.send(request, stream=True)
        for _ in range(MAX_REDIRECTS):
            if reply.next_request is None:
                return reply
            following = reply.next_request
            reply.close()
            reply = self.client.send(following, stream=True)
        if reply.next_request is not None:
            reply.close()
            raise RedirectError(f'{request.url} redirected more than {MAX_REDIRECTS} times')
        return reply

    def _open(self, url: str, params: Mapping[str, str] | None) -> httpx.Response:
        """A streamed GET that waits ``delay`` first and retries a 429 or 503 after the wait it names."""
        for attempt in range(RETRIES):
            if self.delay:
                self.sleep(self.delay)
            reply = self._send(self.client.build_request('GET', url, params=params))
            if reply.status_code in (429, 503) and attempt + 1 < RETRIES:
                wait = float(reply.headers.get('Retry-After') or BACKOFF_S * 2**attempt)
                reply.close()
                self.sleep(min(wait, RETRY_AFTER_CAP_S))
                continue
            reply.raise_for_status()
            return reply
        raise RuntimeError('unreachable')  # pragma: no cover

    def _read(self, url: str, params: Mapping[str, str] | None, sink: Any) -> tuple[str, int]:
        digest, size = hashlib.sha256(), 0
        reply = self._open(url, params)
        try:
            for chunk in reply.iter_bytes(CHUNK):
                size += len(chunk)
                if self.spent + size > self.budget:
                    raise BudgetError(f'{url} would pass the {self.budget} byte budget')
                digest.update(chunk)
                sink.write(chunk)
        finally:
            reply.close()
        self.spent += size
        return digest.hexdigest(), size

    def download(self, url: str, *parts: str | Path) -> Downloaded:
        dest = self.tree.under(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + '.part')
        try:
            with part.open('wb') as handle:
                sha, size = self._read(url, None, handle)
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        return Downloaded(dest, sha, size)

    def text(self, url: str, params: Mapping[str, str] | None = None) -> str:
        buffer = io.BytesIO()
        self._read(url, params, buffer)
        return buffer.getvalue().decode('utf-8')

    def json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        return json.loads(self.text(url, params))


def make_client() -> httpx.Client:
    return httpx.Client(headers=HEADERS, timeout=TIMEOUT_S, follow_redirects=False)


def row_source(source: Source, got: Downloaded) -> dict[str, Any]:
    return {
        'path': str(got.path),
        'sha256': got.sha256,
        'bytes': got.size,
        'source': asdict(source),
    }


# ------------------------------------------------------------------ Open Images faces


def class_id(text: str, name: str) -> str:
    for row in csv.reader(io.StringIO(text)):
        if len(row) >= 2 and row[1] == name:
            return row[0]
    raise LookupError(f'no class named {name!r}')


def face_candidates(
    boxes: str, images: str, face: str, want: int = FACE_CANDIDATES, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """Seeded photos holding exactly one face box, plain (no group, no depiction), small, with a CC BY 2.0 image."""
    faces: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO(boxes)):
        if row['LabelName'] == face:
            faces.setdefault(row['ImageID'], []).append(row)
    single = {i: r[0] for i, r in faces.items() if len(r) == 1}
    meta = {
        r['ImageID']: r
        for r in csv.DictReader(io.StringIO(images))
        if OI_IMAGE_LICENCE in r['License'] and r['ImageID'] in single
    }
    out = []
    for image_id in sorted(meta):
        b = single[image_id]
        if b['IsGroupOf'] != '0' or b['IsDepiction'] != '0':
            continue
        x1, x2, y1, y2 = (float(b[k]) for k in ('XMin', 'XMax', 'YMin', 'YMax'))
        if not FACE_MIN_AREA <= (x2 - x1) * (y2 - y1) <= FACE_MAX_AREA:
            continue
        m = meta[image_id]
        out.append(
            {
                'file': f'{image_id}.jpg',
                'image_id': image_id,
                'subset': m['Subset'],
                'box': [x1, y1, x2, y2],
                'source': asdict(
                    Source(
                        f'oi-{image_id}',
                        m['OriginalLandingURL'],
                        OI_LICENCE_TEXT,
                        f'author: {m["Author"]}',
                    )
                ),
            }
        )
    random.Random(seed).shuffle(out)
    return out[:want]


def fetch_faces(
    fet: Fetcher, want: int = FACE_CANDIDATES, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    face = class_id(fet.text(OI_CLASSES_URL), FACE_CLASS)
    rows = face_candidates(fet.text(OI_BOXES_URL), fet.text(OI_IMAGES_URL), face, want, seed)
    for row in rows:
        got = fet.download(
            OI_PHOTO_URL.format(subset=row['subset'], image_id=row['image_id']),
            'faces',
            row['file'],
        )
        row.update(path=str(got.path), sha256=got.sha256, bytes=got.size)
    return {'candidates': rows}


# ------------------------------------------------------------------ TextOCR photos


def fetch_text(
    fet: Fetcher,
    annotations: Path,
    images_csv: Path,
    seed: int = DEFAULT_SEED,
    count: int = people_sets.TEXT_PHOTOS,
) -> dict[str, Any]:
    """The TextOCR photos picked by the kit's rule, among those with a CC BY 2.0 licence in the Open Images file."""
    ann = json.loads(annotations.read_text())
    wanted = set(ann['imgs'])
    meta: dict[str, dict[str, str]] = {}
    with images_csv.open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['ImageID'] in wanted and OI_IMAGE_LICENCE in row['License']:
                meta[row['ImageID']] = row
    picked = people_sets.pick_text_photos(ann, count=count, seed=seed, available=set(meta))
    images: dict[str, Any] = {}
    for image_id in picked:
        m = meta[image_id]
        got = fet.download(
            TEXT_PHOTO_URL.format(subset=TEXT_SUBSET, image_id=image_id), 'text', f'{image_id}.jpg'
        )
        source = Source(
            f'oi-{image_id}', m['OriginalLandingURL'], 'CC BY 2.0', f'author: {m["Author"]}'
        )
        images[image_id] = row_source(source, got)
    return {'annotations': str(annotations), 'images': images}


# ------------------------------------------------------------------ Wikimedia Commons


@dataclass(frozen=True)
class CommonsFile:
    title: str
    url: str
    page: str
    licence: str
    author: str
    size: int
    width: int
    height: int
    mime: str


def licence_allowed(short: str) -> bool:
    """Free to share and adapt: CC0, public domain, CC BY and CC BY-SA (no NC, no ND, none stated)."""
    low = short.strip().lower()
    if not low:
        return False
    if low.startswith(('cc0', 'public domain')) or low == 'pd':
        return True
    return low.startswith('cc by') and '-nc' not in low and '-nd' not in low


def commons_files(
    reply: Mapping[str, Any], mimes: Sequence[str], max_bytes: int, ratio: float | None = None
) -> list[CommonsFile]:
    out = []
    for page in reply.get('query', {}).get('pages', {}).values():
        info = page['imageinfo'][0]
        meta = info.get('extmetadata', {})
        licence = meta.get('LicenseShortName', {}).get('value', '')
        if info['mime'] not in mimes or info['size'] > max_bytes or not licence_allowed(licence):
            continue
        if ratio and abs(info['width'] / info['height'] - ratio) > 0.02 * ratio:
            continue
        author = re.sub(r'<[^>]+>', '', meta.get('Artist', {}).get('value', '')).strip()
        out.append(
            CommonsFile(
                page['title'], info['url'], info['descriptionurl'], licence, author,
                info['size'], info['width'], info['height'], info['mime'],
            )
        )  # fmt: skip
    return sorted(out, key=lambda f: f.title)


def commons_category(fet: Fetcher, category: str) -> dict[str, Any]:
    result: dict[str, Any] = fet.json(
        COMMONS_API,
        {
            'action': 'query', 'format': 'json', 'generator': 'categorymembers',
            'gcmtitle': category, 'gcmtype': 'file', 'gcmlimit': str(COMMONS_PAGE),
            'prop': 'imageinfo', 'iiprop': 'url|size|mime|extmetadata',
            'iiextmetadatafilter': 'LicenseShortName|Artist',
        },
    )  # fmt: skip
    return result


def commons_download(fet: Fetcher, f: CommonsFile, folder: str) -> dict[str, Any]:
    name = re.sub(r'[^\w.\-]+', '_', f.title.removeprefix('File:'))
    have = fet.tree.under(folder, name)
    # Commons answers 429 to a long run: a file already whole (the size the listing gives) is kept, so
    # the rerun fetches only what the last one did not get.
    if have.is_file() and have.stat().st_size == f.size:
        got = Downloaded(have, hashlib.sha256(have.read_bytes()).hexdigest(), f.size)
    else:
        got = fet.download(f.url, folder, name)
    return row_source(Source(f'commons-{name}', f.page, f.licence, f'author: {f.author}'), got)


def fetch_panoramas(fet: Fetcher, count: int = PANORAMA_COUNT) -> dict[str, Any]:
    """The first ``count`` 2:1 JPEGs of the Commons 360 category (title order) under an open licence."""
    found = commons_files(
        commons_category(fet, PANORAMA_CATEGORY), ('image/jpeg',), PANORAMA_MAX_BYTES, ratio=2.0
    )
    return {'files': [commons_download(fet, f, 'panorama') for f in found[:count]]}


def fetch_svg(fet: Fetcher) -> dict[str, Any]:
    found = commons_files(commons_category(fet, SVG_CATEGORY), ('image/svg+xml',), SVG_MAX_BYTES)
    if not found:
        raise LookupError('no open-licence SVG in the category')
    return commons_download(fet, found[0], 'formats')


# ------------------------------------------------------------------ format samples


def fetch_jxl(fet: Fetcher) -> dict[str, Any]:
    tree = fet.json(f'{GITHUB_API}/{JXL_REPO}/git/trees/main', {'recursive': '1'})
    jxl = sorted(
        (e for e in tree['tree'] if e['path'].endswith('.jxl') and e['size'] >= JXL_MIN_BYTES),
        key=lambda e: (e['size'], e['path']),
    )
    if not jxl:
        raise LookupError('no .jxl file over the size floor in the test data')
    licence = fet.json(f'{GITHUB_API}/{JXL_REPO}/license')['license']['spdx_id']
    path = jxl[0]['path']
    got = fet.download(f'{GITHUB_RAW}/{JXL_REPO}/main/{path}', 'formats', Path(path).name)
    return row_source(
        Source('libjxl-testdata', f'https://github.com/{JXL_REPO}', licence, path), got
    )


def heic_sample(root: Path) -> dict[str, Any]:
    """The first COCO HEIC of the attribution list that exists on disk, unchanged."""
    with (root / 'ATTRIBUTION.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            path = root / 'images' / row['file_name'].replace('.jpg', '.heic')
            if path.is_file():
                source = Source(f'coco-{row["image_id"]}', row['flickr_url'], row['license_name'])
                return {
                    'path': str(path),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'bytes': path.stat().st_size,
                    'source': asdict(source),
                }
    raise LookupError(f'no HEIC file listed in {root}/ATTRIBUTION.csv exists')


# ------------------------------------------------------------------ named faces for the regions set


def region_rows(
    labels: Sequence[Mapping[str, Any]],
    detected: Mapping[str, tuple[int, int, Sequence[float]]],
    root: Path,
    want: int = REGION_PHOTOS,
) -> list[dict[str, Any]]:
    """One photo per identity: only photos with exactly one detected face (``detected``) and an open licence."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in labels:
        name, rel = row['identity'], row['path']
        if name in seen or rel not in detected or not licence_allowed(row['licence']):
            continue
        seen.add(name)
        width, height, box = detected[rel]
        source = Source(
            f'commons-{Path(rel).stem}',
            row['file_page'],
            row['licence'],
            f'author: {row["author"]}',
        )
        out.append(
            {'path': str(root / rel), 'name': name, 'box': list(box), 'width': width,
             'height': height, 'source': asdict(source)}
        )  # fmt: skip
        if len(out) == want:
            break
    return out


def fetch_regions(root: Path, want: int = REGION_PHOTOS) -> dict[str, Any]:
    """Named photos from the recorded Commons faces folder (``commons_faces.npz`` and ``labels.jsonl``)."""
    import numpy as np

    with np.load(root / 'commons_faces.npz', allow_pickle=False) as data:
        files, widths, heights = data['files'], data['width'], data['height']
        face_img, boxes = data['face_img'], data['box']
    counts = np.bincount(face_img, minlength=len(files))
    detected = {
        str(files[i]): (
            int(widths[i]),
            int(heights[i]),
            [float(v) for v in boxes[face_img == i][0]],
        )
        for i in np.flatnonzero(counts == 1)
    }
    labels = [json.loads(line) for line in (root / 'labels.jsonl').read_text().splitlines() if line]
    return {'rows': region_rows(labels, detected, root, want)}


def run_fetch(kind: str, fet: Fetcher, args: Any) -> dict[str, Any]:
    """The ``--inputs`` fragment of one fetch kind (faces, text, regions, panorama, formats)."""
    if kind == 'faces':
        return fetch_faces(fet, seed=args.seed)
    if kind == 'text':
        return fetch_text(fet, args.textocr, args.oi_images_csv, seed=args.seed)
    if kind == 'regions':
        return fetch_regions(args.data_root / COMMONS_FACES)
    if kind == 'panorama':
        return fetch_panoramas(fet)
    return {
        'given': {
            'jxl': fetch_jxl(fet),
            'svg': fetch_svg(fet),
            'heic': heic_sample(args.data_root / HEIC_FOLDER),
        }
    }
