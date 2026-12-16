#!/usr/bin/env python3
"""Fetch and plan the public format test set ``format_set_v1`` (plan 08 section 5.1, lane S1).

One COCO val2017 scene photo is re-encoded into every container the engine reads, so a stack B and a stack C
see the same scene in each format; the camera RAW rows are real CC0 files of raw.pixls.us. The tracked manifest
``scripts/datasets/manifests/format_set_v1.json`` holds the fixed inputs (seed, encoder image digest, the
26-file RAW preview survey with its recorded sizes) and, after a fetch, one row per file: path, format, source
URL, licence, licence URL, SHA-256, bytes, how it was made and why it was chosen. A row without a licence on
the allow list is refused, so nothing unlicensed reaches the set.

Rules (all recorded in the manifest):

* scene: the lowest COCO image id of ``coco_va_200`` with at least two ``person`` boxes of area at least 32 x 32
  and at least one legible COCO-Text word (``--instances``, ``--cocotext``);
* RAW: from the CC0 files LibRaw decoded (``--decoded``, the survey's ``libraw_*.jsonl``), up to 3 per extension
  of :data:`RAW_EXTENSIONS`, chosen with seed 20261210, plus one with flip 5 or 6 and one 4-colour or linear
  file when the first pick has none;
* survey RAW: each of the 26 files records the path ``src.domain.raw_formats.preview_serves`` gives for its
  recorded preview and full sizes (``preview`` or ``full``) and the reason.

Subcommands:

    fetch_format_set.py fetch --out DIR --list-only [--instances F --cocotext F --decoded F]
    fetch_format_set.py fetch --out DIR --instances F --cocotext F --decoded F
    fetch_format_set.py encode --out DIR          # prints the docker argv; runs nothing

``encode`` is run by the coordinator (network, Docker): the encoders run once in a throwaway
``debian:trixie-slim`` container pinned by digest. A second ``fetch`` then hashes the encoded files into the
manifest. Documentation read: ImageMagick command-line options, libjpeg-turbo ``jpegtran``, libwebp ``cwebp``,
libheif ``heif-enc``, libavif ``avifenc``, libjxl ``cjxl``, OpenJPEG ``opj_compress``; COCO licences
(https://cocodataset.org/#termsofuse); raw.pixls.us licence listing.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shlex
import sys
import urllib.parse
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets import fetch_metadata_testset as pixls
from scripts.datasets._common import FetchError, download, sha256_file, write_json
from src.domain.raw_formats import NO_EMBEDDED_JPEG, PREVIEW_SERVED, preview_serves


logger = logging.getLogger('datasets.format_set')

MANIFEST = _REPO_ROOT / 'scripts/datasets/manifests/format_set_v1.json'
SCENE_POOL = _REPO_ROOT / 'scripts/datasets/manifests/coco_va_200.json'
SEED = 20261210
MIN_PERSON_AREA = 32 * 32
PERSON_CATEGORY = 1
RAW_EXTENSIONS = (
    'cr2',
    'cr3',
    'nef',
    'arw',
    'raf',
    'orf',
    'rw2',
    'pef',
    'srw',
    '3fr',
    'iiq',
    'dng',
    'rwl',
)
RAW_PER_EXTENSION = 3
RAW_FLIPS = (5, 6)
#: Licences a row may carry: attribution and public-domain terms that allow a re-encode. NonCommercial and
#: NoDerivatives terms are not on the list.
ALLOWED_LICENCES = frozenset(
    {
        'CC0-1.0',
        'CC-BY-2.0',
        'CC-BY-4.0',
        'CC-BY-SA-2.0',
        'CC-BY-SA-4.0',
        'BSD-2-Clause',
        'BSD-3-Clause',
        'PD-no-known-copyright',
        'US-Gov-PD',
    }
)
#: COCO's licence ids (``licenses`` of the annotation file) by their terms.
COCO_LICENCES = {
    1: 'CC-BY-NC-SA-2.0',
    2: 'CC-BY-NC-2.0',
    3: 'CC-BY-NC-ND-2.0',
    4: 'CC-BY-2.0',
    5: 'CC-BY-SA-2.0',
    6: 'CC-BY-ND-2.0',
    7: 'PD-no-known-copyright',
    8: 'US-Gov-PD',
}
ENCODE_PACKAGES = 'imagemagick libjpeg-turbo-progs webp libheif-examples libavif-bin libjxl-tools libopenjp2-tools'

# (output name, format, tool, argv; ``{scene}`` is the scene PNG, ``{jpg}`` the baseline JPEG, ``{out}`` the file).
ENCODERS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        'scene_baseline.jpg',
        'jpeg',
        'convert',
        (
            'convert',
            '{scene}',
            '-quality',
            '95',
            '-sampling-factor',
            '4:2:0',
            '-interlace',
            'None',
            '{out}',
        ),
    ),
    (
        'scene_progressive.jpg',
        'jpeg',
        'jpegtran',
        ('jpegtran', '-progressive', '-copy', 'all', '-outfile', '{out}', '{jpg}'),
    ),
    (
        'scene_cmyk.jpg',
        'jpeg',
        'convert',
        ('convert', '{scene}', '-colorspace', 'CMYK', '-quality', '95', '{out}'),
    ),
    ('scene_rgb8.png', 'png', 'convert', ('convert', '{scene}', '-depth', '8', 'PNG24:{out}')),
    ('scene_rgb16.png', 'png', 'convert', ('convert', '{scene}', '-depth', '16', 'PNG48:{out}')),
    ('scene_lossy.webp', 'webp', 'cwebp', ('cwebp', '-q', '90', '{scene}', '-o', '{out}')),
    ('scene_lossless.webp', 'webp', 'cwebp', ('cwebp', '-lossless', '{scene}', '-o', '{out}')),
    ('scene_lzw.tif', 'tiff', 'convert', ('convert', '{scene}', '-compress', 'LZW', '{out}')),
    ('scene.bmp', 'bmp', 'convert', ('convert', '{scene}', 'BMP3:{out}')),
    ('scene.heic', 'heic', 'heif-enc', ('heif-enc', '-q', '90', '{scene}', '-o', '{out}')),
    ('scene.avif', 'avif', 'avifenc', ('avifenc', '-q', '80', '{scene}', '{out}')),
    ('scene_lossy.jxl', 'jxl', 'cjxl', ('cjxl', '{scene}', '{out}', '-d', '1.0')),
    (
        'scene_from_jpeg.jxl',
        'jxl',
        'cjxl',
        ('cjxl', '{jpg}', '{out}', '--lossless_jpeg=1'),
    ),
    ('scene.jp2', 'jp2', 'opj_compress', ('opj_compress', '-i', '{scene}', '-o', '{out}')),
    ('scene.j2k', 'j2k', 'opj_compress', ('opj_compress', '-i', '{scene}', '-o', '{out}')),
    ('scene_layered.psd', 'psd', 'convert', ('convert', '{scene}', '(', '+clone', ')', '{out}')),
)


def check_licence(row: dict[str, Any]) -> None:
    """Refuse a row with no licence, no licence URL or a licence off :data:`ALLOWED_LICENCES`."""
    name = str(row.get('licence') or '')
    url = str(row.get('licence_url') or '')
    label = row.get('path') or row.get('url') or row.get('file') or row
    if not name or not url:
        raise FetchError(f'row without a licence and licence URL, refused: {label}')
    if name not in ALLOWED_LICENCES:
        raise FetchError(f'licence {name!r} is not on the allow list, row refused: {label}')


def pick_scene(
    instances: dict[str, Any], cocotext: dict[str, Any], pool_ids: set[int]
) -> dict[str, Any]:
    """The lowest image id of ``pool_ids`` with two person boxes of area >= 32 x 32 and a legible COCO-Text
    word; the COCO image row, with its licence name resolved through :data:`COCO_LICENCES`."""
    persons: dict[int, int] = {}
    for ann in instances['annotations']:
        _x, _y, w, h = ann['bbox']
        if (
            ann['category_id'] == PERSON_CATEGORY
            and not ann.get('iscrowd')
            and w * h >= MIN_PERSON_AREA
        ):
            persons[ann['image_id']] = persons.get(ann['image_id'], 0) + 1
    images = {img['id']: img for img in instances['images']}
    for image_id in sorted(pool_ids):
        if image_id not in images or persons.get(image_id, 0) < 2:
            continue
        words = (cocotext['anns'][str(a)] for a in cocotext['imgToAnns'].get(str(image_id), []))
        if any(w['legibility'] == 'legible' for w in words):
            return {**images[image_id], 'licence': COCO_LICENCES[images[image_id]['license']]}
    raise FetchError('no photo of the scene pool meets the scene rule')


def pick_raw(decoded: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """Up to :data:`RAW_PER_EXTENSION` CC0 files LibRaw decoded per extension, seeded and sorted by path; then
    one with flip 5 or 6 and one 4-colour or linear file when the pick has none."""
    pool = sorted(
        (r for r in decoded if r['ok'] and r['licence'] == 'CC0-1.0'), key=lambda r: r['path']
    )
    chosen: list[dict[str, Any]] = []
    for ext in RAW_EXTENSIONS:
        rows = [r for r in pool if r['ext'] == ext]
        chosen += random.Random(f'{seed}:{ext}').sample(rows, min(RAW_PER_EXTENSION, len(rows)))
    for label, wanted in (
        ('flip', lambda r: r['flip'] in RAW_FLIPS),
        ('colours', lambda r: r['colors'] != 3),
    ):
        if not any(wanted(r) for r in chosen):
            extra = [r for r in pool if wanted(r) and r not in chosen]
            if not extra:
                raise FetchError(f'no decoded CC0 RAW with the {label} property to add')
            chosen.append(random.Random(f'{seed}:{label}').choice(extra))
    return sorted(chosen, key=lambda r: r['path'])


def survey_path(row: dict[str, Any]) -> tuple[str, str]:
    """(``preview`` or ``full``, reason) of a survey row, from its recorded sizes via ``preview_serves``.

    A row with no JPEG preview (a bitmap or none) is the engine's ``no_embedded_jpeg``, as ExifTool's picker
    gives for it."""
    if row['preview'] is None:
        return 'full', NO_EMBEDDED_JPEG
    reason = preview_serves(tuple(row['preview']), tuple(row['full']), ())
    return ('preview', PREVIEW_SERVED) if reason is None else ('full', reason)


def survey_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in manifest['raw_survey']:
        path, reason = survey_path(item)
        row = {
            'path': f'raw_survey/{item["file"]}',
            'format': 'raw',
            'url': item['url'],
            'licence': manifest['raw_survey_licence'],
            'licence_url': manifest['raw_survey_licence_url'],
            'made': 'fetched',
            'why': f'preview survey, {item["camera"]}',
            'expect_path': path,
            'expect_reason': reason,
        }
        check_licence(row)
        rows.append(row)
    return rows


def encode_script(names: tuple[str, ...] = ()) -> str:
    """The shell script of the container: install the encoders, record their versions, run each recipe."""
    lines = [
        'apt-get update -qq',
        f'apt-get install -y -qq --no-install-recommends {ENCODE_PACKAGES}',
        'cd /work',
        f'dpkg-query -W {ENCODE_PACKAGES} > encoder_versions.txt',
    ]
    for name, _fmt, _tool, argv in ENCODERS:
        if names and name not in names:
            continue
        done = [a.format(scene='scene.png', jpg='scene_baseline.jpg', out=name) for a in argv]
        lines.append(shlex.join(done))
    lines.append(f'chown -R {os.getuid()}:{os.getgid()} /work')
    return '\n'.join(lines)


def encode_argv(manifest: dict[str, Any], work: Path) -> list[str]:
    """The ``docker run`` argv of the one-off encode; nothing runs here."""
    return [
        'docker',
        'run',
        '--rm',
        '-v',
        f'{work}:/work',
        manifest['encode_image'],
        'sh',
        '-ec',
        encode_script(),
    ]


def encoded_rows(manifest: dict[str, Any], scene: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows = []
    for name, fmt, tool, argv in ENCODERS:
        row = {
            'path': f'encoded/{name}',
            'format': fmt,
            'url': scene['coco_url'] if scene else None,
            'licence': scene['licence'] if scene else None,
            'licence_url': scene['licence_url'] if scene else None,
            'made': f'{tool} ({shlex.join(argv)}), image {manifest["encode_image"]}',
            'why': 'the scene photo in this container',
        }
        rows.append(row)
    return rows


def raw_pick_rows(picked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'path': item['path'],
            'format': 'raw',
            'url': None,
            'licence': item['licence'],
            'licence_url': 'https://creativecommons.org/publicdomain/zero/1.0/',
            'made': 'fetched',
            'why': f'seeded pick, extension {item["ext"]}, flip {item["flip"]}, colours {item["colors"]}',
        }
        for item in picked
    ]


def build_plan(manifest: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Every planned file row; the scene and RAW picks need their annotation inputs."""
    plan = survey_rows(manifest)
    scene = None
    if args.instances and args.cocotext:
        pool = {r['image_id'] for r in json.loads(SCENE_POOL.read_text(encoding='utf-8'))}
        instances = json.loads(args.instances.read_text(encoding='utf-8'))
        scene = pick_scene(instances, json.loads(args.cocotext.read_text(encoding='utf-8')), pool)
        licence_url = next(
            (x['url'] for x in instances['licenses'] if x['id'] == scene['license']), ''
        )
        scene['licence_url'] = licence_url
        plan.append(
            {
                'path': 'scene/scene.jpg',
                'format': 'jpeg',
                'url': scene['coco_url'],
                'licence': scene['licence'],
                'licence_url': licence_url,
                'made': 'fetched',
                'why': f'scene photo, COCO val2017 id {scene["id"]}',
            }
        )
        plan += encoded_rows(manifest, scene)
    if args.decoded:
        decoded = [
            json.loads(line)
            for line in args.decoded.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        plan += raw_pick_rows(pick_raw(decoded))
    for row in plan:
        if row['url'] is not None or row['format'] != 'raw':
            check_licence(row)
    return plan


def run_fetch(args: argparse.Namespace) -> int:
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    plan = build_plan(manifest, args)
    if args.list_only:
        print(json.dumps({'seed': SEED, 'files': plan}, indent=1))
        return 0
    if not (args.instances and args.cocotext and args.decoded):
        raise FetchError('fetch needs --instances, --cocotext and --decoded (or --list-only)')
    listing = {
        Path(urllib.parse.unquote(urllib.parse.urlparse(c['url']).path)).parts[-3]: c
        for c in pixls.parse_pixls_listing(pixls.http_text(pixls.PIXLS_LISTING))
    }
    for row in plan:
        dest = args.out / row['path']
        if row['path'].startswith('raw.pixls.us/'):
            row['url'] = listing[Path(row['path']).name.split('__', 1)[0]]['url']
        if row['url'] is not None and row['made'] == 'fetched':
            download(row['url'], dest)
        if dest.is_file():
            row['bytes'], row['sha256'] = dest.stat().st_size, sha256_file(dest)
    manifest['files'] = plan
    write_json(MANIFEST, manifest)
    missing = [r['path'] for r in plan if 'sha256' not in r]
    logger.info('%d rows, %d not on disk yet (run the encode step)', len(plan), len(missing))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch', help='download the originals and write the manifest')
    f.add_argument('--out', type=Path, required=True)
    f.add_argument('--instances', type=Path, help='COCO instances_val2017.json')
    f.add_argument('--cocotext', type=Path, help='COCO-Text json (anns, imgToAnns)')
    f.add_argument('--decoded', type=Path, help='the survey libraw_*.jsonl')
    f.add_argument('--list-only', action='store_true')
    e = sub.add_parser('encode', help='print the docker argv of the encode step; runs nothing')
    e.add_argument('--out', type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == 'encode':
            manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
            print(shlex.join(encode_argv(manifest, (args.out / 'encoded').resolve())))
            return 0
        return run_fetch(args)
    except FetchError as exc:
        logger.error('%s', exc)
        return 1


if __name__ == '__main__':
    sys.exit(main())
