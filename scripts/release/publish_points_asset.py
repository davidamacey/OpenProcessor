#!/usr/bin/env python3
"""Stage the points-of-interest data file as a release asset set, locally.

Usage:
    scripts/release/publish_points_asset.py --source-dir DIR --out DIR
    scripts/release/publish_points_asset.py --verify DIR

``--source-dir`` holds what the maintainer build produced outside the app (it needs DuckDB, see
``src/services/points_fetch.py``): the data file, ``NOTICE.txt`` (Foursquare's notice) and ``manifest.json``.
``--out`` must be missing or empty and receives the flat file set of the GitHub release ``points-<release>``,
the names ``scripts/library/fetch_points.py`` downloads:

    points-<release>.csv.gz          the data
    NOTICE.txt                       Foursquare's notice, which Apache-2.0 asks to travel with its rows
    points-<release>.manifest.json   the manifest the fetcher reads first
    OVERTURE-LICENCE-NOTE.txt        the credit and the three source licences (owner decision Q14)
    SHA256SUMS                       ``sha256sum -c`` format, every file but itself

The manifest is read with the same rules the app applies (``src.domain.points_of_interest.parse_manifest``:
Overture places, only the three permissive licences, a notice file) and must name the whole world, not a
country subset. Both files must match the SHA-256 it names. Nothing is uploaded: this tool has no network
code, and the owner decides when a release carries the set (``docs/design/deployment_profiles_plan.md``,
lane 12).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.domain import points_of_interest as poi
from src.utils.http_download import sha256_file


NOTE_FILE = ROOT / 'scripts' / 'release' / 'points_notice' / 'OVERTURE-LICENCE-NOTE.txt'
NOTE_NAME = 'OVERTURE-LICENCE-NOTE.txt'
SOURCE_MANIFEST = 'manifest.json'


class PublishError(Exception):
    """The set cannot be built or does not verify."""


def _checked_manifest(source: Path) -> poi.Manifest:
    path = source / SOURCE_MANIFEST
    if not path.is_file():
        raise PublishError(f'{path}: no such file')
    try:
        manifest = poi.parse_manifest(json.loads(path.read_text(encoding='utf-8')))
    except (ValueError, poi.PointsDataError) as exc:
        raise PublishError(f'{path} is refused: {exc}') from exc
    if manifest.countries is not None:
        raise PublishError(
            f'{path}: a country subset ({manifest.dataset_version}) is not published'
        )
    if not manifest.data_file.startswith(f'points-{manifest.release}.'):
        raise PublishError(
            f'{path}: data file {manifest.data_file!r} is not named points-{manifest.release}.<ext>'
        )
    for name in (manifest.data_file, manifest.notice_file):
        file = source / name
        if not file.is_file():
            raise PublishError(f'{file}: no such file')
        if sha256_file(file) != manifest.files[name]['sha256']:
            raise PublishError(f'{file}: SHA-256 differs from the manifest')
    return manifest


def publish(source: Path, out: Path) -> Path:
    """Write the asset set of one release into ``out``; returns ``out``.

    Raises:
        PublishError: ``out`` is not empty, or a source file is missing, refused or does not match its
            checksum. Nothing is written in that case.
    """
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise PublishError(f'{out} is not empty')
    manifest = _checked_manifest(source)
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    try:
        for name in (manifest.data_file, manifest.notice_file):
            shutil.copyfile(source / name, out / name)
        shutil.copyfile(source / SOURCE_MANIFEST, out / f'points-{manifest.release}.manifest.json')
        shutil.copyfile(NOTE_FILE, out / NOTE_NAME)
        sums = [f'{sha256_file(p)}  {p.name}' for p in sorted(out.iterdir())]
        (out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n', encoding='utf-8')
    except BaseException:
        if created:
            shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def verify(folder: Path) -> list[str]:
    """What is wrong with a staged set: a file that differs from SHA256SUMS or the manifest, a missing or an
    unlisted file, no licence note. An empty list is a good set."""
    sums_file = folder / 'SHA256SUMS'
    manifests = sorted(folder.glob('points-*.manifest.json'))
    if not sums_file.is_file() or len(manifests) != 1:
        return [f'{folder}: no SHA256SUMS or not exactly one points-<release>.manifest.json']
    problems: list[str] = []
    recorded: dict[str, str] = {}
    for line in sums_file.read_text(encoding='utf-8').splitlines():
        digest, _, name = line.partition('  ')
        recorded[name] = digest
    for name, digest in recorded.items():
        path = folder / name
        if not path.is_file():
            problems.append(f'{name}: listed in SHA256SUMS but missing')
        elif sha256_file(path) != digest:
            problems.append(f'{name}: SHA-256 differs from SHA256SUMS')
    problems += [
        f'{p.name}: not listed in SHA256SUMS'
        for p in sorted(folder.iterdir())
        if p.name != 'SHA256SUMS' and p.name not in recorded
    ]
    if NOTE_NAME not in recorded:
        problems.append(f'{NOTE_NAME}: the licence note is missing')
    try:
        manifest = poi.parse_manifest(json.loads(manifests[0].read_text(encoding='utf-8')))
    except (ValueError, poi.PointsDataError) as exc:
        return [*problems, f'{manifests[0].name} is refused: {exc}']
    problems += [
        f'{name}: SHA-256 differs from the manifest'
        for name in (manifest.data_file, manifest.notice_file)
        if (folder / name).is_file()
        and sha256_file(folder / name) != manifest.files[name]['sha256']
    ]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=2)[0])
    parser.add_argument('--source-dir', type=Path, help='folder with the maintainer build')
    parser.add_argument('--out', type=Path, help='new or empty folder for the asset set')
    parser.add_argument('--verify', type=Path, metavar='DIR', help='check a staged set and exit')
    args = parser.parse_args(argv)
    try:
        if args.verify:
            problems = verify(args.verify)
            for problem in problems:
                print(f'ERROR: {problem}', file=sys.stderr)
            return 1 if problems else 0
        if not (args.source_dir and args.out):
            parser.error('--source-dir and --out are required')
        out = publish(args.source_dir, args.out)
    except PublishError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(f'wrote {out} ({len(list(out.iterdir()))} files); nothing was uploaded')
    return 0


if __name__ == '__main__':
    sys.exit(main())
