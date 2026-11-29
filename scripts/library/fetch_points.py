#!/usr/bin/env python3
"""Fetch the points-of-interest data set the place job names landmarks from.

Data: Overture Maps places of one release, filtered to landmark classes with a confidence of at least 0.5
(research note ``docs/research/offline_points_of_interest.md``, RN9a). Its sources carry CDLA-Permissive-2.0,
Apache-2.0 and CC0-1.0 (https://docs.overturemaps.org/attribution/); the credit is in ``ATTRIBUTION.md``. The
file is built once per release by a maintainer (outside the app: it needs DuckDB) and published with its
manifest; this script downloads it. Three files go into ``--out`` (a new, empty directory):

* ``points-<release>.csv.gz``: ``name,kind,lat,lon,country``, one landmark per line;
* ``NOTICE.txt``: Foursquare's notice, which Apache-2.0 asks to travel with its rows;
* ``manifest.json``: the version (``overture-<release>``, with ``:CC,CC`` after it for a country subset),
  the licences, the row count and the SHA-256 of each file. A manifest whose licences are not all among the
  three permissive ones, or whose files do not match their SHA-256, is refused.

``--countries FR,DE`` records a subset: the loader keeps only those countries' rows, and the version says so.

    fetch_points.py --out DIR [--release 2026-11-18.0] [--countries FR,DE] [--base-url URL]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import (
    DownloadTooLargeError,
    FetchError,
    MissingUpstreamError,
    download,
    sha256_file,
    write_json,
)
from src.domain import points_of_interest as poi


if TYPE_CHECKING:
    from collections.abc import Callable


RELEASE = '2026-11-18.0'
BASE_URL = 'https://github.com/davidamacey/OpenProcessor/releases/download/points-{release}/'
"""Where a release's three files are published (an asset of a GitHub release of the project)."""
MANIFEST_MAX_BYTES = 1 << 20
"""A manifest is a few kilobytes of JSON."""
NOTICE_MAX_BYTES = 1 << 20
"""The notice holds three licence texts (about 70 KB); the bound for a manifest that declares no size."""
MARGIN_BYTES = 1 << 20
MIN_DATA_BYTES = 1_000
"""A real file is far larger; this only refuses an error page saved as the file."""


def _countries(text: str | None) -> tuple[str, ...] | None:
    if not text:
        return None
    codes = tuple(sorted({c.strip().upper() for c in text.split(',') if c.strip()}))
    bad = [c for c in codes if not poi.COUNTRY_RE.match(c)]
    if bad or not codes:
        raise FetchError(f'--countries takes ISO two-letter codes, not {bad or text!r}')
    return codes


def _cap(declared: object, is_data: bool) -> int:
    """The most bytes a file may have: the size its manifest declares plus a margin (5 percent, at least a
    mebibyte), else the fixed bound of its kind."""
    if isinstance(declared, int) and not isinstance(declared, bool) and declared > 0:
        return declared + max(MARGIN_BYTES, declared // 20)
    return poi.MAX_DOWNLOAD_BYTES if is_data else NOTICE_MAX_BYTES


def _remote_manifest(base: str, release: str, out: Path) -> poi.Manifest:
    try:
        path = download(
            f'{base}points-{release}.manifest.json',
            out / 'remote-manifest.json',
            max_bytes=MANIFEST_MAX_BYTES,
        )
    except MissingUpstreamError:
        raise FetchError(poi.NOT_PUBLISHED.format(release=release)) from None
    except DownloadTooLargeError:
        raise FetchError(poi.DOWNLOAD_TOO_LARGE.format(name='the manifest')) from None
    try:
        return poi.parse_manifest(json.loads(path.read_text(encoding='utf-8')))
    except (ValueError, poi.PointsDataError) as exc:
        raise FetchError(f'the published manifest of {release} is refused: {exc}') from exc


def main(
    argv: list[str] | None = None, *, on_length: Callable[[int | None], None] | None = None
) -> int:
    """Fetch and check the files; ``on_length`` is told the data file's ``Content-Length`` (``None``: not sent).

    Every refusal is a :class:`FetchError` whose text is a sentence the person is shown; nothing is loaded.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True, help='a new or empty directory')
    parser.add_argument('--release', default=RELEASE)
    parser.add_argument('--countries', help='ISO codes to keep, comma separated (default: all)')
    parser.add_argument(
        '--base-url', help='a folder holding the published files (default: the project release)'
    )
    args = parser.parse_args(argv)
    out: Path = args.out
    if out.exists() and any(out.iterdir()):
        raise FetchError(f'{out} is not empty: fetch into a new directory')
    base = (args.base_url or BASE_URL.format(release=args.release)).rstrip('/') + '/'
    subset = _countries(args.countries)
    remote = _remote_manifest(base, args.release, out)
    if remote.countries is not None or remote.release != args.release:
        raise FetchError(
            f'the published manifest names {remote.dataset_version}, not release {args.release}'
        )
    files: dict[str, dict[str, object]] = {}
    for name in (remote.data_file, remote.notice_file):
        expected = remote.files[name].get('sha256')
        try:
            path = download(
                base + name,
                out / name,
                on_length=on_length if name == remote.data_file else None,
                max_bytes=_cap(remote.files[name].get('bytes'), name == remote.data_file),
            )
        except MissingUpstreamError:
            raise FetchError(poi.NOT_PUBLISHED.format(release=args.release)) from None
        except DownloadTooLargeError:
            raise FetchError(poi.DOWNLOAD_TOO_LARGE.format(name=name)) from None
        if path.stat().st_size < MIN_DATA_BYTES and name == remote.data_file:
            raise FetchError(f'{name} is {path.stat().st_size} bytes, shorter than a real file')
        digest = sha256_file(path)
        if digest != expected:
            raise FetchError(poi.CHECKSUM_REFUSED)
        files[name] = {'url': base + name, 'bytes': path.stat().st_size, 'sha256': digest}
    (out / 'remote-manifest.json').unlink()
    version = poi.version_of(remote.release, subset)
    write_json(
        out / 'manifest.json',
        {
            'dataset_version': version,
            'release': remote.release,
            'source': poi.SOURCE_NAME,
            'theme': 'places',
            'licences': list(remote.licences),
            'countries': None if subset is None else list(subset),
            'rows': remote.rows,
            'data_file': remote.data_file,
            'notice_file': remote.notice_file,
            'fetched_on': dt.datetime.now(dt.UTC).date().isoformat(),
            'files': files,
        },
    )
    print(f'{version}: {len(files)} files in {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
