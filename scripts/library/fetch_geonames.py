#!/usr/bin/env python3
"""Fetch the GeoNames place data the place job matches photo positions against.

Source: https://download.geonames.org/export/dump/ (licence Creative Commons Attribution 4.0,
https://creativecommons.org/licenses/by/4.0/, stated in that folder's readme.txt; the credit is in
ATTRIBUTION.md). Six files go into ``--out`` (a new, empty directory):

* ``cities500.zip``: every place with a population above 500 or the seat of an administrative
  division down to PPLA4 (about 237,000 rows); tab-separated UTF-8, the ``geoname`` table columns;
* ``admin1CodesASCII.txt``: ``code<TAB>name<TAB>name ascii<TAB>geonameid``, the code being
  ``<country>.<admin1 code>``;
* ``admin2Codes.txt``: ``<country>.<admin1>.<admin2><TAB>name<TAB>name ascii<TAB>geonameid``;
* ``countryInfo.txt``: one line per country, the ISO code in column 0 and the country's geonameid in
  column 16;
* ``shapes_all_low.zip``: ``shapes_all_low.txt``, the country boundaries in the readme's "Boundaries"
  format (header ``geoNameId<TAB>geoJSON``, then a country's geonameid and its GeoJSON ``Polygon`` or
  ``MultiPolygon`` per line; about 250 countries, Antarctica included, 38,000 rings). They place a
  photo that is far from every town in its country;
* ``alternateNamesV2.zip``: ``alternateNamesV2.txt``, every alternate name of every place (about 800 MB
  unzipped; columns alternateNameId, geonameid, isolanguage, alternate name, isPreferredName, isShortName,
  isColloquial, isHistoric, from, to). The loader keeps the names of the first-level regions only, so a region
  typed by the name people know ("Faro District", a translation) is understood.

``manifest.json`` records the date, the URLs, the sizes, the SHA-256 of each file and the data set
version (``geonames-<date>``) that the loader (``python -m src.services.library.places_load``) stores
in ``geo_places.dataset_version``.

    fetch_geonames.py --out DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, download, sha256_file, write_json


BASE = 'https://download.geonames.org/export/dump/'
FILES = (
    'cities500.zip',
    'admin1CodesASCII.txt',
    'admin2Codes.txt',
    'countryInfo.txt',
    'shapes_all_low.zip',
    'alternateNamesV2.zip',
)
LICENCE = 'CC-BY-4.0'
MIN_BYTES = {
    'cities500.zip': 5_000_000,
    'admin1CodesASCII.txt': 50_000,
    'admin2Codes.txt': 500_000,
    'countryInfo.txt': 20_000,
    'shapes_all_low.zip': 500_000,
    'alternateNamesV2.zip': 100_000_000,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True, help='a new or empty directory')
    args = parser.parse_args(argv)
    out: Path = args.out
    if out.exists() and any(out.iterdir()):
        raise FetchError(f'{out} is not empty: fetch into a new directory')
    today = dt.datetime.now(dt.UTC).date().isoformat()
    files: dict[str, dict[str, object]] = {}
    for name in FILES:
        path = download(BASE + name, out / name)
        size = path.stat().st_size
        if size < MIN_BYTES[name]:
            raise FetchError(
                f'{name} is {size} bytes, shorter than a real file ({MIN_BYTES[name]})'
            )
        files[name] = {'url': BASE + name, 'bytes': size, 'sha256': sha256_file(path)}
    write_json(
        out / 'manifest.json',
        {
            'dataset_version': f'geonames-{today}',
            'fetched_on': today,
            'licence': LICENCE,
            'source': BASE,
            'files': files,
        },
    )
    print(f'geonames-{today}: {len(files)} files in {out} (licence {LICENCE})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
