#!/usr/bin/env python3
"""Maintainer step, once per Overture release: build the points-of-interest files the app downloads.

Not part of the app and not run by any test: it reads the places theme of one Overture Maps release from the
public bucket (about 12 GB over the network, no account) with DuckDB, keeps the landmark classes of
``src/domain/points_of_interest.py`` (the same list and confidence floor the loader enforces), and writes into
``--out`` (a new, empty directory):

* ``points-<release>.csv.gz``: ``id,name,kind,lat,lon,country``, where ``id`` is Overture's feature id, a GERS id
  (a UUID that the GERS registry keeps stable for places across releases, https://docs.overturemaps.org/gers/);
  it is the landmark's public key, so a reordered or newer file never moves a photo to another landmark;
* ``points-<release>.manifest.json``: version, licences, row count and SHA-256 of each file (what
  ``src/services/library/points_fetch.py`` checks);
* ``NOTICE.txt``: Foursquare's notice with the Apache-2.0 and CDLA-Permissive-2.0 texts, which the data must carry
  (https://docs.overturemaps.org/attribution/). Their texts are read from ``--licence-dir``, a folder the
  maintainer fills from the pages below: ``foursquare-NOTICE.txt`` (https://opensource.foursquare.com/places-notice-txt/),
  ``Apache-2.0.txt`` (https://www.apache.org/licenses/LICENSE-2.0.txt) and ``CDLA-Permissive-2.0.txt``
  (https://cdla.dev/permissive-2-0/). A missing text stops the build.

DuckDB is not a dependency of the app, the image or the venv: install it for this run only
(``python3 -m venv /tmp/duck && /tmp/duck/bin/pip install duckdb``). Query shape:
https://docs.overturemaps.org/getting-data/duckdb/ (``httpfs``, ``s3_region``, ``read_parquet`` over the
``theme=places/type=place`` folder; fields from https://docs.overturemaps.org/schema/reference/places/place/).
Publishing the three files as the assets of the GitHub release ``points-<release>`` is the owner's decision.

    build_points.py --release 2026-11-18.0 --out DIR --licence-dir DIR [--countries FR,AT]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import sha256_file, write_json
from src.domain import points_of_interest as poi


BUCKET = 's3://overturemaps-us-west-2/release/{release}/theme=places/type=place/*'
REGION = 'us-west-2'
LICENCE_FILES = {
    'foursquare-NOTICE.txt': 'Foursquare NOTICE (https://opensource.foursquare.com/places-notice-txt/)',
    'Apache-2.0.txt': 'Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)',
    'CDLA-Permissive-2.0.txt': 'CDLA Permissive 2.0 (https://cdla.dev/permissive-2-0/)',
}


def _quoted(values: list[str]) -> str:
    return ', '.join("'" + v.replace("'", "''") + "'" for v in values)


def kind_predicate(column: str = 'taxonomy.primary') -> str:
    """The landmark rule of the domain as SQL: the listed classes, or a class ending in a listed suffix."""
    suffixes = ' OR '.join(f"endswith({column}, '{s}')" for s in poi.LANDMARK_SUFFIXES)
    return f'({column} IN ({_quoted(sorted(poi.LANDMARK_KINDS))}) OR {suffixes})'


def landmarks_sql(release: str, countries: tuple[str, ...] | None = None) -> str:
    """The query over one release: a name, a landmark class, a confidence at or above the floor, not closed."""
    country = 'list_extract(addresses, 1).country'
    where = [
        'names.primary IS NOT NULL',
        f"coalesce(operating_status, 'open') <> '{poi.CLOSED_STATUS}'",
        f'confidence >= {poi.MIN_CONFIDENCE}',
        kind_predicate(),
    ]
    if countries:
        where.append(f'{country} IN ({_quoted(list(countries))})')
    return (
        f'SELECT id::varchar AS id, trim(names.primary) AS name, taxonomy.primary AS kind, bbox.ymin AS lat, bbox.xmin AS lon, '  # nosec B608  constants of the domain
        f"coalesce({country}, '') AS country, "
        'list_distinct(list_transform(sources, x -> x.license)) AS licences '
        f"FROM read_parquet('{BUCKET.format(release=release)}', hive_partitioning = 1) "
        f'WHERE {" AND ".join(where)} ORDER BY id'
    )


def notice_text(licence_dir: Path) -> str:
    missing = [n for n in LICENCE_FILES if not (licence_dir / n).is_file()]
    if missing:
        raise SystemExit(f'--licence-dir lacks {missing}: save each text from {LICENCE_FILES}')
    parts = [
        f'=== {LICENCE_FILES[n]} ===\n{(licence_dir / n).read_text(encoding="utf-8").strip()}\n'
        for n in LICENCE_FILES
    ]
    return '\n'.join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--release', required=True, help='an Overture release, such as 2026-11-18.0'
    )
    parser.add_argument('--out', type=Path, required=True, help='a new or empty directory')
    parser.add_argument('--licence-dir', type=Path, required=True, help='the three licence texts')
    parser.add_argument('--countries', help='trial build: ISO codes to keep, comma separated')
    args = parser.parse_args(argv)
    subset = (
        tuple(sorted({c.strip().upper() for c in args.countries.split(',') if c.strip()}))
        if args.countries
        else None
    )
    if subset and not all(poi.COUNTRY_RE.match(c) for c in subset):
        raise SystemExit(f'--countries takes ISO two-letter codes, not {subset}')
    out: Path = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty: build into a new directory')
    notice = notice_text(args.licence_dir)
    try:
        import duckdb  # lazily: DuckDB is a maintainer tool, not a dependency of the app
    except ModuleNotFoundError:
        raise SystemExit(
            'this script needs DuckDB: python3 -m venv /tmp/duck && /tmp/duck/bin/pip install duckdb'
        ) from None
    out.mkdir(parents=True, exist_ok=True)
    data = out / f'points-{args.release}.csv.gz'
    con = duckdb.connect()
    con.execute('INSTALL httpfs; LOAD httpfs;')
    con.execute(f"SET s3_region = '{REGION}'")
    con.execute(f'CREATE TEMP TABLE landmarks AS {landmarks_sql(args.release, subset)}')  # nosec B608  built from the domain's constants
    licences = sorted(
        {
            x
            for (row,) in con.execute('SELECT licences FROM landmarks').fetchall()
            for x in row or []
            if x
        }
    )
    refused = [x for x in licences if x not in poi.ACCEPTED_LICENCES]
    if refused:
        raise SystemExit(
            f'the rows carry licences outside the three permissive ones: {refused}; nothing written'
        )
    con.execute(
        f"COPY (SELECT {', '.join(poi.CSV_COLUMNS)} FROM landmarks) TO '{data}' (FORMAT csv, HEADER, COMPRESSION gzip)"  # nosec B608  fixed column names and a path of this script
    )
    rows = con.execute('SELECT count(*) FROM landmarks').fetchone()[0]
    (out / 'NOTICE.txt').write_text(notice, encoding='utf-8')
    manifest = {
        'dataset_version': poi.version_of(args.release, subset),
        'release': args.release,
        'source': poi.SOURCE_NAME,
        'theme': 'places',
        'licences': sorted(poi.ACCEPTED_LICENCES & set(licences)) or sorted(poi.ACCEPTED_LICENCES),
        'rows': rows,
        'data_file': data.name,
        'notice_file': 'NOTICE.txt',
        'files': {
            n: {'sha256': sha256_file(out / n), 'bytes': (out / n).stat().st_size}
            for n in (data.name, 'NOTICE.txt')
        },
    }
    write_json(out / f'points-{args.release}.manifest.json', manifest)
    print(json.dumps({'version': manifest['dataset_version'], 'rows': rows}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
