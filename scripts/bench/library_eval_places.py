"""Country agreement of the library's offline place lookup on labelled photos (owed by lane L-A6).

The lookup is the product's own: the nearest-town statement of ``src.db.repos.library_places``
(``NEAREST``) over the loaded GeoNames ``geo_places``, the country-outline statement (``COUNTRY_OF``)
over ``geo_country_shapes``, and the rule of the place job
(:func:`src.services.library.places.place_row`: the nearest town within ``MAX_KM``, else the country
outline the position lies in, else no place).
A labelled photo is a position and the ISO country it was taken in; a photo with no place counts as a
miss. The bar is an agreement of at least 0.98 with a 95 percent Wilson lower bound of at least 0.97 on
at least 1,000 labelled photos; the script exits 1 below the bar and 2 with too few photos.

Labels are a CSV ``lat,lon,country`` (``--labels``), or the pin of ``fetch_geotagged_commons.py``
(``--commons-manifest``) with the country of each of its sites (``--site-country SITE=CC``, repeated):
the photos' own EXIF positions with the country of the site they were found at. Public photos only.

    library_eval_places.py --labels labelled.csv
    library_eval_places.py --commons-manifest pin.json --site-country Lisbon=PT --site-country Paris=FR

Run it against a database that holds the loaded data set (``python -m
src.services.library.places_load``); it only reads ``geo_places`` and ``geo_country_shapes``, as the app role through the product's
``OP_DB_*`` settings (the same ones the API reads), never the superuser.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.db.repos import library_places
from src.services.library.places import MAX_KM, place_row


if TYPE_CHECKING:
    from collections.abc import Sequence

BAR = 0.98
LOWER_BOUND = 0.97
MIN_PHOTOS = 1_000
CHUNK = 500
Z95 = 1.959964
Label = tuple[float, float, str]


def wilson_lower(hits: int, total: int, z: float = Z95) -> float:
    """The lower end of the Wilson score interval of ``hits`` in ``total`` trials."""
    if total == 0:
        return 0.0
    p = hits / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - spread) / (1 + z * z / total)


def read_labels(path: Path) -> list[Label]:
    with path.open(newline='', encoding='utf-8') as handle:
        return [
            (float(r['lat']), float(r['lon']), r['country'].strip().upper())
            for r in csv.DictReader(handle)
        ]


def read_commons(path: Path, site_country: dict[str, str]) -> list[Label]:
    images = json.loads(path.read_text(encoding='utf-8'))['images']
    missing = sorted({i['site'] for i in images} - set(site_country))
    if missing:
        raise SystemExit(f'no --site-country for the sites: {missing}')
    return [(i['lat'], i['lon'], site_country[i['site']]) for i in images]


def _positions(conn: Any, statement: Any, keys: list[int], chunk: Sequence[Label]) -> list[Any]:
    """The rows of one of the repository's ``unnest(keys, lats, lons)`` statements on a raw psycopg
    connection: its ``:name`` binds become ``%(name)s`` and its three arrays are typed."""
    sql = re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))
    for name in ('keys', 'lats', 'lons'):
        sql = sql.replace(
            f'%({name})s', f'%({name})s::{"bigint" if name == "keys" else "float8"}[]'
        )
    params = {'keys': keys, 'lats': [c[0] for c in chunk], 'lons': [c[1] for c in chunk]}
    return list(conn.execute(sql, params).fetchall())


def lookup(conn: Any, labels: Sequence[Label]) -> list[str | None]:
    """The country the product names for each position, ``None`` where it names no place: the
    nearest town within ``MAX_KM``, else the country outline the position lies in."""
    found: dict[int, str | None] = {}
    for start in range(0, len(labels), CHUNK):
        chunk = labels[start : start + CHUNK]
        keys = list(range(start, start + len(chunk)))
        countries = dict(_positions(conn, library_places.COUNTRY_OF, keys, chunk))
        for key, geonames_id, name, country, admin1, admin2, km in _positions(
            conn, library_places.NEAREST, keys, chunk
        ):
            near = (
                None
                if geonames_id is None
                else library_places.NearestPlace(geonames_id, name, country, admin1, admin2, km)
            )
            row = place_row(key, 0, near, 'store', countries.get(key))
            found[key] = None if row is None else row['country_code']
    return [found.get(i) for i in range(len(labels))]


def lookup_as_app(labels: Sequence[Label]) -> list[str | None]:
    """``lookup`` on a connection of the product's own app role (``OP_DB_*`` settings); ``geo_places``
    holds no project data, so no superuser and no secrets file beyond the app's own are needed."""
    from src.db.engine import one_off_connection

    with one_off_connection('app', 'op-places-eval') as sa:
        conn = sa.connection.driver_connection
        if conn is None:
            raise SystemExit('no database connection')
        conn.autocommit = True
        return lookup(conn, labels)


def report(labels: Sequence[Label], named: Sequence[str | None]) -> dict[str, Any]:
    hits = sum(1 for (_, _, truth), got in zip(labels, named, strict=True) if truth == got)
    misses = Counter(
        f'{truth}->{got or "none"}'
        for (_, _, truth), got in zip(labels, named, strict=True)
        if truth != got
    )
    total = len(labels)
    agreement = hits / total if total else 0.0
    lower = wilson_lower(hits, total)
    return {
        'photos': total,
        'agreement': round(agreement, 4),
        'wilson_lower_95': round(lower, 4),
        'no_place': sum(1 for g in named if g is None),
        'max_km': MAX_KM,
        'bar': BAR,
        'lower_bound_bar': LOWER_BOUND,
        'meets_bar': total >= MIN_PHOTOS and agreement >= BAR and lower >= LOWER_BOUND,
        'worst_confusions': misses.most_common(10),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--labels', type=Path, help='CSV with lat,lon,country')
    parser.add_argument('--commons-manifest', type=Path)
    parser.add_argument('--site-country', action='append', default=[], metavar='SITE=CC')
    args = parser.parse_args(argv)
    if (args.labels is None) == (args.commons_manifest is None):
        parser.error('give exactly one of --labels and --commons-manifest')
    labels = (
        read_labels(args.labels)
        if args.labels
        else read_commons(args.commons_manifest, dict(s.split('=', 1) for s in args.site_country))
    )
    named = lookup_as_app(labels)
    result = report(labels, named)
    print(json.dumps(result, indent=2, sort_keys=True))
    if len(labels) < MIN_PHOTOS:
        return 2
    return 0 if result['meets_bar'] else 1


if __name__ == '__main__':
    sys.exit(main())
