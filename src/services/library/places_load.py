"""Load the GeoNames place data into ``geo_places`` (deployment-wide reference data).

``python -m src.services.library.places_load DIR`` reads what ``scripts/library/fetch_geonames.py``
wrote (``manifest.json``, ``cities500.zip``, ``admin1CodesASCII.txt``, ``admin2Codes.txt``,
``countryInfo.txt``, ``shapes_all_low.zip``).
File formats are those of the GeoNames export readme
(https://download.geonames.org/export/dump/readme.txt): tab-separated UTF-8; ``cities500.txt`` has
the ``geoname`` table's 19 columns (geonameid, name, asciiname, alternatenames, latitude, longitude,
feature class, feature code, country code, cc2, admin1 code, admin2 code, admin3 code, admin4 code,
population, elevation, dem, timezone, modification date); ``admin1CodesASCII.txt`` and
``admin2Codes.txt`` map ``<country>.<admin1>[.<admin2>]`` to a name. ``shapes_all_low.txt`` (in the
zip) is the readme's "Boundaries" format: a ``geoNameId`` and ``geoJSON`` header, then one tab-separated
line per country, the country's geonameId and its GeoJSON ``Polygon`` or ``MultiPolygon``;
``countryInfo.txt`` gives each country's ISO code (column 0) beside its geonameId (column 16). Every
ring of every polygon becomes a ``geo_country_shapes`` row (ring 0 the outer boundary, then its holes),
which the place job uses for a position with no town in reach. The sections of a populated place
(feature code ``PPLX``, a city's districts) are not loaded, so a photo in a city is placed at the city
(:data:`SECTION_CODE`); ``geo_places.dataset_version`` is the fetched version plus that filter
(:func:`stored_version`). The data is CC BY 4.0 (credited in
``ATTRIBUTION.md``).

One deployment transaction per chunk (``geo_places`` belongs to no project): rows are upserted by
``geonames_id`` through ``unnest`` arrays, rows of an older data set version are deleted at the end;
the country outlines are replaced in one transaction (readers see the old set until it commits);
and every located photo of every library gets an open ``geocoder`` ledger row for the new version
(``seed``), so the place job re-places the libraries with it. A file of the wrong shape is refused
before anything is written.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.db.repos import library_places as repo, library_points as points_repo
from src.db.repos.analysers import geocoder_analyser
from src.db.session import async_session_factory, deployment_tx
from src.domain.points_of_interest import analysed_version
from src.services.projects.script_binding import bind_script_actor


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

CITIES_COLUMNS = 19
SECTION_CODE = 'PPLX'
"""The GeoNames feature code of a section of a populated place (a district: Paris's "Paris 03 Temple",
Rome's "Pigna"). A photo is placed at the nearest row of ``geo_places``; with the districts in, the nearest
row in a city is always a district and the city's own row (``PPLC``, ``PPLA``, ``PPL``) is never held, so a
typed city name names no place. The districts are not loaded; their photos take the city
(https://www.geonames.org/export/codes.html)."""
STORED_FILTER = 'sections-out'
MAX_ROWS = 2_000_000
MAX_UNZIPPED_BYTES = 1 << 30
MAX_RINGS = 500_000
COUNTRY_INFO_COLUMNS = 17
_MEMBER = 'cities500.txt'
_SHAPES_MEMBER = 'shapes_all_low.txt'
_SHAPES_HEADER = 'geoNameId\tgeoJSON'

GeoRow = tuple[
    int, str, str, str, str | None, str | None, str | None, float, float, int | None, str
]
ShapeRow = tuple[int, str, int, int, str, str]
"""``geo_country_shapes`` columns: country geonameId, ISO code, part, ring, outline text, version."""


class PlaceDataError(ValueError):
    """A data file that is not what the GeoNames export documents."""


def stored_version(manifest_version: str) -> str:
    """The version ``geo_places`` stores: the fetched data set's, named by the filter its rows went through,
    so a reload of the same fetch replaces rows loaded without it (and the places job runs again)."""
    return f'{manifest_version}+{STORED_FILTER}'


def parse_names(text: str) -> dict[str, str]:
    """``code`` to ``name`` from an ``admin1CodesASCII.txt`` or ``admin2Codes.txt`` body (the ASCII
    name column when the name is empty)."""
    out: dict[str, str] = {}
    for fields in csv.reader(io.StringIO(text), delimiter='\t', quoting=csv.QUOTE_NONE):
        if not fields:
            continue
        if len(fields) != 4:
            raise PlaceDataError(f'a code file row has {len(fields)} columns, not 4: {fields[:2]}')
        out[fields[0]] = fields[1] or fields[2]
    return out


def parse_cities(
    lines: Iterator[str], admin1: Mapping[str, str], admin2: Mapping[str, str], version: str
) -> Iterator[GeoRow]:
    """The ``geo_places`` rows of ``cities500.txt`` lines, but the sections of a populated place
    (:data:`SECTION_CODE`). A row with a bad shape, coordinate or id raises :class:`PlaceDataError`,
    a section's included; nothing else is skipped."""
    for number, line in enumerate(lines, 1):
        fields = line.rstrip('\n').split('\t')
        if number > MAX_ROWS:
            raise PlaceDataError(f'more than {MAX_ROWS} rows: not cities500')
        if len(fields) != CITIES_COLUMNS:
            raise PlaceDataError(f'cities500 line {number}: {len(fields)} columns, not 19')
        try:
            geonames_id, lat, lon = int(fields[0]), float(fields[4]), float(fields[5])
            population = int(fields[14]) if fields[14] else None
        except ValueError as exc:
            raise PlaceDataError(f'cities500 line {number}: {exc}') from exc
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or not fields[8]:
            raise PlaceDataError(f'cities500 line {number}: no valid position or country')
        if fields[7] == SECTION_CODE:
            continue
        country, a1, a2 = fields[8], fields[10] or None, fields[11] or None
        a1_name = admin1.get(f'{country}.{a1}') if a1 else None
        a2_name = admin2.get(f'{country}.{a1}.{a2}') if a1 and a2 else None
        yield (
            geonames_id, fields[1], fields[2], country, a1, a1_name, a2_name,
            lat, lon, population, version,
        )  # fmt: skip


def parse_country_ids(text: str) -> dict[int, str]:
    """``geonameId`` to ISO code from a ``countryInfo.txt`` body (comment lines start with ``#``; a
    country with no geonameId has no shape and is left out)."""
    out: dict[int, str] = {}
    for fields in csv.reader(
        (line for line in io.StringIO(text) if not line.startswith('#') and line.strip()),
        delimiter='\t',
        quoting=csv.QUOTE_NONE,
    ):
        if len(fields) < COUNTRY_INFO_COLUMNS:
            raise PlaceDataError(
                f'a countryInfo row has {len(fields)} columns, fewer than 17: {fields[:2]}'
            )
        if fields[16].isdigit():
            out[int(fields[16])] = fields[0]
    return out


def _number(value: Any, number: int) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PlaceDataError(f'shapes_all_low line {number}: bad coordinate {value!r}')
    return str(value)


def _outline(ring: Any, number: int) -> str | None:
    """The ``polygon`` text of a GeoJSON ring (``[lon, lat]`` points, the first point repeated at the
    end), or ``None`` for a ring with fewer than three distinct points (no area)."""
    if not isinstance(ring, list):
        raise PlaceDataError(f'shapes_all_low line {number}: a ring is not a list')
    points: list[tuple[str, str]] = []
    for point in ring:
        if not isinstance(point, list) or len(point) < 2:
            raise PlaceDataError(f'shapes_all_low line {number}: bad point {point!r}')
        lon, lat = _number(point[0], number), _number(point[1], number)
        if not (-180 <= float(lon) <= 180 and -90 <= float(lat) <= 90):
            raise PlaceDataError(f'shapes_all_low line {number}: no valid position {lon},{lat}')
        points.append((lon, lat))
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(set(points)) < 3:
        return None
    return '(' + ','.join(f'({lon},{lat})' for lon, lat in points) + ')'


def _polygons(geometry: Any, number: int) -> list[Any]:
    kind = geometry.get('type') if isinstance(geometry, dict) else None
    coordinates = geometry.get('coordinates') if isinstance(geometry, dict) else None
    if kind not in ('Polygon', 'MultiPolygon') or not isinstance(coordinates, list):
        raise PlaceDataError(f'shapes_all_low line {number}: a {kind} is not a country shape')
    return [coordinates] if kind == 'Polygon' else coordinates


def parse_shapes(
    lines: Iterator[str], countries: Mapping[int, str], version: str
) -> Iterator[ShapeRow]:
    """The ``geo_country_shapes`` rows of ``shapes_all_low.txt`` lines (header first). A line that is
    not a country of ``countries`` or not a GeoJSON polygon raises :class:`PlaceDataError`; a ring with
    no area is dropped, which loses nothing a position can fall in."""
    header = next(lines, '').rstrip('\n')
    if header != _SHAPES_HEADER:
        raise PlaceDataError(f'shapes_all_low header is {header!r}, not {_SHAPES_HEADER!r}')
    rings = 0
    for number, line in enumerate(lines, 2):
        fields = line.rstrip('\n').split('\t')
        if len(fields) != 2:
            raise PlaceDataError(f'shapes_all_low line {number}: {len(fields)} columns, not 2')
        try:
            geonames_id, geometry = int(fields[0]), json.loads(fields[1])
        except ValueError as exc:
            raise PlaceDataError(f'shapes_all_low line {number}: {exc}') from exc
        if geonames_id not in countries:
            raise PlaceDataError(f'shapes_all_low line {number}: no country {geonames_id}')
        for part, polygon in enumerate(_polygons(geometry, number)):
            for ring, points in enumerate(polygon):
                outline = _outline(points, number)
                if outline is None:
                    continue
                rings += 1
                if rings > MAX_RINGS:
                    raise PlaceDataError(f'more than {MAX_RINGS} rings: not shapes_all_low')
                yield geonames_id, countries[geonames_id], part, ring, outline, version


def _unzipped(path: Path, member: str) -> Iterator[str]:
    """The lines of ``member`` of the zip at ``path``, refused above :data:`MAX_UNZIPPED_BYTES`."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        if info.file_size > MAX_UNZIPPED_BYTES:
            raise PlaceDataError(f'{member} is larger than {MAX_UNZIPPED_BYTES} bytes')
        with archive.open(info) as raw:
            yield from io.TextIOWrapper(raw, encoding='utf-8')


def _read(directory: Path) -> tuple[str, list[GeoRow], list[ShapeRow]]:
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    version = stored_version(str(manifest['dataset_version']))
    admin1 = parse_names((directory / 'admin1CodesASCII.txt').read_text(encoding='utf-8'))
    admin2 = parse_names((directory / 'admin2Codes.txt').read_text(encoding='utf-8'))
    countries = parse_country_ids((directory / 'countryInfo.txt').read_text(encoding='utf-8'))
    rows = list(
        parse_cities(_unzipped(directory / 'cities500.zip', _MEMBER), admin1, admin2, version)
    )
    if not rows:
        raise PlaceDataError('cities500.txt has no row')
    shapes = list(
        parse_shapes(
            _unzipped(directory / 'shapes_all_low.zip', _SHAPES_MEMBER), countries, version
        )
    )
    if not shapes:
        raise PlaceDataError('shapes_all_low.txt has no ring')
    return version, rows, shapes


async def loaded_version() -> str | None:
    """The version of the data set (towns and country outlines of one version), ``None`` while it is
    not fully loaded."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'read the place data set') as tx,
    ):
        return await repo.dataset_version(tx)


async def load(directory: Path) -> dict[str, int | str]:
    """Load the data set of ``directory``; its version and the counts of towns loaded, towns of an
    old version removed, country rings loaded and ledger rows opened."""
    version, rows, shapes = await asyncio.to_thread(_read, directory)
    async with async_session_factory()() as session:
        for start in range(0, len(rows), repo.GEO_CHUNK):
            async with deployment_tx(session, 'load geo_places'):
                await repo.upsert_geo_places(session, rows[start : start + repo.GEO_CHUNK])
        async with deployment_tx(session, 'drop old geo_places versions'):
            removed = await repo.delete_other_versions(session, version)
        async with deployment_tx(session, 'replace geo_country_shapes'):
            await repo.replace_country_shapes(session, shapes)
        opened = await seed(session, version)
    return {
        'version': version,
        'loaded': len(rows),
        'removed': removed,
        'rings': len(shapes),
        'opened': opened,
    }


async def seed(session: AsyncSession, version: str) -> int:
    """Open a ``geocoder`` ledger row for every located photo (a library's job places it) that has
    none or has one done for another version (the towns' version, with the points' when those are loaded:
    :func:`src.domain.points_of_interest.analysed_version`); chunked by key range, one transaction each."""
    opened = 0
    after = 0
    async with deployment_tx(session, 'find the last photo key') as tx:
        last = await repo.max_photo_key(tx)
        analyser = await geocoder_analyser(
            tx, analysed_version(version, await points_repo.loaded_version(tx))
        )
    while after < last:
        upto = after + repo.SEED_CHUNK
        async with deployment_tx(session, 'open place work') as tx:
            opened += await repo.seed_pending(tx, analyser, after=after, upto=upto)
        after = upto
    return opened


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('directory', type=Path, help='the output directory of fetch_geonames.py')
    args = parser.parse_args(argv)
    bind_script_actor('places load')
    print(json.dumps(asyncio.run(load(args.directory)), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
