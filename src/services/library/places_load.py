"""Load the GeoNames place data into ``geo_places`` (deployment-wide reference data).

``python -m src.services.library.places_load DIR`` reads what ``scripts/library/fetch_geonames.py``
wrote (``manifest.json``, ``cities500.zip``, ``admin1CodesASCII.txt``, ``admin2Codes.txt``,
``countryInfo.txt``, ``shapes_all_low.zip``, ``alternateNamesV2.zip``).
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
which the place job uses for a position with no town in reach. The districts of a city are loaded with the id
of the town they belong to in ``parent_geonames_id`` (:func:`district_parents`), and the place job places a photo
at that town: a photo in an arrondissement is held by Paris, and the district row still anchors the position
(a photo in the 16th is nearer Passy than Neuilly's centre). GeoNames files some districts as towns (Paris's
arrondissements are ``PPL``, Marseille's ``PPLA5``) and some as sections of a populated place (feature code
``PPLX``, :data:`SECTION_CODE`: Lyon's arrondissements, Rome's "Pigna"); a section with no town is not loaded, so
no photo is held by a neighbourhood. ``geo_places.dataset_version`` is the fetched version plus those steps
(:func:`stored_version`). The data is CC BY 4.0 (credited in
``ATTRIBUTION.md``).

The other names of a first-level region (``alternateNamesV2.txt`` in its zip: ``alternateNameId``, ``geonameid``,
``isolanguage``, ``alternate name``, ``isPreferredName``, ``isShortName``, ``isColloquial``, ``isHistoric``,
``from``, ``to``) go to ``geo_place_aliases`` (:func:`parse_aliases`), so a person who types "Faro District" or a
translation of the region's name is understood: the name of the region's ``geonameid`` in the languages the library
reads (:func:`alias_languages`), never a historic name or a pseudo-language (``abbr``, ``link``, ``wkdt``, ...).
GeoNames lists no "Algarve" for the Faro district (the Algarve is an area of its own there), so the names it lacks
are in ``examples/place_aliases.json`` with the source of each (:func:`curated_aliases`). Each row is an :class:`~src.domain.place_rows.AliasRow` that carries its source
(``curated`` or ``geonames``); the curated rows come first, so a curated name wins a clash of keys. The table is
replaced whole in one transaction.

One deployment transaction per chunk (``geo_places`` belongs to no project): rows are upserted by
``geonames_id`` through ``unnest`` arrays, rows of an older data set version are deleted at the end;
the country outlines are replaced in one transaction (readers see the old set until it commits);
and every located photo of every library gets an open ``geocoder`` ledger row for the new version
(``seed``), so the place job re-places the libraries with it. Each of those steps (the town chunks, the outlines,
the aliases, the ledger rows) is a transaction of its own, so a failure between two leaves the earlier ones
loaded: loaded towns and outlines make :func:`loaded_version` answer, and ``places install`` loads again only
with ``--force``. A file of the wrong shape is refused before anything is written.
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

from src.db.engine import run_with_engine
from src.db.repos import (
    library_place_reads as reads,
    library_places as repo,
    library_points as points_repo,
)
from src.db.repos.analysers import geocoder_analyser
from src.db.session import async_session_factory, deployment_tx
from src.domain.place_rows import CURATED, GEONAMES, AliasRow, GeoRow, ShapeRow
from src.domain.points_of_interest import analysed_version
from src.domain.query_sentence_text import shipped_languages
from src.services.projects.script_binding import bind_script_actor


if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CITIES_COLUMNS = 19
SECTION_CODE = 'PPLX'
"""The GeoNames feature code of a section of a populated place (a neighbourhood: Rome's "Pigna", Lyon's
"Lyon 02"). A photo is placed at the nearest row of ``geo_places``; a section is loaded only when
:func:`district_parents` names the town it belongs to, so the nearest row is never a neighbourhood that
holds the photo in place of its city (https://www.geonames.org/export/codes.html)."""
SEAT_RANK = {'PPLC': 0, 'PPLA': 1, 'PPLA2': 2, 'PPLA3': 3, 'PPLA4': 4}
"""The feature codes of the seat of an administrative unit, highest first: a capital, then the seat of a
first-, second-, third- and fourth-order division (https://www.geonames.org/export/codes.html). ``PPLA4`` is the
seat of the unit the ``admin4`` code names, so it is the lowest code that can be the seat of the unit
:func:`district_parents` groups by; ``PPLA5`` (Marseille's arrondissements) is below it."""
STORED_FILTER = 'sections-of-no-town-out+districts-up'
MAX_ROWS = 2_000_000
MAX_UNZIPPED_BYTES = 1 << 30
MAX_ALIAS_BYTES = 4 << 30
"""``alternateNamesV2.txt`` is about 0.8 GB unzipped today and grows; it is read line by line, never held."""
ALTERNATE_COLUMNS = 10
ALIAS_NAME, ALIAS_LANGUAGE, ALIAS_HISTORIC = 3, 2, 7
CURATED_ALIASES = Path(__file__).resolve().parents[3] / 'examples' / 'place_aliases.json'
"""The names of regions GeoNames does not list, each with the source of the claim."""
MAX_RINGS = 500_000
COUNTRY_INFO_COLUMNS = 17
_MEMBER = 'cities500.txt'
_SHAPES_MEMBER = 'shapes_all_low.txt'
_ALTERNATE_MEMBER = 'alternateNamesV2.txt'
_SHAPES_HEADER = 'geoNameId\tgeoJSON'

_Unit = tuple[str, str, str, str, str]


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


def parse_admin1_ids(text: str) -> dict[int, tuple[str, str]]:
    """``geonameId`` of a first-level region to its ``(country, admin1 code)``, from an ``admin1CodesASCII.txt`` body
    (the key column is ``<country>.<code>``, the geonameId the fourth)."""
    out: dict[int, tuple[str, str]] = {}
    for fields in csv.reader(io.StringIO(text), delimiter='\t', quoting=csv.QUOTE_NONE):
        if not fields:
            continue
        country, _, code = fields[0].partition('.')
        if len(fields) != 4 or not code or not fields[3].isdigit():
            raise PlaceDataError(f'a code file row has no region id: {fields[:2]}')
        out[int(fields[3])] = (country, code)
    return out


def alias_languages() -> frozenset[str]:
    """The languages a region's alternate name is kept in: none given (the name as the place's own people write
    it), English, and every language a library's search can read (``examples/query_sentence/<code>.json``). A
    GeoNames language such as ``pt-BR`` or ``zh-Hans`` counts by its first part."""
    return frozenset({'', 'en', *shipped_languages()})


def parse_aliases(
    lines: Iterator[str], regions: Mapping[int, tuple[str, str]], languages: Collection[str]
) -> list[AliasRow]:
    """The alternate names of the first-level regions in ``alternateNamesV2.txt`` lines, each once, as
    ``(country, admin1 code, name)``. A name of a place that is not a region, of a language outside ``languages``
    (this leaves the pseudo-languages ``abbr``, ``link``, ``wkdt``, ``iata``, ``post`` out too) or marked historic
    is skipped. A line of another width raises :class:`PlaceDataError`."""
    out: dict[AliasRow, None] = {}
    for number, line in enumerate(lines, 1):
        fields = line.rstrip('\n').split('\t')
        if len(fields) != ALTERNATE_COLUMNS:
            raise PlaceDataError(
                f'alternateNamesV2 line {number}: {len(fields)} columns, not {ALTERNATE_COLUMNS}'
            )
        if fields[ALIAS_HISTORIC] == '1' or not fields[ALIAS_NAME].strip():
            continue
        if fields[ALIAS_LANGUAGE].split('-', 1)[0] not in languages:
            continue
        region = regions.get(int(fields[1])) if fields[1].isdigit() else None
        if region is not None:
            out[AliasRow(*region, fields[ALIAS_NAME].strip(), GEONAMES)] = None
    return list(out)


def curated_aliases(path: Path, regions: Mapping[int, tuple[str, str]]) -> list[AliasRow]:
    """The names ``path`` (``examples/place_aliases.json``) gives to regions GeoNames lists: each entry holds the
    country, the admin1 code, the name and the note that says why the name means that region. An entry with no
    note, or for a region ``regions`` (the admin1 file) does not hold, raises :class:`PlaceDataError`: a name
    nobody can trace, or for a region that is gone, is never loaded."""
    known = set(regions.values())
    out: list[AliasRow] = []
    for entry in json.loads(path.read_text(encoding='utf-8'))['aliases']:
        country, code, name = entry.get('country'), entry.get('admin1'), entry.get('name')
        if not (country and code and name):
            raise PlaceDataError(
                f'{path.name}: an alias needs a country, an admin1 code and a name: {entry}'
            )
        if not str(entry.get('note', '')).strip():
            raise PlaceDataError(f'{path.name}: the alias {name!r} has no note giving its source')
        if (country, code) not in known:
            raise PlaceDataError(
                f'{path.name}: the alias {name!r} names {country}.{code}, not a GeoNames region'
            )
        out.append(AliasRow(country, code, name, CURATED))
    return out


def curated_pairs(path: Path) -> list[tuple[str, str]]:
    """The ``(country, admin1 code)`` each entry of ``path`` names, so a loaded data set is asked only for those."""
    entries = json.loads(path.read_text(encoding='utf-8'))['aliases']
    return sorted(
        {
            (str(e['country']), str(e['admin1']))
            for e in entries
            if e.get('country') and e.get('admin1')
        }
    )


def district_parents(units: Mapping[_Unit, Sequence[tuple[int, str]]]) -> dict[int, int]:
    """``geonameId`` of a district to the id of its town, from the places of each ``admin4`` unit.

    GeoNames gives every populated place the admin codes of the unit it lies in; ``admin4`` is the municipality
    where the country fills it (France's commune, Germany's Gemeinde, Belgium's commune): Paris and its
    arrondissements share ``FR.11.75.751.75056``, Marseille and its ten share ``FR.93.13.133.13055``. The town of
    a unit is its place with the highest seat code (:data:`SEAT_RANK`); every other place of the unit is a
    district of it. A unit with no seat code, or with two places of the highest one, names no town, so its places
    stay as they are (nothing is guessed). A country that leaves ``admin4`` empty has no units, so no
    district there is rolled up: the ``hierarchy`` file of the export (user-entered parent links) gave Paris 15
    and 16 the wrong towns, Vanves and Neuilly, and covers 5,940 of 237,000 places, so it is not used.
    ``units`` maps a unit to its ``(geonameId, feature code)`` pairs."""
    out: dict[int, int] = {}
    for members in units.values():
        seats = [(SEAT_RANK[code], gid) for gid, code in members if code in SEAT_RANK]
        if not seats:
            continue
        best = min(rank for rank, _ in seats)
        top = [gid for rank, gid in seats if rank == best]
        if len(top) != 1:
            continue
        out.update({gid: top[0] for gid, _ in members if gid != top[0]})
    return out


def parse_cities(
    lines: Iterator[str], admin1: Mapping[str, str], admin2: Mapping[str, str], version: str
) -> Iterator[GeoRow]:
    """The ``geo_places`` rows of ``cities500.txt`` lines, each district with its town
    (:func:`district_parents`), but the sections of a populated place (:data:`SECTION_CODE`) that have none. A
    row with a bad shape, coordinate or id raises :class:`PlaceDataError`, a section's included; nothing else
    is skipped. The whole file is read before the first row is yielded: a district's town can come after it."""
    rows: list[GeoRow] = []
    sections: set[int] = set()
    units: dict[_Unit, list[tuple[int, str]]] = {}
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
            sections.add(geonames_id)
        country, a1, a2 = fields[8], fields[10] or None, fields[11] or None
        a1_name = admin1.get(f'{country}.{a1}') if a1 else None
        a2_name = admin2.get(f'{country}.{a1}.{a2}') if a1 and a2 else None
        if fields[13]:
            unit = (country, fields[10], fields[11], fields[12], fields[13])
            units.setdefault(unit, []).append((geonames_id, fields[7]))
        rows.append(
            GeoRow(
                geonames_id,
                fields[1],
                fields[2],
                country,
                a1,
                a1_name,
                a2_name,
                lat,
                lon,
                population,
                None,
                version,
            )
        )
    parents = district_parents(units)
    for row in rows:
        parent = parents.get(row.geonames_id)
        if parent is not None or row.geonames_id not in sections:
            yield row._replace(parent=parent)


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
                yield ShapeRow(geonames_id, countries[geonames_id], part, ring, outline, version)


def _unzipped(path: Path, member: str, limit: int = MAX_UNZIPPED_BYTES) -> Iterator[str]:
    """The lines of ``member`` of the zip at ``path``, refused above ``limit`` bytes."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        if info.file_size > limit:
            raise PlaceDataError(f'{member} is larger than {limit} bytes')
        with archive.open(info) as raw:
            yield from io.TextIOWrapper(raw, encoding='utf-8')


def _read(
    directory: Path, curated: Path
) -> tuple[str, list[GeoRow], list[ShapeRow], list[AliasRow]]:
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    version = stored_version(str(manifest['dataset_version']))
    admin1 = parse_names((directory / 'admin1CodesASCII.txt').read_text(encoding='utf-8'))
    admin2 = parse_names((directory / 'admin2Codes.txt').read_text(encoding='utf-8'))
    regions = parse_admin1_ids((directory / 'admin1CodesASCII.txt').read_text(encoding='utf-8'))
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
    aliases = [
        *curated_aliases(curated, regions),
        *parse_aliases(
            _unzipped(directory / 'alternateNamesV2.zip', _ALTERNATE_MEMBER, MAX_ALIAS_BYTES),
            regions,
            alias_languages(),
        ),
    ]
    return version, rows, shapes, aliases


async def loaded_version() -> str | None:
    """The version of the data set (towns and country outlines of one version), ``None`` while it is
    not fully loaded."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'read the place data set') as tx,
    ):
        return await repo.dataset_version(tx)


async def load(directory: Path, curated: Path = CURATED_ALIASES) -> dict[str, int | str]:
    """Load the data set of ``directory`` with the curated region names of ``curated`` (the shipped file unless
    given); its version and the counts of towns loaded, towns of an old version removed, country rings loaded,
    region aliases loaded and ledger rows opened."""
    version, rows, shapes, aliases = await asyncio.to_thread(_read, directory, curated)
    async with async_session_factory()() as session:
        for start in range(0, len(rows), repo.GEO_CHUNK):
            async with deployment_tx(session, 'load geo_places'):
                await repo.upsert_geo_places(session, rows[start : start + repo.GEO_CHUNK])
        async with deployment_tx(session, 'drop old geo_places versions'):
            removed = await repo.delete_other_versions(session, version)
        async with deployment_tx(session, 'replace geo_country_shapes'):
            await repo.replace_country_shapes(session, shapes)
        async with deployment_tx(session, 'replace geo_place_aliases'):
            await repo.replace_aliases(session, aliases)
        opened = await seed(session, version)
    return {
        'version': version,
        'loaded': len(rows),
        'removed': removed,
        'rings': len(shapes),
        'aliases': len(aliases),
        'opened': opened,
    }


async def refresh_curated_aliases(curated: Path = CURATED_ALIASES) -> int:
    """Make the curated rows of ``geo_place_aliases`` equal ``curated`` (the shipped file) without fetching
    or loading anything else; the rows added or removed (0: already equal). The loaded rows are the record of
    what was loaded last, so no second stamp can drift from them. The file is checked against the regions
    of the loaded towns (only the regions the file names are read), as a full load checks it against GeoNames' admin1 file."""
    async with async_session_factory()() as session:
        async with deployment_tx(session, 'read the curated place aliases') as tx:
            regions = await reads.admin1_names(tx, await asyncio.to_thread(curated_pairs, curated))
            loaded = await repo.curated_aliases_loaded(tx)
        wanted = await asyncio.to_thread(curated_aliases, curated, dict(enumerate(regions)))
        wanted_keys = {(r.country, r.admin1, r.name) for r in wanted}
        if wanted_keys == loaded:
            return 0
        async with deployment_tx(session, 'replace curated geo_place_aliases'):
            await repo.replace_curated_aliases(session, wanted)
    return len(wanted_keys ^ loaded)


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
    done = asyncio.run(run_with_engine(load(args.directory), 'op-places-load', one_shot=True))
    print(json.dumps(done, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
