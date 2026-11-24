"""Load the GeoNames place data into ``geo_places`` (deployment-wide reference data).

``python -m src.services.library.places_load DIR`` reads what ``scripts/library/fetch_geonames.py``
wrote (``manifest.json``, ``cities500.zip``, ``admin1CodesASCII.txt``, ``admin2Codes.txt``).
File formats are those of the GeoNames export readme
(https://download.geonames.org/export/dump/readme.txt): tab-separated UTF-8; ``cities500.txt`` has
the ``geoname`` table's 19 columns (geonameid, name, asciiname, alternatenames, latitude, longitude,
feature class, feature code, country code, cc2, admin1 code, admin2 code, admin3 code, admin4 code,
population, elevation, dem, timezone, modification date); ``admin1CodesASCII.txt`` and
``admin2Codes.txt`` map ``<country>.<admin1>[.<admin2>]`` to a name. The data is CC BY 4.0
(credited in ``ATTRIBUTION.md``).

One deployment transaction per chunk (``geo_places`` belongs to no project): rows are upserted by
``geonames_id`` through ``unnest`` arrays, rows of an older data set version are deleted at the end,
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
from typing import TYPE_CHECKING

from src.db.repos import library_places as repo
from src.db.repos.analysers import geocoder_analyser
from src.db.session import async_session_factory, deployment_tx


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

CITIES_COLUMNS = 19
MAX_ROWS = 2_000_000
MAX_UNZIPPED_BYTES = 1 << 30
_MEMBER = 'cities500.txt'

GeoRow = tuple[
    int, str, str, str, str | None, str | None, str | None, float, float, int | None, str
]


class PlaceDataError(ValueError):
    """A data file that is not what the GeoNames export documents."""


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
    """The ``geo_places`` rows of ``cities500.txt`` lines. A row with a bad shape, coordinate or id
    raises :class:`PlaceDataError`; nothing is skipped silently."""
    for number, line in enumerate(lines, 1):
        fields = line.rstrip('\n').split('\t')
        if len(fields) != CITIES_COLUMNS:
            raise PlaceDataError(f'cities500 line {number}: {len(fields)} columns, not 19')
        try:
            geonames_id, lat, lon = int(fields[0]), float(fields[4]), float(fields[5])
            population = int(fields[14]) if fields[14] else None
        except ValueError as exc:
            raise PlaceDataError(f'cities500 line {number}: {exc}') from exc
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or not fields[8]:
            raise PlaceDataError(f'cities500 line {number}: no valid position or country')
        country, a1, a2 = fields[8], fields[10] or None, fields[11] or None
        a1_name = admin1.get(f'{country}.{a1}') if a1 else None
        a2_name = admin2.get(f'{country}.{a1}.{a2}') if a1 and a2 else None
        yield (
            geonames_id, fields[1], fields[2], country, a1, a1_name, a2_name,
            lat, lon, population, version,
        )  # fmt: skip
        if number > MAX_ROWS:
            raise PlaceDataError(f'more than {MAX_ROWS} rows: not cities500')


def _read(directory: Path) -> tuple[str, list[GeoRow]]:
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    version = str(manifest['dataset_version'])
    admin1 = parse_names((directory / 'admin1CodesASCII.txt').read_text(encoding='utf-8'))
    admin2 = parse_names((directory / 'admin2Codes.txt').read_text(encoding='utf-8'))
    with zipfile.ZipFile(directory / 'cities500.zip') as archive:
        info = archive.getinfo(_MEMBER)
        if info.file_size > MAX_UNZIPPED_BYTES:
            raise PlaceDataError(f'{_MEMBER} is larger than {MAX_UNZIPPED_BYTES} bytes')
        with archive.open(info) as raw:
            rows = list(
                parse_cities(io.TextIOWrapper(raw, encoding='utf-8'), admin1, admin2, version)
            )
    if not rows:
        raise PlaceDataError('cities500.txt has no row')
    return version, rows


async def loaded_version() -> str | None:
    """The version of the data set in ``geo_places``, ``None`` while it is empty."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'read the place data set') as tx,
    ):
        return await repo.dataset_version(tx)


async def load(directory: Path) -> dict[str, int | str]:
    """Load the data set of ``directory``; its version and the counts of rows loaded, rows of an old
    version removed and ledger rows opened."""
    version, rows = await asyncio.to_thread(_read, directory)
    async with async_session_factory()() as session:
        for start in range(0, len(rows), repo.GEO_CHUNK):
            async with deployment_tx(session, 'load geo_places'):
                await repo.upsert_geo_places(session, rows[start : start + repo.GEO_CHUNK])
        async with deployment_tx(session, 'drop old geo_places versions'):
            removed = await repo.delete_other_versions(session, version)
        opened = await seed(session, version)
    return {'version': version, 'loaded': len(rows), 'removed': removed, 'opened': opened}


async def seed(session: AsyncSession, version: str) -> int:
    """Open a ``geocoder`` ledger row for every located photo (a library's job places it) that has
    none or has one done for another version; chunked by key range, one transaction each."""
    opened = 0
    after = 0
    async with deployment_tx(session, 'find the last photo key') as tx:
        last = await repo.max_photo_key(tx)
        analyser = await geocoder_analyser(tx, version)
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
    print(json.dumps(asyncio.run(load(args.directory)), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
